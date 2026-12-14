"""One complete pick on the REAL robot without the GUI: camera -> AI -> locked
coordinate -> robot X/Y (calibrated, height-corrected) -> ONE command on the serial port.

    python tools/pick_once.py --yes
    python tools/pick_once.py --yes --confidence 0.35 --max-seconds 90

Steps: loads the model, opens the webcam, opens the robot session exactly like
`python -m src.main --robot serial` (same config, calibration, ROI and safety
checks), waits until the robot has finished its boot/HOME output, waits for a
LOCKED product that passes every check, sends ONE command, then watches the robot
replies and the pick spot (PICKED / FAILED_STILL_PRESENT) and exits.
If the robot reports a HOME failure (NEED_HOME) nothing is sent.
Everything is logged in logs/picks_*.csv; snapshots in logs/pick_once_*.jpg.
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

from _common import PROJECT_ROOT, imwrite, read_json, resolve

import cv2

from src.calib_check import CheckSettings, check_mapping, load_reference
from src.camera import CameraConfig, USBCamera
from src.centroid import add_centroids
from src.models import DEFAULT_MODEL, MODEL_CHOICES, MODEL_LABELS, create_detector, default_checkpoint
from src.exclusion import load_exclusion
from src.mask_nms import mask_nms
from src.robot_session import RobotSessionError, build_session
from src.tracking import ObjectTracker, load_tracking_config
from src.visualizer import Visualizer

NOT_READY_MARKERS = ("NEED_HOME", "ERR HOME", "HOME that bai")


def snapshot(vis: Visualizer, frame, detections, tracks, session, name: str) -> None:
    mgr = session.manager
    view = vis.render(frame, detections, 0.0, 0.0, {}, tracks=tracks)
    zones = [(z.center_px, z.radius_px, False) for z in mgr.zones]
    view = vis.draw_robot_overlay(view, tracks, mgr.status_lines(time.perf_counter()), mgr.track_tags(), zones,
                                  None if mgr.roi is None else mgr.roi.polygon_px, None, mgr.targets)
    path = resolve(f"logs/pick_once_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{name}.jpg")
    imwrite(path, view)
    print(f"snapshot: {path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yes", action="store_true", help="required: allow ONE real command to the robot")
    ap.add_argument("--confidence", type=float, default=0.35)
    ap.add_argument("--nms-iou", type=float, default=0.55)
    ap.add_argument("--model", choices=MODEL_CHOICES, default=DEFAULT_MODEL, help="yolo (default) or rfdetr")
    ap.add_argument("--checkpoint", type=Path, default=None, help="default: the file of --model")
    ap.add_argument("--max-seconds", type=float, default=90.0, help="give up if nothing was sent by then")
    ap.add_argument("--quiet-s", type=float, default=6.0, help="robot silent this long = boot/HOME finished")
    ap.add_argument("--watch-s", type=float, default=30.0, help="max time to watch after sending")
    ap.add_argument("--skip-calib-check", action="store_true",
                    help="do not verify the mapping on the plate marks before sending")
    args = ap.parse_args()
    if not args.yes:
        print("This moves the REAL robot. Re-run with --yes when the work area is clear.")
        return 2

    checkpoint = default_checkpoint(args.model, PROJECT_ROOT) if args.checkpoint is None else resolve(args.checkpoint)
    detector = create_detector(args.model, checkpoint, args.confidence).load()
    print(f"model loaded: {MODEL_LABELS[args.model]} ({checkpoint.name})")
    tracker = ObjectTracker(load_tracking_config(resolve("config/tracking_config.json")))
    exclusion = load_exclusion(resolve("config/effector_exclusion.json"))
    print("effector exclusion:", "ON" if exclusion else "none")
    want = tuple(read_json("calibration/homography.json")["image_size"])
    camera = None
    for attempt in range(3):     # the webcam sometimes starts at 640x480: reopen until the size matches
        camera = USBCamera(CameraConfig(**read_json("config/camera_config.json"))).open()
        ok, frame = camera.read()
        got = None if not ok or frame is None else (frame.shape[1], frame.shape[0])
        if got == want:
            break
        print(f"camera gives {got}, calibration needs {want}: reopening ({attempt + 1}/3)")
        camera.release()
        camera = None
        time.sleep(1.0)
    if camera is None:
        print("camera never delivered the calibrated frame size - nothing sent")
        return 1
    print(f"camera opened {want[0]}x{want[1]}")
    try:
        session = build_session("serial", PROJECT_ROOT, resolve("config/robot_config.json"),
                                resolve("config/pick_config.json"), resolve("calibration/homography.json"),
                                None, PROJECT_ROOT / "logs", confirm=lambda _: "YES")
    except RobotSessionError as exc:
        camera.release()
        print(exc)
        return 3
    vis = Visualizer(MODEL_LABELS[args.model])
    if not args.skip_calib_check:
        time.sleep(1.5)                                       # auto-exposure
        ok, frame = camera.read()
        report = check_mapping(frame, session.transform, load_reference(resolve("calibration/points.json")),
                               CheckSettings(max_check_error_mm=session.manager.geometry.max_check_error_mm or 3.0))
        print(f"calibration check {report.status}: {report.message}")
        if not report.ok:
            print("nothing sent. Fix it in the main program (key K, then Y) or with tools/recalibrate.py.")
            camera.release()
            session.close()
            return 6
    mgr, link = session.manager, session.link
    start = time.perf_counter()
    last_rx_count, last_rx_time = 0, start
    sent_at = None
    frame = detections = tracks = None
    try:
        while True:
            ok, frame = camera.read()
            captured = time.perf_counter()
            if not ok:
                print("camera read failed")
                return 1
            detections = add_centroids(mask_nms(detector.predict(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)),
                                                args.nms_iou), frame.shape[:2])
            if exclusion is not None:
                detections, _ = exclusion.filter(detections, (frame.shape[1], frame.shape[0]))
            now = time.perf_counter()
            tracks = tracker.update(detections, timestamp=now)
            mgr.update(now, tracks, tracker.last_stats, (frame.shape[1], frame.shape[0]), frame_time=captured)
            rx = getattr(link, "rx_log", [])
            if len(rx) != last_rx_count:
                last_rx_count, last_rx_time = len(rx), now
            if sent_at is None:
                bad = [line for line in rx if any(m in line for m in NOT_READY_MARKERS)]
                if bad:
                    print(f"ROBOT NOT READY, nothing sent: {bad[-1]}")
                    print("Fix HOME on the robot (serial_monitor: HOME) and run again.")
                    return 4
                quiet = now - last_rx_time >= args.quiet_s and now - start >= args.quiet_s
                ready = [(tid, info) for tid, info in mgr.targets.items() if not info["reasons"]]
                if quiet and ready and mgr.next_candidate is not None:
                    info = mgr.targets[mgr.next_candidate]
                    print(f"target ID {mgr.next_candidate}: X {info['xy'][0]:.1f} Y {info['xy'][1]:.1f} mm "
                          f"-> {info['wire']!r} + CR")
                    snapshot(vis, frame, detections, tracks, session, "before")
                    mgr.request_pick()
                    sent_at = now
                elif now - start > args.max_seconds:
                    print("nothing sent: no product passed the checks in time")
                    for tid, info in sorted(mgr.targets.items()):
                        xy = "n/a" if info["xy"] is None else f"X {info['xy'][0]:.1f} Y {info['xy'][1]:.1f}"
                        print(f"  ID {tid}: {xy} -> {info['reasons'] or 'ok'}")
                    if not mgr.targets:
                        print("  no LOCKED product seen")
                    return 5
            else:
                finished = mgr.jobs and not mgr.jobs[-1].active
                if finished or now - sent_at > args.watch_s:
                    job = mgr.jobs[-1] if mgr.jobs else None
                    snapshot(vis, frame, detections, tracks, session, "after")
                    print(f"RESULT: {job.state if job else 'not sent'} - {mgr.message}")
                    return 0
    finally:
        camera.release()
        session.close()


if __name__ == "__main__":
    raise SystemExit(main())
