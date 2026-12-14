"""Run webcam inference with the local model (YOLO11s-seg V7 by default, RF-DETR Seg Small
with ``--model rfdetr``), Task 3 pixel tracking and, optionally, the pick workflow (``--robot dry-run`` / ``--robot serial``).

Without ``--robot`` only pixel coordinates (u, v) are produced and nothing is sent.
With ``--robot`` commands start only on key P (one pick) or after key A (auto mode);
robot X/Y come exclusively from a calibration file, never from raw pixels.
"""

from __future__ import annotations

import argparse
import csv
import json
import threading
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np

try:
    from .calib_check import (CHECK_BLOCK, CHECK_FIX, CHECK_OK, CheckReport, CheckSettings, apply_fix,
                              check_mapping, load_reference)
    from .camera import CameraConfig, USBCamera
    from .centroid import add_centroids
    from .models import DEFAULT_MODEL, MODEL_CHOICES, MODEL_LABELS, create_detector, default_checkpoint
    from .display import open_window, show_fitted
    from .mask_nms import mask_nms
    from .robot_session import RobotSession, RobotSessionError, build_session
    from .tracking import ObjectTracker, load_tracking_config
    from .exclusion import load_exclusion
    from .frame_pipeline import InferenceWorker, LatestFrameGrabber
    from .visualizer import Visualizer
except ImportError:  # Support `python src/main.py` as well as `python -m src.main`.
    from calib_check import (CHECK_BLOCK, CHECK_FIX, CHECK_OK, CheckReport, CheckSettings, apply_fix,
                             check_mapping, load_reference)
    from camera import CameraConfig, USBCamera
    from centroid import add_centroids
    from models import DEFAULT_MODEL, MODEL_CHOICES, MODEL_LABELS, create_detector, default_checkpoint
    from display import open_window, show_fitted
    from mask_nms import mask_nms
    from robot_session import RobotSession, RobotSessionError, build_session
    from tracking import ObjectTracker, load_tracking_config
    from exclusion import load_exclusion
    from frame_pipeline import InferenceWorker, LatestFrameGrabber
    from visualizer import Visualizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WINDOW_NAME = "DELTA_AI_VISION"
SCENE_SHIFT_SHOW_SECONDS = 10.0  # How long the on-screen "scene shift" warning stays.
TRACK_LOG_FIELDS = [
    "time_s", "inference_index", "inference_ms", "postprocess_ms", "detections",
    "track_id", "class_id", "class_name", "state", "observed", "confidence", "centroid_method",
    "cur_u", "cur_v", "lock_u", "lock_v", "hits", "misses", "class_uncertain", "class_conflicts",
    "revivals", "lock_refreshes", "merged_ids", "scene_shift_du", "scene_shift_dv",
]


def load_camera_config(path: Path) -> CameraConfig:
    with path.open("r", encoding="utf-8") as file:
        return CameraConfig(**json.load(file))


def _resolve(path: Path) -> Path:
    """Relative CLI paths are resolved against the project root."""
    return path if path.is_absolute() else PROJECT_ROOT / path


def _log_tracks(writer: Any, t: float, index: int, inference_ms: float, postprocess_ms: float,
                n_detections: int, tracks: list[Any], scene_shift: dict[str, Any] | None = None) -> None:
    """Write one CSV row per track for offline flicker/stability analysis.

    ``scene_shift`` (only on the inference where it was detected) fills the shift columns.
    """
    du = f"{scene_shift['du']:.1f}" if scene_shift else ""
    dv = f"{scene_shift['dv']:.1f}" if scene_shift else ""
    for track in tracks:
        lock = track.locked_centroid or (None, None)
        writer.writerow({
            "time_s": f"{t:.3f}", "inference_index": index, "inference_ms": f"{inference_ms:.1f}",
            "postprocess_ms": f"{postprocess_ms:.1f}", "detections": n_detections,
            "track_id": track.track_id, "class_id": track.class_id, "class_name": track.class_name,
            "state": track.state, "observed": int(track.observed_this_update),
            "confidence": f"{track.confidence:.4f}", "centroid_method": track.centroid_method,
            "cur_u": track.current_centroid[0], "cur_v": track.current_centroid[1],
            "lock_u": lock[0], "lock_v": lock[1], "hits": track.hits, "misses": track.misses,
            "class_uncertain": int(track.class_uncertain), "class_conflicts": track.class_conflicts,
            "revivals": track.revivals, "lock_refreshes": track.lock_refreshes,
            "merged_ids": " ".join(map(str, track.merged_ids)),
            "scene_shift_du": du, "scene_shift_dv": dv,
        })


class CalibrationChecker:
    """Runs calib_check.check_mapping in a background thread (~1 s) and gates picking."""

    START_DELAY_S = 1.5      # let auto-exposure settle before the start-up check

    def __init__(self, session: Any, calibration_path: Path, points_path: Path, settings: CheckSettings) -> None:
        self.session = session
        self.calibration_path = calibration_path
        self.points_path = points_path
        self.settings = settings
        self.report: CheckReport | None = None
        self.report_time = 0.0
        self.frame: Any = None
        self._thread: threading.Thread | None = None
        self.session.manager.calibration_gate = "calibration check pending"

    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, frame: Any) -> None:
        if self.busy:
            return
        self.frame = frame
        self.session.manager.calibration_gate = "calibration check running"
        transform = self.session.transform
        reference = load_reference(self.points_path)
        print("[calib] checking the pixel -> robot mapping on the plate marks ...")

        def run() -> None:
            try:
                report = check_mapping(frame, transform, reference, self.settings)
            except Exception as exc:  # never let the check crash the app
                report = CheckReport(CHECK_BLOCK, f"check failed: {exc!r}")
            self.report, self.report_time = report, perf_counter()

        self._thread = threading.Thread(target=run, name="calib-check", daemon=True)
        self._thread.start()

    def poll(self) -> None:
        """Main thread: apply a finished report to the pick gate (once)."""
        if self.busy or self.report is None or self._thread is None:
            return
        self._thread = None
        r = self.report
        gate = None if r.status == CHECK_OK else (
            "camera moved: press Y to apply the re-fit (K = check again)" if r.status == CHECK_FIX
            else f"calibration check failed: {r.message}")
        self.session.manager.calibration_gate = gate
        print(f"[calib] {r.status}: {r.message}")

    def apply(self) -> None:
        r = self.report
        if r is None or r.status != CHECK_FIX or self.busy:
            print("[calib] nothing to apply (press K to check first)")
            return
        backup = apply_fix(r, self.calibration_path, self.points_path, self.frame)
        message = self.session.reload_calibration(self.calibration_path)
        self.session.manager.calibration_gate = None
        print(f"[calib] new calibration applied ({message}); old files in {backup}")
        self.report = CheckReport(CHECK_OK, f"re-fit applied: {message}", r.n_found, r.n_compared,
                                  drift_mm={}, pixels=r.pixels, image_size=r.image_size)
        self.report_time = perf_counter()

    def draw(self, view: Any) -> None:
        """Marks coloured by drift for 15 s after a check, plus a status banner."""
        r = self.report
        if r is None and not self.busy:
            return
        h = view.shape[0]
        if self.busy:
            text, color = "CALIBRATION CHECK running ...", (0, 200, 255)
        else:
            color = {CHECK_OK: (0, 200, 0), CHECK_FIX: (0, 200, 255)}.get(r.status, (0, 0, 255))
            text = f"CALIBRATION {r.status}: {r.message}"
            if perf_counter() - self.report_time < 15.0:
                for name, (u, v) in r.pixels.items():
                    d = r.drift_mm.get(name)
                    c = (0, 200, 0) if d is not None and d <= self.settings.ok_mm else (
                        (0, 200, 255) if d is not None else (200, 200, 200))
                    cv2.drawMarker(view, (int(round(u)), int(round(v))), c, cv2.MARKER_TILTED_CROSS, 18, 2)
                    if d is not None:
                        cv2.putText(view, f"{d:.1f}", (int(u) + 8, int(v) - 8), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.5, c, 1, cv2.LINE_AA)
            elif r.status == CHECK_OK:
                return
        (tw, th), _ = cv2.getTextSize(text[:150], cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(view, (0, h // 2 - th - 12), (tw + 16, h // 2 + 8), (20, 20, 20), -1)
        cv2.putText(view, text[:150], (8, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)


def main() -> int:
    parser = argparse.ArgumentParser(description="Webcam product detection (YOLO11s-seg V7 or RF-DETR)")
    parser.add_argument("--model", choices=MODEL_CHOICES, default=DEFAULT_MODEL,
                        help="yolo (default): weights/yolo11s_seg_v7.pt; rfdetr: weights/checkpoint_best_ema.pth")
    parser.add_argument("--checkpoint", type=Path, default=None, help="default: the file of --model")
    parser.add_argument("--camera-config", type=Path, default=PROJECT_ROOT / "config" / "camera_config.json")
    parser.add_argument("--confidence", type=float, default=0.5, help="Confidence threshold (0..1)")
    parser.add_argument("--nms-iou", type=float, default=0.55, help="Class-aware mask/box NMS IoU threshold")
    parser.add_argument("--tracking-config", type=Path, default=PROJECT_ROOT / "config" / "tracking_config.json")
    parser.add_argument("--track-log", type=Path, default=None,
                        help="Optional CSV file with one row per track per inference (e.g. logs/tracks.csv)")
    parser.add_argument("--robot", choices=("off", "dry-run", "serial"), default="off",
                        help="off: vision only. dry-run: full pick workflow, simulated robot. "
                             "serial: real STM32 (refuses unless everything is configured and validated)")
    parser.add_argument("--robot-config", type=Path, default=PROJECT_ROOT / "config" / "robot_config.json")
    parser.add_argument("--pick-config", type=Path, default=PROJECT_ROOT / "config" / "pick_config.json")
    parser.add_argument("--calibration", type=Path, default=PROJECT_ROOT / "calibration" / "homography.json")
    parser.add_argument("--exclusion", type=Path, default=PROJECT_ROOT / "config" / "effector_exclusion.json",
                        help="pixel areas whose detections are ignored (robot effector at rest)")
    parser.add_argument("--no-exclusion", action="store_true", help="do not ignore any area")
    parser.add_argument("--skip-calib-check", action="store_true",
                        help="robot mode: do NOT check the mapping on the plate marks at start-up "
                             "(e.g. marks erased); picking is then allowed without the check")
    parser.add_argument("--intrinsics", type=Path, default=None,
                        help="Lens intrinsics (default: the file named inside the calibration)")
    args = parser.parse_args()

    checkpoint = default_checkpoint(args.model, PROJECT_ROOT) if args.checkpoint is None else _resolve(args.checkpoint)
    if not checkpoint.is_file():
        print(f"Checkpoint not found: {checkpoint}")
        print(f"Copy the user's {MODEL_LABELS[args.model]} file there (see HUONG_DAN_CAI_DAT.md); "
              "no alternate weights are downloaded. Other model: --model "
              + ("rfdetr" if args.model == "yolo" else "yolo"))
        return 2

    camera: USBCamera | None = None
    grabber: LatestFrameGrabber | None = None
    worker: InferenceWorker | None = None
    log_file = None
    session: RobotSession | None = None
    try:
        if args.robot != "off":
            try:
                session = build_session(
                    args.robot, PROJECT_ROOT, _resolve(args.robot_config), _resolve(args.pick_config),
                    _resolve(args.calibration), None if args.intrinsics is None else _resolve(args.intrinsics),
                    PROJECT_ROOT / "logs")
            except RobotSessionError as exc:
                print(exc)
                return 3
        tracker = ObjectTracker(load_tracking_config(_resolve(args.tracking_config)))
        exclusion = None if args.no_exclusion else load_exclusion(_resolve(args.exclusion))
        if exclusion is not None:
            print(f"Ignoring detections in {len(exclusion.polygons_px)} exclusion area(s) "
                  f"({exclusion.label}) from {_resolve(args.exclusion)}")
        print(f"Tracking config loaded: {_resolve(args.tracking_config)}")
        lowest = min([tracker.config.confidence_threshold,
                      *tracker.config.class_confidence_thresholds.values()])
        if args.confidence > lowest:
            print(f"WARNING: model --confidence {args.confidence:.2f} is above the lowest tracking "
                  f"threshold {lowest:.2f}; detections between them never reach the tracker. "
                  f"Run with --confidence {lowest:.2f} to use class_confidence_thresholds.")
        log_writer = None
        if args.track_log is not None:
            log_path = _resolve(args.track_log)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_file = log_path.open("w", newline="", encoding="utf-8")
            log_writer = csv.DictWriter(log_file, fieldnames=TRACK_LOG_FIELDS)
            log_writer.writeheader()
            print(f"Writing track log: {log_path}")
        camera = USBCamera(load_camera_config(args.camera_config)).open()
        # Driver properties are read once here: the capture object is used by the camera
        # thread from now on and must not be queried concurrently.
        camera_info = camera.get_camera_info()
        print("Camera opened:", camera_info)
        detector = create_detector(args.model, checkpoint, args.confidence).load()
        print(f"{MODEL_LABELS[args.model]} loaded from: {checkpoint}")
        visualizer = Visualizer(MODEL_LABELS[args.model])

        def analyse(image_bgr: Any) -> dict[str, Any]:
            """Heavy, stateless part (inference thread): model + NMS + centroids + exclusion."""
            t0 = perf_counter()
            found = detector.predict(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
            t1 = perf_counter()
            found = add_centroids(mask_nms(found, args.nms_iou), image_bgr.shape[:2])
            if exclusion is not None:
                found, _ignored = exclusion.filter(found, (image_bgr.shape[1], image_bgr.shape[0]))
            return {"detections": found, "model_ms": (t1 - t0) * 1000.0,
                    "post_ms": (perf_counter() - t1) * 1000.0}

        grabber = LatestFrameGrabber(camera.read).start()
        worker = InferenceWorker(grabber, analyse).start()
        print("Camera and AI run in background threads; the window shows every camera frame.")
        inference_fps = 0.0           # finished inferences per second (not camera FPS)
        previous_inference_end: float | None = None
        inference_index = 0
        inference_ms = postprocess_ms = 0.0
        detections: list[dict[str, Any]] = []
        tracks: list[Any] = []
        last_result_seq = 0
        display_seq = 0
        start_time = perf_counter()
        show_grid = False
        window_ready = False
        if session is not None:
            session.start_time = start_time
        checker: CalibrationChecker | None = None
        if session is not None and not args.skip_calib_check:
            calibration_path = _resolve(args.calibration)
            checker = CalibrationChecker(
                session, calibration_path, calibration_path.parent / "points.json",
                CheckSettings(max_check_error_mm=session.manager.geometry.max_check_error_mm or 3.0))
            print("Start-up calibration check in 1.5 s: keep the plate clear and the robot parked. "
                  "Keys: K = check again, Y = apply a proposed re-fit.")
        elif session is not None:
            print("WARNING: --skip-calib-check: the pixel -> robot mapping is NOT verified at start-up.")

        while True:
            if grabber.error is not None:
                print(f"Camera stopped: {grabber.error}")
                break
            if worker.error is not None:
                print(f"Inference stopped: {worker.error}")
                break
            packet = grabber.wait_newer(display_seq, timeout=0.1)
            if packet is None:
                packet = grabber.latest()
                if packet is None:            # no frame yet
                    if window_ready and (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q"), 27):
                        break
                    continue
            display_seq = packet.seq
            frame = packet.frame

            if session is not None:
                session.manager.poll_link(perf_counter())   # ACK/DONE/ERR within one frame
            if checker is not None:
                if checker.report is None and not checker.busy and packet.time - start_time >= checker.START_DELAY_S:
                    checker.start(packet.frame)
                checker.poll()

            # A new AI result: tracking + robot logic run HERE (main thread only).
            result = worker.latest()
            if result is not None and result.seq != last_result_seq:
                last_result_seq = result.seq
                inference_end = result.finished
                detections = result.value["detections"]
                inference_ms = result.value["model_ms"]
                analysed = result.packet.frame
                t_track = perf_counter()
                tracks = tracker.update(detections, timestamp=inference_end)
                postprocess_ms = result.value["post_ms"] + (perf_counter() - t_track) * 1000.0
                inference_index += 1
                if previous_inference_end is not None and inference_end > previous_inference_end:
                    measured = 1.0 / (inference_end - previous_inference_end)
                    inference_fps = measured if inference_fps == 0 else 0.8 * inference_fps + 0.2 * measured
                previous_inference_end = inference_end
                shift = tracker.last_scene_shift if tracker.last_stats.get("scene_shift") else None
                if shift is not None:
                    print(f"WARNING: scene shift ({shift['du']:+.0f}, {shift['dv']:+.0f}) px on "
                          f"{shift['tracks']} locked products - camera or table moved? "
                          "(any pixel->robot calibration must be re-checked)")
                if log_writer is not None:
                    _log_tracks(log_writer, inference_end - start_time, inference_index, inference_ms,
                                postprocess_ms, len(detections), tracks, shift)
                    log_file.flush()
                if session is not None:
                    session.manager.update(inference_end, tracks, tracker.last_stats,
                                           (int(analysed.shape[1]), int(analysed.shape[0])),
                                           frame_time=result.packet.time)

            now_display = perf_counter()
            recent_shift = (tracker.last_scene_shift
                            if tracker.last_scene_shift is not None
                            and now_display - tracker.last_scene_shift["time"] < SCENE_SHIFT_SHOW_SECONDS
                            else None)
            frame_size = (int(frame.shape[1]), int(frame.shape[0]))
            info = dict(camera_info, measured_fps=grabber.fps, actual_frame_size=frame_size)
            view = visualizer.render(frame, detections, inference_fps, inference_ms, info,
                                     tracks=tracks, processing_ms=postprocess_ms,
                                     scene_shift=recent_shift)
            if session is not None:
                mgr = session.manager
                zones = [(z.center_px, z.radius_px, False) for z in mgr.zones]
                zones += [(j.pixel, mgr.config.exclusion_radius_px, True) for j in mgr.pending]
                view = visualizer.draw_robot_overlay(
                    view, tracks, mgr.status_lines(perf_counter()), mgr.track_tags(), zones,
                    None if mgr.roi is None else mgr.roi.polygon_px,
                    session.grid_lines(frame_size) if show_grid else None, mgr.targets)
            if checker is not None:
                checker.draw(view)
            if not window_ready:
                size = open_window(WINDOW_NAME, frame_size)
                print(f"Display window {size[0]}x{size[1]} (frame {frame_size[0]}x{frame_size[1]}, "
                      "full frame shown, aspect kept; resize freely)")
                window_ready = True
            if exclusion is not None:
                for poly in exclusion.polygons_px:
                    cv2.polylines(view, [np.round(np.asarray(poly)).astype(np.int32)], True, (90, 90, 90), 2)
            show_fitted(WINDOW_NAME, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if session is not None:
                now = perf_counter()
                if key in (ord("x"), ord("X")):
                    session.manager.emergency_stop(now)
                    continue
                if key in (ord("p"), ord("P")):
                    session.manager.request_pick()
                    continue
                if key in (ord("a"), ord("A")):
                    session.manager.toggle_auto()
                    print(f"[robot] {session.manager.message}")
                    continue
                if key == ord(" "):
                    session.manager.toggle_pause(now)
                    print(f"[robot] {session.manager.message}")
                    continue
                if key in (ord("k"), ord("K")) and checker is not None:
                    checker.start(frame)
                    continue
                if key in (ord("y"), ord("Y")) and checker is not None:
                    checker.apply()
                    continue
                if key in (ord("h"), ord("H")):
                    session.manager.home(now)
                    print(f"[robot] {session.manager.message}")
                    continue
                if key in (ord("g"), ord("G")):
                    show_grid = not show_grid
                    if show_grid and not session.grid_lines(frame_size):
                        print("[robot] no mm grid: calibration missing or for another frame size")
                    continue
            if key in (ord("m"), ord("M")):
                visualizer.show_masks = not visualizer.show_masks
            elif key in (ord("b"), ord("B")):
                visualizer.show_boxes = not visualizer.show_boxes
            elif key in (ord("c"), ord("C")):
                visualizer.show_centroids = not visualizer.show_centroids
            elif key in (ord("r"), ord("R")):
                tracker.reset()
                print("Tracker reset: all tracks cleared (new IDs continue from the last one).")
            elif key in (ord("s"), ord("S")):
                output_dir = PROJECT_ROOT / "logs"
                output_dir.mkdir(parents=True, exist_ok=True)
                output_path = output_dir / f"detection_{datetime.now():%Y%m%d_%H%M%S_%f}.jpg"
                # cv2.imwrite cannot handle non-ASCII Windows paths (e.g. "Đồ Án"); encode
                # in memory and let Python write the bytes instead.
                encoded, buffer = cv2.imencode(".jpg", view)
                try:
                    if not encoded:
                        raise OSError("JPEG encoding failed")
                    output_path.write_bytes(buffer.tobytes())
                    print(f"Saved result image: {output_path}")
                except OSError as exc:
                    print(f"Could not save result image: {output_path} ({exc})")
    except (FileNotFoundError, RuntimeError, ValueError, OSError, ImportError) as exc:
        print(f"Startup or inference error: {exc}")
        return 1
    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        if worker is not None:
            worker.stop()
        if grabber is not None:
            grabber.stop()
        if session is not None:
            mgr = session.manager
            if mgr is not None and mgr.robot_busy:
                mgr.emergency_stop(perf_counter())   # Never quit with a command still running.
            session.close()
        if camera is not None:
            camera.release()
        if log_file is not None:
            log_file.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
