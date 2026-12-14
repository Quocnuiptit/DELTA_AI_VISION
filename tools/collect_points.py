"""Task 4 step 2: collect pixel <-> robot (X, Y) mm correspondences.

Three ways (the first two open the webcam):

  product (recommended): the AI finds the product; you click a LOCKED product and
      type the robot X Y you read after jogging the suction cup onto its centre.
      The point is measured at product-top height with exactly the same centroid
      the pick pipeline will use, so a tilted camera causes no parallax error.
        python tools/collect_points.py --mode product --confidence 0.35

  click: click the centre of a printed marker (cross / chessboard corner) and type
      its robot X Y. Put the marker sheet at product-top height (on a spacer).
        python tools/collect_points.py --mode click --refine
      Freezing (F) also saves the clean frame to calibration/frame_<time>.png.

  image: click on a saved RAW webcam frame (no webcam needed). It must come from
      this camera at the working resolution with the camera not moved since.
        python tools/collect_points.py --image calibration/frame_xxx.png

For each point you type: robot X Y in mm, optionally followed by its HEIGHT Z above
the table in mm ("60 60" = mark on the table, "60 60 19" = top corner of a 19 mm block
standing on that mark), then the role:
  f = fit point (table points: homography, 9+ spread over the whole area;
      height points: camera position for the parallax correction, 4+ spread),
  c = check point (never used for fitting; 3+ to measure the real accuracy).
Keys: F freeze/unfreeze (click mode), U undo last point, L list points,
      Q/ESC save and quit. The file is saved after every point.
Output: calibration/points.json   Next: python tools/fit_homography.py
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from _common import PROJECT_ROOT, fit_window, help_box, imread, imwrite, magnifier, open_camera, resolve, text

import cv2
import numpy as np

from src.calibration import CHECK, FIT, CalibrationError, CalibrationPoint, load_points, save_points

WINDOW = "Collect calibration points"


class Clicks:
    def __init__(self) -> None:
        self.mouse: tuple[int, int] | None = None
        self.clicked: tuple[int, int] | None = None

    def __call__(self, event, x, y, flags, param) -> None:
        self.mouse = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            self.clicked = (x, y)


def ask_point(default_name: str, u: float, v: float, default_z: float = 0.0) -> CalibrationPoint | None:
    print(f"\nPixel (u={u:.2f}, v={v:.2f})")
    raw = input(f"  Robot X Y [Z height above table, default {default_z:g}] in mm "
                "(e.g. 60 60  or  60 60 19), empty = cancel: ").strip().replace(",", " ")
    if not raw:
        print("  cancelled")
        return None
    try:
        values = [float(t) for t in raw.split()[:3]]
        x, y = values[0], values[1]
        z = values[2] if len(values) == 3 else default_z
    except (ValueError, IndexError):
        print("  need two or three numbers; cancelled")
        return None
    role = input("  Role f=fit / c=check [f]: ").strip().lower()
    name = input(f"  Name [{default_name}]: ").strip() or default_name
    try:
        return CalibrationPoint(name, u, v, x, y, CHECK if role.startswith("c") else FIT, z)
    except CalibrationError as exc:
        print("  invalid:", exc)
        return None


def refine(gray: np.ndarray, uv: tuple[int, int], half: int) -> tuple[float, float]:
    """Sub-pixel corner near the click (works on crosses / chessboard corners)."""
    pts = np.array([[uv]], dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3)
    out = cv2.cornerSubPix(gray, pts, (half, half), (-1, -1), criteria)
    u, v = out[0, 0]
    if math.dist((u, v), uv) > half:          # Refinement wandered off: keep the click.
        return float(uv[0]), float(uv[1])
    return float(u), float(v)


def draw_points(view: np.ndarray, points: list[CalibrationPoint]) -> None:
    for p in points:
        color = (0, 220, 0) if p.role == FIT else (0, 220, 255)
        c = (int(round(p.u)), int(round(p.v)))
        cv2.drawMarker(view, c, color, cv2.MARKER_TILTED_CROSS, 22, 2)
        if p.elevated:
            color = (255, 120, 255) if p.role == FIT else (255, 200, 120)
            cv2.drawMarker(view, c, color, cv2.MARKER_SQUARE, 16, 2)
        z = f" z{p.z_mm:g}" if p.elevated else ""
        text(view, f"{p.name} ({p.x_mm:g},{p.y_mm:g}{z}) {p.role}", (c[0] + 12, c[1] - 10), color, 0.5)


def build_pipeline(args):
    from src.centroid import add_centroids
    from src.models import create_detector, default_checkpoint
    from src.mask_nms import mask_nms
    from src.tracking import ObjectTracker, load_tracking_config

    checkpoint = default_checkpoint(args.model, PROJECT_ROOT) if args.checkpoint is None else resolve(args.checkpoint)
    detector = create_detector(args.model, checkpoint, args.confidence).load()
    tracker = ObjectTracker(load_tracking_config(resolve("config/tracking_config.json")))

    def run(frame, t):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        dets = add_centroids(mask_nms(detector.predict(rgb), 0.55), frame.shape[:2])
        return tracker.update(dets, timestamp=t)
    return run


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("product", "click"), default="product")
    ap.add_argument("--image", type=Path, help="click on this saved raw webcam frame (no webcam)")
    ap.add_argument("--z-mm", type=float, default=0.0,
                    help="default height above the table for typed points (type a 3rd number to override)")
    ap.add_argument("--out", type=Path, default=Path("calibration/points.json"))
    ap.add_argument("--refine", action="store_true", help="click mode: snap to a sub-pixel corner")
    ap.add_argument("--refine-px", type=int, default=8)
    ap.add_argument("--model", choices=("yolo", "rfdetr"), default="yolo", help="product mode detector")
    ap.add_argument("--checkpoint", type=Path, default=None, help="default: the file of --model")
    ap.add_argument("--confidence", type=float, default=0.35)
    ap.add_argument("--camera-config", type=Path, default=Path("config/camera_config.json"))
    args = ap.parse_args()
    out = resolve(args.out)

    points: list[CalibrationPoint] = []
    meta: dict = {}
    if out.is_file():
        points, meta = load_points(out)
        print(f"Loaded {len(points)} existing points from {out} (image {meta.get('image_size')})")

    from time import perf_counter, strftime
    still = None
    if args.image is not None:
        still = imread(resolve(args.image)) if resolve(args.image).is_file() else None
        if still is None:
            print(f"cannot read image {args.image}")
            return 1
        cam_cfg = __import__("json").loads(resolve(args.camera_config).read_text(encoding="utf-8"))
        want = (cam_cfg.get("width"), cam_cfg.get("height"))
        got = (still.shape[1], still.shape[0])
        print(f"Image {args.image} {got[0]}x{got[1]}")
        if None not in want and tuple(want) != got:
            print(f"WARNING: camera_config asks for {want[0]}x{want[1]}; the calibration will only be "
                  "valid for frames of the image size. Use a RAW webcam frame, not a phone photo or "
                  "a screenshot with overlays.")
        if points and meta.get("image_size") and tuple(meta["image_size"]) != got:
            print(f"ERROR: {out} was measured on {meta['image_size']}; use another --out")
            return 1
        args.mode = "click"
    camera = open_camera(args.camera_config) if still is None else None
    pipeline = build_pipeline(args) if args.mode == "product" else None
    clicks = Clicks()
    fit_window(WINDOW, (still.shape[1], still.shape[0]) if still is not None else (1920, 1080))
    cv2.setMouseCallback(WINDOW, clicks)
    frozen = still
    frame_file = str(args.image) if still is not None else meta.get("frame") if points else None
    tracks = []
    size = None
    try:
        while True:
            if frozen is None:
                if camera is None:
                    return 1
                ok, frame = camera.read()
                if not ok:
                    print("camera read failed")
                    return 1
                if pipeline is not None:
                    tracks = pipeline(frame, perf_counter())
            else:
                frame = frozen
            size = (frame.shape[1], frame.shape[0])
            view = frame.copy()
            locked = [t for t in tracks if t.state == "LOCKED"]
            for t in tracks:
                if t.state == "REMOVED":
                    continue
                color = (0, 255, 0) if t.state == "LOCKED" else (0, 200, 255)
                c = t.locked_centroid or t.current_centroid
                cv2.circle(view, c, 8, color, 2)
                text(view, f"ID {t.track_id} {t.class_name} {t.state}", (c[0] + 12, c[1] + 22), color, 0.5)
            draw_points(view, points)
            n_fit = sum(p.role == FIT for p in points)
            mode_line = ("PRODUCT mode: click a GREEN (LOCKED) product, then type robot X Y"
                         if pipeline is not None else
                         "IMAGE mode: click a mark, then type X Y [Z] in the console" if camera is None else
                         f"CLICK mode{' (FROZEN)' if frozen is not None else ''}: click marker centre; F freeze")
            help_box(view, [mode_line, f"points: {n_fit} fit, {len(points) - n_fit} check "
                                       "(aim 9+ fit spread over the area, 3+ check)",
                            "U undo | L list | Q save+quit"])
            magnifier(view, clicks.mouse)
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("f"), ord("F")) and pipeline is None and camera is not None:
                frozen = None if frozen is not None else frame.copy()
                if frozen is not None:
                    path = resolve(f"calibration/frame_{strftime('%Y%m%d_%H%M%S')}.png")
                    imwrite(path, frozen)
                    frame_file = str(path.relative_to(PROJECT_ROOT))
                    print(f"frozen; clean frame saved to {frame_file}")
            if key in (ord("u"), ord("U")) and points:
                print("removed", points.pop().name)
                save_points(out, points, size, {'frame': frame_file})
            if key in (ord("l"), ord("L")):
                for p in points:
                    print(f"  {p.name:<8} {p.role:<5} u={p.u:8.2f} v={p.v:8.2f}  X={p.x_mm:8.2f} "
                          f"Y={p.y_mm:8.2f} Z={p.z_mm:6.2f}")
            if clicks.clicked is None:
                continue
            click, clicks.clicked = clicks.clicked, None
            if pipeline is not None:
                if not locked:
                    print("no LOCKED product yet - wait until it turns green")
                    continue
                best = min(locked, key=lambda t: math.dist(t.locked_centroid, click))
                if math.dist(best.locked_centroid, click) > 80:
                    print("click closer to a LOCKED product")
                    continue
                u, v = best.locked_centroid
                print(f"Selected ID {best.track_id} {best.class_name}, locked centroid "
                      f"(jitter {best.centroid_jitter_px() or 0:.2f} px)")
            else:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                u, v = refine(gray, click, args.refine_px) if args.refine else map(float, click)
            point = ask_point(f"P{len(points) + 1}", float(u), float(v), args.z_mm)
            if point is not None:
                if any(p.name == point.name for p in points):
                    point.name = f"{point.name}_{len(points) + 1}"
                points.append(point)
                save_points(out, points, size, {'frame': frame_file})
                print(f"  saved {point.name} -> {out.relative_to(PROJECT_ROOT)} ({len(points)} points)")
    finally:
        if size is not None and points:
            save_points(out, points, size, {'frame': frame_file})
        if camera is not None:
            camera.release()
        cv2.destroyAllWindows()
    print("Next: python tools/fit_homography.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
