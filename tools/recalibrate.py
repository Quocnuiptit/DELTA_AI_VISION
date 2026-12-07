"""Re-calibrate pixel -> robot mm from the marks drawn on the plate (run after the
camera was moved or bumped). No robot is needed.

    python tools/recalibrate.py                       # webcam: SPACE capture, then Y save / N retry
    python tools/recalibrate.py --click               # ignore the old calibration, click 4 points
    python tools/recalibrate.py --image calibration/photo_plate_20261203.jpg
    python tools/recalibrate.py --camera-mm -300 -170 430   # store the measured lens position

How it works:
1. A first guess of where the plate is: the current calibration/homography.json,
   or (first time / camera moved a lot / --click) 4 clicks where the two axes cross
   the OUTER square, in the order X+, Y+, X-, Y-.
2. Every crossing of the drawn lines (centre, square corners, axis x square side)
   is measured automatically to sub-pixel precision (src/plate_marks.py).
3. The homography is fitted (corners of the 70 mm square are independent check
   points), the parallax model uses calibration/camera_position.json, and a
   preview with the X+/Y+ arrows and the mm grid is shown.
4. Y saves: calibration/points.json + homography.json (old files are copied to
   calibration/history/<time>/ first), the frame, and logs/calibration_axes_<time>.jpg.

Measure the camera position again if the camera was moved more than a few cm.
"""

from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path

from _common import PROJECT_ROOT, fit_window, help_box, imread, imwrite, magnifier, open_camera, read_json, resolve, text

import cv2
import numpy as np

from calibration_report import draw_axes
from src.calibration import (CalibrationError, estimate_radial_distortion, fit_homography, format_report,
                             load_camera_position, load_intrinsics, parallax_mm, save_calibration,
                             save_camera_position, save_intrinsics, save_points)
from src.coordinate_transform import OK, CoordinateTransform
from src.plate_marks import (BOOTSTRAP_ORDER, PlateLayout, bootstrap_homography, detect_marks,
                             draw_detection, homography_projector)

WINDOW = "Recalibrate from plate marks"
LENS_CHESSBOARD = "calibration/camera_intrinsics.json"
LENS_ESTIMATE = "calibration/lens_estimated.json"
MIN_MARKS = 8


def previous_projector(cal_path: Path, size: tuple[int, int]):
    """Robot mm -> pixel through the existing calibration (None if unusable)."""
    tr = CoordinateTransform.from_files(cal_path)
    if tr.status(size) != OK:
        return None, tr

    def project(xy: np.ndarray) -> np.ndarray:
        out = [tr.robot_to_pixel(float(x), float(y)) for x, y in np.asarray(xy).reshape(-1, 2)]
        return np.array([o if o is not None else (np.nan, np.nan) for o in out], np.float64)
    return project, tr


def click_bootstrap(frame: np.ndarray, layout: PlateLayout) -> np.ndarray | None:
    """Ask for the 4 axis ends on the outer square; returns a mm -> px homography."""
    r = layout.half_extent
    clicks: list[tuple[int, int]] = []
    state = {"mouse": None}

    def on_mouse(event, x, y, flags, param):
        state["mouse"] = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 4:
            clicks.append((x, y))
    cv2.setMouseCallback(WINDOW, on_mouse)
    while True:
        view = frame.copy()
        for i, c in enumerate(clicks):
            cv2.drawMarker(view, c, (0, 0, 255), cv2.MARKER_CROSS, 30, 2)
            text(view, BOOTSTRAP_ORDER[i], (c[0] + 10, c[1] - 10), (0, 0, 255), 0.8, 2)
        if len(clicks) < 4:
            want = BOOTSTRAP_ORDER[len(clicks)]
            axis, sign = want[0], want[1]
            help_box(view, [f"Click where the {axis} axis ({sign} side) crosses the OUTER square "
                            f"({'X' if axis == 'X' else 'Y'}={sign}{r:g} mm)",
                            f"order: X+, Y+, X-, Y-   ({len(clicks)}/4)   U undo | Q cancel"])
        else:
            help_box(view, ["4 points clicked: ENTER/SPACE detect | U undo | Q cancel"])
        magnifier(view, state["mouse"])
        cv2.imshow(WINDOW, view)
        key = cv2.waitKey(20) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            return None
        if key in (ord("u"), ord("U")) and clicks:
            clicks.pop()
        if key in (13, 32) and len(clicks) == 4:
            try:
                return bootstrap_homography(clicks, layout)
            except ValueError as exc:
                print(exc)
                clicks.clear()


def calibration_shift_mm(old: CoordinateTransform | None, new_cal, intr, size, r: float) -> float | None:
    """How far (mm) the old calibration puts the plate grid compared with the new one."""
    if old is None or old.status(size) != OK:
        return None
    new = CoordinateTransform(new_cal, intr)
    worst = 0.0
    for x in np.linspace(-r, r, 7):
        for y in np.linspace(-r, r, 7):
            uv = new.robot_to_pixel(x, y)
            if uv is None:
                continue
            xy_old = old.try_pixel_to_robot(*uv)
            if xy_old is not None:
                worst = max(worst, float(np.hypot(xy_old[0] - x, xy_old[1] - y)))
    return worst


def save_all(frame, result, cal, stamp: str, args, estimated_lens=None) -> None:
    out_pts, out_cal = resolve(args.points), resolve(args.calibration)
    history = resolve("calibration/history") / stamp
    for f in (out_pts, out_cal, resolve(LENS_ESTIMATE)):
        if f.is_file():
            history.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, history / f.name)
    frame_path = resolve(f"calibration/frame_{stamp}.png")
    if args.image is None:
        imwrite(frame_path, frame)
        frame_rel = str(frame_path.relative_to(PROJECT_ROOT))
    else:
        frame_rel = str(args.image)
    save_points(out_pts, result.points(), (frame.shape[1], frame.shape[0]),
                {"frame": frame_rel, "source": "tools/recalibrate.py (auto-detected plate marks)"})
    if estimated_lens is not None:
        save_intrinsics(resolve(LENS_ESTIMATE), estimated_lens)
    save_calibration(out_cal, cal)
    print(f"saved {out_pts}\nsaved {out_cal}" + (f"\nold files kept in {history}" if history.exists() else ""))


def run(frame: np.ndarray, args, layout: PlateLayout, camera_mm) -> int:
    size = (frame.shape[1], frame.shape[0])
    project, old_tr = (None, None) if args.click else previous_projector(resolve(args.calibration), size)
    if args.clicks:
        project = homography_projector(bootstrap_homography(np.reshape(args.clicks, (4, 2)), layout))
    elif project is None:
        if args.no_gui:
            print("no usable previous calibration: give --clicks (X+ Y+ X- Y- axis ends, u v each)")
            return 1
        print("Click the 4 axis ends on the outer square (X+, Y+, X-, Y-).")
        h = click_bootstrap(frame, layout)
        if h is None:
            return 1
        project = homography_projector(h)
    else:
        print("first guess: current calibration")
    result = detect_marks(frame, project, layout)
    print(f"found {len(result.marks)} marks")
    for name, why in sorted(result.skipped.items()):
        print(f"  {name}: {why}")
    if len(result.marks) < MIN_MARKS:
        print(f"too few marks (< {MIN_MARKS}): clean the plate view (no hand/arm on the lines) or use --click")
        return 1
    intr, intr_file, estimated = None, None, None
    if not args.no_lens and resolve(LENS_CHESSBOARD).is_file():
        intr, intr_file = load_intrinsics(resolve(LENS_CHESSBOARD)), LENS_CHESSBOARD
        print(f"lens: chessboard calibration {LENS_CHESSBOARD}")
    elif not args.no_lens:
        try:
            estimated, before, after = estimate_radial_distortion(result.points(), size)
            intr, intr_file = estimated, LENS_ESTIMATE
            k1, k2 = estimated.dist_coeffs.ravel()[:2]
            print(f"lens: radial distortion estimated from the marks (k1={k1:+.3f}, k2={k2:+.3f}); "
                  f"fit RMS {before:.2f} -> {after:.2f} mm")
        except CalibrationError as exc:
            print(f"lens: not estimated ({exc})")
    if intr is not None and tuple(intr.image_size) != size:
        print(f"lens file is for {intr.image_size}, frame is {size}: lens correction skipped")
        intr, intr_file, estimated = None, None, None
    try:
        cal = fit_homography(result.points(), size, intr, intr_file,
                             args.ransac_mm if args.ransac_mm > 0 else None,
                             f"plate marks Z=0 (auto, squares {list(layout.squares_mm)} mm)", camera_mm)
    except CalibrationError as exc:
        print("FAILED:", exc)
        return 1
    print(format_report(cal))
    robot_cfg = read_json(args.robot_config)
    height = robot_cfg.get("product_height_mm")
    if height and cal.camera_center_mm is not None:
        shift = parallax_mm(cal, [(p.x_mm, p.y_mm) for p in result.points()], float(height))
        print(f"parallax of a {height:g} mm product top: {shift.min():.1f}-{shift.max():.1f} mm (corrected)")
    elif height:
        print(f"WARNING: no camera position (calibration/camera_position.json): products {height:g} mm high "
              "will be REFUSED. Measure it and run: python tools/recalibrate.py --camera-mm X Y H")
    ok, why = cal.validated(robot_cfg.get("max_check_error_mm"))
    print(f"validation: {'PASS' if ok else 'NOT VALIDATED'} - {why}")
    hidden = sum(1 for v in result.skipped.values() if v != "outside the image")
    poor = []
    if cal.fit_rms_mm > 1.5:
        poor.append(f"fit RMS {cal.fit_rms_mm:.2f} mm > 1.5")
    if cal.n_inliers < cal.n_fit:
        poor.append(f"{cal.n_fit - cal.n_inliers} marks rejected as wrong")
    if hidden > 2:
        poor.append(f"{hidden} marks hidden")
    if not ok:
        poor.append("check points not within tolerance")
    if poor:
        print("QUALITY WARNING: " + "; ".join(poor) + " -> take the products and hands off the plate "
              "and capture again (N, then SPACE)")
    moved = calibration_shift_mm(old_tr, cal, intr, size, layout.half_extent)
    if moved is not None:
        print(f"difference to the previous calibration: up to {moved:.1f} mm "
              + ("(camera moved!)" if moved > 1.5 else "(camera did not move noticeably)"))

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tr = CoordinateTransform(cal, intr)
    preview = draw_axes(draw_detection(frame, result, homography_projector(result.homography_mm_to_px)), tr,
                        result.points(), cal.residuals, height)
    preview_path = resolve(f"logs/calibration_axes_{stamp}.jpg")
    imwrite(preview_path, preview)
    print(f"preview: {preview_path}")
    if args.no_gui:
        if args.save:
            save_all(frame, result, cal, stamp, args, estimated)
        else:
            print("not saved (add --save)")
        return 0
    while True:
        view = preview.copy()
        help_box(view, [f"{len(result.marks)} marks | fit RMS {cal.fit_rms_mm:.2f} mm | "
                        f"check max {cal.check_max_mm if cal.check_max_mm is None else round(cal.check_max_mm, 2)} mm",
                        ("POOR: " + "; ".join(poor) + " - clear the plate and retry" if poor else "quality OK"),
                        "Y save | N discard"])
        cv2.imshow(WINDOW, view)
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("y"), ord("Y")):
            save_all(frame, result, cal, stamp, args, estimated)
            print("Check live: python -m src.main --confidence 0.35 --robot dry-run  (press G)")
            return 0
        if key in (ord("n"), ord("N"), ord("q"), ord("Q"), 27):
            print("discarded")
            return 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", type=Path, help="use a saved RAW webcam frame instead of the webcam")
    ap.add_argument("--click", action="store_true", help="ignore the old calibration; click 4 axis ends")
    ap.add_argument("--clicks", type=float, nargs=8, metavar="UV",
                    help="axis ends X+ Y+ X- Y- as 8 numbers u v ... (scripted first guess)")
    ap.add_argument("--camera-mm", type=float, nargs=3, metavar=("X", "Y", "H"),
                    help="store the measured lens position (robot X, Y of the point below the lens, "
                         "height H above the plate, mm) and use it")
    ap.add_argument("--squares", type=float, nargs="+", default=[60, 70, 130],
                    help="half-sizes (mm) of the drawn squares, corners at (+-s, +-s)")
    ap.add_argument("--check-square", type=float, default=70, help="its corners become check points")
    ap.add_argument("--no-lens", action="store_true",
                    help="no lens correction (default: chessboard file, else estimated from the marks)")
    ap.add_argument("--ransac-mm", type=float, default=3.0,
                    help="RANSAC threshold in mm: marks off by more are ignored (0 = use all)")
    ap.add_argument("--points", type=Path, default=Path("calibration/points.json"))
    ap.add_argument("--calibration", type=Path, default=Path("calibration/homography.json"))
    ap.add_argument("--camera-position", type=Path, default=Path("calibration/camera_position.json"))
    ap.add_argument("--robot-config", type=Path, default=Path("config/robot_config.json"))
    ap.add_argument("--camera-config", type=Path, default=Path("config/camera_config.json"))
    ap.add_argument("--no-gui", action="store_true", help="no window (needs --image and a first guess)")
    ap.add_argument("--save", action="store_true", help="with --no-gui: save the result")
    args = ap.parse_args()

    layout = PlateLayout(tuple(args.squares), args.check_square)
    cam_path = resolve(args.camera_position)
    if args.camera_mm is not None:
        save_camera_position(cam_path, args.camera_mm, "measured by hand (tape)")
        print(f"camera position saved to {cam_path}: X={args.camera_mm[0]:g} Y={args.camera_mm[1]:g} "
              f"H={args.camera_mm[2]:g} mm")
    try:
        camera_mm = load_camera_position(cam_path)
    except CalibrationError as exc:
        print(exc)
        return 1
    if camera_mm is None:
        print("no camera position yet (product height correction unavailable)")

    if args.image is not None:
        frame = imread(resolve(args.image)) if resolve(args.image).is_file() else None
        if frame is None:
            print(f"cannot read {args.image}")
            return 1
        if not args.no_gui:
            fit_window(WINDOW, (frame.shape[1], frame.shape[0]))
        return run(frame, args, layout, camera_mm)
    if args.no_gui:
        print("--no-gui needs --image")
        return 1

    camera = open_camera(args.camera_config)
    fit_window(WINDOW)
    try:
        old = None
        while True:
            ok, frame = camera.read()
            if not ok:
                print("camera read failed")
                return 1
            if old is None:
                project, _ = previous_projector(resolve(args.calibration), (frame.shape[1], frame.shape[0]))
                old = project or False
            view = frame.copy()
            if old:
                for x, y in [(0, 0)] + [(s * a, s * b) for s in layout.squares_mm
                                         for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1))]:
                    p = old(np.array([[x, y]]))[0]
                    if np.all(np.isfinite(p)):
                        cv2.circle(view, (int(p[0]), int(p[1])), 7, (0, 0, 255), 2)
            help_box(view, ["Keep hands and the robot arm off the drawn lines.",
                            "Red circles = where the CURRENT calibration expects the marks"
                            if old else "No calibration yet: you will click 4 points",
                            "SPACE capture + detect | Q quit"])
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                return 1
            if key == 32:
                code = run(frame.copy(), args, layout, camera_mm)
                if code == 0:
                    return 0
                print("try again: SPACE (or Q and run with --click)")
                cv2.setMouseCallback(WINDOW, lambda *a: None)
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
