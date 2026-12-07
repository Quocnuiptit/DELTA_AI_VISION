"""Task 4 step 3: compute and validate the pixel -> robot (X, Y) mm homography.

    python tools/fit_homography.py
    python tools/fit_homography.py --no-intrinsics          # skip lens correction
    python tools/fit_homography.py --plane-note "product top, Z=-300"
    python tools/fit_homography.py --camera-mm 20 -350 620   # camera lens X Y height (tape), if
                                                             # there are no height points

Reads calibration/points.json (+ calibration/camera_intrinsics.json if present),
fits on the "fit" points (RANSAC when >= 6), reports the error of every point and
of the independent "check" points, and saves calibration/homography.json.
Points typed with a height Z > 0 locate the camera, which corrects the parallax of
product tops (product_height_mm in robot_config.json).
The calibration counts as VALIDATED for the real robot only when it has >= 2
check points and their max error <= max_check_error_mm in config/robot_config.json.
No webcam or robot is used.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from _common import PROJECT_ROOT, read_json, resolve

from src.calibration import (CalibrationError, fit_homography, format_report, load_camera_position,
                             load_intrinsics, load_points, parallax_mm, save_calibration)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--points", type=Path, default=Path("calibration/points.json"))
    ap.add_argument("--intrinsics", type=Path, default=Path("calibration/camera_intrinsics.json"))
    ap.add_argument("--no-intrinsics", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("calibration/homography.json"))
    ap.add_argument("--ransac-mm", type=float, default=3.0, help="RANSAC inlier threshold; 0 = off")
    ap.add_argument("--plane-note", default="", help="free text: which plane / Z the points were measured at")
    ap.add_argument("--robot-config", type=Path, default=Path("config/robot_config.json"))
    ap.add_argument("--camera-mm", type=float, nargs=3, metavar=("X", "Y", "H"),
                    help="camera lens position measured by hand: robot X, Y and height above the "
                         "calibration plane (mm); default: calibration/camera_position.json")
    ap.add_argument("--camera-position", type=Path, default=Path("calibration/camera_position.json"))
    args = ap.parse_args()

    try:
        points, meta = load_points(resolve(args.points))
    except FileNotFoundError:
        print(f"{args.points} not found - run tools/collect_points.py first")
        return 1
    image_size = tuple(meta.get("image_size") or ())
    if len(image_size) != 2:
        print("points file has no image_size")
        return 1
    intr, intr_file = None, None
    ipath = resolve(args.intrinsics)
    if not args.no_intrinsics and ipath.is_file():
        intr = load_intrinsics(ipath)
        intr_file = str(ipath.relative_to(PROJECT_ROOT)) if ipath.is_relative_to(PROJECT_ROOT) else str(ipath)
        print(f"Using lens intrinsics {intr_file} (RMS {intr.rms_reprojection_px})")
    else:
        print("No lens intrinsics: fitting on raw pixels (fine if distortion is small; "
              "compare check errors with/without)")
    camera_mm = args.camera_mm
    if camera_mm is None and not any(p.elevated for p in points):
        camera_mm = load_camera_position(resolve(args.camera_position))
        if camera_mm is not None:
            print(f"Camera position from {args.camera_position}: X={camera_mm[0]:g} Y={camera_mm[1]:g} "
                  f"H={camera_mm[2]:g} mm")
    try:
        cal = fit_homography(points, image_size, intr, intr_file,
                             args.ransac_mm if args.ransac_mm > 0 else None, args.plane_note,
                             camera_mm)
    except CalibrationError as exc:
        print("FAILED:", exc)
        return 1
    print(format_report(cal))
    robot_cfg = read_json(args.robot_config)
    height = robot_cfg.get("product_height_mm")
    table = [(p.x_mm, p.y_mm) for p in points if not p.elevated]
    if height and cal.camera_center_mm is not None and table:
        shift = parallax_mm(cal, table, float(height))
        print(f"\nParallax of a {height:g} mm product top over the measured area: {shift.min():.1f}-"
              f"{shift.max():.1f} mm (removed by the height correction)")
    elif height:
        print(f"\nWARNING: product_height_mm = {height:g} but no camera position: product coordinates "
              "will be REFUSED (add >= 2 height points or --camera-mm)")
    tol = robot_cfg.get("max_check_error_mm")
    ok, why = cal.validated(tol)
    print(f"\nValidation for the real robot: {'PASS' if ok else 'NOT VALIDATED'} - {why}")
    out = resolve(args.out)
    save_calibration(out, cal)
    print(f"Saved {out}")
    print("Verify visually: python -m src.main --robot dry-run  (press G for the mm grid)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
