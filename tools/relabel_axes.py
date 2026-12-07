"""Fix wrongly assigned robot axes WITHOUT re-measuring anything.

The current calibration was made with X+ = arrow 2 and Y+ = arrow 3 of
logs/plate_axes_question.jpg (arrow 1 = -Y, arrow 4 = -X). If the robot really uses
other directions, give the arrow numbers of the TRUE X+ and Y+:

    python tools/relabel_axes.py --x-arrow 1 --y-arrow 2          # preview only
    python tools/relabel_axes.py --x-arrow 1 --y-arrow 2 --yes    # rewrite + refit

Every mark keeps its pixel position; only its robot X, Y are re-expressed in the new
axes. The tape-measured camera position is converted the same way (it is a physical
point). Old files are copied to calibration/history/<time>/ first. Mirrored frames
(e.g. X+ = arrow 2, Y+ = arrow 1) are allowed: the homography handles them.
"""

from __future__ import annotations

import argparse
import shutil
from datetime import datetime

from _common import read_json, resolve

import numpy as np

from src.calibration import (CalibrationPoint, fit_homography, format_report, load_camera_position,
                             load_intrinsics, load_points, save_calibration, save_camera_position, save_points)
from src.plate_marks import PlateLayout

# Unit direction of each arrow in the CURRENT (old) axes: X_old = arrow 2, Y_old = arrow 3.
ARROWS = {1: (0.0, -1.0), 2: (1.0, 0.0), 3: (0.0, 1.0), 4: (-1.0, 0.0)}


def relabel_matrix(x_arrow: int, y_arrow: int) -> np.ndarray:
    """2x2 matrix M with new_xy = M @ old_xy."""
    if x_arrow not in ARROWS or y_arrow not in ARROWS:
        raise ValueError("arrow numbers are 1..4")
    m = np.array([ARROWS[x_arrow], ARROWS[y_arrow]])
    if abs(np.linalg.det(m)) < 0.5:
        raise ValueError("X+ and Y+ must be perpendicular arrows (not the same / opposite)")
    return m


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--x-arrow", type=int, required=True, help="arrow number (1-4) of the TRUE X+")
    ap.add_argument("--y-arrow", type=int, required=True, help="arrow number (1-4) of the TRUE Y+")
    ap.add_argument("--yes", action="store_true", help="write the files (otherwise preview)")
    args = ap.parse_args()
    try:
        m = relabel_matrix(args.x_arrow, args.y_arrow)
    except ValueError as exc:
        print(exc)
        return 1
    if np.allclose(m, np.eye(2)):
        print("same axes as now (X+ = arrow 2, Y+ = arrow 3): nothing to do")
        return 0
    pts_path, cal_path = resolve("calibration/points.json"), resolve("calibration/homography.json")
    cam_path = resolve("calibration/camera_position.json")
    points, meta = load_points(pts_path)
    names = {(p.x_mm, p.y_mm): p.name for p in PlateLayout().points()}
    new_points = []
    for p in points:
        x, y = (m @ np.array([p.x_mm, p.y_mm])).tolist()
        x, y = round(x, 6) + 0.0, round(y, 6) + 0.0
        new_points.append(CalibrationPoint(names.get((x, y), p.name), p.u, p.v, x, y, p.role, p.z_mm))
    cam = load_camera_position(cam_path)
    new_cam = None
    if cam is not None:
        nx, ny = (m @ np.array(cam[:2])).tolist()
        new_cam = (nx + 0.0, ny + 0.0, cam[2])
        print(f"camera position: X={cam[0]:g} Y={cam[1]:g} -> X={new_cam[0]:g} Y={new_cam[1]:g} (H={cam[2]:g})")
    for old, new in list(zip(points, new_points))[:5]:
        print(f"  {old.name:7s} ({old.x_mm:+g},{old.y_mm:+g}) -> {new.name:7s} ({new.x_mm:+g},{new.y_mm:+g})")
    old_cal = read_json(cal_path)
    intr_file = old_cal.get("intrinsics_file")
    intr = load_intrinsics(resolve(intr_file)) if intr_file else None
    cal = fit_homography(new_points, tuple(meta["image_size"]), intr, intr_file, 3.0,
                         old_cal.get("plane_note", "") + f" | axes relabelled X+=arrow {args.x_arrow}, "
                         f"Y+=arrow {args.y_arrow}", new_cam)
    print(format_report(cal))
    if not args.yes:
        print("preview only - add --yes to write")
        return 0
    history = resolve("calibration/history") / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_relabel")
    history.mkdir(parents=True, exist_ok=True)
    for f in (pts_path, cal_path, cam_path):
        if f.is_file():
            shutil.copy2(f, history / f.name)
    save_points(pts_path, new_points, tuple(meta["image_size"]),
                {k: v for k, v in meta.items() if k not in ("type", "image_size", "updated_at")})
    if new_cam is not None:
        save_camera_position(cam_path, new_cam, f"converted from the old axes (copy in {history.name})")
    save_calibration(cal_path, cal)
    print(f"saved; old files in {history}")
    print("Update x_axis_direction / y_axis_direction text in config/robot_config.json, then check with "
          "python tools/calibration_report.py (logs/calibration_axes.jpg)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
