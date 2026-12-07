"""Task 4 step 1: lens calibration (camera matrix + distortion) with a printed chessboard.

Live (opens the webcam):
    python tools/calibrate_intrinsics.py --cols 9 --rows 6 --square-mm 25
Offline from saved photos:
    python tools/calibrate_intrinsics.py --cols 9 --rows 6 --square-mm 25 --images calibration/intrinsics_images

--cols/--rows = INNER corners of the board; --square-mm = measured square size.
Keys (live): SPACE capture view (only when the board is found), C compute + save,
U undo last capture, Q/ESC quit. Capture 15-20 views: board tilted in different
directions, near every image corner and edge, filling 1/3 or more of the frame.
Output: calibration/camera_intrinsics.json (+ captured images).
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from _common import fit_window, help_box, imread, imwrite, open_camera, resolve, text

import cv2
import numpy as np

from src.calibration import CalibrationError, calibrate_intrinsics, find_chessboard, save_intrinsics

WINDOW = "Calibrate intrinsics"


def detect_preview(frame: np.ndarray, cols: int, rows: int, scale: float = 0.5):
    """Fast detection on a downscaled copy for the live preview."""
    small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None, fx=scale, fy=scale)
    found, corners = cv2.findChessboardCorners(small, (cols, rows), cv2.CALIB_CB_FAST_CHECK)
    return (corners / scale) if found else None


def compute_and_save(corner_sets, cols, rows, square_mm, size, out: Path) -> None:
    try:
        intr = calibrate_intrinsics(corner_sets, cols, rows, square_mm, size)
    except CalibrationError as exc:
        print("Calibration failed:", exc)
        return
    save_intrinsics(out, intr)
    print(f"Saved {out}\n  views: {intr.n_images}  RMS reprojection: {intr.rms_reprojection_px:.3f} px "
          "(good: < 0.5 px; > 1 px: recapture)")
    print("  camera matrix:\n", np.array2string(intr.camera_matrix, precision=2))
    print("  distortion:", np.array2string(intr.dist_coeffs.ravel(), precision=4))


def offline(args, out: Path) -> int:
    files = sorted(p for p in resolve(args.images).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    sets, size = [], None
    for p in files:
        img = imread(p)
        if img is None:
            continue
        size = size or (img.shape[1], img.shape[0])
        if (img.shape[1], img.shape[0]) != size:
            print(f"skip {p.name}: different size")
            continue
        corners = find_chessboard(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), args.cols, args.rows)
        print(f"{p.name}: {'OK' if corners is not None else 'board not found'}")
        if corners is not None:
            sets.append(corners)
    if size is None:
        print("no images found")
        return 1
    compute_and_save(sets, args.cols, args.rows, args.square_mm, size, out)
    return 0


def live(args, out: Path) -> int:
    img_dir = resolve("calibration/intrinsics_images")
    camera = open_camera(args.camera_config)
    fit_window(WINDOW)
    sets: list[np.ndarray] = []
    size = None
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("camera read failed")
                return 1
            size = (frame.shape[1], frame.shape[0])
            preview = detect_preview(frame, args.cols, args.rows)
            view = frame.copy()
            if preview is not None:
                cv2.drawChessboardCorners(view, (args.cols, args.rows), preview.astype(np.float32), True)
            for c in sets:                                   # Coverage of previous captures.
                hull = cv2.convexHull(c.astype(np.float32)).astype(np.int32)
                cv2.polylines(view, [hull], True, (0, 200, 255), 2)
            help_box(view, [f"Chessboard {args.cols}x{args.rows} inner corners, {args.square_mm} mm squares",
                            f"captured views: {len(sets)} (aim 15-20, cover all corners/edges, tilt)",
                            "SPACE capture | U undo | C compute+save | Q quit"])
            text(view, "BOARD FOUND" if preview is not None else "board not found",
                 (10, size[1] - 20), (0, 255, 0) if preview is not None else (0, 0, 255), 0.9, 2)
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key == ord(" ") and preview is not None:
                corners = find_chessboard(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), args.cols, args.rows)
                if corners is None:
                    print("full-resolution detection failed, hold still and retry")
                    continue
                sets.append(corners)
                imwrite(img_dir / f"view_{datetime.now():%Y%m%d_%H%M%S_%f}.png", frame)
                print(f"captured view {len(sets)}")
            elif key in (ord("u"), ord("U")) and sets:
                sets.pop()
                print(f"removed last view ({len(sets)} left)")
            elif key in (ord("c"), ord("C")):
                compute_and_save(sets, args.cols, args.rows, args.square_mm, size, out)
    finally:
        camera.release()
        cv2.destroyAllWindows()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cols", type=int, required=True, help="inner corners per row")
    ap.add_argument("--rows", type=int, required=True, help="inner corners per column")
    ap.add_argument("--square-mm", type=float, required=True, help="measured square size (mm)")
    ap.add_argument("--images", type=Path, help="calibrate from saved images in this folder (no webcam)")
    ap.add_argument("--out", type=Path, default=Path("calibration/camera_intrinsics.json"))
    ap.add_argument("--camera-config", type=Path, default=Path("config/camera_config.json"))
    args = ap.parse_args()
    out = resolve(args.out)
    return offline(args, out) if args.images else live(args, out)


if __name__ == "__main__":
    raise SystemExit(main())
