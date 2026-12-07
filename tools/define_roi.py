"""Draw the pick area (ROI) on the camera image; products outside it are never picked.

    python tools/define_roi.py

Left click adds a corner, U undoes, C clears, S saves, Q/ESC quits.
If a calibration exists, the robot workspace_polygon (mm) from robot_config.json
is drawn in blue so the ROI can be kept inside it. Opens the webcam.
Output: config/workspace_roi.json (pixels of the original frame).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from _common import fit_window, help_box, open_camera, read_json, resolve

import cv2
import numpy as np

from src.coordinate_transform import OK, CoordinateTransform
from src.safety import load_roi, save_roi

WINDOW = "Define pick ROI"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("config/workspace_roi.json"))
    ap.add_argument("--camera-config", type=Path, default=Path("config/camera_config.json"))
    args = ap.parse_args()
    out = resolve(args.out)
    roi = load_roi(out) if out.is_file() else None
    poly: list[list[float]] = [list(p) for p in roi.polygon_px] if roi else []

    transform = CoordinateTransform.from_files(resolve("calibration/homography.json"))
    workspace = read_json("config/robot_config.json").get("workspace_polygon")
    ws_px = None
    if workspace and transform.status() == OK:
        pts = [transform.robot_to_pixel(x, y) for x, y in workspace]
        ws_px = np.array([p for p in pts if p is not None], np.int32)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            poly.append([float(x), float(y)])

    camera = open_camera(args.camera_config)
    fit_window(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                return 1
            size = (frame.shape[1], frame.shape[0])
            view = frame.copy()
            if ws_px is not None and len(ws_px) >= 3:
                cv2.polylines(view, [ws_px], True, (255, 120, 0), 2)
            if poly:
                pts = np.array(poly, np.int32)
                overlay = view.copy()
                if len(pts) >= 3:
                    cv2.fillPoly(overlay, [pts], (0, 200, 0))
                    view = cv2.addWeighted(overlay, 0.25, view, 0.75, 0)
                cv2.polylines(view, [pts], len(pts) >= 3, (0, 255, 0), 2)
                for p in pts:
                    cv2.circle(view, tuple(p), 5, (0, 255, 255), -1)
            help_box(view, ["Click corners of the pick area (green). Blue = robot workspace (if calibrated)",
                            f"{len(poly)} corners | U undo | C clear | S save | Q quit"])
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("u"), ord("U")) and poly:
                poly.pop()
            elif key in (ord("c"), ord("C")):
                poly.clear()
            elif key in (ord("s"), ord("S")):
                if len(poly) < 3:
                    print("need at least 3 corners")
                else:
                    save_roi(out, poly, size)
                    print(f"saved {out} ({len(poly)} corners, image {size[0]}x{size[1]})")
    finally:
        camera.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
