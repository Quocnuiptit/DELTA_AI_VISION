"""Draw the area where detections are ignored (robot effector at its rest position).

    python tools/define_exclusion.py          # webcam; park the robot (HOME / waiting point) first
    python tools/define_exclusion.py --auto   # webcam; area = AI detections ON THE EFFECTOR (+20 px)

Click mode: left click adds a corner around the parked effector, U undo, C clear,
S save, Q quit. Keep the polygon OFF the product positions you want to pick:
a product is only ignored when its centre (or half of its mask) is inside.
--auto: take the plate EMPTY of products (only the parked effector visible); every
detection then found is assumed to be the effector, its mask hull dilated 20 px.
Output: config/effector_exclusion.json (pixels; redo it after the camera moves).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from _common import PROJECT_ROOT, fit_window, help_box, open_camera, resolve

import cv2
import numpy as np

from src.exclusion import ExclusionAreas, load_exclusion, save_exclusion

WINDOW = "Define effector exclusion"


def auto_polygons(frame: np.ndarray, confidence: float, dilate_px: int = 20) -> list[list[list[float]]]:
    from src.centroid import add_centroids
    from src.models import DEFAULT_MODEL, create_detector, default_checkpoint
    from src.mask_nms import mask_nms

    det = create_detector(DEFAULT_MODEL, default_checkpoint(DEFAULT_MODEL, PROJECT_ROOT), confidence).load()
    dets = add_centroids(mask_nms(det.predict(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), 0.55), frame.shape[:2])
    m = np.zeros(frame.shape[:2], np.uint8)
    for d in dets:
        if d.get("mask") is not None:
            ys, xs = np.nonzero(d["mask"])
            if len(xs) >= 3:
                cv2.fillPoly(m, [cv2.convexHull(np.column_stack([xs, ys]).astype(np.int32))], 1)
        print(f"  {d['class_name']} {d['confidence']:.2f} at {d['pixel']}")
    if not m.any():
        return []
    k = 2 * dilate_px + 1
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [cv2.approxPolyDP(c, 3, True).reshape(-1, 2).astype(float).tolist() for c in cnts]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("config/effector_exclusion.json"))
    ap.add_argument("--auto", action="store_true", help="use AI detections on an EMPTY plate as the area")
    ap.add_argument("--confidence", type=float, default=0.2)
    ap.add_argument("--camera-config", type=Path, default=Path("config/camera_config.json"))
    args = ap.parse_args()
    out = resolve(args.out)
    old = load_exclusion(out)
    polys: list[list[list[float]]] = [list(map(list, p)) for p in old.polygons_px] if old else []
    current: list[list[float]] = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            current.append([float(x), float(y)])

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
            for p in polys:
                cv2.polylines(view, [np.round(np.asarray(p)).astype(np.int32)], True, (0, 0, 255), 2)
            if current:
                pts = np.array(current, np.int32)
                cv2.polylines(view, [pts], len(pts) >= 3, (0, 255, 255), 2)
            help_box(view, ["Red = saved exclusion area. Click corners around the PARKED effector (yellow).",
                            "ENTER close polygon | A auto (empty plate!) | U undo | C clear all | S save | Q quit"])
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(1) & 0xFF
            if args.auto:
                args.auto, key = False, ord("a")
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (13, 10) and len(current) >= 3:
                polys.append(list(current))
                current.clear()
            elif key in (ord("u"), ord("U")):
                if current:
                    current.pop()
                elif polys:
                    polys.pop()
            elif key in (ord("c"), ord("C")):
                polys.clear()
                current.clear()
            elif key in (ord("a"), ord("A")):
                print("auto: detections on the current frame (plate must be empty of products):")
                found = auto_polygons(frame, args.confidence)
                print(f"  -> {len(found)} area(s)" if found else "  nothing detected; click the area by hand")
                polys = found or polys
            elif key in (ord("s"), ord("S")):
                if len(current) >= 3:
                    polys.append(list(current))
                    current.clear()
                save_exclusion(out, ExclusionAreas(polys, size), "Drawn with tools/define_exclusion.py.")
                print(f"saved {out} ({len(polys)} area(s))")
    finally:
        camera.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
