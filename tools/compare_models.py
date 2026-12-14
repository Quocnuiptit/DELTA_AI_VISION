"""Compare YOLO11s-seg V7 and RF-DETR on saved frames (no webcam, no robot).

    python tools/compare_models.py                                # raw frames calibration/frame_*.png
    python tools/compare_models.py logs/a.jpg logs/b.png --confidence 0.35

For each image both models run the same post-processing as the live pipeline
(mask NMS + mask centroids). Products are matched by class and nearest centroid;
the table shows per-model confidence, the centroid difference in pixels and the
inference time. Use RAW camera frames: frames with drawn overlays confuse both models.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from _common import PROJECT_ROOT, imread

import cv2
import numpy as np

from src.centroid import add_centroids
from src.mask_nms import mask_nms
from src.models import MODEL_CHOICES, MODEL_LABELS, create_detector, default_checkpoint

MATCH_PX = 40.0   # same product if centroids are closer than this


def run(detector, image_bgr, nms_iou: float) -> tuple[list[dict], float]:
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    t = time.perf_counter()
    found = detector.predict(rgb)
    ms = (time.perf_counter() - t) * 1000
    return add_centroids(mask_nms(found, nms_iou), image_bgr.shape[:2]), ms


def match(a: list[dict], b: list[dict]) -> list[tuple[dict | None, dict | None]]:
    pairs, used = [], set()
    for da in a:
        best, best_d = None, MATCH_PX
        for j, db in enumerate(b):
            if j in used or db["class_name"] != da["class_name"]:
                continue
            d = float(np.hypot(*(np.subtract(da["centroid"], db["centroid"]))))
            if d < best_d:
                best, best_d = j, d
        if best is None:
            pairs.append((da, None))
        else:
            used.add(best)
            pairs.append((da, b[best]))
    pairs += [(None, db) for j, db in enumerate(b) if j not in used]
    return pairs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="*", type=Path)
    ap.add_argument("--confidence", type=float, default=0.35)
    ap.add_argument("--nms-iou", type=float, default=0.55)
    args = ap.parse_args()
    images = [p if p.is_absolute() else PROJECT_ROOT / p for p in args.images] or sorted(
        (PROJECT_ROOT / "calibration").glob("frame_*.png"))
    if not images:
        print("No images: pass raw frames as arguments.")
        return 2

    detectors = {}
    for name in MODEL_CHOICES:
        path = default_checkpoint(name, PROJECT_ROOT)
        if not path.is_file():
            print(f"skip {name}: {path} missing")
            continue
        detectors[name] = create_detector(name, path, args.confidence).load()
        print(f"loaded {MODEL_LABELS[name]}: {path.name}")
    if len(detectors) < 2:
        print("Need both model files to compare.")
        return 2

    totals = {n: [] for n in detectors}
    for path in images:
        image = imread(path)
        if image is None:
            print(f"\n{path.name}: unreadable")
            continue
        results = {}
        for name, det in detectors.items():
            run(det, image, args.nms_iou)                      # warm-up (first call is slower)
            results[name] = run(det, image, args.nms_iou)
            totals[name].append(results[name][1])
        (ya, yms), (ra, rms) = results["yolo"], results["rfdetr"]
        print(f"\n{path.name}  {image.shape[1]}x{image.shape[0]}   yolo {len(ya)} obj {yms:.0f} ms   "
              f"rfdetr {len(ra)} obj {rms:.0f} ms")
        print(f"   {'class':9s} {'yolo (u,v) conf':24s} {'rfdetr (u,v) conf':24s} diff px")
        for dy, dr in match(ya, ra):
            def cell(d):
                return "-" if d is None else f"({d['centroid'][0]},{d['centroid'][1]}) {d['confidence']:.2f}"
            diff = "" if dy is None or dr is None else \
                f"{np.hypot(*np.subtract(dy['centroid'], dr['centroid'])):.1f}"
            cls = (dy or dr)["class_name"]
            print(f"   {cls:9s} {cell(dy):24s} {cell(dr):24s} {diff}")
    print("\nmean inference: " + "   ".join(f"{MODEL_LABELS[n]} {np.mean(v):.0f} ms" for n, v in totals.items() if v))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
