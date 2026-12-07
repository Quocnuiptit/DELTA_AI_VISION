"""Class-aware same-frame duplicate suppression using mask IoU when available."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def _bbox_iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw, ih = max(0.0, min(ax2, bx2) - max(ax1, bx1)), max(0.0, min(ay2, by2) - max(ay1, by1))
    intersection = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def _mask_iou(a: Any, b: Any) -> float | None:
    if a is None or b is None:
        return None
    ma, mb = np.asarray(a), np.asarray(b)
    if ma.ndim != 2 or mb.ndim != 2 or ma.size == 0 or mb.size == 0:
        return None
    if ma.shape != mb.shape:
        mb = cv2.resize(mb.astype(np.uint8), (ma.shape[1], ma.shape[0]), interpolation=cv2.INTER_NEAREST)
    ma, mb = ma.astype(bool), mb.astype(bool)
    union = np.count_nonzero(ma | mb)
    return float(np.count_nonzero(ma & mb) / union) if union else None


def mask_nms(detections: list[dict[str, Any]], iou_threshold: float = 0.55) -> list[dict[str, Any]]:
    """Keep higher-confidence duplicates per class; preserve original ordering.

    The moderate default reduces duplicate boxes on the same item without
    suppressing detections from different classes. Use mask IoU if both masks
    are usable, otherwise use box IoU.
    """
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be between 0 and 1")
    indexed = list(enumerate(detections))
    ranked = sorted(
        indexed,
        key=lambda pair: float(pair[1].get("confidence", 0.0)),
        reverse=True,
    )
    kept: list[tuple[int, dict[str, Any]]] = []
    for index, candidate in ranked:
        suppress = False
        for _, chosen in kept:
            if candidate.get("class_id") != chosen.get("class_id"):
                continue
            overlap = _mask_iou(candidate.get("mask"), chosen.get("mask"))
            if overlap is None:
                overlap = _bbox_iou(candidate["bbox"], chosen["bbox"])
            if overlap > iou_threshold:
                suppress = True
                break
        if not suppress:
            kept.append((index, candidate))
    kept.sort(key=lambda pair: pair[0])
    return [detection for _, detection in kept]
