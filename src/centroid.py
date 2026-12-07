"""Centroid calculation from instance masks with an explicit box fallback."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def compute_centroid(
    mask: Any,
    bbox: list[float] | tuple[float, float, float, float],
    image_shape: tuple[int, int] | None = None,
) -> tuple[tuple[int, int], str]:
    """Return integer ``(u, v)`` and method label for a mask or bbox center.

    ``image_shape`` is ``(height, width)``; mismatched model masks are mapped to
    the source image with nearest-neighbor interpolation before taking moments.
    """
    if len(bbox) != 4:
        raise ValueError("bbox must contain x1, y1, x2, y2")
    x1, y1, x2, y2 = map(float, bbox)
    if not np.isfinite([x1, y1, x2, y2]).all() or x2 <= x1 or y2 <= y1:
        raise ValueError("bbox coordinates must be finite and have positive area")

    if mask is not None:
        arr = np.asarray(mask)
        if arr.ndim == 3 and arr.shape[-1] == 1:
            arr = arr[..., 0]
        if arr.ndim == 2 and arr.size:
            binary = (arr > 0).astype(np.uint8)
            if image_shape is not None and binary.shape != tuple(image_shape):
                height, width = image_shape
                binary = cv2.resize(binary, (width, height), interpolation=cv2.INTER_NEAREST)
            moments = cv2.moments(binary)
            if moments["m00"] > 0:
                u = int(round(moments["m10"] / moments["m00"]))
                v = int(round(moments["m01"] / moments["m00"]))
                if image_shape is not None:
                    v = min(max(v, 0), image_shape[0] - 1)
                    u = min(max(u, 0), image_shape[1] - 1)
                return (u, v), "mask_centroid"

    return (int(round((x1 + x2) / 2)), int(round((y1 + y2) / 2))), "bbox_center"


def add_centroids(
    detections: list[dict[str, Any]], image_shape: tuple[int, int]
) -> list[dict[str, Any]]:
    """Attach pixel coordinates and their method to each detection in place."""
    for detection in detections:
        center, method = compute_centroid(detection.get("mask"), detection["bbox"], image_shape)
        detection["centroid"] = center
        detection["pixel"] = center
        detection["centroid_method"] = method
    return detections
