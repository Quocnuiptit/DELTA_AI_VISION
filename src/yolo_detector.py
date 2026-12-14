"""Ultralytics YOLO11s-seg inference adapter for the user's V7 checkpoint (weights/yolo11s_seg_v7.pt).

Same contract as ``detector.ProductDetector``: ``load()`` then ``predict(image_rgb)``
returning dicts with class_id, class_name, confidence, bbox [x1, y1, x2, y2] in source
pixels and a source-sized bool mask (or None). Everything downstream (NMS, centroids,
tracking, calibration, picking) is therefore model-independent.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

try:
    from .detector import CLASS_NAMES
except ImportError:  # `python src/main.py`
    from detector import CLASS_NAMES

YOLO_IMAGE_SIZE = 384   # training imgsz of yolo11s_seg_v7 (train_args in the checkpoint)
YOLO_NMS_IOU = 0.7      # Ultralytics' own NMS; the project's class-aware mask_nms runs afterwards


def _numpy(value: Any) -> np.ndarray:
    """torch tensor (any device) or array-like -> NumPy array."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


class YoloDetector:
    """Load the local YOLO segmentation checkpoint once and predict RGB images."""

    def __init__(self, checkpoint_path: str | Path, confidence_threshold: float = 0.5,
                 image_size: int = YOLO_IMAGE_SIZE, nms_iou: float = YOLO_NMS_IOU) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")
        self.checkpoint_path = Path(checkpoint_path).resolve()
        self.confidence_threshold = float(confidence_threshold)
        self.image_size = int(image_size)
        self.nms_iou = float(nms_iou)
        self._model: Any = None

    def load(self) -> "YoloDetector":
        """Load the configured local checkpoint; never download or auto-install anything."""
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"YOLO checkpoint not found: {self.checkpoint_path}. "
                "Place the user's file at weights/yolo11s_seg_v7.pt (or run with --model rfdetr).")
        if self.checkpoint_path.suffix.lower() == ".pth":
            raise ValueError(f"{self.checkpoint_path.name} looks like an RF-DETR checkpoint: use --model rfdetr")
        # Ultralytics would otherwise pip-install missing packages and probe the Internet at import.
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        os.environ.setdefault("YOLO_OFFLINE", "true")
        os.environ.setdefault("YOLO_VERBOSE", "false")
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "Ultralytics is unavailable in this Python environment. Install "
                "pc_app/requirements_ai.txt into the project .venv.") from exc
        try:
            import torch
            torch.set_num_threads(max(1, os.cpu_count() or 1))   # same reason as ProductDetector.load
        except ImportError:
            pass
        try:
            model = YOLO(str(self.checkpoint_path), task="segment")
        except Exception as exc:
            raise RuntimeError(f"Could not load YOLO from {self.checkpoint_path}: {exc}") from exc
        names = {int(k): str(v) for k, v in dict(model.names).items()}
        if names != CLASS_NAMES:
            raise RuntimeError(f"YOLO class names {names} differ from the fixed mapping {CLASS_NAMES}")
        self._model = model
        return self

    def predict(self, image_rgb: np.ndarray) -> list[dict[str, Any]]:
        """Return detections in original input-image pixels (RGB uint8 input, like ProductDetector)."""
        if self._model is None:
            raise RuntimeError("Detector is not loaded; call load() first")
        if not isinstance(image_rgb, np.ndarray) or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("image_rgb must be an HxWx3 NumPy array")
        if image_rgb.dtype != np.uint8:
            raise ValueError("image_rgb must use uint8 pixel values")
        # Ultralytics treats NumPy input as BGR (OpenCV order).
        image_bgr = np.ascontiguousarray(image_rgb[:, :, ::-1])
        try:
            results = self._model.predict(image_bgr, imgsz=self.image_size, conf=self.confidence_threshold,
                                          iou=self.nms_iou, retina_masks=True, verbose=False)
        except Exception as exc:
            raise RuntimeError(f"YOLO inference failed: {exc}") from exc
        if not results:
            return []
        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = _numpy(boxes.xyxy).reshape((-1, 4)).astype(float)
        scores = _numpy(boxes.conf).reshape(-1).astype(float)
        class_ids = _numpy(boxes.cls).reshape(-1)
        masks = getattr(result, "masks", None)
        # retina_masks=True: masks are already source-sized; other sizes are resampled
        # with nearest-neighbour later in centroid.py / mask_nms.py.
        mask_array = None if masks is None else _numpy(masks.data)

        h, w = image_rgb.shape[:2]
        detections: list[dict[str, Any]] = []
        for i, (box, score, class_id_value) in enumerate(zip(xyxy, scores, class_ids)):
            class_id = int(class_id_value)
            if class_id not in CLASS_NAMES or not np.isfinite(box).all() or not np.isfinite(score):
                continue
            x1, x2 = np.clip([box[0], box[2]], 0, w)
            y1, y2 = np.clip([box[1], box[3]], 0, h)
            if x2 <= x1 or y2 <= y1:
                continue
            mask = None
            if mask_array is not None and mask_array.ndim == 3 and i < len(mask_array):
                candidate = mask_array[i]
                if candidate.ndim == 2 and candidate.size:
                    mask = candidate > 0.5 if candidate.dtype.kind == "f" else candidate.astype(bool)
            detections.append({
                "class_id": class_id,
                "class_name": CLASS_NAMES[class_id],
                "confidence": float(score),
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
                "mask": mask,
            })
        return detections
