"""RF-DETR Seg Small inference adapter for the locally supplied V6 checkpoint."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

CLASS_NAMES = {0: "circle", 1: "square", 2: "triangle"}
MODEL_RESOLUTION = 384


class ProductDetector:
    """Load the fixed RF-DETR Seg Small model once and predict RGB images.

    RF-DETR's public ``predict`` API returns supervision.Detections. Its boxes
    and full-resolution masks are expressed in the input image coordinate space.
    """

    def __init__(
        self,
        checkpoint_path: str | Path,
        confidence_threshold: float = 0.5,
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")
        self.checkpoint_path = Path(checkpoint_path).resolve()
        self.confidence_threshold = float(confidence_threshold)
        self._model: Any = None

    def load(self) -> "ProductDetector":
        """Load the configured local checkpoint; never download substitute weights."""
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"RF-DETR checkpoint not found: {self.checkpoint_path}. "
                "Place the user's V6 file at weights/checkpoint_best_ema.pth."
            )
        try:
            from rfdetr import RFDETRSegSmall
        except ImportError as exc:
            raise RuntimeError(
                "RF-DETR is unavailable in this Python environment. Install project "
                "requirements into the selected project virtual environment."
            ) from exc
        try:
            import os

            import torch
            # PyTorch defaults to half the logical CPUs on Windows; all of them is ~30 %
            # faster on CPU here (measured 382 -> 269 ms per frame, same detections).
            torch.set_num_threads(max(1, os.cpu_count() or 1))
        except ImportError:
            pass
        try:
            # pretrain_weights points to the user's local file, preventing a fallback
            # to any downloaded pretrained checkpoint.
            self._model = RFDETRSegSmall(
                pretrain_weights=str(self.checkpoint_path),
                resolution=MODEL_RESOLUTION,
                num_classes=len(CLASS_NAMES),
            )
        except Exception as exc:
            raise RuntimeError(f"Could not initialize RF-DETR from {self.checkpoint_path}: {exc}") from exc
        return self

    def predict(self, image_rgb: np.ndarray) -> list[dict[str, Any]]:
        """Return detections in original input-image pixels.

        Input must be an RGB uint8 NumPy image (OpenCV BGR frames should be
        converted by the caller). RF-DETR's predict API handles its own 384 input
        preprocessing and returns source-image-sized masks and source-space boxes.
        """
        if self._model is None:
            raise RuntimeError("Detector is not loaded; call load() first")
        if not isinstance(image_rgb, np.ndarray) or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("image_rgb must be an HxWx3 NumPy array")
        if image_rgb.dtype != np.uint8:
            raise ValueError("image_rgb must use uint8 pixel values")
        try:
            result = self._model.predict(image_rgb, threshold=self.confidence_threshold)
            boxes = np.asarray(result.xyxy)
            scores = np.asarray(result.confidence)
            class_ids = np.asarray(result.class_id)
            masks = getattr(result, "mask", None)
        except Exception as exc:
            raise RuntimeError(f"RF-DETR inference failed: {exc}") from exc

        if boxes.size == 0:
            return []
        boxes = boxes.reshape((-1, 4))
        scores = scores.reshape(-1)
        class_ids = class_ids.reshape(-1)
        mask_array = None if masks is None else np.asarray(masks)
        h, w = image_rgb.shape[:2]
        detections: list[dict[str, Any]] = []
        for i, (box, score, class_id_value) in enumerate(zip(boxes, scores, class_ids)):
            class_id = int(class_id_value)
            if class_id not in CLASS_NAMES or not np.isfinite(box).all() or not np.isfinite(score):
                continue
            x1, y1, x2, y2 = map(float, box)
            # RF-DETR's public predictor maps decoded boxes back to source dimensions.
            x1, x2 = np.clip([x1, x2], 0, w)
            y1, y2 = np.clip([y1, y2], 0, h)
            if x2 <= x1 or y2 <= y1:
                continue
            mask = None
            if mask_array is not None and mask_array.ndim == 3 and i < len(mask_array):
                candidate = np.asarray(mask_array[i])
                if candidate.ndim == 2 and candidate.size:
                    # Segmentation API normally returns original-sized masks. If a
                    # backend provides another size, resample binary mask to source
                    # frame with nearest-neighbor in the visualizer/centroid utility.
                    mask = candidate.astype(bool, copy=False)
            detections.append({
                "class_id": class_id,
                "class_name": CLASS_NAMES[class_id],
                "confidence": float(score),
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
                "mask": mask,
            })
        return detections
