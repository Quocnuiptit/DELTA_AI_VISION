"""Model choice shared by src.main, tools/pick_once.py and pc_app/ai_delta.py.

YOLO11s-seg V7 is the default since 2026-12-09; RF-DETR Seg Small stays available with
``--model rfdetr``. Both detectors return the same detection dicts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

DEFAULT_MODEL = "yolo"
MODEL_CHOICES = ("yolo", "rfdetr")
# Default checkpoint per model, relative to the project root (weights/ is gitignored).
DEFAULT_CHECKPOINTS = {
    "yolo": Path("weights") / "yolo11s_seg_v7.pt",
    "rfdetr": Path("weights") / "checkpoint_best_ema.pth",
}
MODEL_LABELS = {
    "yolo": "YOLO11s-seg V7",
    "rfdetr": "RF-DETR Seg Small",
}


def _check(model: str) -> str:
    if model not in MODEL_CHOICES:
        raise ValueError(f"unknown model {model!r}; choose one of {', '.join(MODEL_CHOICES)}")
    return model


def default_checkpoint(model: str, project_root: Path) -> Path:
    return Path(project_root) / DEFAULT_CHECKPOINTS[_check(model)]


def create_detector(model: str, checkpoint: str | Path, confidence_threshold: float) -> Any:
    """Unloaded detector for ``model``; call ``.load()`` (slow: imports the framework)."""
    if _check(model) == "yolo":
        try:
            from .yolo_detector import YoloDetector
        except ImportError:
            from yolo_detector import YoloDetector
        return YoloDetector(checkpoint, confidence_threshold=confidence_threshold)
    try:
        from .detector import ProductDetector
    except ImportError:
        from detector import ProductDetector
    return ProductDetector(checkpoint, confidence_threshold=confidence_threshold)
