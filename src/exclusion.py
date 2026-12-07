"""Pixel areas where detections are ignored, e.g. the robot effector at its rest position.

The black suction-cup effector parks above the plate centre and the model sometimes
sees it as a "triangle". A detection is dropped BEFORE tracking (so it can never be
CONFIRMED/LOCKED or picked) when its centroid lies inside an exclusion polygon, or
when at least ``max_inside_fraction`` of its mask (bbox if no mask) is inside.
A real product only partly under the effector keeps its centroid outside and stays.

Polygons are in original-frame pixels, so they must be redrawn if the camera moves
(tools/define_exclusion.py).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np


@dataclass
class ExclusionAreas:
    polygons_px: list[list[list[float]]]
    image_size: tuple[int, int]
    max_inside_fraction: float = 0.5
    label: str = "robot effector rest position"
    _mask: np.ndarray | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.image_size = (int(self.image_size[0]), int(self.image_size[1]))
        self.polygons_px = [[[float(x), float(y)] for x, y in poly] for poly in self.polygons_px]
        if any(len(p) < 3 for p in self.polygons_px):
            raise ValueError("every exclusion polygon needs >= 3 points")
        if not 0 < self.max_inside_fraction <= 1:
            raise ValueError("max_inside_fraction must be in (0, 1]")

    def mask(self) -> np.ndarray:
        if self._mask is None:
            m = np.zeros((self.image_size[1], self.image_size[0]), np.uint8)
            for poly in self.polygons_px:
                cv2.fillPoly(m, [np.round(np.asarray(poly)).astype(np.int32)], 1)
            self._mask = m.astype(bool)
        return self._mask

    def contains(self, uv: Sequence[float]) -> bool:
        u, v = int(round(uv[0])), int(round(uv[1]))
        w, h = self.image_size
        return 0 <= u < w and 0 <= v < h and bool(self.mask()[v, u])

    def inside_fraction(self, det: dict[str, Any]) -> float:
        area = self.mask()
        m = det.get("mask")
        if m is not None and m.shape == area.shape:
            total = int(m.sum())
            return float((m & area).sum()) / total if total else 0.0
        x1, y1, x2, y2 = (int(round(c)) for c in det["bbox"])
        box = area[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
        return float(box.mean()) if box.size else 0.0

    def filter(self, detections: list[dict[str, Any]], frame_size: tuple[int, int]
               ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """(kept, dropped). Does nothing when the frame size differs from the polygons'."""
        if tuple(frame_size) != self.image_size or not self.polygons_px:
            return list(detections), []
        kept, dropped = [], []
        for det in detections:
            c = det.get("centroid") or det.get("pixel")
            if (c is not None and self.contains(c)) or self.inside_fraction(det) >= self.max_inside_fraction:
                dropped.append(det)
            else:
                kept.append(det)
        return kept, dropped


def load_exclusion(path: str | Path) -> ExclusionAreas | None:
    p = Path(path)
    if not p.is_file():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    return ExclusionAreas(data.get("polygons_px", []), tuple(data["image_size"]),
                          float(data.get("max_inside_fraction", 0.5)), str(data.get("label", "")))


def save_exclusion(path: str | Path, areas: ExclusionAreas, note: str = "") -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = {"type": "pixel_exclusion", "label": areas.label, "image_size": list(areas.image_size),
            "max_inside_fraction": areas.max_inside_fraction, "polygons_px": areas.polygons_px,
            "_doc": "Detections whose centroid is inside, or whose mask is >= max_inside_fraction inside, "
                    "are ignored before tracking (never LOCKED / picked). Redraw if the camera moves: "
                    "python tools/define_exclusion.py. " + note}
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(p)
