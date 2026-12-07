"""Shared helpers for the interactive calibration tools (run from the project root)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _stream in (sys.stdout, sys.stderr):        # Paths like "Đồ Án" on a cp1252 console.
    try:
        _stream.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src.camera import CameraConfig, USBCamera  # noqa: E402

FONT = cv2.FONT_HERSHEY_SIMPLEX


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def open_camera(config_path: str | Path = "config/camera_config.json") -> USBCamera:
    with resolve(config_path).open("r", encoding="utf-8") as file:
        camera = USBCamera(CameraConfig(**json.load(file))).open()
    print("Camera opened:", camera.get_camera_info())
    return camera


def imwrite(path: str | Path, image: np.ndarray) -> None:
    """cv2.imwrite fails on non-ASCII Windows paths (e.g. 'Đồ Án'); encode in memory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        raise OSError(f"cannot encode {path}")
    path.write_bytes(buf.tobytes())


def imread(path: str | Path) -> np.ndarray | None:
    data = np.frombuffer(Path(path).read_bytes(), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def text(img: np.ndarray, msg: str, org: tuple[int, int], color=(255, 255, 255), scale=0.6, thick=1) -> None:
    (tw, th), base = cv2.getTextSize(msg, FONT, scale, thick)
    x, y = org
    cv2.rectangle(img, (x - 3, y - th - 4), (x + tw + 3, y + base + 1), (25, 25, 25), -1)
    cv2.putText(img, msg, org, FONT, scale, color, thick, cv2.LINE_AA)


def help_box(img: np.ndarray, lines: list[str]) -> None:
    y = 28
    for line in lines:
        text(img, line, (10, y), (240, 240, 240), 0.6, 1)
        y += 26


def magnifier(img: np.ndarray, center: tuple[int, int] | None, zoom: int = 6, half: int = 20) -> None:
    """Zoomed crop around the mouse, drawn in the top-right corner (for precise clicks)."""
    if center is None:
        return
    h, w = img.shape[:2]
    u, v = center
    x1, y1 = max(0, u - half), max(0, v - half)
    x2, y2 = min(w, u + half + 1), min(h, v + half + 1)
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        return
    big = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
    cy, cx = (v - y1) * zoom + zoom // 2, (u - x1) * zoom + zoom // 2
    cv2.line(big, (cx, 0), (cx, big.shape[0]), (0, 0, 255), 1)
    cv2.line(big, (0, cy), (big.shape[1], cy), (0, 0, 255), 1)
    bh, bw = big.shape[:2]
    img[10:10 + bh, w - bw - 10:w - 10] = big
    cv2.rectangle(img, (w - bw - 11, 9), (w - 9, 10 + bh), (0, 255, 255), 1)


def fit_window(name: str, frame_size: tuple[int, int] = (1920, 1080)) -> None:
    """Window that fits the screen with the camera aspect ratio (mouse clicks are
    mapped back to original-frame pixels by OpenCV). Don't stretch it by hand when
    clicking calibration points."""
    from src.display import open_window
    open_window(name, frame_size)


def read_json(path: str | Path) -> dict[str, Any]:
    with resolve(path).open("r", encoding="utf-8") as file:
        return json.load(file)
