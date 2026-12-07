"""On-screen display helpers: show the full camera frame without cropping or stretching.

A 1920x1080 frame in an AUTOSIZE window is larger than a 1920x1080 screen (title bar,
taskbar, Windows 125/150 % scaling), so the window gets cut off and the view looks
zoomed. Here the window is sized to fit the screen work area with the frame's
aspect ratio, and every frame is letterboxed to the window's current client size,
so resizing the window never distorts the picture. Only the DISPLAY is scaled:
processing and saved images keep the original resolution.
"""

from __future__ import annotations

import cv2
import numpy as np

TITLE_BAR_PX = 40


def screen_work_area() -> tuple[int, int] | None:
    """Usable desktop size (without the taskbar) on Windows, else None."""
    try:
        import ctypes
        from ctypes import wintypes

        rect = wintypes.RECT()
        if ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0):  # SPI_GETWORKAREA
            return int(rect.right - rect.left), int(rect.bottom - rect.top)
    except (AttributeError, OSError, ImportError):
        pass
    return None


def fit_size(frame_size: tuple[int, int], area: tuple[int, int], fill: float = 0.95) -> tuple[int, int]:
    """Largest (w, h) with the frame's aspect ratio that fits in ``fill`` of the area."""
    fw, fh = frame_size
    aw, ah = area
    scale = min(1.0, fill * aw / fw, (fill * ah - TITLE_BAR_PX) / fh)
    return max(1, int(round(fw * scale))), max(1, int(round(fh * scale)))


def open_window(name: str, frame_size: tuple[int, int], fill: float = 0.95) -> tuple[int, int]:
    """Resizable window sized and centred to fit the screen; returns the window size."""
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    area = screen_work_area() or (1280, 720)
    w, h = fit_size(frame_size, area, fill)
    cv2.resizeWindow(name, w, h)
    cv2.moveWindow(name, max(0, (area[0] - w) // 2), max(0, (area[1] - h - TITLE_BAR_PX) // 2))
    return w, h


def letterbox(image: np.ndarray, target: tuple[int, int]) -> np.ndarray:
    """Scale ``image`` uniformly to fit ``target`` (w, h) and pad with black bars."""
    tw, th = target
    ih, iw = image.shape[:2]
    if tw <= 0 or th <= 0:
        return image
    scale = min(tw / iw, th / ih)
    nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
    if (nw, nh) == (tw, th) and (nw, nh) == (iw, ih):
        return image
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (nw, nh), interpolation=interp)
    canvas = np.zeros((th, tw) + image.shape[2:], dtype=image.dtype)
    x, y = (tw - nw) // 2, (th - nh) // 2
    canvas[y:y + nh, x:x + nw] = resized
    return canvas


def show_fitted(name: str, image: np.ndarray) -> None:
    """imshow letterboxed to the window's current client size (no stretching)."""
    try:
        _, _, w, h = cv2.getWindowImageRect(name)
    except cv2.error:
        w = h = 0
    cv2.imshow(name, letterbox(image, (w, h)) if w > 0 and h > 0 else image)
