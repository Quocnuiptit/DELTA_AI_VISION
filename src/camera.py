"""USB camera capture helpers using OpenCV (frames remain at native size)."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any

import cv2


_BACKENDS = {
    "ANY": cv2.CAP_ANY,
    "DSHOW": getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY),
    "MSMF": getattr(cv2, "CAP_MSMF", cv2.CAP_ANY),
}


@dataclass
class CameraConfig:
    """Requested camera settings. Actual frame size is always read from frames."""

    camera_index: int = 0
    requested_width: int = 1920
    requested_height: int = 1080
    requested_fps: float = 30.0
    backend: str = "DSHOW"
    fourcc: str | None = "MJPG"
    strict_resolution: bool = False

    def __post_init__(self) -> None:
        self.backend = self.backend.upper()
        if self.backend not in _BACKENDS:
            raise ValueError(f"Unsupported backend {self.backend!r}; use DSHOW, MSMF, or ANY")
        if self.camera_index < 0:
            raise ValueError("camera_index must be non-negative")
        if self.requested_width <= 0 or self.requested_height <= 0:
            raise ValueError("Requested dimensions must be positive")
        if self.requested_fps <= 0:
            raise ValueError("requested_fps must be positive")


class USBCamera:
    """Open and read a USB camera without resizing captured frames."""

    def __init__(self, config: CameraConfig | None = None) -> None:
        self.config = config or CameraConfig()
        self._capture: cv2.VideoCapture | None = None
        self._last_read_time: float | None = None
        self._measured_fps = 0.0
        self._frame_count = 0
        self._actual_size: tuple[int, int] | None = None

    @property
    def is_opened(self) -> bool:
        return self._capture is not None and self._capture.isOpened()

    def open(self) -> "USBCamera":
        """Open the configured device and request capture properties."""
        self.release()
        capture = cv2.VideoCapture(self.config.camera_index, _BACKENDS[self.config.backend])
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(
                f"Could not open camera index {self.config.camera_index} "
                f"using {self.config.backend}. Check connection, permissions, and index."
            )

        if self.config.fourcc:
            code = cv2.VideoWriter_fourcc(*self.config.fourcc[:4])
            capture.set(cv2.CAP_PROP_FOURCC, code)
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.requested_width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.requested_height)
        capture.set(cv2.CAP_PROP_FPS, self.config.requested_fps)
        self._capture = capture

        # Read once so resolution validation uses frame.shape, not driver metadata.
        ok, frame = self.read()
        if not ok or frame is None:
            self.release()
            raise RuntimeError(f"Camera index {self.config.camera_index} opened but returned no frame")
        height, width = frame.shape[:2]
        if self.config.strict_resolution and (width, height) != (
            self.config.requested_width, self.config.requested_height
        ):
            self.release()
            raise RuntimeError(
                f"Requested {self.config.requested_width}x{self.config.requested_height}, "
                f"camera delivered {width}x{height}"
            )
        return self

    def read(self) -> tuple[bool, Any | None]:
        """Return (success, BGR frame); the frame is never resized."""
        if not self.is_opened:
            return False, None
        assert self._capture is not None
        ok, frame = self._capture.read()
        if not ok or frame is None:
            return False, None
        now = perf_counter()
        if self._last_read_time is not None:
            delta = now - self._last_read_time
            if delta > 0:
                instant_fps = 1.0 / delta
                self._measured_fps = instant_fps if self._frame_count == 0 else (
                    0.9 * self._measured_fps + 0.1 * instant_fps
                )
        self._last_read_time = now
        self._frame_count += 1
        self._actual_size = (int(frame.shape[1]), int(frame.shape[0]))
        return True, frame

    def get_frame_info(self, frame: Any | None = None) -> dict[str, Any]:
        """Describe a frame using its actual shape and report measured capture FPS."""
        if frame is not None:
            if getattr(frame, "ndim", 0) < 2:
                raise ValueError("frame must have at least two dimensions")
            height, width = frame.shape[:2]
            channels = int(frame.shape[2]) if frame.ndim >= 3 else 1
            size = (int(width), int(height))
        else:
            size = self._actual_size
            channels = None
        return {
            "width": size[0] if size else None,
            "height": size[1] if size else None,
            "channels": channels,
            "measured_fps": self._measured_fps,
            "frame_count": self._frame_count,
        }

    def get_camera_info(self) -> dict[str, Any]:
        """Return requested settings and driver-reported properties for diagnostics."""
        cap = self._capture
        return {
            "opened": self.is_opened,
            "camera_index": self.config.camera_index,
            "backend": self.config.backend,
            "requested_width": self.config.requested_width,
            "requested_height": self.config.requested_height,
            "requested_fps": self.config.requested_fps,
            "actual_frame_size": self._actual_size,
            "reported_width": cap.get(cv2.CAP_PROP_FRAME_WIDTH) if self.is_opened and cap else None,
            "reported_height": cap.get(cv2.CAP_PROP_FRAME_HEIGHT) if self.is_opened and cap else None,
            "reported_fps": cap.get(cv2.CAP_PROP_FPS) if self.is_opened and cap else None,
            "measured_fps": self._measured_fps,
        }

    def release(self) -> None:
        """Release the device; safe to call repeatedly."""
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __enter__(self) -> "USBCamera":
        return self.open()

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.release()
