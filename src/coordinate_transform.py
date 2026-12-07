"""Task 4: map original-frame pixels (u, v) to robot plane millimetres (X, Y).

The transform refuses to produce robot coordinates unless a calibration file is
loaded and the current frame has the size the calibration was measured on.
Callers get ``None`` (``try_pixel_to_robot``) or a ``CalibrationError``
(``pixel_to_robot``); pixel coordinates are never passed through as mm.

``z_mm`` is the height of the observed point above the calibration plane (e.g. the
product height when the marks were drawn on the table). Heights other than 0 need
the camera centre stored in the calibration; without it the call is refused rather
than returning a parallax-shifted coordinate.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

try:
    from .calibration import (CalibrationError, CameraIntrinsics, HomographyCalibration,
                              distort_pixels, load_calibration, load_intrinsics, undistort_pixels)
except ImportError:  # Support running from inside src/.
    from calibration import (CalibrationError, CameraIntrinsics, HomographyCalibration,
                             distort_pixels, load_calibration, load_intrinsics, undistort_pixels)


OK = "OK"
UNCALIBRATED = "UNCALIBRATED"
SIZE_MISMATCH = "SIZE_MISMATCH"
INVALID = "INVALID"


class CoordinateTransform:
    """Pixel (u, v) -> robot (X, Y) mm through optional undistortion + homography."""

    def __init__(self, calibration: HomographyCalibration | None = None,
                 intrinsics: CameraIntrinsics | None = None, error: str | None = None) -> None:
        self.calibration = calibration
        self.intrinsics = intrinsics
        self._error = error
        if calibration is not None and error is None:
            if calibration.undistorted and intrinsics is None:
                self._error = "calibration was fitted on undistorted pixels but intrinsics are missing"
            elif intrinsics is not None and tuple(intrinsics.image_size) != tuple(calibration.image_size):
                self._error = "intrinsics and homography were made for different image sizes"
            elif intrinsics is not None and not calibration.undistorted:
                self.intrinsics = None  # H was fitted on raw pixels: never undistort before it.

    @classmethod
    def from_files(cls, homography_path: str | Path | None,
                   intrinsics_path: str | Path | None = None) -> "CoordinateTransform":
        """Never raises: a missing or broken file yields UNCALIBRATED / INVALID status."""
        if homography_path is None or not Path(homography_path).is_file():
            return cls(error=None)
        try:
            cal = load_calibration(homography_path)
        except (CalibrationError, OSError) as exc:
            return cls(error=f"cannot load {homography_path}: {exc}")
        intr = None
        if cal.undistorted:
            path = intrinsics_path or cal.intrinsics_file
            if path is not None and not Path(path).is_file() and not Path(path).is_absolute():
                # Stored relative to the project root (= parent of calibration/).
                candidate = Path(homography_path).resolve().parent.parent / path
                path = candidate if candidate.is_file() else path
            if path is None or not Path(path).is_file():
                return cls(cal, None, f"intrinsics file not found: {path}")
            try:
                intr = load_intrinsics(path)
            except (CalibrationError, OSError) as exc:
                return cls(cal, None, f"cannot load intrinsics {path}: {exc}")
        return cls(cal, intr)

    # ------------------------------------------------------------------ status
    def status(self, frame_size: tuple[int, int] | None = None) -> str:
        if self._error is not None:
            return INVALID
        if self.calibration is None:
            return UNCALIBRATED
        if frame_size is not None and tuple(map(int, frame_size)) != tuple(self.calibration.image_size):
            return SIZE_MISMATCH
        return OK

    def message(self, frame_size: tuple[int, int] | None = None) -> str:
        state = self.status(frame_size)
        if state == INVALID:
            return f"INVALID calibration: {self._error}"
        if state == UNCALIBRATED:
            return "UNCALIBRATED: no calibration/homography.json - robot X/Y unavailable"
        if state == SIZE_MISMATCH:
            w, h = self.calibration.image_size
            return f"SIZE MISMATCH: calibrated for {w}x{h}, frame is {frame_size[0]}x{frame_size[1]}"
        c = self.calibration
        acc = (f"check max {c.check_max_mm:.1f} mm" if c.check_max_mm is not None
               else "NO check points")
        height = "height-corrected" if c.has_height_model else "NO height model"
        return f"CALIBRATED ({c.n_fit} fit pts, fit RMS {c.fit_rms_mm:.1f} mm, {acc}, {height})"

    @property
    def has_height_model(self) -> bool:
        return self.calibration is not None and self.calibration.has_height_model

    # -------------------------------------------------------------- transforms
    def pixel_to_robot(self, u: float, v: float, frame_size: tuple[int, int] | None = None,
                       z_mm: float = 0.0) -> tuple[float, float]:
        state = self.status(frame_size)
        if state != OK:
            raise CalibrationError(self.message(frame_size))
        xy = self.calibration.to_robot(undistort_pixels([(u, v)], self.intrinsics), z_mm)[0]
        if not np.all(np.isfinite(xy)):
            raise CalibrationError("pixel maps to a non-finite robot coordinate")
        return float(xy[0]), float(xy[1])

    def try_pixel_to_robot(self, u: float, v: float, frame_size: tuple[int, int] | None = None,
                           z_mm: float = 0.0) -> tuple[float, float] | None:
        try:
            return self.pixel_to_robot(u, v, frame_size, z_mm)
        except CalibrationError:
            return None

    def robot_to_pixel(self, x_mm: float, y_mm: float, z_mm: float = 0.0) -> tuple[float, float] | None:
        """Robot mm (at height z) -> original-frame pixel (for overlays such as a mm grid)."""
        if self.status() != OK:
            return None
        try:
            uv = self.calibration.from_robot([(x_mm, y_mm)], z_mm)
        except CalibrationError:
            return None
        u, v = distort_pixels(uv, self.intrinsics)[0]
        return float(u), float(v)

    def grid_polylines(self, x_range: tuple[float, float], y_range: tuple[float, float],
                       step_mm: float, samples: int = 20, z_mm: float = 0.0) -> list[np.ndarray]:
        """Robot-plane grid lines projected into the image (for visual verification)."""
        if self.status() != OK or step_mm <= 0:
            return []
        lines: list[np.ndarray] = []
        xs = np.arange(x_range[0], x_range[1] + 1e-9, step_mm)
        ys = np.arange(y_range[0], y_range[1] + 1e-9, step_mm)
        for x in xs:
            pts = [self.robot_to_pixel(x, y, z_mm) for y in np.linspace(y_range[0], y_range[1], samples)]
            lines.append(np.asarray([p for p in pts if p is not None], dtype=np.float64))
        for y in ys:
            pts = [self.robot_to_pixel(x, y, z_mm) for x in np.linspace(x_range[0], x_range[1], samples)]
            lines.append(np.asarray([p for p in pts if p is not None], dtype=np.float64))
        return [ln for ln in lines if len(ln) >= 2]

    def describe(self) -> dict[str, Any]:
        return {"status": self.status(), "message": self.message(),
                "image_size": None if self.calibration is None else list(self.calibration.image_size)}
