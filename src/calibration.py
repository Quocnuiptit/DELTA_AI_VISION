"""Task 4: camera intrinsics and pixel -> robot-plane homography (fit, validate, save).

Coordinate frames (never mix them):
- ``(u, v)``: pixel in the ORIGINAL webcam frame (top-left origin), as produced by
  the detector/tracker.
- undistorted ``(u', v')``: same pixel after removing lens distortion (still pixels,
  same camera matrix). Only exists when intrinsics are available.
- ``(X, Y)``: robot plane coordinates in millimetres, measured by the user on the
  real robot. This module never invents any of them.

A homography is only valid for ONE plane (the "calibration plane", Z=0 here, e.g. the
table with drawn marks). Points ABOVE it (product tops, ``z_mm`` > 0) are seen shifted
away from the camera (parallax). With the camera centre ``C`` (robot X, Y and height
above the plane, mm) the shift is undone exactly for a pinhole camera:

    G = H(pixel)                       # where the pixel ray hits the plane Z=0
    P = C_xy + (G - C_xy) * (C_z - z) / C_z      # the same ray at height z

``C`` is solved from "height points" (pixel of a point at known X, Y, z > 0, e.g. the
top corner of a block standing on a drawn corner) or entered from a tape measure.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np


FIT = "fit"
CHECK = "check"
ROLES = (FIT, CHECK)


class CalibrationError(ValueError):
    """Calibration data is missing, inconsistent or geometrically unusable."""


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


# --------------------------------------------------------------------------- intrinsics
@dataclass
class CameraIntrinsics:
    """Pinhole camera matrix + distortion for one resolution (OpenCV model)."""

    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    image_size: tuple[int, int]           # (width, height) of the frames it was computed on
    rms_reprojection_px: float | None = None
    n_images: int = 0
    created_at: str = ""

    def __post_init__(self) -> None:
        self.camera_matrix = np.asarray(self.camera_matrix, dtype=np.float64).reshape(3, 3)
        self.dist_coeffs = np.asarray(self.dist_coeffs, dtype=np.float64).reshape(1, -1)
        self.image_size = (int(self.image_size[0]), int(self.image_size[1]))
        if not np.all(np.isfinite(self.camera_matrix)) or not np.all(np.isfinite(self.dist_coeffs)):
            raise CalibrationError("camera intrinsics contain non-finite values")

    def to_json(self) -> dict[str, Any]:
        return {
            "type": "camera_intrinsics",
            "camera_matrix": self.camera_matrix.tolist(),
            "dist_coeffs": self.dist_coeffs.ravel().tolist(),
            "image_size": list(self.image_size),
            "rms_reprojection_px": self.rms_reprojection_px,
            "n_images": self.n_images,
            "created_at": self.created_at,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "CameraIntrinsics":
        try:
            return cls(data["camera_matrix"], data["dist_coeffs"], tuple(data["image_size"]),
                       data.get("rms_reprojection_px"), int(data.get("n_images", 0)),
                       str(data.get("created_at", "")))
        except (KeyError, TypeError) as exc:
            raise CalibrationError(f"invalid intrinsics file: {exc}") from exc


def save_intrinsics(path: str | Path, intrinsics: CameraIntrinsics) -> None:
    _write_json(path, intrinsics.to_json())


def load_intrinsics(path: str | Path) -> CameraIntrinsics:
    return CameraIntrinsics.from_json(_read_json(path))


def chessboard_object_points(cols: int, rows: int, square_mm: float) -> np.ndarray:
    """Inner-corner grid (cols x rows) on the board plane, Z=0, in mm."""
    if cols < 2 or rows < 2 or square_mm <= 0:
        raise CalibrationError("chessboard needs >= 2x2 inner corners and a positive square size")
    grid = np.zeros((rows * cols, 3), np.float32)
    grid[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_mm)
    return grid


def find_chessboard(gray: np.ndarray, cols: int, rows: int) -> np.ndarray | None:
    """Sub-pixel inner corners (N,1,2) of a cols x rows chessboard, or None."""
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(gray, (cols, rows), flags)
    if not found:
        return None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3)
    return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)


def calibrate_intrinsics(corner_sets: Sequence[np.ndarray], cols: int, rows: int, square_mm: float,
                         image_size: tuple[int, int]) -> CameraIntrinsics:
    """OpenCV camera calibration from several chessboard views (>= 8 recommended)."""
    if len(corner_sets) < 3:
        raise CalibrationError("need at least 3 chessboard views (15-20 recommended)")
    board = chessboard_object_points(cols, rows, square_mm)
    rms, k, dist, _, _ = cv2.calibrateCamera(
        [board] * len(corner_sets), [np.asarray(c, np.float32) for c in corner_sets],
        (int(image_size[0]), int(image_size[1])), None, None)
    return CameraIntrinsics(k, dist, image_size, float(rms), len(corner_sets), _now_iso())


def undistort_pixels(uv: Any, intrinsics: CameraIntrinsics | None) -> np.ndarray:
    """Original-frame pixels -> undistorted pixels (N,2). Identity without intrinsics."""
    pts = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    if intrinsics is None or not len(pts):
        return pts.copy()
    k = intrinsics.camera_matrix
    # The default 5 iterations leave ~0.04 px error at strongly distorted corners.
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-9)
    src = pts.reshape(-1, 1, 2)
    if hasattr(cv2, "undistortPointsIter"):          # OpenCV 4.x
        out = cv2.undistortPointsIter(src, k, intrinsics.dist_coeffs, None, k, criteria)
    else:                                             # OpenCV 5.x: criteria argument
        out = cv2.undistortPoints(src, k, intrinsics.dist_coeffs, R=None, P=k, criteria=criteria)
    return out.reshape(-1, 2)


def distort_pixels(uv_undistorted: Any, intrinsics: CameraIntrinsics | None) -> np.ndarray:
    """Inverse of ``undistort_pixels`` (used only for drawing overlays)."""
    pts = np.asarray(uv_undistorted, dtype=np.float64).reshape(-1, 2)
    if intrinsics is None or not len(pts):
        return pts.copy()
    k = intrinsics.camera_matrix
    normalized = np.column_stack([(pts[:, 0] - k[0, 2]) / k[0, 0], (pts[:, 1] - k[1, 2]) / k[1, 1],
                                  np.ones(len(pts))])
    out, _ = cv2.projectPoints(normalized, np.zeros(3), np.zeros(3), k, intrinsics.dist_coeffs)
    return out.reshape(-1, 2)


# ------------------------------------------------------------------- correspondences
@dataclass
class CalibrationPoint:
    """One measured correspondence: pixel (u, v) in the original frame <-> robot (X, Y) mm."""

    name: str
    u: float
    v: float
    x_mm: float
    y_mm: float
    role: str = FIT          # "fit": used to compute H / camera centre; "check": validation only
    z_mm: float = 0.0        # height above the calibration plane (0 = on the plane)

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise CalibrationError(f"point {self.name!r}: role must be one of {ROLES}")
        values = [float(self.u), float(self.v), float(self.x_mm), float(self.y_mm), float(self.z_mm)]
        if not all(math.isfinite(x) for x in values):
            raise CalibrationError(f"point {self.name!r} has non-finite values")
        if values[4] < 0:
            raise CalibrationError(f"point {self.name!r}: z_mm must be >= 0 (height above the plane)")
        self.u, self.v, self.x_mm, self.y_mm, self.z_mm = values

    @property
    def elevated(self) -> bool:
        return self.z_mm > 0


def load_points(path: str | Path) -> tuple[list[CalibrationPoint], dict[str, Any]]:
    """Return (points, metadata). File format: {"image_size": [w, h], "points": [...]}."""
    data = _read_json(path)
    try:
        points = [CalibrationPoint(**p) for p in data.get("points", [])]
    except TypeError as exc:
        raise CalibrationError(f"invalid point entry in {path}: {exc}") from exc
    return points, {k: v for k, v in data.items() if k != "points"}


def save_points(path: str | Path, points: Sequence[CalibrationPoint], image_size: tuple[int, int],
                extra: dict[str, Any] | None = None) -> None:
    data = {"type": "calibration_points", "image_size": [int(image_size[0]), int(image_size[1])],
            "updated_at": _now_iso(), **(extra or {}),
            "points": [{"name": p.name, "u": p.u, "v": p.v, "x_mm": p.x_mm, "y_mm": p.y_mm,
                        "z_mm": p.z_mm, "role": p.role} for p in points]}
    _write_json(path, data)


# ------------------------------------------------------------------------ homography
@dataclass
class PointResidual:
    name: str
    role: str
    error_mm: float
    dx_mm: float
    dy_mm: float
    inlier: bool
    z_mm: float = 0.0


def lift_to_height(ground_xy: Any, camera_mm: Sequence[float], z_mm: float) -> np.ndarray:
    """Plane-Z=0 hit point(s) of pixel rays -> X, Y of the same rays at height ``z_mm``."""
    g = np.asarray(ground_xy, dtype=np.float64).reshape(-1, 2)
    cx, cy, cz = (float(c) for c in camera_mm)
    if z_mm >= cz:
        raise CalibrationError(f"height {z_mm} mm is not below the camera ({cz:.0f} mm)")
    c = np.array([cx, cy])
    return c + (g - c) * ((cz - z_mm) / cz)


def drop_to_plane(xy: Any, camera_mm: Sequence[float], z_mm: float) -> np.ndarray:
    """Inverse of ``lift_to_height``: point(s) at height z -> where their rays hit Z=0."""
    p = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    cx, cy, cz = (float(c) for c in camera_mm)
    if z_mm >= cz:
        raise CalibrationError(f"height {z_mm} mm is not below the camera ({cz:.0f} mm)")
    c = np.array([cx, cy])
    return c + (p - c) * (cz / (cz - z_mm))


def solve_camera_center(ground_xy: Any, true_xy: Any, z_mm: Any) -> tuple[np.ndarray, float]:
    """Camera centre (X, Y, Z mm) from points at known heights; returns (centre, RMS mm).

    For a point at height z seen where its ray hits the plane at G:
    (G - P) * C_z + z * C_xy = z * G  (two linear equations per point, 3 unknowns).
    """
    g = np.asarray(ground_xy, dtype=np.float64).reshape(-1, 2)
    p = np.asarray(true_xy, dtype=np.float64).reshape(-1, 2)
    z = np.asarray(z_mm, dtype=np.float64).ravel()
    if len(g) < 2 or np.any(z <= 0):
        raise CalibrationError("need >= 2 height points (z_mm > 0) to locate the camera")
    rows, rhs = [], []
    for (gx, gy), (px, py), h in zip(g, p, z):
        rows += [[h, 0.0, gx - px], [0.0, h, gy - py]]
        rhs += [h * gx, h * gy]
    a, b = np.asarray(rows), np.asarray(rhs)
    s = np.linalg.svd(a, compute_uv=False)
    if s[-1] < 1e-6 * s[0]:
        raise CalibrationError("height points are degenerate (put them at different X, Y positions)")
    center, *_ = np.linalg.lstsq(a, b, rcond=None)
    if not np.all(np.isfinite(center)) or center[2] <= z.max():
        raise CalibrationError(f"camera height came out as {center[2]:.0f} mm (not above the points): "
                               "check the heights and X, Y typed for the height points")
    pred = np.vstack([lift_to_height(gi, center, hi)[0] for gi, hi in zip(g, z)])
    rms = float(np.sqrt(np.mean(np.sum((pred - p) ** 2, axis=1))))
    return center, rms


@dataclass
class HomographyCalibration:
    """H maps UNDISTORTED pixels (or raw pixels if ``undistorted`` is False) to robot mm."""

    homography: np.ndarray
    image_size: tuple[int, int]
    undistorted: bool
    intrinsics_file: str | None = None
    plane_note: str = ""
    created_at: str = ""
    n_fit: int = 0
    n_check: int = 0
    n_inliers: int = 0
    fit_rms_mm: float = 0.0
    fit_max_mm: float = 0.0
    check_rms_mm: float | None = None
    check_max_mm: float | None = None
    residuals: list[PointResidual] = field(default_factory=list)
    camera_center_mm: tuple[float, float, float] | None = None   # robot X, Y + height above plane
    camera_center_source: str | None = None                      # "height_points" / "measured"
    camera_center_rms_mm: float | None = None
    n_height: int = 0

    def __post_init__(self) -> None:
        self.homography = np.asarray(self.homography, dtype=np.float64).reshape(3, 3)
        self.image_size = (int(self.image_size[0]), int(self.image_size[1]))
        if not np.all(np.isfinite(self.homography)) or abs(np.linalg.det(self.homography)) < 1e-12:
            raise CalibrationError("homography is singular or non-finite")
        if self.camera_center_mm is not None:
            c = tuple(float(v) for v in self.camera_center_mm)
            if len(c) != 3 or not all(math.isfinite(v) for v in c) or c[2] <= 0:
                raise CalibrationError("camera_center_mm must be [X, Y, height > 0] in mm")
            self.camera_center_mm = c

    @property
    def has_height_model(self) -> bool:
        return self.camera_center_mm is not None

    def to_robot(self, uv: Any, z_mm: float = 0.0) -> np.ndarray:
        """Already-undistorted pixels -> robot X, Y (mm) of points at height ``z_mm``."""
        ground = self.apply(uv)
        if z_mm == 0:
            return ground
        if self.camera_center_mm is None:
            raise CalibrationError("no camera position in the calibration: cannot correct a "
                                   f"{z_mm:g} mm height (add height points, see README)")
        return lift_to_height(ground, self.camera_center_mm, z_mm)

    def from_robot(self, xy: Any, z_mm: float = 0.0) -> np.ndarray:
        """Robot X, Y at height ``z_mm`` -> undistorted pixels."""
        if z_mm != 0:
            if self.camera_center_mm is None:
                raise CalibrationError("no camera position in the calibration")
            xy = drop_to_plane(xy, self.camera_center_mm, z_mm)
        return self.inverse(xy)

    def apply(self, uv: Any) -> np.ndarray:
        """Already-undistorted pixels (N,2) -> robot (X, Y) mm (N,2)."""
        return apply_homography(self.homography, uv)

    def inverse(self, xy: Any) -> np.ndarray:
        return apply_homography(np.linalg.inv(self.homography), xy)

    def validated(self, max_check_error_mm: float | None, min_check_points: int = 2) -> tuple[bool, str]:
        """Usable on the real robot only with enough independent check points within tolerance."""
        if max_check_error_mm is None:
            return False, "max_check_error_mm (pick tolerance) is not set in robot_config.json"
        if self.n_check < min_check_points or self.check_max_mm is None:
            return False, f"need >= {min_check_points} independent check points (have {self.n_check})"
        if self.check_max_mm > max_check_error_mm:
            return False, (f"check error {self.check_max_mm:.2f} mm exceeds tolerance "
                           f"{max_check_error_mm:.2f} mm")
        return True, f"check max error {self.check_max_mm:.2f} mm <= {max_check_error_mm:.2f} mm"

    def to_json(self) -> dict[str, Any]:
        return {
            "type": "pixel_to_robot_homography",
            "homography": self.homography.tolist(),
            "maps": "undistorted pixel -> robot mm" if self.undistorted else "original pixel -> robot mm",
            "image_size": list(self.image_size),
            "undistorted": self.undistorted,
            "intrinsics_file": self.intrinsics_file,
            "plane_note": self.plane_note,
            "created_at": self.created_at,
            "n_fit": self.n_fit, "n_check": self.n_check, "n_inliers": self.n_inliers,
            "fit_rms_mm": self.fit_rms_mm, "fit_max_mm": self.fit_max_mm,
            "check_rms_mm": self.check_rms_mm, "check_max_mm": self.check_max_mm,
            "residuals": [vars(r) for r in self.residuals],
            "camera_center_mm": None if self.camera_center_mm is None else list(self.camera_center_mm),
            "camera_center_source": self.camera_center_source,
            "camera_center_rms_mm": self.camera_center_rms_mm,
            "n_height": self.n_height,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "HomographyCalibration":
        try:
            return cls(
                data["homography"], tuple(data["image_size"]), bool(data["undistorted"]),
                data.get("intrinsics_file"), str(data.get("plane_note", "")),
                str(data.get("created_at", "")), int(data.get("n_fit", 0)), int(data.get("n_check", 0)),
                int(data.get("n_inliers", 0)), float(data.get("fit_rms_mm", 0.0)),
                float(data.get("fit_max_mm", 0.0)), data.get("check_rms_mm"), data.get("check_max_mm"),
                [PointResidual(**r) for r in data.get("residuals", [])],
                camera_center_mm=data.get("camera_center_mm"),
                camera_center_source=data.get("camera_center_source"),
                camera_center_rms_mm=data.get("camera_center_rms_mm"),
                n_height=int(data.get("n_height", 0)))
        except (KeyError, TypeError, ValueError) as exc:
            raise CalibrationError(f"invalid homography file: {exc}") from exc


def apply_homography(h: np.ndarray, pts: Any) -> np.ndarray:
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    hom = np.column_stack([p, np.ones(len(p))]) @ np.asarray(h, dtype=np.float64).T
    w = hom[:, 2:3]
    if np.any(np.abs(w) < 1e-12):
        raise CalibrationError("point maps to infinity (outside the calibrated plane)")
    return hom[:, :2] / w


def _check_spread(pts: np.ndarray, what: str) -> None:
    """Reject collinear / coincident point sets (homography would be meaningless)."""
    centered = pts - pts.mean(axis=0)
    s = np.linalg.svd(centered, compute_uv=False)
    if s[0] <= 1e-9 or s[1] / s[0] < 1e-3:
        raise CalibrationError(f"{what} points are (almost) collinear; spread them over the work area")


def fit_homography(points: Sequence[CalibrationPoint], image_size: tuple[int, int],
                   intrinsics: CameraIntrinsics | None = None, intrinsics_file: str | None = None,
                   ransac_threshold_mm: float | None = 3.0, plane_note: str = "",
                   camera_center_mm: Sequence[float] | None = None) -> HomographyCalibration:
    """Fit H on the plane "fit" points (z=0; >= 4, >= 6 for RANSAC), then the camera
    centre on the elevated "fit" points (z > 0, >= 2) unless ``camera_center_mm`` was
    measured by hand; report errors on all points.

    Check points never influence H or the camera centre, so their error is an honest
    accuracy estimate (elevated check points test the height correction).
    """
    if intrinsics is not None and tuple(intrinsics.image_size) != tuple(image_size):
        raise CalibrationError(f"intrinsics were computed for {intrinsics.image_size}, "
                               f"points were measured on {tuple(image_size)}")
    names = [p.name for p in points]
    if len(set(names)) != len(names):
        raise CalibrationError("point names must be unique")
    fit_pts = [p for p in points if p.role == FIT and not p.elevated]
    height_pts = [p for p in points if p.role == FIT and p.elevated]
    if len(fit_pts) < 4:
        raise CalibrationError(f"need >= 4 fit points on the plane (z=0, have {len(fit_pts)}); "
                               "9+ recommended")
    uv = undistort_pixels([(p.u, p.v) for p in fit_pts], intrinsics)
    xy = np.asarray([(p.x_mm, p.y_mm) for p in fit_pts], dtype=np.float64)
    _check_spread(uv, "pixel")
    _check_spread(xy, "robot")

    use_ransac = ransac_threshold_mm is not None and len(fit_pts) >= 6
    if use_ransac:
        h, mask = cv2.findHomography(uv, xy, cv2.RANSAC, float(ransac_threshold_mm))
    else:
        h, mask = cv2.findHomography(uv, xy, 0)
    if h is None:
        raise CalibrationError("OpenCV could not compute a homography from these points")
    # Without RANSAC every point is used by the fit (OpenCV may still return a 3-px "inlier" mask).
    inlier = (mask.ravel().astype(bool) if use_ransac and mask is not None
              else np.ones(len(fit_pts), bool))
    if inlier.sum() < 4:
        raise CalibrationError("fewer than 4 RANSAC inliers; re-measure the points")
    if use_ransac and inlier.sum() < len(fit_pts):
        h, _ = cv2.findHomography(uv[inlier], xy[inlier], 0)   # Least-squares refit on inliers.

    cal = HomographyCalibration(h, image_size, intrinsics is not None, intrinsics_file, plane_note,
                                _now_iso(), len(fit_pts), sum(p.role == CHECK for p in points),
                                int(inlier.sum()), n_height=len(height_pts))
    if camera_center_mm is not None:
        cal.camera_center_mm = tuple(float(c) for c in camera_center_mm)
        cal.__post_init__()
        cal.camera_center_source = "measured"
    elif len(height_pts) >= 2:
        ground = cal.apply(undistort_pixels([(p.u, p.v) for p in height_pts], intrinsics))
        center, rms = solve_camera_center(ground, [(p.x_mm, p.y_mm) for p in height_pts],
                                          [p.z_mm for p in height_pts])
        cal.camera_center_mm = tuple(float(c) for c in center)
        cal.camera_center_source = "height_points"
        cal.camera_center_rms_mm = rms
    fit_inlier = dict(zip((p.name for p in fit_pts), inlier))
    cal.residuals = evaluate_points(cal, points, intrinsics, fit_inlier)
    fit_err = [r.error_mm for r in cal.residuals if r.role == FIT and r.inlier and r.z_mm == 0]
    chk_err = [r.error_mm for r in cal.residuals if r.role == CHECK]
    cal.fit_rms_mm = float(np.sqrt(np.mean(np.square(fit_err))))
    cal.fit_max_mm = float(np.max(fit_err))
    if chk_err:
        cal.check_rms_mm = float(np.sqrt(np.mean(np.square(chk_err))))
        cal.check_max_mm = float(np.max(chk_err))
    return cal


def evaluate_points(cal: HomographyCalibration, points: Sequence[CalibrationPoint],
                    intrinsics: CameraIntrinsics | None,
                    inliers: dict[str, bool] | None = None) -> list[PointResidual]:
    """Per-point error (mm) of an existing calibration, e.g. for new check points.

    Elevated points are corrected for their height when the camera centre is known;
    otherwise their error shows the raw parallax.
    """
    if not points:
        return []
    uv = undistort_pixels([(p.u, p.v) for p in points], intrinsics if cal.undistorted else None)
    pred = cal.apply(uv)
    out = []
    for p, (x, y) in zip(points, pred):
        if p.elevated and cal.camera_center_mm is not None:
            x, y = lift_to_height([(x, y)], cal.camera_center_mm, p.z_mm)[0]
        dx, dy = float(x - p.x_mm), float(y - p.y_mm)
        out.append(PointResidual(p.name, p.role, math.hypot(dx, dy), dx, dy,
                                 True if inliers is None else bool(inliers.get(p.name, True)), p.z_mm))
    return out


def save_calibration(path: str | Path, cal: HomographyCalibration) -> None:
    _write_json(path, cal.to_json())


def load_calibration(path: str | Path) -> HomographyCalibration:
    return HomographyCalibration.from_json(_read_json(path))


def format_report(cal: HomographyCalibration) -> str:
    lines = [f"Homography ({'undistorted' if cal.undistorted else 'raw'} pixels -> mm), "
             f"image {cal.image_size[0]}x{cal.image_size[1]}",
             f"fit points {cal.n_fit} (inliers {cal.n_inliers}): RMS {cal.fit_rms_mm:.2f} mm, "
             f"max {cal.fit_max_mm:.2f} mm"]
    if cal.check_max_mm is None:
        lines.append("check points: NONE - accuracy unknown (add independent check points!)")
    else:
        lines.append(f"check points {cal.n_check}: RMS {cal.check_rms_mm:.2f} mm, "
                     f"max {cal.check_max_mm:.2f} mm")
    if cal.camera_center_mm is not None:
        cx, cy, cz = cal.camera_center_mm
        how = (f"from {cal.n_height} height points, RMS {cal.camera_center_rms_mm:.2f} mm"
               if cal.camera_center_source == "height_points" else "measured by hand")
        lines.append(f"camera centre X={cx:.0f} Y={cy:.0f} mm, {cz:.0f} mm above the plane ({how})")
    else:
        lines.append("camera centre: UNKNOWN - points above the plane (product tops) cannot be corrected "
                     "for parallax (add >= 2 height points or --camera-mm)")
    lines.append(f"{'name':<10} {'role':<6} {'Z mm':>5} {'err mm':>7} {'dX':>7} {'dY':>7}")
    for r in cal.residuals:
        flag = "" if r.inlier else "  OUTLIER (ignored by fit)"
        if r.z_mm > 0 and cal.camera_center_mm is None:
            flag += "  (not height-corrected)"
        lines.append(f"{r.name:<10} {r.role:<6} {r.z_mm:5.1f} {r.error_mm:7.2f} {r.dx_mm:7.2f} "
                     f"{r.dy_mm:7.2f}{flag}")
    return "\n".join(lines)


def parallax_mm(cal: HomographyCalibration, xy: Any, z_mm: float) -> np.ndarray:
    """How far (mm) a point at height z would be mis-placed WITHOUT height correction."""
    if cal.camera_center_mm is None or z_mm <= 0:
        return np.zeros(len(np.asarray(xy).reshape(-1, 2)))
    p = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    g = drop_to_plane(p, cal.camera_center_mm, z_mm)
    return np.hypot(*(g - p).T)


# ------------------------------------------------------- radial lens estimate (no chessboard)
def estimate_radial_distortion(points: Sequence[CalibrationPoint], image_size: tuple[int, int]
                               ) -> tuple[CameraIntrinsics, float, float]:
    """Approximate lens model (k1, k2 around the image centre) from plane marks alone.

    Chooses k1, k2 so that the undistorted FIT points (z=0) are best explained by one
    homography. The focal length is a fixed nominal value (only the k's absorb the
    shape), so this is NOT a full camera calibration: prefer a chessboard
    (tools/calibrate_intrinsics.py) when available. Returns (intrinsics, RMS mm
    before, RMS mm after) on the fit points.
    """
    from scipy.optimize import least_squares

    fit_pts = [p for p in points if p.role == FIT and not p.elevated]
    if len(fit_pts) < 10:
        raise CalibrationError("need >= 10 plane fit points spread over the image to estimate lens distortion")
    w, h = int(image_size[0]), int(image_size[1])
    f = 1000.0 * w / 1920.0
    k = np.array([[f, 0.0, (w - 1) / 2.0], [0.0, f, (h - 1) / 2.0], [0.0, 0.0, 1.0]])
    uv = np.asarray([(p.u, p.v) for p in fit_pts], np.float64)
    xy = np.asarray([(p.x_mm, p.y_mm) for p in fit_pts], np.float64)

    def residuals(kk: np.ndarray) -> np.ndarray:
        intr = CameraIntrinsics(k, [kk[0], kk[1], 0.0, 0.0, 0.0], (w, h))
        und = undistort_pixels(uv, intr)
        hh, _ = cv2.findHomography(und, xy, 0)
        if hh is None:
            return np.full(2 * len(uv), 1e3)
        return (apply_homography(hh, und) - xy).ravel()

    before = float(np.sqrt(np.mean(residuals(np.zeros(2)).reshape(-1, 2) ** 2) * 2))
    sol = least_squares(residuals, np.zeros(2), bounds=([-0.6, -0.6], [0.6, 0.6]))
    after = float(np.sqrt(np.mean(sol.fun.reshape(-1, 2) ** 2) * 2))
    intr = CameraIntrinsics(k, [sol.x[0], sol.x[1], 0.0, 0.0, 0.0], (w, h), None, 0,
                            _now_iso() + " estimated from plate marks (approximate)")
    return intr, before, after


# ----------------------------------------------------------------- camera position
def save_camera_position(path: str | Path, camera_mm: Sequence[float], note: str = "") -> None:
    """Camera lens position measured by hand: robot X, Y of the point on the plate plane
    straight below the lens, and the lens height H above that plane (mm)."""
    c = [float(v) for v in camera_mm]
    if len(c) != 3 or not all(math.isfinite(v) for v in c) or c[2] <= 0:
        raise CalibrationError("camera position must be X Y H (mm) with H > 0")
    _write_json(path, {"type": "camera_position", "camera_mm": c, "note": note, "measured_at": _now_iso(),
                       "_doc": "X, Y = robot coordinates of the foot of the perpendicular from the lens "
                               "to the plate plane; H = lens height above the plate surface (mm)."})


def load_camera_position(path: str | Path) -> tuple[float, float, float] | None:
    """Measured camera position, or None when the file does not exist."""
    if not Path(path).is_file():
        return None
    data = _read_json(path)
    c = data.get("camera_mm")
    if not isinstance(c, list) or len(c) != 3 or float(c[2]) <= 0:
        raise CalibrationError(f"{path}: camera_mm must be [X, Y, H > 0]")
    return float(c[0]), float(c[1]), float(c[2])


# ------------------------------------------------------------------------------- io
def _read_json(path: str | Path) -> dict[str, Any]:
    try:
        with Path(path).open("r", encoding="utf-8") as file:
            data = json.load(file)
    except FileNotFoundError:
        raise
    except (OSError, json.JSONDecodeError) as exc:
        raise CalibrationError(f"cannot read {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise CalibrationError(f"{path} must contain a JSON object")
    return data


def _write_json(path: str | Path, data: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
