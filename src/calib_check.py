"""Start-up / on-demand check that the pixel -> robot mapping still holds, and a ~1 s fix.

How the camera movement is measured (robust to hidden or noisy marks):
1. the plate marks are detected in the current frame (src/plate_marks.py), using the
   current calibration as the first guess;
2. each mark is paired with WHERE IT WAS IN THE IMAGE WHEN THE CALIBRATION WAS MADE
   (calibration/points.json); the drawing errors of the marks therefore cancel out;
3. one image-to-image motion G (old pixel -> new pixel, lens-undistorted) is fitted with
   RANSAC, so marks covered by a product, the effector or glare are rejected. G is a
   similarity (shift + rotation + scale, 4 parameters: robust with few marks); a full
   homography (8 parameters) is used only with >= 16 marks when it fits clearly better;
4. the effect of G is measured in millimetres over the whole work area (+-130 mm grid):
   "how far would a product be mis-placed if nothing was corrected".

Decision (pick tolerance of the suction cup: 3 mm):
    OK     worst-case drift <= ok_mm (1.0 mm)            -> picking allowed
    FIX    drift <= fix_mm, enough inlier marks and a small fit residual
           -> new mapping H_new = H_calibration o G^-1 (the original calibration, made on a
              clear plate with all marks, is KEPT and only the camera motion is removed);
              the operator confirms with key Y
    BLOCK  too few marks, large move or poor fit -> no picking until fixed

The lens model and the camera position are kept (they do not change when the camera is
nudged), so a check or a fix takes about 1 s.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    from .calibration import (CalibrationError, CalibrationPoint, HomographyCalibration, apply_homography,
                              distort_pixels, load_points, save_calibration, save_points, undistort_pixels)
    from .coordinate_transform import OK as TRANSFORM_OK, CoordinateTransform
    from .plate_marks import DetectionResult, PlateLayout, detect_marks
except ImportError:  # Support running from inside src/.
    from calibration import (CalibrationError, CalibrationPoint, HomographyCalibration, apply_homography,
                             distort_pixels, load_points, save_calibration, save_points, undistort_pixels)
    from coordinate_transform import OK as TRANSFORM_OK, CoordinateTransform
    from plate_marks import DetectionResult, PlateLayout, detect_marks

CHECK_OK = "OK"
CHECK_FIX = "FIX"
CHECK_BLOCK = "BLOCK"


@dataclass
class CheckSettings:
    ok_mm: float = 1.0               # worst-case drift over the work area still treated as "not moved"
    fix_mm: float = 10.0             # larger moves need the full tool (tools/recalibrate.py --click)
    min_marks: int = 10              # inlier marks needed (out of ~22) to trust the estimate
    homography_min_marks: int = 16   # full perspective model only with this many inliers
    ransac_px: float = 2.0           # a mark further than this from the common motion is ignored
    max_fit_rms_mm: float = 0.8      # residual of the common motion (detection noise), in mm
    max_check_error_mm: float = 3.0  # pick tolerance (kept for the report)
    grid_half_mm: float = 130.0      # work area used to express the drift in mm
    grid_step_mm: float = 10.0


@dataclass
class CheckReport:
    status: str
    message: str
    n_found: int = 0
    n_compared: int = 0
    n_inliers: int = 0
    model: str = ""
    median_mm: float | None = None   # drift over the work-area grid
    max_mm: float | None = None
    fit_rms_mm: float | None = None
    drift_mm: dict[str, float] = field(default_factory=dict)       # per mark (display)
    pixels: dict[str, tuple[float, float]] = field(default_factory=dict)
    outliers: list[str] = field(default_factory=list)
    new_calibration: HomographyCalibration | None = None
    new_points: list[CalibrationPoint] = field(default_factory=list)
    image_size: tuple[int, int] | None = None

    @property
    def ok(self) -> bool:
        return self.status == CHECK_OK


def _transform_project(transform: CoordinateTransform):
    def project(xy: np.ndarray) -> np.ndarray:
        out = [transform.robot_to_pixel(float(x), float(y)) for x, y in np.asarray(xy).reshape(-1, 2)]
        return np.array([o if o is not None else (np.nan, np.nan) for o in out], np.float64)
    return project


def check_mapping(frame: np.ndarray, transform: CoordinateTransform, reference: list[CalibrationPoint],
                  settings: CheckSettings | None = None, layout: PlateLayout | None = None) -> CheckReport:
    """Compare the marks in ``frame`` with their positions at calibration time."""
    settings = settings or CheckSettings()
    size = (int(frame.shape[1]), int(frame.shape[0]))
    if transform.status(size) != TRANSFORM_OK:
        return CheckReport(CHECK_BLOCK, transform.message(size), image_size=size)
    cal = transform.calibration
    intr = transform.intrinsics if cal.undistorted else None
    ref = {p.name: p for p in reference if not p.elevated}
    if not ref:
        return CheckReport(CHECK_BLOCK, "no reference marks in calibration/points.json", image_size=size)
    result: DetectionResult = detect_marks(frame, _transform_project(transform), layout)
    found = {m.mark.name: m for m in result.marks}
    names = [n for n in found if n in ref]
    report = CheckReport(CHECK_BLOCK, "", len(result.marks), len(names),
                         pixels={n: (m.u, m.v) for n, m in found.items()}, image_size=size)
    for n in names:                                   # per-mark drift, only for the display
        a = transform.try_pixel_to_robot(found[n].u, found[n].v, size)
        b = transform.try_pixel_to_robot(ref[n].u, ref[n].v, size)
        if a is not None and b is not None:
            report.drift_mm[n] = float(np.hypot(a[0] - b[0], a[1] - b[1]))
    if len(names) < settings.min_marks:
        report.message = (f"only {len(names)} marks visible (need {settings.min_marks}): clear the plate, "
                          "park the robot, check the lighting - then press K again")
        return report

    old_uv = undistort_pixels([(ref[n].u, ref[n].v) for n in names], intr)
    new_uv = undistort_pixels([(found[n].u, found[n].v) for n in names], intr)
    a, mask = cv2.estimateAffinePartial2D(old_uv, new_uv, method=cv2.RANSAC,
                                          ransacReprojThreshold=settings.ransac_px, maxIters=4000)
    if a is None:
        report.message = "could not estimate the camera motion from the marks"
        return report
    inl = mask.ravel().astype(bool)
    report.n_inliers = int(inl.sum())
    report.outliers = [n for n, keep in zip(names, inl) if not keep]
    if report.n_inliers < settings.min_marks:
        report.message = (f"only {report.n_inliers} consistent marks (need {settings.min_marks}): "
                          "clear the plate and press K again")
        return report
    a, _ = cv2.estimateAffinePartial2D(old_uv[inl], new_uv[inl], method=cv2.LMEDS)
    g = np.vstack([a, [0.0, 0.0, 1.0]])
    report.model = "similarity"
    if report.n_inliers >= settings.homography_min_marks:
        hg, _ = cv2.findHomography(old_uv[inl], new_uv[inl], 0)
        if hg is not None:
            err_s = np.hypot(*(apply_homography(g, old_uv[inl]) - new_uv[inl]).T)
            err_h = np.hypot(*(apply_homography(hg, old_uv[inl]) - new_uv[inl]).T)
            if np.sqrt(np.mean(err_h ** 2)) < 0.7 * np.sqrt(np.mean(err_s ** 2)):
                g, report.model = hg, "homography"
    h_old = cal.homography
    h_new = h_old @ np.linalg.inv(g)
    # Residual after correction: each inlier mark must map back to where it was (mm).
    resid = np.hypot(*(apply_homography(h_new, new_uv[inl]) - apply_homography(h_old, old_uv[inl])).T)
    report.fit_rms_mm = float(np.sqrt(np.mean(resid ** 2)))
    # Drift over the work area if nothing was corrected.
    r, st = settings.grid_half_mm, settings.grid_step_mm
    grid = np.array([(x, y) for x in np.arange(-r, r + 1e-9, st) for y in np.arange(-r, r + 1e-9, st)])
    moved = apply_homography(h_old, apply_homography(g, apply_homography(np.linalg.inv(h_old), grid)))
    drift = np.hypot(*(moved - grid).T)
    report.median_mm, report.max_mm = float(np.median(drift)), float(drift.max())
    summary = (f"{report.n_inliers}/{len(names)} marks, drift median {report.median_mm:.2f} mm, "
               f"max {report.max_mm:.2f} mm, fit {report.fit_rms_mm:.2f} mm, {report.model}")
    if report.max_mm <= settings.ok_mm:
        report.status = CHECK_OK
        report.message = "mapping OK: " + summary
        return report
    if report.max_mm > settings.fix_mm:
        report.message = f"camera moved too much ({summary}): run python tools/recalibrate.py --click"
        return report
    if report.fit_rms_mm > settings.max_fit_rms_mm:
        report.message = (f"camera moved but the marks disagree ({summary}): clear the plate and press K, "
                          "or run tools/recalibrate.py")
        return report
    note = (f"{cal.plane_note} | drift-corrected {datetime.now().isoformat(timespec='seconds')} "
            f"(was {report.max_mm:.1f} mm, {report.n_inliers} marks, fit {report.fit_rms_mm:.2f} mm)")
    report.new_calibration = HomographyCalibration(
        h_new, size, cal.undistorted, cal.intrinsics_file, note, datetime.now().isoformat(timespec="seconds"),
        cal.n_fit, cal.n_check, cal.n_inliers, cal.fit_rms_mm, cal.fit_max_mm, cal.check_rms_mm,
        cal.check_max_mm, list(cal.residuals), camera_center_mm=cal.camera_center_mm,
        camera_center_source=cal.camera_center_source, camera_center_rms_mm=cal.camera_center_rms_mm,
        n_height=cal.n_height)
    # New reference = every original mark moved by the camera motion (hidden ones included).
    for p in reference:
        if p.elevated:
            report.new_points.append(p)
            continue
        u, v = distort_pixels(apply_homography(g, undistort_pixels([(p.u, p.v)], intr)), intr)[0]
        report.new_points.append(CalibrationPoint(p.name, float(u), float(v), p.x_mm, p.y_mm, p.role, p.z_mm))
    report.status = CHECK_FIX
    report.message = f"camera moved ({summary}) - press Y to apply the correction"
    return report


def apply_fix(report: CheckReport, calibration_path: str | Path, points_path: str | Path,
              frame: np.ndarray | None = None, history_dir: str | Path | None = None) -> Path:
    """Save the re-fitted calibration (old files copied to calibration/history/<time>_check/)."""
    if report.status != CHECK_FIX or report.new_calibration is None:
        raise CalibrationError("nothing to apply: the check did not produce a fix")
    calibration_path, points_path = Path(calibration_path), Path(points_path)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    history = Path(history_dir) if history_dir else calibration_path.parent / "history"
    backup = history / f"{stamp}_check"
    backup.mkdir(parents=True, exist_ok=True)
    for f in (calibration_path, points_path):
        if f.is_file():
            shutil.copy2(f, backup / f.name)
    extra: dict[str, Any] = {"source": "src/calib_check.py (start-up / K check, drift correction)",
                             "drift_median_mm": report.median_mm, "drift_max_mm": report.max_mm}
    if frame is not None:
        frame_path = calibration_path.parent / f"frame_{stamp}.png"
        try:
            import cv2
            ok, buf = cv2.imencode(".png", frame)
            if ok:
                frame_path.write_bytes(buf.tobytes())
                extra["frame"] = str(frame_path)
        except ImportError:
            pass
    save_points(points_path, report.new_points, report.image_size, extra)
    save_calibration(calibration_path, report.new_calibration)
    return backup


def load_reference(points_path: str | Path) -> list[CalibrationPoint]:
    path = Path(points_path)
    if not path.is_file():
        return []
    points, _ = load_points(path)
    return points
