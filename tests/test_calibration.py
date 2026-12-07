"""Task 4 tests with SYNTHETIC geometry only (known ground-truth homography/camera).

No real calibration points or robot coordinates are created here.
"""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.calibration import (
    CHECK, FIT, CalibrationError, CalibrationPoint, CameraIntrinsics, apply_homography,
    calibrate_intrinsics, chessboard_object_points, distort_pixels, evaluate_points, fit_homography,
    load_calibration, load_intrinsics, load_points, save_calibration, save_intrinsics, save_points,
    undistort_pixels,
)

SIZE = (1920, 1080)
# Synthetic ground truth: robot mm -> undistorted pixel (tilted camera = perspective terms).
H_TRUE_MM_TO_PX = np.array([[4.0, 0.3, 700.0], [0.2, 3.6, 120.0], [0.0004, 0.0002, 1.0]])
K = np.array([[1400.0, 0.0, 960.0], [0.0, 1400.0, 540.0], [0.0, 0.0, 1.0]])
DIST = np.array([[-0.25, 0.08, 0.0005, -0.0004, 0.0]])


def synthetic_points(xy_list, role=FIT, intrinsics=None, noise_px=0.0, seed=0):
    rng = np.random.default_rng(seed)
    uv = apply_homography(H_TRUE_MM_TO_PX, xy_list)
    if intrinsics is not None:
        uv = distort_pixels(uv, intrinsics)              # What the real lens would show.
    uv = uv + rng.normal(0, noise_px, uv.shape) if noise_px else uv
    return [CalibrationPoint(f"{role[0]}{i}", float(u), float(v), float(x), float(y), role)
            for i, ((u, v), (x, y)) in enumerate(zip(uv, xy_list))]


GRID = [(x, y) for x in (-60, 0, 60) for y in (-40, 20, 80)]          # 9 fit points (mm)
CHECKS = [(-30, -10), (30, 50), (45, -25)]


class HomographyTests(unittest.TestCase):
    def test_exact_points_recover_mapping(self):
        pts = synthetic_points(GRID) + synthetic_points(CHECKS, CHECK)
        cal = fit_homography(pts, SIZE)
        self.assertLess(cal.fit_max_mm, 1e-4)
        self.assertLess(cal.check_max_mm, 1e-4)
        uv = apply_homography(H_TRUE_MM_TO_PX, [(12.5, 33.0)])
        np.testing.assert_allclose(cal.apply(uv)[0], (12.5, 33.0), atol=1e-6)
        self.assertEqual((cal.n_fit, cal.n_check), (9, 3))

    def test_noise_gives_small_reported_check_error(self):
        pts = synthetic_points(GRID, noise_px=0.5, seed=1) + synthetic_points(CHECKS, CHECK, noise_px=0.5, seed=2)
        cal = fit_homography(pts, SIZE)
        self.assertLess(cal.check_max_mm, 1.0)    # ~0.25 mm/px scale -> sub-mm.
        self.assertGreater(cal.check_max_mm, 0.0)

    def test_ransac_rejects_a_mistyped_point(self):
        pts = synthetic_points(GRID)
        pts[4].x_mm += 25.0                        # User typed a wrong X.
        cal = fit_homography(pts, SIZE, ransac_threshold_mm=3.0)
        bad = [r for r in cal.residuals if not r.inlier]
        self.assertEqual([r.name for r in bad], [pts[4].name])
        self.assertLess(cal.fit_max_mm, 1e-4)

    def test_lens_distortion_is_removed_with_intrinsics(self):
        intr = CameraIntrinsics(K, DIST, SIZE)
        pts = synthetic_points(GRID, intrinsics=intr) + synthetic_points(CHECKS, CHECK, intrinsics=intr)
        with_intr = fit_homography(pts, SIZE, intr, ransac_threshold_mm=None)
        without = fit_homography(pts, SIZE, None, ransac_threshold_mm=None)
        self.assertLess(with_intr.check_max_mm, 1e-3)
        self.assertGreater(without.check_max_mm, 10 * max(with_intr.check_max_mm, 1e-3))

    def test_undistort_and_distort_are_inverse(self):
        intr = CameraIntrinsics(K, DIST, SIZE)
        uv = np.array([[100.0, 80.0], [960.0, 540.0], [1800.0, 1000.0]])
        np.testing.assert_allclose(distort_pixels(undistort_pixels(uv, intr), intr), uv, atol=1e-3)

    def test_too_few_or_collinear_points_are_rejected(self):
        with self.assertRaises(CalibrationError):
            fit_homography(synthetic_points(GRID[:3]), SIZE)
        line = [(x, 2 * x) for x in range(0, 60, 10)]
        with self.assertRaises(CalibrationError):
            fit_homography(synthetic_points(line), SIZE)

    def test_check_points_never_influence_the_fit(self):
        good = synthetic_points(GRID)
        bad_check = synthetic_points(CHECKS, CHECK)
        bad_check[0].x_mm += 20.0
        cal = fit_homography(good + bad_check, SIZE)
        self.assertLess(cal.fit_max_mm, 1e-4)
        self.assertAlmostEqual(cal.check_max_mm, 20.0, places=3)

    def test_validation_needs_tolerance_and_check_points(self):
        cal = fit_homography(synthetic_points(GRID), SIZE)
        self.assertFalse(cal.validated(2.0)[0])                 # No check points.
        cal = fit_homography(synthetic_points(GRID) + synthetic_points(CHECKS, CHECK), SIZE)
        self.assertFalse(cal.validated(None)[0])                # No tolerance.
        self.assertTrue(cal.validated(2.0)[0])

    def test_intrinsics_size_mismatch_rejected(self):
        intr = CameraIntrinsics(K, DIST, (1280, 720))
        with self.assertRaises(CalibrationError):
            fit_homography(synthetic_points(GRID), SIZE, intr)

    def test_files_roundtrip(self):
        intr = CameraIntrinsics(K, DIST, SIZE, 0.3, 15, "now")
        pts = synthetic_points(GRID, intrinsics=intr) + synthetic_points(CHECKS, CHECK, intrinsics=intr)
        cal = fit_homography(pts, SIZE, intr, "calibration/camera_intrinsics.json")
        with tempfile.TemporaryDirectory() as tmp:
            save_points(Path(tmp) / "p.json", pts, SIZE)
            loaded_pts, meta = load_points(Path(tmp) / "p.json")
            self.assertEqual(meta["image_size"], list(SIZE))
            self.assertEqual([p.name for p in loaded_pts], [p.name for p in pts])
            save_intrinsics(Path(tmp) / "i.json", intr)
            save_calibration(Path(tmp) / "h.json", cal)
            cal2 = load_calibration(Path(tmp) / "h.json")
            intr2 = load_intrinsics(Path(tmp) / "i.json")
        np.testing.assert_allclose(cal2.homography, cal.homography)
        self.assertEqual(cal2.check_max_mm, cal.check_max_mm)
        res = evaluate_points(cal2, pts, intr2)
        self.assertLess(max(r.error_mm for r in res), 1e-3)


class IntrinsicsTests(unittest.TestCase):
    def test_chessboard_calibration_recovers_camera(self):
        cols, rows, sq = 9, 6, 25.0
        board = chessboard_object_points(cols, rows, sq)
        rng = np.random.default_rng(3)
        views = []
        for i in range(12):
            rvec = rng.uniform(-0.35, 0.35, 3)
            tvec = np.array([rng.uniform(-150, 30), rng.uniform(-100, 0), rng.uniform(450, 700)])
            img, _ = cv2.projectPoints(board, rvec, tvec, K, DIST)
            views.append(img.astype(np.float32))
        intr = calibrate_intrinsics(views, cols, rows, sq, SIZE)
        self.assertLess(intr.rms_reprojection_px, 0.05)
        np.testing.assert_allclose(intr.camera_matrix[0, 0], K[0, 0], rtol=0.02)
        np.testing.assert_allclose(intr.camera_matrix[:2, 2], K[:2, 2], atol=15)


if __name__ == "__main__":
    unittest.main()
