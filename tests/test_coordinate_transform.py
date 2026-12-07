"""Task 4 tests: pixel -> robot transform refuses to work without a valid calibration."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.calibration import (CHECK, CalibrationError, CameraIntrinsics, fit_homography,
                             save_calibration, save_intrinsics)
from src.coordinate_transform import (INVALID, OK, SIZE_MISMATCH, UNCALIBRATED, CoordinateTransform)
from tests.test_calibration import CHECKS, DIST, GRID, H_TRUE_MM_TO_PX, K, SIZE, synthetic_points
from src.calibration import apply_homography, distort_pixels


class CoordinateTransformTests(unittest.TestCase):
    def setUp(self):
        self.intr = CameraIntrinsics(K, DIST, SIZE)
        pts = synthetic_points(GRID, intrinsics=self.intr) + synthetic_points(CHECKS, CHECK, intrinsics=self.intr)
        self.cal = fit_homography(pts, SIZE, self.intr)

    def test_missing_file_is_uncalibrated_and_gives_no_coordinates(self):
        tr = CoordinateTransform.from_files("does/not/exist.json")
        self.assertEqual(tr.status(), UNCALIBRATED)
        self.assertIsNone(tr.try_pixel_to_robot(960, 540, SIZE))
        with self.assertRaises(CalibrationError):
            tr.pixel_to_robot(960, 540, SIZE)

    def test_raw_pixel_maps_to_known_mm(self):
        tr = CoordinateTransform(self.cal, self.intr)
        uv = distort_pixels(apply_homography(H_TRUE_MM_TO_PX, [(10.0, -5.0)]), self.intr)[0]
        x, y = tr.pixel_to_robot(uv[0], uv[1], SIZE)
        self.assertAlmostEqual(x, 10.0, places=2)
        self.assertAlmostEqual(y, -5.0, places=2)
        back = tr.robot_to_pixel(10.0, -5.0)
        np.testing.assert_allclose(back, uv, atol=0.05)

    def test_frame_size_mismatch_is_refused(self):
        tr = CoordinateTransform(self.cal, self.intr)
        self.assertEqual(tr.status((1280, 720)), SIZE_MISMATCH)
        self.assertIsNone(tr.try_pixel_to_robot(100, 100, (1280, 720)))
        self.assertEqual(tr.status(SIZE), OK)

    def test_undistorted_calibration_without_intrinsics_is_invalid(self):
        tr = CoordinateTransform(self.cal, None)
        self.assertEqual(tr.status(), INVALID)
        self.assertIsNone(tr.try_pixel_to_robot(960, 540))

    def test_from_files_and_grid_overlay(self):
        with tempfile.TemporaryDirectory() as tmp:
            ipath, hpath = Path(tmp) / "i.json", Path(tmp) / "h.json"
            save_intrinsics(ipath, self.intr)
            self.cal.intrinsics_file = str(ipath)
            save_calibration(hpath, self.cal)
            tr = CoordinateTransform.from_files(hpath)
            self.assertEqual(tr.status(SIZE), OK, tr.message(SIZE))
            lines = tr.grid_polylines((-60, 60), (-40, 80), 20)
        self.assertEqual(len(lines), 7 + 7)
        self.assertTrue(all(len(ln) >= 2 for ln in lines))

    def test_broken_file_is_invalid_not_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            hpath = Path(tmp) / "h.json"
            hpath.write_text("{not json", encoding="utf-8")
            tr = CoordinateTransform.from_files(hpath)
        self.assertEqual(tr.status(), INVALID)


if __name__ == "__main__":
    unittest.main()
