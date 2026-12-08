"""Start-up mapping check (drift of the plate marks) on SYNTHETIC images."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.calib_check import CHECK_BLOCK, CHECK_FIX, CHECK_OK, CheckSettings, apply_fix, check_mapping, load_reference
from src.calibration import fit_homography, load_calibration, save_calibration, save_points
from src.coordinate_transform import CoordinateTransform
from src.plate_marks import PlateLayout, bootstrap_homography, detect_marks, homography_projector
from tests.test_plate_marks import LENS, SIZE, axis_end_clicks, render, to_image


def shifted(image, dx, dy):
    return cv2.warpAffine(image, np.float32([[1, 0, dx], [0, 1, dy]]), SIZE, borderValue=(200, 196, 192))


class CalibrationCheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layout = PlateLayout()
        cls.image = render(cls.layout)
        guess = homography_projector(bootstrap_homography(axis_end_clicks(cls.layout), cls.layout))
        cls.reference = detect_marks(cls.image, guess, cls.layout).points()
        cls.cal = fit_homography(cls.reference, SIZE, LENS, "lens.json", 3.0)
        cls.transform = CoordinateTransform(cls.cal, LENS)

    def test_unchanged_camera_is_ok(self):
        r = check_mapping(self.image, self.transform, self.reference)
        self.assertEqual(r.status, CHECK_OK, r.message)
        self.assertLess(r.max_mm, 0.3)
        self.assertGreaterEqual(r.n_compared, 18)

    def test_small_bump_proposes_a_good_refit(self):
        bumped = shifted(self.image, 10, -6)
        r = check_mapping(bumped, self.transform, self.reference)
        self.assertEqual(r.status, CHECK_FIX, r.message)
        self.assertGreater(r.median_mm, 1.0)
        with tempfile.TemporaryDirectory() as tmp:
            cal_path, pts_path = Path(tmp) / "homography.json", Path(tmp) / "points.json"
            save_calibration(cal_path, self.cal)
            save_points(pts_path, self.reference, SIZE)
            backup = apply_fix(r, cal_path, pts_path, bumped)
            self.assertTrue((backup / "homography.json").is_file())          # old file kept
            new = CoordinateTransform(load_calibration(cal_path), LENS)
            again = check_mapping(bumped, new, load_reference(pts_path))
        self.assertEqual(again.status, CHECK_OK, again.message)
        for x, y in [(0.0, 0.0), (100.0, -80.0), (-110.0, 95.0)]:         # bumped image -> right mm
            u, v = to_image([(x, y)])[0] + (10, -6)
            self.assertLess(np.hypot(*np.subtract(new.pixel_to_robot(u, v, SIZE), (x, y))), 0.6)

    def test_hidden_marks_block(self):
        blank = np.full_like(self.image, 200)
        r = check_mapping(blank, self.transform, self.reference)
        self.assertEqual(r.status, CHECK_BLOCK)
        self.assertIn("marks visible", r.message)

    def test_large_move_is_not_accepted_silently(self):
        r = check_mapping(shifted(self.image, 120, 90), self.transform, self.reference)
        self.assertNotEqual(r.status, CHECK_OK)
        if r.status == CHECK_FIX:          # if it was found, the refit must really be valid
            self.assertLessEqual(r.new_calibration.check_max_mm, CheckSettings().max_check_error_mm)

    def test_gate_blocks_picking(self):
        from tests.test_pick_manager import Harness, det
        h = Harness()
        h.build()
        h.mgr.calibration_gate = "calibration check failed: test"
        h.settle([det(1, 960, 540)])
        h.mgr.request_pick()
        h.step([det(1, 960, 540)])
        self.assertEqual(h.mgr.jobs, [])
        self.assertIn("calibration check failed: test", h.mgr.blocked[1])


if __name__ == "__main__":
    unittest.main()
