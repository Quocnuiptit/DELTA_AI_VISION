"""Parallax (product height) correction tests with a SYNTHETIC tilted pinhole camera.

The marks layout mirrors the user's drawn squares (corners at +-60, +-70, +-130 mm)
only as test geometry; the camera pose and all pixels are invented test fixtures.
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.calibration import (CHECK, FIT, CalibrationError, CalibrationPoint, drop_to_plane, fit_homography,
                             lift_to_height, load_calibration, load_points, parallax_mm, save_calibration,
                             solve_camera_center)
from src.coordinate_transform import CoordinateTransform

SIZE = (1920, 1080)
K = np.array([[1350.0, 0.0, 960.0], [0.0, 1350.0, 540.0], [0.0, 0.0, 1.0]])
CAMERA = np.array([40.0, -260.0, 620.0])          # X, Y, height above the table (mm)
LOOK_AT = np.array([0.0, 10.0, 0.0])
YAW_DEG = 40.0                                     # the drawn squares look rotated in the image


def _rotation():
    f = LOOK_AT - CAMERA
    f /= np.linalg.norm(f)
    yaw = np.radians(YAW_DEG)
    hint = np.array([np.sin(yaw), np.cos(yaw), 0.0])
    r = np.cross(f, hint)
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    return np.vstack([r, d, f])


R = _rotation()


def project(x, y, z=0.0):
    pc = R @ (np.array([x, y, z], dtype=float) - CAMERA)
    assert pc[2] > 0
    return float(K[0, 0] * pc[0] / pc[2] + K[0, 2]), float(K[1, 1] * pc[1] / pc[2] + K[1, 2])


def point(name, x, y, z=0.0, role=FIT, noise=None):
    u, v = project(x, y, z)
    if noise is not None:
        u, v = u + noise[0], v + noise[1]
    return CalibrationPoint(name, u, v, x, y, role, z)


def squares(rng=None, sigma=0.0):
    def n():
        return None if rng is None else tuple(rng.normal(0, sigma, 2))
    pts = [point("O", 0, 0, noise=n())]
    for i, (sx, sy) in enumerate([(1, 1), (-1, 1), (-1, -1), (1, -1)], 1):
        pts.append(point(f"A{i}", 60 * sx, 60 * sy, noise=n()))
        pts.append(point(f"C{i}", 130 * sx, 130 * sy, noise=n()))
        pts.append(point(f"B{i}", 70 * sx, 70 * sy, role=CHECK, noise=n()))
    return pts


def height_points(z=19.0, rng=None, sigma=0.0):
    def n():
        return None if rng is None else tuple(rng.normal(0, sigma, 2))
    fit = [point(f"H{i}", 130 * sx, 130 * sy, z, noise=n())
           for i, (sx, sy) in enumerate([(1, 1), (-1, 1), (-1, -1), (1, -1)], 1)]
    check = [point("HC1", 60, -60, z, CHECK, n()), point("HC2", -70, 70, z, CHECK, n())]
    return fit + check


class HeightModelTests(unittest.TestCase):
    def test_lift_and_drop_are_inverse(self):
        xy = np.array([[100.0, -50.0], [0.0, 0.0]])
        back = lift_to_height(drop_to_plane(xy, CAMERA, 19.0), CAMERA, 19.0)
        np.testing.assert_allclose(back, xy, atol=1e-9)
        with self.assertRaises(CalibrationError):
            lift_to_height(xy, CAMERA, 700.0)                     # above the camera

    def test_table_only_calibration_shows_parallax_and_refuses_heights(self):
        pts = squares() + height_points()
        cal = fit_homography([p for p in pts if not p.elevated] + [p for p in pts if p.elevated and p.role == CHECK],
                             SIZE)
        self.assertIsNone(cal.camera_center_mm)
        self.assertLess(cal.fit_max_mm, 1e-3)                     # the table itself is exact
        raw = {r.name: r.error_mm for r in cal.residuals}
        self.assertGreater(raw["HC1"], 3.0)                       # product top is mis-placed
        tr = CoordinateTransform(cal)
        u, v = project(60, -60, 19.0)
        self.assertIsNotNone(tr.try_pixel_to_robot(u, v, SIZE))   # z=0 still works (table)
        self.assertIsNone(tr.try_pixel_to_robot(u, v, SIZE, 19.0))
        with self.assertRaises(CalibrationError):
            tr.pixel_to_robot(u, v, SIZE, 19.0)
        self.assertIn("NO height model", tr.message())

    def test_height_points_recover_camera_and_correct_product_tops(self):
        cal = fit_homography(squares() + height_points(), SIZE)
        self.assertEqual(cal.camera_center_source, "height_points")
        np.testing.assert_allclose(cal.camera_center_mm, CAMERA, atol=0.05)
        self.assertLess(cal.check_max_mm, 1e-3)                   # includes elevated check points
        tr = CoordinateTransform(cal)
        for x, y in [(25.0, -40.0), (-110.0, 95.0), (0.0, 0.0)]:
            u, v = project(x, y, 19.0)
            np.testing.assert_allclose(tr.pixel_to_robot(u, v, SIZE, 19.0), (x, y), atol=1e-3)
            np.testing.assert_allclose(tr.robot_to_pixel(x, y, 19.0), (u, v), atol=1e-3)
        self.assertGreater(parallax_mm(cal, [(130, 130)], 19.0)[0], 3.0)

    def test_realistic_click_noise_keeps_sub_mm_accuracy(self):
        rng = np.random.default_rng(7)
        cal = fit_homography(squares(rng, 0.7) + height_points(rng=rng, sigma=0.7), SIZE)
        self.assertLess(np.linalg.norm(np.subtract(cal.camera_center_mm, CAMERA)), 40.0)
        tr = CoordinateTransform(cal)
        errs = []
        for x in range(-120, 121, 40):
            for y in range(-120, 121, 40):
                u, v = project(x, y, 19.0)
                errs.append(np.hypot(*np.subtract(tr.pixel_to_robot(u, v, SIZE, 19.0), (x, y))))
        self.assertLess(max(errs), 1.0)

    def test_hand_measured_camera_position(self):
        cal = fit_homography(squares(), SIZE, camera_center_mm=CAMERA + [5, -5, 10])
        self.assertEqual(cal.camera_center_source, "measured")
        u, v = project(100, 100, 19.0)
        x, y = CoordinateTransform(cal).pixel_to_robot(u, v, SIZE, 19.0)
        self.assertLess(np.hypot(x - 100, y - 100), 0.6)          # tape error 1-2 cm -> sub-mm

    def test_degenerate_or_wrong_height_points_are_rejected(self):
        g = [[10.0, 10.0]]
        with self.assertRaises(CalibrationError):
            solve_camera_center(g, [[9.0, 9.0]], [19.0])          # one point is not enough
        with self.assertRaises(CalibrationError):
            # Parallax pointing TOWARDS the camera: impossible for a real point above the table.
            solve_camera_center([[100.0, 100.0], [-100.0, 100.0]], [[110.0, 110.0], [-110.0, 110.0]],
                                [19.0, 19.0])
        with self.assertRaises(CalibrationError):
            CalibrationPoint("neg", 1, 1, 0, 0, FIT, -5.0)

    def test_files_roundtrip_and_old_files_still_load(self):
        cal = fit_homography(squares() + height_points(), SIZE)
        with tempfile.TemporaryDirectory() as tmp:
            save_calibration(Path(tmp) / "h.json", cal)
            cal2 = load_calibration(Path(tmp) / "h.json")
            old = json.loads((Path(tmp) / "h.json").read_text(encoding="utf-8"))
            for key in ("camera_center_mm", "camera_center_source", "camera_center_rms_mm", "n_height"):
                old.pop(key)
            for r in old["residuals"]:
                r.pop("z_mm")
            (Path(tmp) / "old.json").write_text(json.dumps(old), encoding="utf-8")
            cal_old = load_calibration(Path(tmp) / "old.json")
            (Path(tmp) / "p.json").write_text(json.dumps({"image_size": list(SIZE), "points": [
                {"name": "a", "u": 1, "v": 2, "x_mm": 3, "y_mm": 4, "role": "fit"}]}), encoding="utf-8")
            pts, _ = load_points(Path(tmp) / "p.json")
        np.testing.assert_allclose(cal2.camera_center_mm, cal.camera_center_mm)
        self.assertEqual(cal2.n_height, 4)
        self.assertIsNone(cal_old.camera_center_mm)
        self.assertEqual(pts[0].z_mm, 0.0)


if __name__ == "__main__":
    unittest.main()
