"""Automatic plate-mark detection on SYNTHETIC images (tilted camera + barrel lens).

The mark layout (axes + squares 60/70/130 mm) mirrors the user's drawing; the camera,
lens and pixels are invented test fixtures.
"""

import unittest

import cv2
import numpy as np

from src.calibration import CHECK, CameraIntrinsics, distort_pixels, estimate_radial_distortion, fit_homography
from src.coordinate_transform import CoordinateTransform
from src.plate_marks import PlateLayout, bootstrap_homography, detect_marks, homography_projector
from tests.test_height_model import SIZE, project

LENS = CameraIntrinsics([[1000.0, 0, 959.5], [0, 1000.0, 539.5], [0, 0, 1]], [-0.15, 0.06, 0, 0, 0], SIZE)


def to_image(xy, lens=LENS):
    uv = np.array([project(x, y) for x, y in np.asarray(xy).reshape(-1, 2)])
    return distort_pixels(uv, lens) if lens is not None else uv


def render(layout=PlateLayout(), lens=LENS, seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((SIZE[1], SIZE[0], 3), (200, 196, 192), np.uint8)
    for line in layout.lines():
        pts = to_image(line.points(np.linspace(line.lo, line.hi, 200)), lens)
        cv2.polylines(img, [np.round(pts * 4).astype(np.int32)], False, (70, 215, 225), 5, cv2.LINE_AA, shift=2)
    # A handwritten label right next to the S130++ corner (the real photo has one).
    c = to_image([(142, 142)], lens)[0]
    cv2.putText(img, "9", (int(c[0]) - 12, int(c[1]) + 14), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (70, 215, 225), 4)
    img = cv2.GaussianBlur(img, (0, 0), 1.0)
    noise = rng.normal(0, 3, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def axis_end_clicks(layout, lens=LENS, jitter=0.0, seed=1):
    r = layout.half_extent
    clicks = to_image([(r, 0), (0, r), (-r, 0), (0, -r)], lens)
    return clicks + np.random.default_rng(seed).normal(0, jitter, clicks.shape)


class PlateMarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layout = PlateLayout()
        cls.image = render(cls.layout)

    def test_every_visible_crossing_is_found_precisely_from_rough_clicks(self):
        guess = homography_projector(bootstrap_homography(axis_end_clicks(self.layout, jitter=10.0),
                                                          self.layout))
        res = detect_marks(self.image, guess, self.layout)
        visible = [m for m in self.layout.points()
                   if np.all((to_image([(m.x_mm, m.y_mm)])[0] > 15) & (to_image([(m.x_mm, m.y_mm)])[0] < np.array(SIZE) - 15))]
        self.assertEqual({m.mark.name for m in res.marks}, {m.name for m in visible}, res.skipped)
        errs = [np.hypot(*(np.array([m.u, m.v]) - to_image([(m.mark.x_mm, m.mark.y_mm)])[0])) for m in res.marks]
        self.assertLess(max(errs), 0.8)                       # sub-pixel, label "9" ignored
        roles = {m.mark.name: m.mark.role for m in res.marks}
        self.assertEqual(roles["S70++"], CHECK)
        self.assertEqual(roles["S60++"], roles["O"])

    def test_lens_estimate_makes_mm_accurate(self):
        guess = homography_projector(bootstrap_homography(axis_end_clicks(self.layout, jitter=5.0), self.layout))
        pts = detect_marks(self.image, guess, self.layout).points()
        plain = fit_homography(pts, SIZE, ransac_threshold_mm=None)
        lens, before, after = estimate_radial_distortion(pts, SIZE)
        cal = fit_homography(pts, SIZE, lens, "lens.json", ransac_threshold_mm=None)
        self.assertLess(after, before)
        self.assertLess(cal.check_max_mm, 0.4)
        self.assertLess(cal.check_max_mm, plain.check_max_mm)
        tr = CoordinateTransform(cal, lens)
        for x, y in [(30.0, -95.0), (-110.0, 20.0), (100.0, 100.0)]:
            u, v = to_image([(x, y)])[0]
            self.assertLess(np.hypot(*np.subtract(tr.pixel_to_robot(u, v, SIZE), (x, y))), 0.5)

    def test_previous_calibration_is_a_good_enough_first_guess_after_a_small_bump(self):
        guess_pts = detect_marks(self.image, homography_projector(
            bootstrap_homography(axis_end_clicks(self.layout), self.layout)), self.layout)
        old_h = guess_pts.homography_mm_to_px
        shifted = np.float32([[1, 0, 14], [0, 1, -9]])                # camera bumped: image moved
        bumped = cv2.warpAffine(self.image, shifted, SIZE, borderValue=(200, 196, 192))
        res = detect_marks(bumped, homography_projector(old_h), self.layout)
        found = {m.mark.name: (m.u, m.v) for m in res.marks}
        before = {m.mark.name: (m.u, m.v) for m in guess_pts.marks}
        common = set(found) & set(before)
        self.assertGreater(len(common), 18)
        for name in common:
            np.testing.assert_allclose(np.subtract(found[name], before[name]), (14, -9), atol=0.8)

    def test_degenerate_bootstrap_is_rejected(self):
        with self.assertRaises(ValueError):
            bootstrap_homography([(0, 0), (0, 0), (0, 0), (0, 0)])


if __name__ == "__main__":
    unittest.main()
