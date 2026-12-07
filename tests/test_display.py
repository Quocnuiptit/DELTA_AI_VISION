"""Display helper tests: the shown picture keeps the camera aspect ratio (no GUI opened)."""

import unittest

import numpy as np

from src.display import fit_size, letterbox


class DisplayTests(unittest.TestCase):
    def test_window_fits_screen_with_camera_aspect(self):
        for area in [(1920, 1032), (1536, 816), (1280, 680), (2560, 1400)]:
            w, h = fit_size((1920, 1080), area)
            self.assertLessEqual(w, area[0])
            self.assertLessEqual(h + 40, area[1])
            self.assertAlmostEqual(w / h, 1920 / 1080, delta=0.01)
        self.assertEqual(fit_size((1920, 1080), (3840, 2100)), (1920, 1080))   # never upscaled

    def test_letterbox_keeps_whole_frame_and_aspect(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[:, :10] = 255                                    # left edge marker
        frame[:, -10:] = 200                                   # right edge marker
        out = letterbox(frame, (1000, 800))                    # taller window than 16:9
        self.assertEqual(out.shape, (800, 1000, 3))
        rows = np.where(out.any(axis=(1, 2)))[0]
        self.assertAlmostEqual(1000 / (rows[-1] - rows[0] + 1), 16 / 9, delta=0.02)
        self.assertGreater(out[400, 2].max(), 100)             # left edge still visible
        self.assertGreater(out[400, -3].max(), 100)            # right edge still visible

    def test_same_size_is_untouched(self):
        frame = np.ones((1080, 1920, 3), np.uint8)
        self.assertIs(letterbox(frame, (1920, 1080)), frame)


if __name__ == "__main__":
    unittest.main()
