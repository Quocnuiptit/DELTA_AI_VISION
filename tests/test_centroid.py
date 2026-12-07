"""Unit tests for mask centroid and explicitly labeled bbox fallback."""

import unittest

import numpy as np

from src.centroid import compute_centroid


class CentroidTests(unittest.TestCase):
    def test_mask_moments(self):
        mask = np.zeros((20, 30), dtype=np.uint8)
        mask[4:10, 8:16] = 1
        point, method = compute_centroid(mask, [0, 0, 2, 2])
        self.assertEqual(point, (12, 6))
        self.assertEqual(method, "mask_centroid")

    def test_empty_mask_uses_labeled_bbox_fallback(self):
        point, method = compute_centroid(np.zeros((4, 4), dtype=np.uint8), [10, 20, 30, 60])
        self.assertEqual(point, (20, 40))
        self.assertEqual(method, "bbox_center")

    def test_invalid_mask_uses_bbox_fallback(self):
        point, method = compute_centroid(np.ones((2, 2, 2)), [2, 4, 8, 10])
        self.assertEqual(point, (5, 7))
        self.assertEqual(method, "bbox_center")

    def test_mask_resized_to_original_image_space(self):
        mask = np.zeros((10, 10), dtype=np.uint8)
        mask[2:4, 2:4] = 1
        point, method = compute_centroid(mask, [0, 0, 10, 10], (20, 30))
        self.assertEqual(method, "mask_centroid")
        self.assertGreater(point[0], 2)
        self.assertGreater(point[1], 2)


if __name__ == "__main__":
    unittest.main()
