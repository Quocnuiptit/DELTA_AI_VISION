"""Unit tests for class-aware same-frame NMS."""

import unittest

import numpy as np

from src.mask_nms import mask_nms


def detection(class_id, confidence, bbox, mask=None):
    return {"class_id": class_id, "confidence": confidence, "bbox": bbox, "mask": mask}


class MaskNMSTests(unittest.TestCase):
    def test_higher_confidence_duplicate_is_kept(self):
        first = detection(0, 0.95, [0, 0, 20, 20])
        duplicate = detection(0, 0.75, [1, 1, 19, 19])
        self.assertEqual(mask_nms([duplicate, first]), [first])

    def test_different_classes_are_not_suppressed(self):
        circle = detection(0, 0.8, [0, 0, 20, 20])
        square = detection(1, 0.9, [0, 0, 20, 20])
        self.assertEqual(len(mask_nms([circle, square])), 2)

    def test_masks_drive_overlap_decision(self):
        a = np.zeros((30, 50), dtype=np.uint8)
        b = np.zeros_like(a)
        a[5:15, 5:15] = 1
        b[5:15, 30:40] = 1
        first = detection(0, 0.9, [0, 0, 40, 20], a)
        second = detection(0, 0.8, [0, 0, 40, 20], b)
        self.assertEqual(len(mask_nms([first, second])), 2)

    def test_empty_detections(self):
        self.assertEqual(mask_nms([]), [])

    def test_invalid_threshold(self):
        with self.assertRaises(ValueError):
            mask_nms([], 1.1)


if __name__ == "__main__":
    unittest.main()
