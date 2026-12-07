"""Unit tests for fixed class mapping and empty inference results."""

import unittest

import numpy as np

from src.detector import CLASS_NAMES, ProductDetector


class EmptyResult:
    xyxy = np.empty((0, 4), dtype=float)
    confidence = np.empty((0,), dtype=float)
    class_id = np.empty((0,), dtype=int)
    mask = np.empty((0, 16, 16), dtype=bool)


class DetectorTests(unittest.TestCase):
    def test_fixed_class_mapping(self):
        self.assertEqual(CLASS_NAMES, {0: "circle", 1: "square", 2: "triangle"})

    def test_empty_predictions_return_empty_list(self):
        detector = ProductDetector("unused.pth")
        detector._model = type("FakeModel", (), {"predict": lambda self, image, threshold: EmptyResult()})()
        result = detector.predict(np.zeros((20, 30, 3), dtype=np.uint8))
        self.assertEqual(result, [])


if __name__ == "__main__":
    unittest.main()
