"""Effector exclusion area: detections inside are dropped before tracking."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.exclusion import ExclusionAreas, load_exclusion, save_exclusion
from src.tracking import ObjectTracker, TrackingConfig
from tests.test_tracking import det

SIZE = (1920, 1080)
AREA = ExclusionAreas([[[760, 150], [1010, 150], [1010, 470], [760, 470]]], SIZE)


def with_mask(d, x1, y1, x2, y2):
    m = np.zeros((SIZE[1], SIZE[0]), bool)
    m[y1:y2, x1:x2] = True
    return dict(d, mask=m)


class ExclusionTests(unittest.TestCase):
    def test_effector_dropped_product_partly_under_it_kept(self):
        effector = with_mask(det(2, 860, 370), 770, 270, 960, 460)
        product = with_mask(det(2, 1044, 393), 955, 285, 1115, 500)   # centre outside, ~4% inside
        kept, dropped = AREA.filter([effector, product], SIZE)
        self.assertEqual([d["centroid"] for d in kept], [product["centroid"]])
        self.assertEqual(len(dropped), 1)

    def test_mostly_inside_without_centre_inside_is_dropped(self):
        d = with_mask(det(1, 1000, 300), 900, 250, 1030, 350)          # centre on the edge zone
        d["centroid"] = d["pixel"] = (1015, 300)                        # just outside the polygon
        self.assertEqual(AREA.filter([d], SIZE)[1], [d])

    def test_other_frame_size_is_not_filtered(self):
        d = det(1, 860, 370)
        self.assertEqual(AREA.filter([d], (1280, 720)), ([d], []))

    def test_excluded_detection_never_locks(self):
        tracker = ObjectTracker(TrackingConfig())
        for t in range(10):
            kept, _ = AREA.filter([det(2, 860, 370)], SIZE)
            tracks = tracker.update(kept, timestamp=0.5 * t)
        self.assertEqual(tracks, [])

    def test_file_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            save_exclusion(Path(tmp) / "e.json", AREA)
            again = load_exclusion(Path(tmp) / "e.json")
            self.assertIsNone(load_exclusion(Path(tmp) / "missing.json"))
        self.assertEqual(again.polygons_px, AREA.polygons_px)
        self.assertTrue(again.contains((900, 300)))
        self.assertFalse(again.contains((1100, 300)))


if __name__ == "__main__":
    unittest.main()
