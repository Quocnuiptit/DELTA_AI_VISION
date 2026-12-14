"""YoloDetector adapter: same detection dicts as ProductDetector, BGR input to Ultralytics,
masks/boxes in source pixels. Uses a fake model (no ultralytics, no weights needed)."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.models import DEFAULT_MODEL, MODEL_CHOICES, create_detector, default_checkpoint
from src.yolo_detector import YoloDetector


class _Boxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy, self.conf, self.cls = np.asarray(xyxy, float), np.asarray(conf, float), np.asarray(cls, float)

    def __len__(self):
        return len(self.conf)


class _Masks:
    def __init__(self, data):
        self.data = data


class _Result:
    def __init__(self, boxes, masks):
        self.boxes, self.masks = boxes, masks


class FakeYolo:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def predict(self, image, **kwargs):
        self.calls.append((image, kwargs))
        return [self.result]


def _detector(result) -> tuple[YoloDetector, FakeYolo]:
    det = YoloDetector("unused.pt", confidence_threshold=0.35)
    det._model = FakeYolo(result)
    return det, det._model


class YoloDetectorTests(unittest.TestCase):
    def test_empty_result(self):
        det, _ = _detector(_Result(_Boxes(np.empty((0, 4)), [], []), None))
        self.assertEqual(det.predict(np.zeros((20, 30, 3), np.uint8)), [])

    def test_detection_dict_and_bgr_input(self):
        h, w = 40, 60
        mask = np.zeros((1, h, w), np.uint8)
        mask[0, 10:20, 5:15] = 1
        det, fake = _detector(_Result(_Boxes([[5, 10, 15, 20]], [0.8], [2]), _Masks(mask)))
        rgb = np.zeros((h, w, 3), np.uint8)
        rgb[..., 0] = 255                                   # pure red in RGB
        out = det.predict(rgb)
        image, kwargs = fake.calls[0]
        self.assertEqual(image[0, 0].tolist(), [0, 0, 255])  # Ultralytics got BGR
        self.assertTrue(kwargs["retina_masks"])
        self.assertEqual(kwargs["conf"], 0.35)
        self.assertEqual(kwargs["imgsz"], 384)
        self.assertEqual(len(out), 1)
        d = out[0]
        self.assertEqual((d["class_id"], d["class_name"]), (2, "triangle"))
        self.assertAlmostEqual(d["confidence"], 0.8)
        self.assertEqual(d["bbox"], [5.0, 10.0, 15.0, 20.0])
        self.assertEqual(d["mask"].dtype, bool)
        self.assertEqual(int(d["mask"].sum()), 100)

    def test_boxes_clipped_and_bad_entries_dropped(self):
        det, _ = _detector(_Result(_Boxes([[-5, -5, 100, 100], [1, 1, 5, 5], [3, 3, 3, 9]],
                                          [0.9, 0.9, 0.9], [0, 7, 1]), None))
        out = det.predict(np.zeros((40, 60, 3), np.uint8))
        self.assertEqual(len(out), 1)                      # class 7 unknown, zero-width box dropped
        self.assertEqual(out[0]["bbox"], [0.0, 0.0, 60.0, 40.0])
        self.assertIsNone(out[0]["mask"])

    def test_float_masks_thresholded(self):
        mask = np.full((1, 10, 10), 0.2, np.float32)
        mask[0, :5] = 0.9
        det, _ = _detector(_Result(_Boxes([[0, 0, 10, 10]], [0.6], [1]), _Masks(mask)))
        self.assertEqual(int(det.predict(np.zeros((10, 10, 3), np.uint8))[0]["mask"].sum()), 50)

    def test_not_loaded_and_rfdetr_file_refused(self):
        with self.assertRaises(RuntimeError):
            YoloDetector("x.pt").predict(np.zeros((4, 4, 3), np.uint8))
        with self.assertRaises(FileNotFoundError):
            YoloDetector("missing_model.pt").load()
        with tempfile.TemporaryDirectory() as tmp:
            pth = Path(tmp) / "checkpoint_best_ema.pth"
            pth.write_bytes(b"x")
            with self.assertRaises(ValueError):             # RF-DETR file given to the YOLO adapter
                YoloDetector(pth).load()


class ModelChoiceTests(unittest.TestCase):
    def test_yolo_is_default(self):
        self.assertEqual(DEFAULT_MODEL, "yolo")
        self.assertEqual(set(MODEL_CHOICES), {"yolo", "rfdetr"})
        root = Path("/repo")
        self.assertEqual(default_checkpoint("yolo", root), root / "weights" / "yolo11s_seg_v7.pt")
        self.assertEqual(default_checkpoint("rfdetr", root), root / "weights" / "checkpoint_best_ema.pth")

    def test_factory(self):
        self.assertIsInstance(create_detector("yolo", "a.pt", 0.4), YoloDetector)
        from src.detector import ProductDetector
        self.assertIsInstance(create_detector("rfdetr", "a.pth", 0.4), ProductDetector)
        with self.assertRaises(ValueError):
            create_detector("other", "a.pt", 0.4)


if __name__ == "__main__":
    unittest.main()
