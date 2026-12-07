"""Camera / inference threads with a FAKE camera (no webcam, no model)."""

import threading
import time
import unittest

import numpy as np

from src.frame_pipeline import InferenceWorker, LatestFrameGrabber


class FakeCamera:
    """~200 fps camera whose frames carry their number in pixel [0, 0]."""

    def __init__(self, fail_after=None):
        self.n = 0
        self.fail_after = fail_after
        self.lock = threading.Lock()

    def read(self):
        time.sleep(0.005)
        with self.lock:
            self.n += 1
            n = self.n
        if self.fail_after is not None and n > self.fail_after:
            return False, None
        frame = np.zeros((4, 4, 3), np.uint16)
        frame[0, 0, 0] = n
        return True, frame


def wait_until(cond, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


class FramePipelineTests(unittest.TestCase):
    def test_grabber_keeps_only_the_newest_frame(self):
        cam = FakeCamera()
        grabber = LatestFrameGrabber(cam.read).start()
        try:
            self.assertTrue(wait_until(lambda: grabber.latest() is not None and grabber.latest().seq > 20))
            p = grabber.latest()
            self.assertGreaterEqual(int(p.frame[0, 0, 0]), p.seq)        # newest, not a buffered old one
            newer = grabber.wait_newer(p.seq, timeout=1.0)
            self.assertIsNotNone(newer)
            self.assertGreater(newer.seq, p.seq)
            self.assertGreater(grabber.fps, 50)
        finally:
            grabber.stop()

    def test_worker_skips_frames_and_always_analyses_the_newest(self):
        cam = FakeCamera()
        grabber = LatestFrameGrabber(cam.read).start()

        def slow_model(frame):
            time.sleep(0.06)                 # much slower than the camera
            return int(frame[0, 0, 0])

        worker = InferenceWorker(grabber, slow_model).start()
        try:
            self.assertTrue(wait_until(lambda: worker.latest() is not None and worker.latest().seq >= 4))
            r = worker.latest()
            self.assertEqual(r.value, r.packet.seq)                     # result belongs to its own frame
            self.assertGreater(grabber.latest().seq - r.packet.seq, -1)
            seen = []
            last = 0
            while len(seen) < 3:
                cur = worker.latest()
                if cur.seq != last:
                    seen.append(cur.packet.seq)
                    last = cur.seq
                time.sleep(0.005)
            self.assertTrue(all(b - a > 3 for a, b in zip(seen, seen[1:])))   # stale frames were skipped
            self.assertGreater(r.inference_ms, 50)
        finally:
            worker.stop()
            grabber.stop()

    def test_camera_failure_is_reported_and_threads_end(self):
        cam = FakeCamera(fail_after=5)
        grabber = LatestFrameGrabber(cam.read, max_failures=5).start()
        worker = InferenceWorker(grabber, lambda f: 0).start()
        self.assertTrue(wait_until(lambda: grabber.error is not None))
        worker.stop()
        grabber.stop()
        self.assertIn("no frame", grabber.error)
        self.assertIsNone(grabber.wait_newer(10 ** 6, timeout=0.05))

    def test_inference_error_is_reported(self):
        cam = FakeCamera()
        grabber = LatestFrameGrabber(cam.read).start()

        def broken(frame):
            raise RuntimeError("model crashed")

        worker = InferenceWorker(grabber, broken).start()
        try:
            self.assertTrue(wait_until(lambda: worker.error is not None))
            self.assertIn("model crashed", worker.error)
        finally:
            worker.stop()
            grabber.stop()


if __name__ == "__main__":
    unittest.main()
