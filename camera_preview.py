"""Share the latest camera frame between the PC preview and the AI worker."""

import threading
from time import perf_counter

import cv2
import numpy as np


class CameraPreview:
    def __init__(self, camera, roi, origin, exclusion=None):
        self._camera = camera
        self._roi_size = roi.image_size if roi is not None else None
        self._polygon = np.asarray(roi.polygon_px, dtype=np.int32) if roi is not None else None
        # grey = effector exclusion areas (config/effector_exclusion.json): detections there are ignored
        self._excl_size = tuple(exclusion.image_size) if exclusion is not None else None
        self._excl = ([np.round(np.asarray(p)).astype(np.int32) for p in exclusion.polygons_px]
                      if exclusion is not None else [])
        self._origin = tuple(round(value) for value in origin) if origin is not None else None
        self._ready = threading.Condition()
        self._stopped = False
        self._error = None
        self._info = {}
        self._latest = (0, None)
        self._latest_time = None
        self.last_frame_time = None     # perf_counter() capture time of the frame last given by read()
        self._overlay = None
        self._last_ai_frame = 0
        self._thread = threading.Thread(target=self._capture, name="Camera preview")

        # The capture thread owns the device from open through release.
        self._camera.release()
        self._thread.start()

    def _capture(self):
        try:
            self._camera.open()
            info = self._camera.get_camera_info()
            with self._ready:
                self._info = info
            while not self._stopped:
                ok, frame = self._camera.read()
                captured = perf_counter()
                if not ok or frame is None:
                    raise RuntimeError("Không đọc được khung ảnh từ camera")
                with self._ready:
                    self._latest = (self._latest[0] + 1, frame)
                    self._latest_time = captured
                    self._ready.notify_all()
        except Exception as exc:
            with self._ready:
                self._error = exc
        finally:
            try:
                self._camera.release()
            finally:
                with self._ready:
                    self._stopped = True
                    self._ready.notify_all()

    def read(self):
        """Provide a fresh, full-resolution frame to the AI's camera interface."""
        with self._ready:
            if not self._ready.wait_for(
                lambda: self._stopped or self._latest[0] != self._last_ai_frame, timeout=5
            ):
                raise RuntimeError("Camera không trả khung ảnh mới")
            if self._error is not None:
                raise RuntimeError(str(self._error)) from self._error
            if self._stopped:
                return False, None
            self._last_ai_frame, frame = self._latest
            self.last_frame_time = self._latest_time
        return True, frame.copy()

    def get_camera_info(self):
        with self._ready:
            return self._info.copy()

    def set_origin(self, origin):
        """Move the robot-origin dot (after a calibration fix was applied)."""
        value = tuple(round(v) for v in origin) if origin is not None else None
        with self._ready:
            self._origin = value

    def set_detection_overlay(self, layer):
        overlay = None if layer is None else (layer, cv2.cvtColor(layer, cv2.COLOR_BGR2GRAY))
        with self._ready:
            self._overlay = overlay

    def latest_preview(self, previous):
        """Read the newest frame without waiting or queueing older frames."""
        with self._ready:
            number, frame = self._latest
            overlay = self._overlay
            origin = self._origin
        if frame is None or number == previous:
            return previous, None
        draw_roi = self._roi_size == (frame.shape[1], frame.shape[0])
        draw_excl = bool(self._excl) and self._excl_size == (frame.shape[1], frame.shape[0])
        draw_detections = overlay is not None and overlay[0].shape == frame.shape
        if draw_roi or draw_excl or draw_detections:
            frame = frame.copy()
        if draw_excl:
            cv2.polylines(frame, self._excl, True, (128, 128, 128), 3, cv2.LINE_AA)
            x, y = self._excl[0].min(axis=0)
            cv2.putText(frame, "vung bo qua (dau hut)", (int(x), max(20, int(y) - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (128, 128, 128), 2, cv2.LINE_AA)
        if draw_roi:
            cv2.polylines(frame, [self._polygon], True, (0, 255, 0), 2)
            if origin is not None:
                cv2.circle(frame, origin, 7, (0, 0, 255), cv2.FILLED, cv2.LINE_AA)
        if draw_detections:
            layer, mask = overlay
            cv2.copyTo(layer, mask, frame)
        return number, frame

    def release(self):
        with self._ready:
            self._stopped = True
            self._ready.notify_all()
        self._thread.join()
