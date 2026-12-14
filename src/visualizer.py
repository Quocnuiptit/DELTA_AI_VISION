"""OpenCV visualization for segmentation masks, boxes, pixel centroids, tracks and timings."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


CLASS_COLORS = {
    0: (255, 150, 40),  # circle, BGR
    1: (60, 210, 80),   # square
    2: (220, 80, 220),  # triangle
}

# Track state tag colours (BGR). Kept distinct from the class colours above.
STATE_COLORS = {
    "DETECTED": (200, 200, 200),
    "CONFIRMING": (0, 215, 255),
    "LOCKED": (0, 230, 0),
    "LOST": (0, 0, 255),
    "MOVED": (0, 140, 255),
    "REMOVED": (128, 128, 128),
}
STATE_HINTS = {
    "LOST": "lock kept",
    "MOVED": "reconfirming",
    "REMOVED": "not verified as picked",
}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _text(canvas: np.ndarray, text: str, org: tuple[int, int], color: tuple[int, int, int],
          scale: float = 0.5, thickness: int = 1) -> None:
    """Text on a dark filled box so it stays readable on any background."""
    (tw, th), baseline = cv2.getTextSize(text, FONT, scale, thickness)
    x, y = org
    cv2.rectangle(canvas, (x - 2, y - th - 3), (x + tw + 2, y + baseline), (30, 30, 30), -1)
    cv2.putText(canvas, text, org, FONT, scale, color, thickness, cv2.LINE_AA)


class Visualizer:
    """Draw detections over the original BGR frame without changing its size."""

    def __init__(self, model_label: str = "YOLO11s-seg V7") -> None:
        self.model_label = model_label
        self.show_masks = True
        self.show_boxes = True
        self.show_centroids = True

    def render(
        self,
        frame_bgr: np.ndarray,
        detections: list[dict[str, Any]],
        fps: float,
        inference_ms: float,
        camera_info: dict[str, Any] | None = None,
        tracks: list[Any] | None = None,
        processing_ms: float | None = None,
        scene_shift: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """Render one view. With ``tracks`` (Task 3) boxes/labels come from tracks;
        without it the Task 2 per-detection view is drawn unchanged."""
        canvas = frame_bgr.copy()
        height, width = canvas.shape[:2]
        if self.show_masks:
            canvas = self._draw_masks(canvas, detections)
        if tracks is None:
            self._draw_detections(canvas, detections)
            panel_lines = self._detection_panel(width, height, detections, fps, inference_ms)
        else:
            self._draw_tracks(canvas, tracks)
            panel_lines = self._track_panel(width, height, detections, tracks, fps,
                                            inference_ms, processing_ms)
            if scene_shift is not None:
                panel_lines.insert(1, f"!! SCENE SHIFT ({scene_shift['du']:+.0f}, {scene_shift['dv']:+.0f}) px "
                                      f"on {scene_shift['tracks']} products: camera/table moved?")
        canvas = self._draw_panel(canvas, panel_lines)
        if tracks is not None and scene_shift is not None:
            _text(canvas, "SCENE SHIFT - check camera/table", (width // 2 - 220, height - 30),
                  (0, 0, 255), 0.9, 2)
        return canvas

    # ------------------------------------------------------------------ masks
    def _draw_masks(self, canvas: np.ndarray, detections: list[dict[str, Any]]) -> np.ndarray:
        height, width = canvas.shape[:2]
        alpha = 0.34
        overlay = canvas.copy()
        drew_mask = False
        for detection in detections:
            mask = detection.get("mask")
            if mask is None:
                continue
            binary = np.asarray(mask)
            if binary.ndim != 2 or binary.size == 0:
                continue
            if binary.shape != (height, width):
                binary = cv2.resize(binary.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
            selector = binary.astype(bool)
            overlay[selector] = CLASS_COLORS.get(detection["class_id"], (255, 255, 255))
            drew_mask = drew_mask or bool(selector.any())
        if drew_mask:
            canvas = cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0)
        return canvas

    # ------------------------------------------------------- Task 2 detections
    def _draw_detections(self, canvas: np.ndarray, detections: list[dict[str, Any]]) -> None:
        for detection in detections:
            class_id = int(detection["class_id"])
            color = CLASS_COLORS.get(class_id, (255, 255, 255))
            x1, y1, x2, y2 = (int(round(value)) for value in detection["bbox"])
            if self.show_boxes:
                cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
                label = f"{detection['class_name'].upper()} | {detection['confidence'] * 100:.1f}%"
                cv2.putText(canvas, label, (x1, max(22, y1 - 8)), FONT, 0.58, color, 2)
            if self.show_centroids and detection.get("centroid") is not None:
                u, v = map(int, detection["centroid"])
                cv2.drawMarker(canvas, (u, v), color, cv2.MARKER_CROSS, 18, 2)
                cv2.putText(canvas, f"Pixel: (u={u}, v={v})", (u + 10, max(20, v - 10)),
                            FONT, 0.5, (255, 255, 255), 2, cv2.LINE_AA)

    def _detection_panel(self, width: int, height: int, detections: list[dict[str, Any]],
                         fps: float, inference_ms: float) -> list[str]:
        lines = [
            "DELTA AI VISION - TASK 2",
            f"Camera: {width}x{height}",
            f"Model: {self.model_label} (384)",
            f"Detected Objects: {len(detections)}",
            f"FPS: {fps:.1f}    Inference: {inference_ms:.1f} ms",
        ]
        if not detections:
            lines.append("No products detected")
        for index, detection in enumerate(detections[:4], start=1):
            pixel = detection.get("pixel", detection.get("centroid"))
            center_text = f"({pixel[0]}, {pixel[1]})" if pixel is not None else "unavailable"
            lines.extend((
                f"OBJECT {index}: {detection['class_name']}  ID {detection['class_id']}",
                f"Confidence: {detection['confidence'] * 100:.1f}%  Pixel: {center_text} "
                f"[{detection.get('centroid_method', 'pending')}]",
            ))
        lines.append("Q/ESC quit | S save | M mask | B box | C centroid")
        return lines

    # ----------------------------------------------------------- Task 3 tracks
    def _draw_tracks(self, canvas: np.ndarray, tracks: list[Any]) -> None:
        for track in tracks:
            class_color = CLASS_COLORS.get(track.class_id, (255, 255, 255))
            state_color = STATE_COLORS.get(track.state, (255, 255, 255))
            x1, y1, x2, y2 = (int(round(value)) for value in track.bbox)
            label_y = max(22, y1 - 8)

            if track.state == "REMOVED":
                _text(canvas, f"ID {track.track_id} REMOVED ({STATE_HINTS['REMOVED']})",
                      (x1, label_y), state_color, 0.5)
                continue

            if self.show_boxes:
                # Thick box = seen in this inference; thin box = last known position.
                cv2.rectangle(canvas, (x1, y1), (x2, y2), class_color,
                              2 if track.observed_this_update else 1)
                label = (f"ID {track.track_id} {track.class_name.upper()}"
                         f"{'(CLASS?)' if getattr(track, 'class_uncertain', False) else ''} "
                         f"{track.confidence * 100:.0f}%")
                (tw, th), _ = cv2.getTextSize(label, FONT, 0.55, 2)
                _text(canvas, label, (x1, label_y), class_color, 0.55, 2)
                state_text = track.state + (f" ({STATE_HINTS[track.state]})"
                                            if track.state in STATE_HINTS else "")
                (sw, sh), _ = cv2.getTextSize(state_text, FONT, 0.5, 1)
                sx = x1 + tw + 8
                cv2.rectangle(canvas, (sx - 3, label_y - sh - 4), (sx + sw + 3, label_y + 4),
                              state_color, -1)
                cv2.putText(canvas, state_text, (sx, label_y), FONT, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

            if not self.show_centroids:
                continue
            if track.observed_this_update:
                u, v = track.current_centroid
                cv2.drawMarker(canvas, (u, v), class_color, cv2.MARKER_CROSS, 14, 2)
                if track.locked_centroid is None:
                    _text(canvas, f"cur ({u}, {v})", (u + 10, v + 18), (255, 255, 255), 0.45)
            if track.state == "MOVED" and track.previous_locked_centroid is not None:
                # Old lock shown only as a grey reference, never as the current position.
                cv2.drawMarker(canvas, track.previous_locked_centroid, (128, 128, 128),
                               cv2.MARKER_TILTED_CROSS, 12, 1)
            if track.locked_centroid is not None:
                lu, lv = track.locked_centroid
                cv2.circle(canvas, (lu, lv), 7, (255, 255, 255), 2)
                cv2.circle(canvas, (lu, lv), 5, state_color, -1)
                _text(canvas, f"LOCK (u={lu}, v={lv})", (lu + 10, max(20, lv - 10)), state_color, 0.5)

    def _track_panel(self, width: int, height: int, detections: list[dict[str, Any]],
                     tracks: list[Any], fps: float, inference_ms: float,
                     processing_ms: float | None) -> list[str]:
        counts = {state: 0 for state in STATE_COLORS}
        for track in tracks:
            counts[track.state] = counts.get(track.state, 0) + 1
        post = f"{processing_ms:.1f} ms" if processing_ms is not None else "n/a"
        lines = [
            "DELTA AI VISION - tracking (pixel coordinates)",
            f"Camera: {width}x{height}   Model: {self.model_label} (384)",
            f"Inference FPS: {fps:.2f}   Inference: {inference_ms:.1f} ms   Post-process: {post}",
            f"Detections: {len(detections)}   Tracks: LOCKED {counts['LOCKED']}  "
            f"CONFIRMING {counts['DETECTED'] + counts['CONFIRMING']}  LOST {counts['LOST']}  "
            f"MOVED {counts['MOVED']}  REMOVED {counts['REMOVED']}",
        ]
        visible = [t for t in tracks if t.state != "REMOVED"]
        if not visible:
            lines.append("No tracked products")
        for track in sorted(visible, key=lambda t: t.track_id)[:8]:
            lock = (f"lock({track.locked_centroid[0]},{track.locked_centroid[1]})"
                    if track.locked_centroid is not None else "lock(-)")
            cur = f"cur({track.current_centroid[0]},{track.current_centroid[1]})"
            flags = ("  CLASS?" if getattr(track, "class_uncertain", False) else "") + \
                    (f"  reid x{track.revivals}" if getattr(track, "revivals", 0) else "") + \
                    (f"  fix x{track.lock_refreshes}" if getattr(track, "lock_refreshes", 0) else "") + \
                    (f"  merged {track.merged_ids}" if getattr(track, "merged_ids", None) else "")
            lines.append(f"ID {track.track_id} {track.class_name:<8} {track.state:<10} {lock} {cur} "
                         f"conf {track.confidence * 100:.0f}% hits {track.hits} miss {track.misses}{flags}")
        lines.append("Q/ESC quit | S save | M mask | B box | C centroid | R reset tracks")
        return lines

    # ------------------------------------------------------------------ panel
    @staticmethod
    def _draw_panel(canvas: np.ndarray, panel_lines: list[str]) -> np.ndarray:
        height, width = canvas.shape[:2]
        line_height, x_pad, y_pad = 21, 10, 9
        panel_height = min(height, y_pad * 2 + line_height * len(panel_lines))
        panel_width = min(width, max((cv2.getTextSize(line, FONT, 0.48, 1)[0][0]
                                      for line in panel_lines), default=0) + x_pad * 2)
        panel = canvas.copy()
        cv2.rectangle(panel, (0, 0), (panel_width, panel_height), (20, 20, 20), -1)
        canvas = cv2.addWeighted(panel, 0.68, canvas, 0.32, 0)
        y = y_pad + 16
        for line in panel_lines:
            if y > height - 2:
                break
            cv2.putText(canvas, line, (x_pad, y), FONT, 0.48, (245, 245, 245), 1, cv2.LINE_AA)
            y += line_height
        return canvas

    # ------------------------------------------------------------ robot layer
    @staticmethod
    def draw_robot_overlay(canvas: np.ndarray, tracks: list[Any], status_lines: list[str],
                           tags: dict[int, str], zones: list[tuple[tuple[float, float], float, bool]],
                           roi: list[list[float]] | None = None,
                           grid: list[np.ndarray] | None = None,
                           targets: dict[int, dict[str, Any]] | None = None) -> np.ndarray:
        """Pick ROI, mm grid, exclusion zones, per-track pick tags and the robot status panel.

        ``zones``: (centre px, radius px, is_active_job). ``targets``: per LOCKED track the
        robot X/Y (mm, height-corrected), the exact command preview and blocking reasons.
        """
        height, width = canvas.shape[:2]
        if grid:
            for line in grid:
                cv2.polylines(canvas, [np.round(line).astype(np.int32)], False, (255, 160, 60), 1, cv2.LINE_AA)
        if roi is not None and len(roi) >= 3:
            cv2.polylines(canvas, [np.asarray(roi, np.int32)], True, (0, 255, 0), 2)
        for center, radius, active in zones:
            c = (int(round(center[0])), int(round(center[1])))
            cv2.circle(canvas, c, int(radius), (0, 0, 255) if active else (0, 140, 255), 2 if active else 1)
        by_id = {t.track_id: t for t in tracks}
        for track_id, info in (targets or {}).items():
            track = by_id.get(track_id)
            if track is None or track.locked_centroid is None:
                continue
            c = track.locked_centroid
            xy = info.get("xy")
            if xy is None:
                _text(canvas, "X/Y n/a", (c[0] + 12, c[1] + 64), (0, 140, 255), 0.6, 2)
            else:
                _text(canvas, f"X {xy[0]:.1f}  Y {xy[1]:.1f} mm", (c[0] + 12, c[1] + 64), (0, 255, 255), 0.65, 2)
            reasons = info.get("reasons") or []
            if reasons:
                _text(canvas, "wait: " + reasons[0], (c[0] + 12, c[1] + 88), (0, 140, 255), 0.5, 1)
            elif info.get("wire"):
                _text(canvas, "P -> " + info["wire"], (c[0] + 12, c[1] + 88), (0, 255, 0), 0.5, 1)
        for track_id, tag in tags.items():
            track = by_id.get(track_id)
            if track is None:
                continue
            c = track.locked_centroid or track.current_centroid
            color = ((0, 0, 255) if tag.startswith("TARGET") else (0, 200, 0) if tag == "PICKED"
                     else (0, 255, 255) if tag == "NEXT" else (0, 140, 255))
            if tag.startswith("TARGET"):
                cv2.drawMarker(canvas, c, color, cv2.MARKER_CROSS, 40, 3)
            _text(canvas, tag, (c[0] - 40, c[1] + 40), color, 0.6, 2)
        if status_lines:
            line_h, pad = 22, 8
            panel_h = pad * 2 + line_h * len(status_lines)
            panel_w = min(width, max(cv2.getTextSize(s, FONT, 0.52, 1)[0][0] for s in status_lines) + 2 * pad)
            y0 = height - panel_h
            overlay = canvas.copy()
            cv2.rectangle(overlay, (0, y0), (panel_w, height), (10, 10, 40), -1)
            canvas = cv2.addWeighted(overlay, 0.75, canvas, 0.25, 0)
            y = y0 + pad + 15
            for i, line in enumerate(status_lines):
                color = (80, 80, 255) if ("E-STOP" in line or "REAL ROBOT" in line) and i == 0 else (240, 240, 240)
                cv2.putText(canvas, line, (pad, y), FONT, 0.52, color, 1, cv2.LINE_AA)
                y += line_h
        return canvas
