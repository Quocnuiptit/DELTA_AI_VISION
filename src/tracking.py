"""Pixel-space object tracking, temporal confirmation and coordinate locking (Task 3).

Products wait motionless under a fixed camera, so a track is matched across
*inferences* (not camera frames) by class, centroid distance and overlap, with
one-to-one Hungarian assignment. Everything here is in original-frame pixel
coordinates ``(u, v)``; no robot coordinates, homography or control.

State machine (see ``ObjectTracker._observe`` / ``_miss``)::

    DETECTED --2nd strong hit--> CONFIRMING --enough stable hits--> LOCKED
    LOCKED --misses > max AND timeout--> LOST --seen again at lock--> LOCKED
    LOCKED/LOST --moved > threshold N times in a row--> MOVED --strong hit--> CONFIRMING
    LOST --removed_timeout since last seen--> REMOVED
    DETECTED/CONFIRMING/MOVED (never re-locked) --misses > max AND timeout--> REMOVED
    REMOVED --strong detection at same place within reidentify_seconds--> CONFIRMING (same ID)

REMOVED only means "no longer observed"; it never means "picked by the robot".
A revived track keeps its ID but must be confirmed again before it is LOCKED.

Class flicker: a detection of another class that sits on an existing track
(centroid within cross_class_merge_distance_px, or overlap / smaller area >=
cross_class_overlap_threshold) is the same product, not a new one. It only adds
a confidence-weighted class vote; the track class is the vote winner. Two live
tracks that end up on the same spot are merged (older/locked one keeps its ID),
so one physical product never carries two IDs.

Lock refresh: a LOCKED product whose last ``lock_refresh_samples`` strong
centroids agree with each other (and keep their box size) but sit 6-15 px away
from the lock gets the lock updated in place (same ID). A scene shift (most
locked products offset by the same vector in one inference) is reported in
``last_scene_shift`` because it usually means the camera or table moved.
"""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass, field, fields
from itertools import count
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

try:
    from .mask_nms import _bbox_iou
except ImportError:  # Support running from inside src/.
    from mask_nms import _bbox_iou


DETECTED = "DETECTED"
CONFIRMING = "CONFIRMING"
LOCKED = "LOCKED"
LOST = "LOST"
MOVED = "MOVED"
REMOVED = "REMOVED"
STATES = (DETECTED, CONFIRMING, LOCKED, LOST, MOVED, REMOVED)

_GATED_COST = 1e6  # Cost of a forbidden (gated-out) pair in the assignment matrix.


@dataclass
class TrackingConfig:
    """Tracking parameters; meanings are documented in config/tracking_config.json."""

    confidence_threshold: float = 0.5
    matching_distance_threshold_px: float = 60.0
    iou_threshold: float = 0.1
    use_mask_iou: bool = True
    distance_cost_weight: float = 1.0
    iou_cost_weight: float = 1.0
    min_hits_to_confirm: int = 3
    confirmation_window: int = 5
    max_missed_detections: int = 3
    lost_timeout_seconds: float = 2.0
    removed_timeout_seconds: float = 6.0
    coordinate_stability_threshold_px: float = 6.0
    movement_threshold_px: float = 15.0
    movement_confirm_detections: int = 2
    centroid_filter_method: str = "median"
    coordinate_history_size: int = 15
    require_mask_centroid: bool = True
    removed_display_seconds: float = 3.0
    class_confidence_thresholds: dict[str, float] = field(default_factory=dict)
    reidentify_seconds: float = 30.0
    reidentify_distance_px: float = 20.0
    cross_class_overlap_threshold: float = 0.6
    cross_class_merge_distance_px: float = 30.0
    class_uncertain_share: float = 0.8
    lock_refresh_samples: int = 4
    lock_refresh_area_tolerance: float = 0.15
    scene_shift_min_tracks: int = 3
    scene_shift_min_fraction: float = 0.6

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")
        for name in ("iou_threshold", "cross_class_overlap_threshold", "class_uncertain_share",
                     "lock_refresh_area_tolerance", "scene_shift_min_fraction"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        for name, value in self.class_confidence_thresholds.items():
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"class_confidence_thresholds[{name!r}] must be between 0 and 1")
        for name in ("matching_distance_threshold_px", "coordinate_stability_threshold_px",
                     "movement_threshold_px"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("lost_timeout_seconds", "removed_timeout_seconds", "removed_display_seconds",
                     "distance_cost_weight", "iou_cost_weight", "reidentify_seconds"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")
        if self.min_hits_to_confirm < 2:
            raise ValueError("min_hits_to_confirm must be at least 2")
        if self.confirmation_window < self.min_hits_to_confirm:
            raise ValueError("confirmation_window must be >= min_hits_to_confirm")
        if self.max_missed_detections < 0:
            raise ValueError("max_missed_detections must be non-negative")
        if self.movement_confirm_detections < 1:
            raise ValueError("movement_confirm_detections must be at least 1")
        if self.coordinate_history_size < self.confirmation_window:
            raise ValueError("coordinate_history_size must be >= confirmation_window")
        if not self.coordinate_stability_threshold_px < self.movement_threshold_px:
            raise ValueError("coordinate_stability_threshold_px must be < movement_threshold_px")
        if not self.movement_threshold_px < self.matching_distance_threshold_px:
            raise ValueError("movement_threshold_px must be < matching_distance_threshold_px")
        if self.removed_timeout_seconds < self.lost_timeout_seconds:
            raise ValueError("removed_timeout_seconds must be >= lost_timeout_seconds")
        if self.reidentify_seconds and self.reidentify_seconds < self.removed_display_seconds:
            raise ValueError("reidentify_seconds must be 0 (off) or >= removed_display_seconds")
        for name in ("reidentify_distance_px", "cross_class_merge_distance_px"):
            if not 0 < getattr(self, name) <= self.matching_distance_threshold_px:
                raise ValueError(f"{name} must be in (0, matching_distance_threshold_px]")
        if self.lock_refresh_samples and not 2 <= self.lock_refresh_samples <= self.confirmation_window:
            raise ValueError("lock_refresh_samples must be 0 (off) or in [2, confirmation_window]")
        if self.scene_shift_min_tracks < 2:
            raise ValueError("scene_shift_min_tracks must be at least 2")
        self.centroid_filter_method = self.centroid_filter_method.lower()
        if self.centroid_filter_method not in ("median", "mean"):
            raise ValueError("centroid_filter_method must be 'median' or 'mean'")


def _confidence_for(config: TrackingConfig, class_name: str) -> float:
    """Coordinate-evidence threshold for one class (per-class override or global)."""
    return float(config.class_confidence_thresholds.get(class_name, config.confidence_threshold))


def load_tracking_config(path: str | Path) -> TrackingConfig:
    """Load a JSON config; keys starting with '_' are documentation and ignored."""
    with Path(path).open("r", encoding="utf-8") as file:
        raw = json.load(file)
    known = {f.name for f in fields(TrackingConfig)}
    values = {k: v for k, v in raw.items() if not k.startswith("_")}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown tracking config keys: {sorted(unknown)}")
    return TrackingConfig(**values)


@dataclass
class _Sample:
    """One strong observation kept for confirmation and lock statistics."""

    centroid: tuple[float, float]
    bbox: tuple[float, float, float, float]
    confidence: float


@dataclass
class Track:
    """One product in the current session.

    ``current_centroid`` is the latest model centroid; ``locked_centroid`` is the
    confirmed, filtered pixel coordinate and is ``None`` unless LOCKED or LOST.
    """

    track_id: int
    class_id: int
    class_name: str
    state: str
    current_centroid: tuple[int, int]
    bbox: list[float]
    confidence: float
    centroid_method: str
    first_seen: float
    last_seen: float
    state_changed_at: float
    mask: Any = None
    locked_centroid: tuple[int, int] | None = None
    locked_bbox: list[float] | None = None
    locked_at: float | None = None
    lock_confirmations: int = 0
    lock_confidence: dict[str, float] | None = None
    previous_locked_centroid: tuple[int, int] | None = None
    hits: int = 0
    misses: int = 0
    age: int = 0
    moved_streak: int = 0
    observed_this_update: bool = False
    class_votes: dict = field(default_factory=dict)     # class_id -> summed confidence
    class_conflicts: int = 0                            # other-class detections absorbed
    class_uncertain: bool = False
    revivals: int = 0                                   # times re-identified after REMOVED
    lock_refreshes: int = 0                             # in-place lock corrections (6-15 px)
    merged_ids: list = field(default_factory=list)      # duplicate track IDs merged into this one
    window: deque = field(default_factory=deque)       # Optional[_Sample] per inference
    history: deque = field(default_factory=deque)      # recent strong centroids

    @property
    def is_locked(self) -> bool:
        return self.state == LOCKED

    @property
    def hits_in_window(self) -> int:
        return sum(1 for sample in self.window if sample is not None)

    def centroid_jitter_px(self) -> float | None:
        """RMS distance of recent strong centroids from their median (per-frame noise)."""
        if len(self.history) < 2:
            return None
        pts = np.asarray(self.history, dtype=float)
        return float(np.sqrt(np.mean(np.sum((pts - np.median(pts, axis=0)) ** 2, axis=1))))

    def to_dict(self) -> dict[str, Any]:
        """Plain snapshot for logging/later tasks (mask and internal buffers omitted)."""
        return {
            "track_id": self.track_id,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "state": self.state,
            "confidence": self.confidence,
            "current_centroid": self.current_centroid,
            "locked_centroid": self.locked_centroid,
            "previous_locked_centroid": self.previous_locked_centroid,
            "bbox": list(self.bbox),
            "locked_bbox": None if self.locked_bbox is None else list(self.locked_bbox),
            "centroid_method": self.centroid_method,
            "lock_confidence": self.lock_confidence,
            "locked_at": self.locked_at,
            "lock_confirmations": self.lock_confirmations,
            "hits": self.hits,
            "misses": self.misses,
            "age": self.age,
            "is_locked": self.is_locked,
            "observed_this_update": self.observed_this_update,
            "class_votes": dict(self.class_votes),
            "class_conflicts": self.class_conflicts,
            "class_uncertain": self.class_uncertain,
            "revivals": self.revivals,
            "lock_refreshes": self.lock_refreshes,
            "merged_ids": list(self.merged_ids),
            "centroid_jitter_px": self.centroid_jitter_px(),
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
        }


def _valid_detection(det: dict[str, Any]) -> bool:
    """Reject detections lacking a usable class, confidence, bbox or centroid."""
    try:
        class_id = int(det["class_id"])
        conf = float(det["confidence"])
        x1, y1, x2, y2 = map(float, det["bbox"])
        u, v = map(float, det["centroid"])
    except (KeyError, TypeError, ValueError):
        return False
    if class_id < 0 or not math.isfinite(conf) or not 0.0 <= conf <= 1.0:
        return False
    if not all(math.isfinite(x) for x in (x1, y1, x2, y2, u, v)):
        return False
    return x2 > x1 and y2 > y1


def _mask_crops(track: Track, det: dict[str, Any], use_mask: bool):
    """Both masks cropped to the union of the two boxes, or None if unusable."""
    if not use_mask or track.mask is None or det.get("mask") is None:
        return None
    ma, mb = np.asarray(track.mask), np.asarray(det["mask"])
    if ma.ndim != 2 or ma.shape != mb.shape or not ma.size:
        return None
    h, w = ma.shape
    x1 = max(0, int(math.floor(min(track.bbox[0], det["bbox"][0]))))
    y1 = max(0, int(math.floor(min(track.bbox[1], det["bbox"][1]))))
    x2 = min(w, int(math.ceil(max(track.bbox[2], det["bbox"][2]))))
    y2 = min(h, int(math.ceil(max(track.bbox[3], det["bbox"][3]))))
    if x2 <= x1 or y2 <= y1:
        return None
    return ma[y1:y2, x1:x2].astype(bool), mb[y1:y2, x1:x2].astype(bool)


def _box_area(box) -> float:
    return max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))


def _overlap(track: Track, det: dict[str, Any], use_mask: bool) -> float:
    """Mask IoU inside the union of both boxes when possible, else bbox IoU."""
    crops = _mask_crops(track, det, use_mask)
    if crops is not None:
        a, b = crops
        union = np.count_nonzero(a | b)
        if union:
            return float(np.count_nonzero(a & b) / union)
    return _bbox_iou(list(track.bbox), [float(x) for x in det["bbox"]])


def _overlap_of_smaller(track: Track, det: dict[str, Any], use_mask: bool) -> float:
    """Intersection / smaller area. High when one shape lies inside the other, e.g. a
    partly hidden product, or a triangle mask drawn on a square product."""
    crops = _mask_crops(track, det, use_mask)
    if crops is not None:
        a, b = crops
        smaller = min(np.count_nonzero(a), np.count_nonzero(b))
        if smaller:
            return float(np.count_nonzero(a & b) / smaller)
    ta, da = list(track.bbox), [float(x) for x in det["bbox"]]
    iw = min(ta[2], da[2]) - max(ta[0], da[0])
    ih = min(ta[3], da[3]) - max(ta[1], da[1])
    smaller = min(_box_area(ta), _box_area(da))
    return float(iw * ih / smaller) if iw > 0 and ih > 0 and smaller > 0 else 0.0


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


class ObjectTracker:
    """Track products across inferences and lock stable pixel centroids.

    Call ``update(detections)`` once per inference with the output of
    ``add_centroids``. Track IDs are unique within the session and never reused.
    """

    def __init__(self, config: TrackingConfig | None = None) -> None:
        self.config = config or TrackingConfig()
        self._ids = count(1)
        self._tracks: list[Track] = []       # visible tracks + hidden REMOVED archive
        self._class_names: dict[int, str] = {}
        self._now = 0.0
        self.last_stats: dict[str, int] = {}
        self._offsets: list[tuple[float, float]] = []  # (du, dv) of locked tracks, this update
        self.last_scene_shift: dict[str, Any] | None = None
        self.scene_shift_events = 0

    @property
    def tracks(self) -> list[Track]:
        """Visible tracks; REMOVED ones only during removed_display_seconds."""
        limit = self.config.removed_display_seconds
        return [t for t in self._tracks
                if t.state != REMOVED or self._now - t.state_changed_at < limit]

    def locked_tracks(self) -> list[Track]:
        return [t for t in self._tracks if t.state == LOCKED]

    def reset(self) -> None:
        """Forget all tracks (IDs keep counting so they stay unique in the session)."""
        self._tracks.clear()

    # ------------------------------------------------------------------ update
    def update(self, detections: list[dict[str, Any]], timestamp: float | None = None) -> list[Track]:
        """Advance all tracks by one inference and return the visible tracks."""
        now = perf_counter() if timestamp is None else float(timestamp)
        self._now = now
        cfg = self.config
        valid = [d for d in detections if _valid_detection(d)]
        for det in valid:
            self._class_names.setdefault(int(det["class_id"]), str(det.get("class_name", det["class_id"])))
        self.last_stats = {"detections": len(detections), "invalid": len(detections) - len(valid)}

        # REMOVED tracks stay in a hidden archive for re-identification, then are purged.
        keep_for = max(cfg.reidentify_seconds, cfg.removed_display_seconds)
        self._tracks = [t for t in self._tracks
                        if t.state != REMOVED or now - t.state_changed_at < keep_for]
        active = [t for t in self._tracks if t.state != REMOVED]
        for track in self._tracks:
            track.observed_this_update = False
        self._offsets = []

        matches, unmatched_dets = self._match(active, valid)
        for track, det in matches:
            self._observe(track, det, now)

        # Other-class detection on an existing product (class flicker): it proves the
        # product is still there and votes on its class, but never creates a new track.
        # Strongest first, so a product seen as two classes is created once.
        absorbed, leftovers = 0, []
        for det in sorted(unmatched_dets, key=lambda d: float(d["confidence"]), reverse=True):
            if self._absorb_other_class(det, now):
                absorbed += 1
            elif self._is_strong(det):
                leftovers.append(det)

        for track in active:
            track.age += 1
            if not track.observed_this_update:
                self._miss(track, now)

        # Re-identify products that reappear where a REMOVED track was recently.
        # Only a product that is back where it was (not one moved while hidden) is revived.
        archive = [t for t in self._tracks if t.state == REMOVED and t.state_changed_at < now]
        revived, fresh = (self._match(archive, leftovers, max_distance=cfg.reidentify_distance_px)
                          if cfg.reidentify_seconds else ([], leftovers))
        for track, det in revived:
            self._revive(track, det, now)

        created = 0
        for det in fresh:
            if self._absorb_other_class(det, now):  # host may be a track created a moment ago
                absorbed += 1
                continue
            self._tracks.append(self._new_track(det, now))
            created += 1
        merged = self._merge_duplicates()
        shift = self._detect_scene_shift(now)
        self.last_stats.update(matched=len(matches), created=created, revived=len(revived),
                               absorbed=absorbed, merged=merged, scene_shift=int(shift))
        return self.tracks

    # ---------------------------------------------------------------- matching
    def _match(
        self, tracks: list[Track], dets: list[dict[str, Any]], max_distance: float | None = None,
    ) -> tuple[list[tuple[Track, dict[str, Any]]], list[dict[str, Any]]]:
        """One-to-one Hungarian assignment with class, distance and overlap gates."""
        if not tracks or not dets:
            return [], list(dets)
        cfg = self.config
        gate = cfg.matching_distance_threshold_px if max_distance is None else max_distance
        cost = np.full((len(tracks), len(dets)), _GATED_COST)
        for i, track in enumerate(tracks):
            for j, det in enumerate(dets):
                if int(det["class_id"]) != track.class_id:
                    continue
                dist = _distance(track.current_centroid, tuple(map(float, det["centroid"])))
                if dist > gate:
                    continue
                iou = _overlap(track, det, cfg.use_mask_iou)
                if iou < cfg.iou_threshold:
                    continue
                cost[i, j] = (cfg.distance_cost_weight * dist / cfg.matching_distance_threshold_px
                              + cfg.iou_cost_weight * (1.0 - iou))
        rows, cols = linear_sum_assignment(cost)
        matches = [(tracks[r], dets[c]) for r, c in zip(rows, cols) if cost[r, c] < _GATED_COST]
        used = {id(det) for _, det in matches}
        return matches, [d for d in dets if id(d) not in used]

    # ----------------------------------------------------------- transitions
    def _is_strong(self, det: dict[str, Any]) -> bool:
        """Strong = usable as coordinate evidence; weak detections only prove presence."""
        name = str(det.get("class_name", self._class_names.get(int(det["class_id"]), "")))
        if float(det["confidence"]) < _confidence_for(self.config, name):
            return False
        if self.config.require_mask_centroid and det.get("centroid_method") != "mask_centroid":
            return False
        return True

    def _other_class_host(self, det: dict[str, Any]) -> Track | None:
        """Visible track of a different class that this detection sits on.

        Same spot = centroids within cross_class_merge_distance_px (well under the size
        of a product, so two real products can never qualify) or overlap / smaller
        area >= cross_class_overlap_threshold. Mask IoU alone misses both cases seen on
        the webcam: a triangle mask drawn on a square product, and a hand-cut mask.
        """
        cfg = self.config
        centroid = tuple(map(float, det["centroid"]))
        best, best_key = None, None
        for track in self._tracks:
            if track.state == REMOVED or track.class_id == int(det["class_id"]):
                continue
            dist = _distance(track.current_centroid, centroid)
            ratio = _overlap_of_smaller(track, det, cfg.use_mask_iou)
            if dist > cfg.cross_class_merge_distance_px and ratio < cfg.cross_class_overlap_threshold:
                continue
            key = (ratio, -dist)
            if best_key is None or key > best_key:
                best, best_key = track, key
        return best

    def _absorb_other_class(self, det: dict[str, Any], now: float) -> bool:
        """Attach an other-class duplicate to its host track; False if there is none."""
        host = self._other_class_host(det)
        if host is None:
            return False
        host.class_conflicts += 1
        if host.observed_this_update:
            self._vote(host, det)
        else:
            self._observe(host, det, now, presence_only=True)
        return True

    def _vote(self, track: Track, det: dict[str, Any]) -> None:
        """Add a confidence-weighted class vote; relabel the track if another class wins."""
        class_id = int(det["class_id"])
        track.class_votes[class_id] = track.class_votes.get(class_id, 0.0) + float(det["confidence"])
        self._relabel(track)

    def _relabel(self, track: Track) -> None:
        winner = max(track.class_votes, key=track.class_votes.get)
        if winner != track.class_id:
            track.class_id = winner
            track.class_name = self._class_names.get(winner, str(winner))
        total = sum(track.class_votes.values())
        track.class_uncertain = (total > 0 and track.class_votes[winner] / total
                                 < self.config.class_uncertain_share)

    def _revive(self, track: Track, det: dict[str, Any], now: float) -> None:
        """Same product seen again after REMOVED: keep the ID, require a new confirmation."""
        if track.locked_centroid is not None:
            track.previous_locked_centroid = track.locked_centroid
        track.locked_centroid = None
        track.locked_bbox = None
        track.locked_at = None
        track.lock_confidence = None
        track.lock_confirmations = 0
        track.moved_streak = 0
        track.window.clear()
        track.history.clear()
        track.revivals += 1
        self._set_state(track, CONFIRMING, now)
        self._observe(track, det, now)

    def _set_state(self, track: Track, state: str, now: float) -> None:
        if track.state != state:
            track.state = state
            track.state_changed_at = now

    def _new_track(self, det: dict[str, Any], now: float) -> Track:
        cfg = self.config
        track = Track(
            track_id=next(self._ids),
            class_id=int(det["class_id"]),
            class_name=str(det.get("class_name", det["class_id"])),
            state=DETECTED,
            current_centroid=tuple(int(round(float(x))) for x in det["centroid"]),
            bbox=[float(x) for x in det["bbox"]],
            confidence=float(det["confidence"]),
            centroid_method=str(det.get("centroid_method", "unknown")),
            first_seen=now,
            last_seen=now,
            state_changed_at=now,
            mask=det.get("mask"),
            window=deque(maxlen=cfg.confirmation_window),
            history=deque(maxlen=cfg.coordinate_history_size),
            hits=1,
            age=1,
            observed_this_update=True,
        )
        self._record_strong(track, det)
        self._vote(track, det)
        return track

    def _record_strong(self, track: Track, det: dict[str, Any]) -> None:
        centroid = (float(det["centroid"][0]), float(det["centroid"][1]))
        track.window.append(_Sample(centroid, tuple(map(float, det["bbox"])), float(det["confidence"])))
        track.history.append(centroid)

    def _observe(self, track: Track, det: dict[str, Any], now: float,
                 presence_only: bool = False) -> None:
        """Apply a matched detection; only strong ones change coordinate evidence.

        ``presence_only`` (other-class duplicate) proves the product is still there
        but is never coordinate evidence.
        """
        cfg = self.config
        strong = not presence_only and self._is_strong(det)
        track.misses = 0
        track.last_seen = now
        track.observed_this_update = True
        track.current_centroid = tuple(int(round(float(x))) for x in det["centroid"])
        track.bbox = [float(x) for x in det["bbox"]]
        track.confidence = float(det["confidence"])
        track.centroid_method = str(det.get("centroid_method", "unknown"))
        track.mask = det.get("mask")
        self._vote(track, det)
        if strong:
            track.hits += 1
            self._record_strong(track, det)
        else:
            track.window.append(None)

        if track.state in (LOCKED, LOST) and track.locked_centroid is not None:
            if presence_only:
                # Other-class sighting. A hand-cut (smaller) mask only proves presence and
                # can never unlock the product; a full-size one far from the lock means the
                # product really moved while being mislabelled, so the lock must go.
                far = _distance(track.current_centroid, track.locked_centroid) > cfg.movement_threshold_px
                if far and self._same_size_as_lock(track, det["bbox"]):
                    track.moved_streak += 1
                    if track.moved_streak >= cfg.movement_confirm_detections:
                        self._start_reconfirmation(track, False, now)
                    return
                self._set_state(track, LOCKED, now)
                return
            if strong:
                self._offsets.append((track.current_centroid[0] - track.locked_centroid[0],
                                      track.current_centroid[1] - track.locked_centroid[1]))
            if _distance(track.current_centroid, track.locked_centroid) > cfg.movement_threshold_px:
                track.moved_streak += 1
                if track.moved_streak >= cfg.movement_confirm_detections:
                    self._start_reconfirmation(track, strong, now)
                return
            # Seen again near the locked position: keep the lock, unless the product has
            # settled 6-15 px away (small nudge, camera/table shift) -> correct it in place.
            track.moved_streak = 0
            if strong:
                self._maybe_refresh_lock(track, now)
            self._set_state(track, LOCKED, now)
            return

        if not strong:
            return
        if track.state in (DETECTED, MOVED):
            self._set_state(track, CONFIRMING, now)
        if track.state == CONFIRMING:
            self._try_lock(track, now)

    def _start_reconfirmation(self, track: Track, strong: bool, now: float) -> None:
        """Locked coordinate is no longer valid: drop it and confirm the new position."""
        track.previous_locked_centroid = track.locked_centroid
        track.locked_centroid = None
        track.locked_bbox = None
        track.locked_at = None
        track.lock_confidence = None
        track.lock_confirmations = 0
        track.moved_streak = 0
        last = track.window[-1] if strong and track.window else None
        track.window.clear()
        track.history.clear()
        if last is not None:
            track.window.append(last)
            track.history.append(last.centroid)
        self._set_state(track, MOVED, now)

    def _try_lock(self, track: Track, now: float) -> None:
        cfg = self.config
        samples = [s for s in track.window if s is not None]
        if len(samples) < cfg.min_hits_to_confirm:
            return
        points = np.asarray([s.centroid for s in samples], dtype=float)
        median = np.median(points, axis=0)
        if np.max(np.hypot(*(points - median).T)) > cfg.coordinate_stability_threshold_px:
            return  # Still settling; the window slides on the next inference.
        center = median if cfg.centroid_filter_method == "median" else points.mean(axis=0)
        confidences = [s.confidence for s in samples]
        track.locked_centroid = (int(round(center[0])), int(round(center[1])))
        track.locked_bbox = [float(x) for x in np.median(np.asarray([s.bbox for s in samples]), axis=0)]
        track.locked_at = now
        track.lock_confirmations = len(samples)
        track.lock_confidence = {
            "mean": float(np.mean(confidences)),
            "min": float(np.min(confidences)),
            "max": float(np.max(confidences)),
        }
        track.moved_streak = 0
        self._set_state(track, LOCKED, now)

    def _maybe_refresh_lock(self, track: Track, now: float) -> None:
        """Move the lock to where the product now sits, if the evidence is unambiguous.

        Needs the last ``lock_refresh_samples`` inferences to be consecutive strong
        hits that agree within the stability threshold, keep the locked box area
        (a hand-cut mask shrinks it, so partial occlusion never drags the lock), and
        whose median is more than the stability threshold from the current lock.
        """
        cfg = self.config
        n = cfg.lock_refresh_samples
        tail = list(track.window)[-n:] if n else []
        if not n or len(tail) < n or any(s is None for s in tail):
            return
        points = np.asarray([s.centroid for s in tail], dtype=float)
        median = np.median(points, axis=0)
        if np.max(np.hypot(*(points - median).T)) > cfg.coordinate_stability_threshold_px:
            return
        offset = _distance(tuple(median), track.locked_centroid)
        if not cfg.coordinate_stability_threshold_px < offset <= cfg.movement_threshold_px:
            return
        if not all(self._same_size_as_lock(track, s.bbox) for s in tail):
            return
        track.previous_locked_centroid = track.locked_centroid
        track.locked_centroid = (int(round(median[0])), int(round(median[1])))
        track.locked_bbox = [float(x) for x in np.median(np.asarray([s.bbox for s in tail]), axis=0)]
        track.locked_at = now
        track.lock_refreshes += 1

    def _same_size_as_lock(self, track: Track, bbox) -> bool:
        """Box area within lock_refresh_area_tolerance of the locked box (not hand-cut)."""
        if track.locked_bbox is None:
            return True
        ref = _box_area(track.locked_bbox)
        return ref > 0 and abs(_box_area(bbox) / ref - 1.0) <= self.config.lock_refresh_area_tolerance

    def _merge_duplicates(self) -> int:
        """Merge live tracks seen at the same spot in this inference into one product.

        Keeps the track that has a locked coordinate, else the older one; the other
        ID disappears (its class votes are added). Returns the number merged.
        """
        cfg = self.config
        live = [t for t in self._tracks if t.state != REMOVED and t.observed_this_update]
        gone: set[int] = set()
        for i, a in enumerate(live):
            for b in live[i + 1:]:
                if a.track_id in gone or b.track_id in gone:
                    continue
                if _distance(a.current_centroid, b.current_centroid) > cfg.cross_class_merge_distance_px:
                    continue
                keep, drop = sorted((a, b), key=lambda t: (t.locked_centroid is None, t.first_seen))
                for class_id, votes in drop.class_votes.items():
                    keep.class_votes[class_id] = keep.class_votes.get(class_id, 0.0) + votes
                keep.class_conflicts += 1
                keep.merged_ids.extend([drop.track_id, *drop.merged_ids])
                self._relabel(keep)
                gone.add(drop.track_id)
        if gone:
            self._tracks = [t for t in self._tracks if t.track_id not in gone]
        return len(gone)

    def _detect_scene_shift(self, now: float) -> bool:
        """Most locked products offset by about the same vector = camera or table moved."""
        cfg = self.config
        offsets = np.asarray(self._offsets, dtype=float).reshape(-1, 2)
        if len(offsets) < cfg.scene_shift_min_tracks:
            return False
        shifted = offsets[np.hypot(*offsets.T) > cfg.coordinate_stability_threshold_px]
        if len(shifted) < cfg.scene_shift_min_tracks or len(shifted) / len(offsets) < cfg.scene_shift_min_fraction:
            return False
        median = np.median(shifted, axis=0)
        if np.max(np.hypot(*(shifted - median).T)) > cfg.coordinate_stability_threshold_px:
            return False  # Products moved in different directions: not a global shift.
        self.scene_shift_events += 1
        self.last_scene_shift = {"time": now, "du": float(median[0]), "dv": float(median[1]),
                                 "tracks": int(len(shifted)), "locked_tracks_seen": int(len(offsets))}
        return True

    def _miss(self, track: Track, now: float) -> None:
        """No detection matched this track in the current inference."""
        cfg = self.config
        track.misses += 1
        track.moved_streak = 0
        track.window.append(None)
        unseen = now - track.last_seen
        missing = track.misses > cfg.max_missed_detections and unseen >= cfg.lost_timeout_seconds
        if track.state == LOCKED:
            if missing:
                self._set_state(track, LOST, now)
        elif track.state == LOST:
            if unseen >= cfg.removed_timeout_seconds:
                self._set_state(track, REMOVED, now)
        elif missing:
            # Never (re)locked: no coordinate to protect, discard the candidate.
            self._set_state(track, REMOVED, now)
