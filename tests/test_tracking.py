"""Unit tests for Task 3 tracking, temporal confirmation and pixel coordinate locking.

All tests feed synthetic detections with explicit timestamps; no webcam or model.
"""

import unittest
from pathlib import Path

import numpy as np

from src.tracking import (
    CONFIRMING, DETECTED, LOCKED, LOST, MOVED, REMOVED,
    ObjectTracker, TrackingConfig, load_tracking_config,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NAMES = {0: "circle", 1: "square", 2: "triangle"}
DT = 0.6  # Seconds between inferences (~1.7 inference/s, as measured in Task 2).


def det(class_id, u, v, conf=0.9, size=60, method="mask_centroid", frame=None):
    """Synthetic detection centred on (u, v); optional square mask in a frame of given shape."""
    half = size / 2
    bbox = [u - half, v - half, u + half, v + half]
    mask = None
    if frame is not None:
        mask = np.zeros(frame, dtype=bool)
        mask[int(v - half):int(v + half), int(u - half):int(u + half)] = True
    return {
        "class_id": class_id, "class_name": NAMES[class_id], "confidence": conf,
        "bbox": bbox, "mask": mask, "centroid": (int(round(u)), int(round(v))),
        "pixel": (int(round(u)), int(round(v))), "centroid_method": method,
    }


class TrackerHarness(unittest.TestCase):
    def setUp(self):
        self.config = TrackingConfig()
        self.tracker = ObjectTracker(self.config)
        self.t = 0.0

    def step(self, detections):
        self.t += DT
        return self.tracker.update(detections, timestamp=self.t)

    def only(self, state=None):
        tracks = [t for t in self.tracker.tracks if state is None or t.state == state]
        self.assertEqual(len(tracks), 1, f"expected one track, got {[t.to_dict() for t in tracks]}")
        return tracks[0]

    def lock_one(self, class_id=0, u=500, v=400):
        for _ in range(self.config.min_hits_to_confirm):
            self.step([det(class_id, u, v)])
        track = self.only()
        self.assertEqual(track.state, LOCKED)
        return track


class ContinuousAndFlickerTests(TrackerHarness):
    def test_01_continuous_detection_confirms_then_locks_with_stable_id(self):
        states = []
        for _ in range(6):
            self.step([det(0, 500, 400)])
            states.append(self.only().state)
        self.assertEqual(states[:3], [DETECTED, CONFIRMING, LOCKED])
        track = self.only()
        self.assertEqual(track.track_id, 1)
        self.assertEqual(track.locked_centroid, (500, 400))
        self.assertEqual(track.lock_confirmations, 3)
        self.assertAlmostEqual(track.lock_confidence["mean"], 0.9)
        self.assertTrue(track.is_locked)

    def test_02_single_missed_inference_keeps_lock(self):
        track = self.lock_one()
        self.step([])
        self.assertEqual(track.state, LOCKED)
        self.assertEqual(track.locked_centroid, (500, 400))
        self.assertEqual(track.misses, 1)
        self.step([det(0, 501, 400)])
        self.assertEqual(self.only().track_id, track.track_id)
        self.assertEqual(track.misses, 0)

    def test_03_several_misses_go_lost_but_not_removed_early(self):
        track = self.lock_one()
        for _ in range(self.config.max_missed_detections):
            self.step([])
            self.assertEqual(track.state, LOCKED)  # Misses within the allowance.
        self.step([])
        self.assertEqual(track.state, LOST)
        self.assertEqual(track.locked_centroid, (500, 400))  # Lock kept while LOST.
        # Still LOST until removed_timeout_seconds since last seen.
        while self.t + DT - track.last_seen < self.config.removed_timeout_seconds:
            self.step([])
            self.assertEqual(track.state, LOST)

    def test_04_reappearing_product_restores_same_track_and_lock(self):
        track = self.lock_one()
        for _ in range(5):
            self.step([])
        self.assertEqual(track.state, LOST)
        self.step([det(0, 502, 399)])
        self.assertEqual(track.state, LOCKED)
        self.assertEqual(track.locked_centroid, (500, 400))
        self.assertEqual(len(self.tracker.tracks), 1)
        self.assertEqual(self.only().track_id, track.track_id)

    def test_flicker_pattern_never_drops_locked_coordinate(self):
        track = self.lock_one()
        for i in range(20):
            self.step([det(0, 500, 400)] if i % 2 else [])  # Detected every other inference.
            self.assertEqual(track.state, LOCKED)
            self.assertEqual(track.locked_centroid, (500, 400))


class MultiObjectTests(TrackerHarness):
    def test_05_two_close_same_class_products_keep_separate_ids(self):
        frame = (1080, 1920)
        # 70 px apart (inside matching distance) but masks do not overlap.
        positions = {"a": (500, 400), "b": (570, 400)}
        for i in range(8):
            jitter = 2 if i % 2 else -2
            dets = [det(0, u + jitter, v, frame=frame) for u, v in positions.values()]
            self.step(dets[::-1] if i % 2 else dets)  # Order must not matter.
        tracks = sorted(self.tracker.tracks, key=lambda t: t.locked_centroid or (0, 0))
        self.assertEqual(len(tracks), 2)
        self.assertEqual([t.state for t in tracks], [LOCKED, LOCKED])
        # Median of the first jittered samples: within the ±2 px jitter of the true centre.
        for track, (u, v) in zip(tracks, positions.values()):
            self.assertLessEqual(abs(track.locked_centroid[0] - u), 2)
            self.assertEqual(track.locked_centroid[1], v)
            self.assertEqual(track.hits, 8)  # Every detection went to its own track.
        self.assertNotEqual(tracks[0].track_id, tracks[1].track_id)

    def test_05b_close_same_class_one_missing_is_not_stolen(self):
        a = det(0, 500, 400, frame=(1080, 1920))
        b = det(0, 570, 400, frame=(1080, 1920))
        for _ in range(3):
            self.step([a, b])
        ids = {t.locked_centroid: t.track_id for t in self.tracker.tracks}
        self.step([b])  # 'a' missed: its track must not grab 'b'.
        by_id = {t.track_id: t for t in self.tracker.tracks}
        self.assertEqual(len(by_id), 2)
        self.assertEqual(by_id[ids[(500, 400)]].misses, 1)
        self.assertEqual(by_id[ids[(570, 400)]].misses, 0)

    def test_06_touching_different_classes_are_never_merged(self):
        # Two 60 px products side by side: centroids 60 px apart, boxes touch.
        for _ in range(4):
            self.step([det(0, 500, 400), det(1, 560, 400)])
        tracks = {t.class_id: t for t in self.tracker.tracks}
        self.assertEqual(set(tracks), {0, 1})
        self.assertEqual(tracks[0].class_name, "circle")
        self.assertEqual(tracks[1].class_name, "square")
        self.assertEqual(tracks[0].locked_centroid, (500, 400))
        self.assertEqual(tracks[1].locked_centroid, (560, 400))

    def test_12_many_products_at_once_get_unique_stable_ids(self):
        layout = [(c % 3, 200 + 200 * c, 300 + 150 * (c % 2)) for c in range(7)]
        first_ids = None
        for _ in range(5):
            self.step([det(c, u, v) for c, u, v in layout])
            ids = sorted(t.track_id for t in self.tracker.tracks)
            first_ids = first_ids or ids
            self.assertEqual(ids, first_ids)
        self.assertEqual(len(set(first_ids)), 7)
        self.assertTrue(all(t.state == LOCKED for t in self.tracker.tracks))


class MovementAndJitterTests(TrackerHarness):
    def test_07_moved_product_is_unlocked_and_reconfirmed(self):
        track = self.lock_one()
        self.step([det(0, 530, 400)])  # First displaced observation: still suspected only.
        self.assertEqual(track.state, LOCKED)
        self.step([det(0, 531, 400)])
        self.assertEqual(track.state, MOVED)
        self.assertIsNone(track.locked_centroid)  # Old coordinate no longer used.
        self.assertEqual(track.previous_locked_centroid, (500, 400))
        self.step([det(0, 530, 401)])
        self.assertEqual(track.state, CONFIRMING)
        self.step([det(0, 530, 400)])
        self.assertEqual(track.state, LOCKED)
        self.assertEqual(track.locked_centroid, (530, 400))
        self.assertEqual(self.only().track_id, track.track_id)

    def test_07b_single_outlier_centroid_does_not_unlock(self):
        track = self.lock_one()
        self.step([det(0, 525, 400)])
        self.step([det(0, 500, 400)])
        self.assertEqual(track.state, LOCKED)
        self.assertEqual(track.locked_centroid, (500, 400))

    def test_08_small_jitter_locks_to_median_and_lock_is_steadier(self):
        noise = [(0, 0), (2, -1), (-2, 1), (1, 2), (-1, -2), (2, 2), (-2, -1), (1, -2)]
        locked_points = []
        for du, dv in noise:
            self.step([det(0, 500 + du, 400 + dv)])
            if self.only().locked_centroid is not None:
                locked_points.append(self.only().locked_centroid)
        track = self.only()
        self.assertEqual(track.state, LOCKED)
        self.assertEqual(track.locked_centroid, (500, 400))
        self.assertEqual(len(set(locked_points)), 1)  # Locked coordinate never moved.
        self.assertGreater(track.centroid_jitter_px(), 0.0)  # Per-frame centroid did.

    def test_08b_unstable_centroids_do_not_lock(self):
        for i in range(6):
            self.step([det(0, 500 + (12 if i % 2 else -12), 400)])
        self.assertIn(self.only().state, (CONFIRMING,))
        self.assertIsNone(self.only().locked_centroid)

    def test_low_confidence_detection_never_changes_locked_coordinate(self):
        self.tracker.config.confidence_threshold = 0.5
        track = self.lock_one()
        for _ in range(6):
            self.step([det(0, 505, 403, conf=0.3)])  # Weak: proves presence only.
        self.assertEqual(track.state, LOCKED)
        self.assertEqual(track.locked_centroid, (500, 400))
        self.assertEqual(track.misses, 0)


class DisappearanceAndInputTests(TrackerHarness):
    def test_09_product_gone_becomes_removed_then_purged(self):
        track = self.lock_one()
        seen = []
        for _ in range(20):
            self.step([])
            seen.append(track.state)
        self.assertIn(LOST, seen)
        self.assertEqual(track.state, REMOVED)
        self.assertGreaterEqual(track.state_changed_at - track.last_seen, self.config.removed_timeout_seconds)
        self.assertEqual(seen.index(REMOVED), seen.index(LOST) + seen.count(LOST))  # LOST precedes REMOVED.
        for _ in range(10):
            self.step([])
        self.assertEqual(self.tracker.tracks, [])

    def test_removed_product_reappearing_in_place_keeps_id_but_must_reconfirm(self):
        track = self.lock_one()
        for _ in range(15):
            self.step([])
        self.assertEqual(track.state, REMOVED)
        self.step([det(0, 502, 400)])
        self.assertEqual([t.track_id for t in self.tracker.tracks], [track.track_id])
        self.assertEqual(track.state, CONFIRMING)          # Not trusted as LOCKED yet.
        self.assertIsNone(track.locked_centroid)
        self.assertEqual(track.previous_locked_centroid, (500, 400))
        self.assertEqual(track.revivals, 1)
        self.step([det(0, 501, 400)])
        self.step([det(0, 501, 401)])
        self.assertEqual(track.state, LOCKED)

    def test_reidentification_window_expires_then_new_id(self):
        self.tracker.config.reidentify_seconds = 10.0
        track = self.lock_one()
        while self.t - track.last_seen < 6.0 + 10.0 + DT:  # removed_timeout + window
            self.step([])
        self.step([det(0, 500, 400)])
        self.assertEqual(self.only().track_id, track.track_id + 1)
        self.assertEqual(self.only().state, DETECTED)

    def test_removed_track_not_revived_by_other_class_or_far_detection(self):
        track = self.lock_one(class_id=0)
        for _ in range(15):
            self.step([])
        self.step([det(1, 500, 400), det(0, 800, 400)])
        ids = sorted(t.track_id for t in self.tracker.tracks if t.state != REMOVED)
        self.assertEqual(ids, [track.track_id + 1, track.track_id + 2])
        self.assertEqual(track.revivals, 0)

    def test_rarely_detected_stationary_circle_keeps_one_id(self):
        # Pattern from logs/tracks.csv: a circle detected only once every ~10-25 s.
        for i in range(200):
            self.step([det(0, 575, 207, conf=0.52)] if i % 30 == 0 else [])
        ids = {t.track_id for t in self.tracker._tracks}
        self.assertEqual(ids, {1})

    def test_unconfirmed_false_positive_is_discarded(self):
        self.step([det(2, 300, 300)])
        track = self.only()
        for _ in range(5):
            self.step([])
        self.assertEqual(track.state, REMOVED)
        self.assertIsNone(track.locked_centroid)

    def test_10_empty_inference_on_empty_tracker(self):
        self.assertEqual(self.step([]), [])
        self.assertEqual(self.tracker.last_stats["detections"], 0)

    def test_11_invalid_detections_and_empty_mask_fallback_are_ignored(self):
        bad_bbox = det(0, 100, 100)
        bad_bbox["bbox"] = [10, 10, 5, 5]
        nan_centroid = det(0, 200, 200)
        nan_centroid["centroid"] = (float("nan"), 3)
        missing_centroid = det(1, 300, 300)
        del missing_centroid["centroid"]
        fallback = det(2, 400, 400, method="bbox_center")  # Empty mask -> bbox centre.
        tracks = self.step([bad_bbox, nan_centroid, missing_centroid, fallback])
        self.assertEqual(tracks, [])
        self.assertEqual(self.tracker.last_stats["invalid"], 3)

    def test_bbox_fallback_keeps_lock_alive_without_moving_it(self):
        track = self.lock_one()
        for _ in range(6):
            self.step([det(0, 503, 401, method="bbox_center")])
        self.assertEqual(track.state, LOCKED)
        self.assertEqual(track.locked_centroid, (500, 400))


class ClassHandlingTests(TrackerHarness):
    def test_per_class_threshold_lets_low_confidence_circles_lock(self):
        self.tracker.config.class_confidence_thresholds = {"circle": 0.35}
        for _ in range(3):
            self.step([det(0, 644, 425, conf=0.40), det(1, 300, 300, conf=0.40)])
        circles = [t for t in self.tracker.tracks if t.class_id == 0]
        self.assertEqual(len(circles), 1)
        self.assertEqual(circles[0].state, LOCKED)
        # The square at 0.40 is still below the global 0.5: never a track.
        self.assertEqual([t for t in self.tracker.tracks if t.class_id == 1], [])

    def test_class_flicker_on_one_product_gives_one_track_with_majority_class(self):
        # Pattern from logs/tracks_c035.csv at (522, 570): triangle and square on one product.
        frame = (1080, 1920)
        seq = [[det(2, 522, 570, 0.60, frame=frame)],
               [det(2, 522, 570, 0.55, frame=frame), det(1, 522, 570, 0.69, frame=frame)],
               [det(1, 522, 570, 0.90, frame=frame)],
               [det(1, 522, 570, 0.88, frame=frame), det(2, 522, 570, 0.45, frame=frame)],
               [det(1, 522, 570, 0.92, frame=frame)],
               [det(1, 522, 570, 0.91, frame=frame)]]
        for dets in seq:
            self.step(dets)
            self.assertEqual(self.only().misses, 0)  # Other-class sighting is still presence.
        track = self.only()
        self.assertEqual(track.class_name, "square")
        self.assertGreaterEqual(track.class_conflicts, 1)
        self.assertEqual(track.track_id, 1)

    def test_same_frame_two_classes_on_one_product_create_one_track(self):
        frame = (1080, 1920)
        self.step([det(2, 522, 570, 0.60, frame=frame), det(1, 522, 570, 0.70, frame=frame)])
        track = self.only()
        self.assertEqual(track.class_name, "square")   # Strongest detection wins creation.
        self.assertTrue(track.class_uncertain)          # 0.70 / 1.30 < 0.8 share.


def triangle_mask(u, v, size=60, frame=(1080, 1920)):
    """Lower-left half of a square: what the model draws when it calls a square a triangle."""
    mask = np.zeros(frame, dtype=bool)
    half = size // 2
    for row in range(size):
        mask[v - half + row, u - half:u - half + row + 1] = True
    return mask


class WebcamLogRegressionTests(TrackerHarness):
    """Failure patterns found in logs/tracks_move.csv (2026-12-02 webcam session)."""

    def test_one_product_seen_as_two_classes_never_gets_two_ids(self):
        # IDs 51/53: one product reported as triangle AND square at (785, 267), both LOCKED.
        frame = (1080, 1920)
        for i in range(10):
            tri = det(2, 785, 268, 0.75, frame=frame)
            tri["mask"] = triangle_mask(785, 268)        # Mask IoU with the square is ~0.5.
            dets = [tri] + ([det(1, 785, 266, 0.65, frame=frame)] if i >= 2 else [])
            self.step(dets)
        live = [t for t in self.tracker.tracks if t.state != REMOVED]
        self.assertEqual(len(live), 1)
        self.assertEqual(live[0].track_id, 1)
        self.assertEqual(live[0].state, LOCKED)

    def test_hand_cut_partial_mask_of_hidden_product_is_absorbed(self):
        # IDs 6/9: the visible part of a covered square was called a triangle 28 px away.
        track = self.lock_one(class_id=1, u=845, v=430)
        for _ in range(5):
            self.step([det(2, 822, 417, 0.6, size=40)])   # Smaller, inside the square's box.
        self.assertEqual([t.track_id for t in self.tracker.tracks], [track.track_id])
        self.assertEqual(track.locked_centroid, (845, 430))  # Presence only: lock untouched.

    def test_product_moved_while_mislabelled_loses_its_lock(self):
        # ID 1 -> 10: a square pushed ~25 px by hand was reported as a triangle meanwhile.
        track = self.lock_one(class_id=1, u=1180, v=173)
        for _ in range(3):
            self.step([det(2, 1158, 185, 0.6)])            # Full-size box, other class.
        self.assertEqual(track.state, MOVED)
        self.assertIsNone(track.locked_centroid)            # Old coordinate is never kept.
        self.assertEqual(len([t for t in self.tracker.tracks if t.state != REMOVED]), 1)

    def test_duplicate_tracks_meeting_at_one_spot_are_merged_keeping_locked_id(self):
        square = self.lock_one(class_id=1, u=500, v=400)
        for _ in range(6):
            self.step([])                                  # Square hidden (LOST).
        self.step([det(2, 540, 400)])                      # Triangle seen 40 px away: new track.
        triangle_id = max(t.track_id for t in self.tracker.tracks)
        self.step([det(1, 535, 400), det(2, 540, 400)])    # Both now on the same spot.
        live = [t for t in self.tracker.tracks if t.state != REMOVED]
        self.assertEqual([t.track_id for t in live], [square.track_id])
        self.assertIn(triangle_id, square.merged_ids)
        self.assertEqual(self.tracker.last_stats["merged"], 1)

    def test_settled_small_shift_refreshes_lock_in_place(self):
        # IDs 4/5/6: table/camera shifted ~12 px; locks stayed wrong for 100+ s.
        track = self.lock_one(u=500, v=400)
        for _ in range(self.config.lock_refresh_samples):
            self.step([det(0, 511, 404)])
        self.assertEqual(track.state, LOCKED)
        self.assertEqual(track.locked_centroid, (511, 404))
        self.assertEqual(track.previous_locked_centroid, (500, 400))
        self.assertEqual(track.lock_refreshes, 1)
        self.assertEqual(self.only().track_id, track.track_id)

    def test_partial_occlusion_or_short_offset_does_not_drag_lock(self):
        track = self.lock_one(u=500, v=400)
        for _ in range(6):
            self.step([det(0, 510, 400, size=40)])         # Hand cuts the mask: box shrinks.
        self.assertEqual(track.locked_centroid, (500, 400))
        for _ in range(self.config.lock_refresh_samples - 1):
            self.step([det(0, 510, 400)])                  # Too few full-size samples.
        self.assertEqual(track.locked_centroid, (500, 400))
        self.assertEqual(track.lock_refreshes, 0)

    def test_scene_shift_is_reported_when_all_products_move_together(self):
        layout = [(1, 300, 300), (2, 500, 300), (1, 700, 300), (2, 900, 300)]
        for _ in range(3):
            self.step([det(c, u, v) for c, u, v in layout])
        self.step([det(c, u + 10, v - 3) for c, u, v in layout])
        self.assertEqual(self.tracker.last_stats["scene_shift"], 1)
        self.assertAlmostEqual(self.tracker.last_scene_shift["du"], 10.0)
        self.assertAlmostEqual(self.tracker.last_scene_shift["dv"], -3.0)

    def test_one_product_nudged_is_not_a_scene_shift(self):
        layout = [(1, 300, 300), (2, 500, 300), (1, 700, 300), (2, 900, 300)]
        for _ in range(3):
            self.step([det(c, u, v) for c, u, v in layout])
        moved = [(c, u + (10 if i == 0 else 0), v) for i, (c, u, v) in enumerate(layout)]
        self.step([det(c, u, v) for c, u, v in moved])
        self.assertEqual(self.tracker.last_stats["scene_shift"], 0)
        self.assertEqual(self.tracker.scene_shift_events, 0)

    def test_product_back_far_from_where_it_vanished_gets_new_id(self):
        # Revivals 30-48 px away: a new product near an old (maybe picked) spot must not
        # inherit the old ID.
        track = self.lock_one(u=500, v=400)
        for _ in range(15):
            self.step([])
        self.assertEqual(track.state, REMOVED)
        self.step([det(0, 540, 400)])
        self.assertEqual(track.revivals, 0)
        self.assertEqual([t.track_id for t in self.tracker.tracks if t.state != REMOVED],
                         [track.track_id + 1])

    def test_project_config_does_not_lock_sporadic_hits(self):
        # ID 9: 3 strong hits out of 5 inferences locked a ghost; project config needs 4 of 6.
        self.tracker = ObjectTracker(load_tracking_config(PROJECT_ROOT / "config" / "tracking_config.json"))
        for hit in [1, 1, 0, 0, 1, 0, 1, 0]:
            self.step([det(2, 820, 416, 0.6)] if hit else [])
            self.assertNotEqual(self.tracker.tracks[0].state if self.tracker.tracks else None, LOCKED)
        tracker = self.tracker
        for _ in range(4):
            self.step([det(1, 300, 300)])
        self.assertEqual([t.state for t in tracker.tracks if t.class_id == 1], [LOCKED])


class ConfigTests(unittest.TestCase):
    def test_project_config_loads(self):
        config = load_tracking_config(PROJECT_ROOT / "config" / "tracking_config.json")
        self.assertEqual(config.centroid_filter_method, "median")
        self.assertLess(config.movement_threshold_px, config.matching_distance_threshold_px)
        self.assertLess(config.cross_class_merge_distance_px, config.matching_distance_threshold_px)

    def test_inconsistent_thresholds_are_rejected(self):
        with self.assertRaises(ValueError):
            TrackingConfig(movement_threshold_px=80.0, matching_distance_threshold_px=60.0)
        with self.assertRaises(ValueError):
            TrackingConfig(min_hits_to_confirm=6, confirmation_window=5)
        with self.assertRaises(ValueError):
            TrackingConfig(centroid_filter_method="mode")
        with self.assertRaises(ValueError):
            TrackingConfig(reidentify_distance_px=80.0)
        with self.assertRaises(ValueError):
            TrackingConfig(lock_refresh_samples=7, confirmation_window=5)


if __name__ == "__main__":
    unittest.main()
