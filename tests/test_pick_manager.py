"""Task 5 tests: safety checks and the pick workflow (tracker + PickManager + links).

Robot geometry and protocol values here are TEST FIXTURES, not real robot data.
"""

import unittest

from src.calibration import CHECK, CalibrationPoint, fit_homography
from src.coordinate_transform import CoordinateTransform
from src.pick_manager import (ABORTED, FAILED_STILL_PRESENT, PICKED, TIMEOUT, PickManager)
from src.robot_communication import DryRunLink, SerialLink
from src.safety import (PickSafetyConfig, PixelROI, RobotGeometry, point_in_polygon, robot_reasons)
from src.tracking import ObjectTracker, TrackingConfig
from tests.test_robot_communication import FIXTURE, FakeSerial
from tests.test_tracking import det

SIZE = (1920, 1080)
DT = 0.5


def make_cfg(**kw):
    base = dict(min_lock_age_s=0.5, max_stale_s=1.0, require_roi=False, scene_stable_s=1.0,
                exclusion_radius_px=60, post_pick_exclusion_s=10, verify_settle_s=0.5,
                verify_window_s=1.0, verify_radius_px=40, verify_min_hits=2,
                max_auto_attempts=1, max_manual_attempts=3, dry_run_motion_s=2.0)
    base.update(kw)
    return PickSafetyConfig(**base)


def raw_pixel_transform():
    """Fixture calibration on raw pixels: X = (u - 960) / 4, Y = (v - 540) / 4 (mm)."""
    pts = [CalibrationPoint(f"p{i}", 960 + 4 * x, 540 + 4 * y, x, y)
           for i, (x, y) in enumerate([(-100, -60), (0, -60), (100, -60), (-100, 60), (0, 60), (100, 60)])]
    pts += [CalibrationPoint("c0", 960 + 4 * 50, 540 + 4 * 10, 50, 10, CHECK),
            CalibrationPoint("c1", 960 - 4 * 70, 540 + 4 * 30, -70, 30, CHECK)]
    return CoordinateTransform(fit_homography(pts, SIZE))


FIXTURE_GEOMETRY = RobotGeometry(
    workspace_polygon=[[-200, -150], [200, -150], [200, 150], [-200, 150]], z_limits_mm=[-400, -100],
    pick_z_mm=-300, place_positions_mm={"circle": [150, 100, -280], "square": [150, 0, -280],
                                        "triangle": [150, -100, -280]},
    max_check_error_mm=2.0, dry_run=False, product_height_mm=0.0)   # fixture: calibrated at pick plane


class Harness(unittest.TestCase):
    def build(self, link=None, transform=None, geometry=None, cfg=None, **mgr_kw):
        self.t = 0.0
        self.tracker = ObjectTracker(TrackingConfig())
        self.events = []
        self.mgr = PickManager(link or DryRunLink(2.0), transform or CoordinateTransform(),
                               geometry or RobotGeometry(), cfg or make_cfg(),
                               on_event=self.events.append, **mgr_kw)
        return self.mgr

    def step(self, dets, n=1):
        for _ in range(n):
            self.t += DT
            tracks = self.tracker.update(dets, timestamp=self.t)
            self.mgr.update(self.t, tracks, self.tracker.last_stats, SIZE)
        return self.tracker.tracks

    def settle(self, dets, n=6):
        return self.step(dets, n)       # Lock (3 hits) + scene stable (1 s) + lock age.


class DryRunWorkflowTests(Harness):
    def test_nothing_is_sent_without_operator_action(self):
        self.build()
        self.settle([det(1, 900, 500)], 12)
        self.assertEqual(self.mgr.jobs, [])
        self.assertIsNotNone(self.mgr.next_candidate)

    def test_pick_removed_product_is_verified_and_never_picked_again(self):
        self.build()
        self.settle([det(1, 900, 500)])
        self.mgr.request_pick()
        self.step([det(1, 900, 500)])
        job = self.mgr.active
        self.assertIsNotNone(job)
        self.assertIsNone(job.robot_xy)                      # Uncalibrated dry-run.
        self.assertTrue(any("uncalibrated" in w.lower() or "calibration" in w.lower() for w in job.warnings))
        self.step([], 10)                                     # Operator removes the product.
        self.assertEqual(job.state, PICKED)
        self.assertIn(job.track_id, self.mgr.picked_ids)
        # A product put back on the same spot within the exclusion time is not picked.
        self.mgr.auto = True
        self.settle([det(1, 902, 500)], 8)
        self.assertEqual(len(self.mgr.jobs), 1)

    def test_product_still_present_after_done_is_failed_and_not_auto_retried(self):
        self.build(cfg=make_cfg(post_pick_exclusion_s=1.0))
        self.settle([det(1, 900, 500)])
        self.mgr.auto = True
        self.step([det(1, 900, 500)], 12)
        self.assertEqual(self.mgr.jobs[0].state, FAILED_STILL_PRESENT)
        self.step([det(1, 900, 500)], 10)
        self.assertEqual(len(self.mgr.jobs), 1)               # max_auto_attempts = 1.
        self.mgr.request_pick()                               # Operator retries explicitly.
        self.step([det(1, 900, 500)])
        self.assertEqual(len(self.mgr.jobs), 2)

    def test_occluded_by_arm_then_back_in_place_is_failed_not_picked(self):
        self.build()
        self.settle([det(1, 900, 500)])
        self.mgr.request_pick()
        self.step([det(1, 900, 500)])
        job = self.mgr.active
        self.step([], 4)                                      # Arm hides the product.
        self.step([det(1, 900, 500)], 8)                      # Arm leaves: product still there.
        self.assertEqual(job.state, FAILED_STILL_PRESENT)
        self.assertNotIn(job.track_id, self.mgr.picked_ids)

    def test_one_job_at_a_time_and_neighbour_waits(self):
        self.build()
        dets = [det(1, 600, 500), det(2, 1200, 500)]
        self.settle(dets)
        self.mgr.auto = True
        self.step(dets)
        self.assertEqual(len(self.mgr.jobs), 1)
        first = self.mgr.jobs[0].track_id
        self.step([d for d in dets if d["centroid"][0] != (600 if first == 1 else 1200)], 12)
        self.assertEqual(self.mgr.jobs[0].state, PICKED)
        self.assertEqual(len(self.mgr.jobs), 2)
        self.assertNotEqual(self.mgr.jobs[1].track_id, first)

    def test_busy_scene_blocks_new_picks(self):
        self.build()
        self.settle([det(1, 900, 500)])
        self.mgr.auto = True
        self.step([det(1, 900, 500), det(2, 300, 300)])       # Hand brings a new object: new track.
        self.assertEqual(self.mgr.jobs, [])
        self.assertTrue(any("scene busy" in r for r in self.mgr.blocked[1]))

    def test_estop_aborts_and_disables_auto(self):
        self.build()
        self.settle([det(1, 900, 500)])
        self.mgr.auto = True
        self.step([det(1, 900, 500)])
        job = self.mgr.active
        self.mgr.emergency_stop(self.t)
        self.assertEqual(job.state, ABORTED)
        self.assertFalse(self.mgr.auto)
        self.step([det(1, 900, 500)], 6)
        self.mgr.request_pick()
        self.step([det(1, 900, 500)])
        self.assertEqual(len(self.mgr.jobs), 1)               # Blocked until SPACE clears E-stop.

    def test_roi_blocks_products_outside(self):
        roi = PixelROI([[0, 0], [800, 0], [800, 1080], [0, 1080]], SIZE)
        self.build(cfg=make_cfg(require_roi=True))
        self.mgr.roi = roi
        self.settle([det(1, 900, 500)])
        self.mgr.request_pick()
        self.step([det(1, 900, 500)])
        self.assertEqual(self.mgr.jobs, [])
        self.assertIn("outside pick ROI", self.mgr.blocked[1])
        refused = [e for e in self.events if e["event"] == "pick_refused"]
        self.assertTrue(refused and "outside pick ROI" in refused[-1]["message"])   # logged + printed

    def test_every_locked_product_shows_mm_and_the_exact_command(self):
        from src.robot_communication import ProtocolConfig
        proto = ProtocolConfig(command_template="{pick_x:g} {pick_y:g} 15 157.6 12.9 35", line_ending="\r",
                               no_done_wait_s=10.0)
        geometry = RobotGeometry(product_height_mm=0.0)
        self.build(link=DryRunLink(2.0, proto), transform=raw_pixel_transform(), geometry=geometry)
        self.settle([det(1, 1160, 580)])
        info = self.mgr.targets[1]
        self.assertEqual(info["xy"], (50.0, 10.0))
        self.assertEqual(info["wire"], "50 10 15 157.6 12.9 35")
        self.assertEqual(info["reasons"], [])
        self.mgr.request_pick()
        self.step([det(1, 1160, 580)])
        self.assertEqual(self.mgr.jobs[0].wire, "50 10 15 157.6 12.9 35")

    def test_uncertain_class_does_not_block_when_the_shape_is_not_sent(self):
        from src.robot_communication import ProtocolConfig
        xy_only = ProtocolConfig(command_template="{pick_x:g} {pick_y:g}", no_done_wait_s=5.0)
        with_shape = ProtocolConfig(command_template="{pick_x:g} {pick_y:g} {class_id}", no_done_wait_s=5.0)
        from unittest import mock
        import src.pick_manager as pm
        real = pm.vision_reasons
        with mock.patch.object(pm, "vision_reasons", lambda *a, **k: real(*a, **k) + ["class uncertain"]):
            for proto, blocked in ((xy_only, False), (with_shape, True)):
                self.build(link=DryRunLink(2.0, proto), transform=raw_pixel_transform(),
                           geometry=RobotGeometry(product_height_mm=0.0))
                self.settle([det(1, 1160, 580)])
                self.assertEqual("class uncertain" in self.mgr.blocked.get(1, []), blocked)


    def test_home_key_and_start_after_estop(self):
        from src.robot_communication import ProtocolConfig
        proto = ProtocolConfig(command_template="{class_word} {pick_x:g} {pick_y:g}",
                               class_words={"square": "VUONG"}, stop_command="STOP",
                               start_command="START", home_command="HOME", no_done_wait_s=5.0)
        self.build(link=DryRunLink(2.0, proto), transform=raw_pixel_transform(),
                   geometry=RobotGeometry(product_height_mm=0.0))
        self.mgr.home(0.0)
        self.assertIn("HOME", self.mgr.message)
        self.mgr.emergency_stop(0.0)
        self.mgr.toggle_pause(0.1)                                  # clear E-STOP -> START
        self.assertTrue(any(e["event"] == "start" for e in self.events))
        self.settle([det(1, 1160, 580)])
        self.assertEqual(self.mgr.targets[1]["wire"], "VUONG 50 10")


class FastCycleTests(Harness):
    """Serial replies read every frame; verification judged only on frames captured after DONE."""

    def start_job(self, **cfg):
        from src.robot_communication import ProtocolConfig
        proto = ProtocolConfig(command_template="{class_word} {pick_x:g} {pick_y:g}",
                               class_words={"square": "VUONG"}, ack_pattern=r"^ACK VUONG",
                               done_pattern=r"^DONE\b", ack_timeout_s=2.0, done_timeout_s=20.0)
        link = SerialLink("COMX", 115200, proto, serial_factory=FakeSerial).open()
        geometry = RobotGeometry(workspace_polygon=[[-200, -150], [200, -150], [200, 150], [-200, 150]],
                                 max_check_error_mm=3.0, dry_run=False, product_height_mm=0.0)
        self.build(link=link, transform=raw_pixel_transform(), geometry=geometry,
                   cfg=make_cfg(verify_settle_s=0.5, verify_window_s=1.0, verify_min_hits=2, **cfg),
                   ack_timeout_s=2.0, done_timeout_s=20.0)
        self.settle([det(1, 1160, 580)])
        self.mgr.request_pick()
        self.step([det(1, 1160, 580)])
        self.assertEqual(link._ser.written[-1], b"VUONG 50 10\n")
        return link

    def test_ack_and_done_are_seen_between_inferences(self):
        link = self.start_job()
        link._ser.rx = b"ACK VUONG\rDONE\r"
        self.mgr.poll_link(self.t + 0.03)                 # display-rate poll, no new inference
        job = self.mgr.jobs[0]
        self.assertEqual(job.state, "VERIFYING")
        self.assertAlmostEqual(job.done_at, self.t + 0.03)

    def test_frames_captured_before_done_never_count(self):
        link = self.start_job()
        link._ser.rx = b"ACK VUONG\rDONE\r"
        self.mgr.poll_link(self.t)
        done = self.mgr.jobs[0].done_at
        # Late results of OLD frames (product still visible) arrive after DONE: ignored.
        for k in range(4):
            tracks = self.tracker.update([det(1, 1160, 580)], timestamp=done + 0.6 + 0.1 * k)
            self.mgr.update(done + 0.6 + 0.1 * k, tracks, self.tracker.last_stats, SIZE, frame_time=done - 0.1)
        self.assertEqual(self.mgr.jobs[0].presence_hits, 0)
        # Fresh frames: the spot is empty -> PICKED.
        for k in range(6):
            t = done + 0.6 + 0.3 * k
            tracks = self.tracker.update([], timestamp=t)
            self.mgr.update(t, tracks, self.tracker.last_stats, SIZE, frame_time=t)
        self.assertEqual(self.mgr.jobs[0].state, PICKED)

    def test_too_few_frames_means_timeout_not_picked(self):
        link = self.start_job()
        link._ser.rx = b"ACK VUONG\rDONE\r"
        self.mgr.poll_link(self.t)
        done = self.mgr.jobs[0].done_at
        tracks = self.tracker.update([], timestamp=done + 0.7)
        self.mgr.update(done + 0.7, tracks, self.tracker.last_stats, SIZE, frame_time=done + 0.7)
        tracks = self.tracker.update([], timestamp=done + 5.0)    # AI stalled, window long over
        self.mgr.update(done + 5.0, tracks, self.tracker.last_stats, SIZE, frame_time=done + 5.0)
        self.assertEqual(self.mgr.jobs[0].state, TIMEOUT)
        self.assertTrue(self.mgr.paused)


class RealRobotGateTests(Harness):
    def serial(self):
        return SerialLink("COMX", 9600, FIXTURE, serial_factory=FakeSerial).open()

    def test_uncalibrated_real_robot_never_sends(self):
        link = self.serial()
        self.build(link=link, geometry=FIXTURE_GEOMETRY)
        self.settle([det(1, 960, 540)])
        self.mgr.request_pick()
        self.step([det(1, 960, 540)])
        self.assertEqual(link._ser.written, [])
        self.assertTrue(any("UNCALIBRATED" in r for r in self.mgr.blocked[1]))

    def test_calibrated_command_carries_mm_and_waits_for_done(self):
        link = self.serial()
        self.build(link=link, transform=raw_pixel_transform(), geometry=FIXTURE_GEOMETRY,
                   ack_timeout_s=FIXTURE.ack_timeout_s, done_timeout_s=FIXTURE.done_timeout_s)
        self.settle([det(1, 1160, 580)])
        self.mgr.request_pick()
        self.step([det(1, 1160, 580)])
        self.assertEqual(link._ser.written[-1], b"T 1 50.0 10.0 -300.0 150.0 0.0 -280.0\n")
        link._ser.rx = b"A 1\nD 1\n"
        self.step([], 6)
        self.assertEqual(self.mgr.jobs[0].state, PICKED)

    def test_shape_and_xy_only_protocol_without_done_reply(self):
        from src.robot_communication import ProtocolConfig
        proto = ProtocolConfig(command_template="P,{seq},{class_id},{pick_x:.1f},{pick_y:.1f}",
                               ack_pattern=r"^A,(?P<seq>\d+)", ack_timeout_s=1.0, no_done_wait_s=2.0)
        link = SerialLink("COMX", 115200, proto, serial_factory=FakeSerial).open()
        geometry = RobotGeometry(workspace_polygon=[[-130, -130], [130, -130], [130, 130], [-130, 130]],
                                 max_check_error_mm=3.0, dry_run=False, product_height_mm=0.0)
        self.assertEqual(geometry.missing(need_z=False, need_place=False), [])
        self.build(link=link, transform=raw_pixel_transform(), geometry=geometry,
                   ack_timeout_s=1.0, assume_done_after_s=2.0)
        self.settle([det(1, 1160, 580)])
        self.mgr.request_pick()
        self.step([det(1, 1160, 580)])
        self.assertEqual(link._ser.written[-1], b"P,1,1,50.0,10.0\n")      # square = class 1
        link._ser.rx = b"A,1\n"
        self.step([], 8)                                                   # no DONE line ever
        self.assertEqual(self.mgr.jobs[0].state, PICKED)
        self.assertTrue(any(e["event"] == "assumed_done" for e in self.events))

    def test_product_height_without_camera_position_is_blocked(self):
        from dataclasses import replace
        link = self.serial()
        self.build(link=link, transform=raw_pixel_transform(),
                   geometry=replace(FIXTURE_GEOMETRY, product_height_mm=19.0))
        self.settle([det(1, 1160, 580)])
        self.mgr.request_pick()
        self.step([det(1, 1160, 580)])
        self.assertEqual(link._ser.written, [])
        self.assertTrue(any("camera position" in r for r in self.mgr.blocked[1]))
        self.assertIn("product_height_mm", RobotGeometry().missing())

    def test_parallax_height_precedence(self):
        g = RobotGeometry(product_height_mm=19.0)
        self.assertEqual(g.parallax_height_for("circle"), 19.0)            # fallback: product height
        g = RobotGeometry(product_height_mm=19.0, parallax_height_mm=10.0,
                          parallax_height_mm_by_class={"triangle": 12.0, "square": None})
        self.assertEqual(g.parallax_height_for("circle"), 10.0)
        self.assertEqual(g.parallax_height_for("square"), 10.0)
        self.assertEqual(g.parallax_height_for("triangle"), 12.0)
        self.assertEqual(sorted(g.heights_in_use()), [10.0, 12.0, 19.0])
        self.assertNotIn("product_height_mm", RobotGeometry(parallax_height_mm=10.0).missing())
        with self.assertRaises(ValueError):
            RobotGeometry(parallax_height_mm=-1.0)

    def test_target_uses_parallax_height_not_product_height(self):
        from dataclasses import replace
        from src.calibration import lift_to_height
        camera = (-250.0, -120.0, 400.0)                                   # fixture camera centre
        pts = [CalibrationPoint(f"p{i}", 960 + 4 * x, 540 + 4 * y, x, y)
               for i, (x, y) in enumerate([(-100, -60), (0, -60), (100, -60), (-100, 60), (0, 60), (100, 60)])]
        pts += [CalibrationPoint("c0", 960 + 200, 540 + 40, 50, 10, CHECK),
                CalibrationPoint("c1", 960 - 280, 540 + 120, -70, 30, CHECK)]
        transform = CoordinateTransform(fit_homography(pts, SIZE, camera_center_mm=camera))
        geometry = replace(FIXTURE_GEOMETRY, product_height_mm=19.0, parallax_height_mm=10.0)
        self.build(transform=transform, geometry=geometry)
        self.settle([det(1, 1160, 580)])                                   # ground point (50, 10) mm
        xy = self.mgr.targets[1]["xy"]
        expected = lift_to_height([(50.0, 10.0)], camera, 10.0)[0]
        self.assertAlmostEqual(xy[0], expected[0], places=3)
        self.assertAlmostEqual(xy[1], expected[1], places=3)
        at_19 = lift_to_height([(50.0, 10.0)], camera, 19.0)[0]
        self.assertGreater(abs(xy[0] - at_19[0]) + abs(xy[1] - at_19[1]), 0.5)

    # Fixture bins (NOT the real ones): circle bin far from both products, square bin near the square.
    BINS = {"circle": [150.0, 100.0], "square": [-80.0, -50.0], "triangle": [150.0, -100.0]}
    CIRCLE = (0, 560, 300)        # robot (-100, -60): ~291 mm from the circle bin
    SQUARE = (1, 680, 380)        # robot (-70, -40): ~14 mm from the square bin

    def order_harness(self, **cfg):
        from dataclasses import replace
        self.build(transform=raw_pixel_transform(), geometry=replace(FIXTURE_GEOMETRY, bin_positions_mm=self.BINS),
                   cfg=make_cfg(**cfg))

    def test_nearest_bin_picks_product_closest_to_its_own_bin(self):
        self.order_harness(selection_order="nearest_bin")
        self.settle([det(*self.CIRCLE), det(*self.SQUARE)], 8)
        self.assertEqual(self.mgr.next_candidate, 2)                     # square (ID 2), not the older ID 1

    def test_oldest_lock_order_is_unchanged(self):
        self.order_harness(selection_order="oldest_lock")
        self.settle([det(*self.CIRCLE), det(*self.SQUARE)], 8)
        self.assertEqual(self.mgr.next_candidate, 1)

    def test_nearest_bin_without_bin_falls_back_to_oldest_lock(self):
        from dataclasses import replace
        self.build(transform=raw_pixel_transform(),
                   geometry=replace(FIXTURE_GEOMETRY, bin_positions_mm={"circle": self.BINS["circle"]}),
                   cfg=make_cfg(selection_order="nearest_bin"))
        self.settle([det(*self.CIRCLE), det(*self.SQUARE)], 8)
        self.assertEqual(self.mgr.next_candidate, 1)                     # square bin unknown -> after circle

    def test_max_wait_puts_long_waiting_product_first(self):
        for wait, expected in ((None, 2), (2.0, 1)):
            with self.subTest(max_wait_s=wait):
                self.order_harness(selection_order="nearest_bin", max_wait_s=wait)
                self.settle([det(*self.CIRCLE)], 6)                      # circle locked first
                self.settle([det(*self.CIRCLE), det(*self.SQUARE)], 8)   # then the square arrives
                self.assertEqual(self.mgr.next_candidate, expected)

    def test_bin_positions_must_be_xy(self):
        with self.assertRaises(ValueError):
            RobotGeometry(bin_positions_mm={"circle": [1.0, 2.0, 3.0]})
        with self.assertRaises(ValueError):
            make_cfg(selection_order="nearest")

    def test_target_outside_workspace_is_blocked(self):
        link = self.serial()
        self.build(link=link, transform=raw_pixel_transform(), geometry=FIXTURE_GEOMETRY)
        self.settle([det(1, 1900, 540)])                      # X = 235 mm > 200 mm limit.
        self.mgr.request_pick()
        self.step([det(1, 1900, 540)])
        self.assertEqual(link._ser.written, [])
        self.assertTrue(any("outside robot workspace" in r for r in self.mgr.blocked[1]))

    def test_missing_done_reply_times_out_and_pauses(self):
        link = self.serial()
        self.build(link=link, transform=raw_pixel_transform(), geometry=FIXTURE_GEOMETRY,
                   ack_timeout_s=1.0, done_timeout_s=3.0)
        self.settle([det(1, 1160, 580)])
        self.mgr.auto = True
        self.step([det(1, 1160, 580)])
        link._ser.rx = b"A 1\n"
        self.step([det(1, 1160, 580)], 10)
        self.assertEqual(self.mgr.jobs[0].state, TIMEOUT)
        self.assertFalse(self.mgr.auto)
        self.assertTrue(self.mgr.paused)
        self.assertEqual(len(self.mgr.jobs), 1)


class PipelineTests(Harness):
    """pipeline_depth 2: one command running + one queued in the firmware (QUEUED reply).
    Reply lines are the real firmware's (docs/LOG_PHAN_HOI_LENH_UART.md); no job numbers."""

    FAR = [det(1, 760, 540), det(1, 1160, 540)]        # X = -50 and +50 mm: 100 mm apart

    def build_pipeline(self, queued=True, **cfg):
        from src.robot_communication import ProtocolConfig
        proto = ProtocolConfig(command_template="{class_word} {pick_x:g} {pick_y:g}", line_ending="\r",
                               class_words={"circle": "TRON", "square": "VUONG", "triangle": "TAMGIAC"},
                               stop_command="STOP", ack_pattern=r"^(ACK PICK|QUEUED)\b",
                               queued_pattern=r"^QUEUED\b" if queued else None,
                               done_pattern=r"^DONE PICK\b", error_pattern=r"^ERR",
                               ack_timeout_s=2.0, done_timeout_s=20.0)
        self.link = SerialLink("COMX", 115200, proto, serial_factory=FakeSerial).open()
        geometry = RobotGeometry(workspace_polygon=[[-200, -150], [200, -150], [200, 150], [-200, 150]],
                                 max_check_error_mm=3.0, dry_run=False, product_height_mm=0.0)
        base = dict(pipeline_depth=2, max_auto_attempts=None)
        base.update(cfg)
        self.build(link=self.link, transform=raw_pixel_transform(), geometry=geometry, cfg=make_cfg(**base),
                   ack_timeout_s=2.0, done_timeout_s=20.0)

    def reply(self, *lines):
        self.link._ser.rx += ("\r".join(lines) + "\r").encode("ascii")

    def written(self):
        return [w.decode("ascii") for w in self.link._ser.written]

    def start_two(self):
        self.build_pipeline()
        self.settle(self.FAR)
        self.mgr.auto = True
        self.step(self.FAR)
        self.step(self.FAR)
        self.assertEqual(self.written(), ["VUONG -50 0\r", "VUONG 50 0\r"])   # 2nd sent before any reply
        self.reply("> VUONG -50 0", "ACK PICK A tip=(-50.00, 0.00, -316.00)",
                   "> VUONG 50 0", "QUEUED SORT H2 VUONG (1/1)")
        self.step(self.FAR)
        self.assertEqual([j.state for j in self.mgr.jobs], ["EXECUTING", "QUEUED"])

    def test_next_command_is_queued_while_the_first_runs(self):
        self.start_two()
        one, two = self.mgr.jobs
        self.reply("DONE PICK 2.71 s | cho tai tip=(157.60, 12.90, -262.00)",
                   "> SORT (tu hang doi)", "ACK PICK A tip=(50.00, 0.00, -316.00)")
        self.step([self.FAR[1]])                       # product 1 is gone, the arm goes to product 2
        self.assertEqual((one.state, two.state), ("VERIFYING", "EXECUTING"))
        self.step([self.FAR[1]], 3)
        self.assertEqual(one.state, PICKED)            # verified while the robot works on #2
        self.reply("DONE PICK 2.90 s | cho tai tip=(157.60, 12.90, -262.00)")
        self.step([], 4)
        self.assertEqual(two.state, PICKED)
        self.assertEqual(len(self.mgr.jobs), 2)
        self.assertEqual(len(self.written()), 2)
        order = [(e["event"], e["job_id"]) for e in self.events if e["event"] in ("sent", "done")]
        self.assertEqual(order, [("sent", 1), ("sent", 2), ("done", 1), ("done", 2)])

    def test_never_more_than_one_queued_command(self):
        self.build_pipeline()
        dets = [det(1, 660, 540), det(1, 960, 540), det(1, 1260, 540)]   # X = -75, 0, 75 mm
        self.settle(dets)
        self.mgr.auto = True
        self.step(dets, 4)
        self.assertEqual(len(self.written()), 2)       # the firmware would answer ERR BUSY to a 3rd

    def test_neighbour_closer_than_40_mm_waits_for_the_first(self):
        self.build_pipeline()
        dets = [det(1, 900, 540), det(1, 1000, 540)]   # X = -15 and +10 mm: 25 mm apart
        self.settle(dets)
        self.mgr.auto = True
        self.step(dets, 3)
        self.assertEqual(len(self.mgr.jobs), 1)
        self.assertIn("within 40 mm of job #1", self.mgr.blocked[2])
        self.reply("ACK PICK A tip=(-15.00, 0.00, -316.00)", "DONE PICK 2.5 s | cho tai tip=(1, 2, 3)")
        self.step([dets[1]], 4)
        self.assertEqual(self.mgr.jobs[0].state, PICKED)
        self.assertEqual(len(self.mgr.jobs), 2)        # now the neighbour goes
        self.assertEqual(self.written()[-1], "VUONG 10 0\r")

    def test_arm_hid_the_spot_then_the_product_is_back_so_it_is_picked_again(self):
        self.build_pipeline()
        p = det(1, 760, 540)
        self.settle([p])
        self.mgr.auto = True
        self.step([p])
        self.reply("ACK PICK A tip=(-50.00, 0.00, -316.00)", "DONE PICK 2.71 s | cho tai tip=(1, 2, 3)")
        self.step([], 4)                               # arm over the spot during the check
        self.assertEqual(self.mgr.jobs[0].state, PICKED)
        self.step([p], 10)                             # arm gone: the product never left
        self.assertTrue(any(e["event"] == "pick_missed" for e in self.events))
        self.assertEqual(self.mgr.jobs[0].state, FAILED_STILL_PRESENT)
        self.assertEqual(len(self.mgr.jobs), 2)        # picked again (no attempt limit)
        self.assertEqual(self.written(), ["VUONG -50 0\r", "VUONG -50 0\r"])

    def test_product_present_at_the_check_is_retried_until_gone(self):
        self.build_pipeline()
        p = det(1, 760, 540)
        self.settle([p])
        self.mgr.auto = True
        for attempt in range(3):
            self.step([p])
            self.reply("ACK PICK A tip=(-50.00, 0.00, -316.00)", "DONE PICK 2.71 s | cho tai tip=(1, 2, 3)")
            self.step([p], 4)
            self.assertEqual(self.mgr.jobs[attempt].state, FAILED_STILL_PRESENT)
        self.assertGreaterEqual(len(self.mgr.jobs), 3)

    def test_product_put_down_while_the_robot_runs_waits_for_a_stable_scene(self):
        self.build_pipeline()
        a, b = self.FAR
        self.settle([a])
        self.mgr.auto = True
        self.step([a])
        self.reply("ACK PICK A tip=(-50.00, 0.00, -316.00)")
        self.step([a, b], 3)                           # a hand puts b down during the motion
        self.assertEqual(len(self.mgr.jobs), 1)        # new track -> scene busy, then lock too recent
        self.assertIn("lock too recent", self.mgr.blocked[2])
        self.step([a, b], 1)                           # b LOCKED 0.5 s and the scene quiet for 1 s
        self.assertEqual(len(self.mgr.jobs), 2)
        self.assertEqual(self.written()[-1], "VUONG 50 0\r")

    def test_robot_error_cancels_both_and_pauses(self):
        self.start_two()
        self.reply("ERR LIMIT M2 | cong tac bi cham ngoai y muon -> dung ngay, can HOME lai")
        self.step(self.FAR)
        self.assertEqual([j.state for j in self.mgr.jobs], ["FAILED_ROBOT_ERROR"] * 2)
        self.assertFalse(self.mgr.auto)
        self.assertTrue(self.mgr.paused)

    def test_emergency_stop_aborts_both(self):
        self.start_two()
        self.mgr.emergency_stop(self.t)
        self.assertEqual([j.state for j in self.mgr.jobs], [ABORTED, ABORTED])
        self.assertEqual(self.written()[-1], "STOP\r")
        self.assertEqual(self.mgr.inflight, [])

    def test_queued_command_that_never_starts_times_out(self):
        self.start_two()
        self.reply("DONE PICK 2.71 s | cho tai tip=(1, 2, 3)")       # ...but no ACK PICK for #2
        self.step([self.FAR[1]], 6)
        self.assertEqual(self.mgr.jobs[1].state, TIMEOUT)
        self.assertFalse(self.mgr.auto)

    def test_auto_turns_off_when_the_plate_is_empty(self):
        self.build_pipeline(stop_when_empty_s=1.0)
        p = det(1, 760, 540)
        self.settle([p])
        self.mgr.auto = True
        self.mgr.toggle_auto(); self.mgr.toggle_auto()   # operator START: auto ON
        self.step([p])
        self.reply("ACK PICK A tip=(-50.00, 0.00, -316.00)", "DONE PICK 2.71 s | cho tai tip=(1, 2, 3)")
        self.step([], 8)
        self.assertTrue(self.mgr.auto)                   # still watching the picked spot
        self.step([], 12)
        self.assertFalse(self.mgr.auto)
        self.assertTrue(any(e["event"] == "plate_empty" for e in self.events))

    def test_empty_plate_before_any_pick_keeps_auto_on(self):
        self.build_pipeline(stop_when_empty_s=1.0)
        self.mgr.toggle_auto()
        self.step([], 10)
        self.assertTrue(self.mgr.auto)

    def test_firmware_without_queue_reply_stays_one_at_a_time(self):
        self.build_pipeline(queued=False)
        self.assertEqual(self.mgr.depth, 1)
        self.settle(self.FAR)
        self.mgr.auto = True
        self.step(self.FAR, 3)
        self.assertEqual(len(self.written()), 1)

    def test_dry_run_robot_queues_like_the_firmware(self):
        self.build(link=DryRunLink(2.0), transform=raw_pixel_transform(),
                   geometry=RobotGeometry(product_height_mm=0.0),
                   cfg=make_cfg(pipeline_depth=2, max_auto_attempts=None))
        self.settle(self.FAR)
        self.mgr.auto = True
        self.step(self.FAR, 3)                         # both sent; replies read on the next update
        self.assertEqual([j.state for j in self.mgr.jobs], ["EXECUTING", "QUEUED"])
        self.step([self.FAR[1]], 5)                    # 1 DONE after 2 s, 2 starts at once
        self.assertEqual([j.state for j in self.mgr.jobs], [PICKED, "EXECUTING"])
        self.step([], 6)
        self.assertEqual([j.state for j in self.mgr.jobs], [PICKED, PICKED])


class SafetyHelperTests(unittest.TestCase):
    def test_point_in_polygon_with_edges(self):
        square = [[0, 0], [10, 0], [10, 10], [0, 10]]
        self.assertTrue(point_in_polygon((5, 5), square))
        self.assertTrue(point_in_polygon((10, 5), square))
        self.assertFalse(point_in_polygon((11, 5), square))

    def test_robot_reasons_lists_every_missing_value(self):
        reasons = robot_reasons(None, None, None, RobotGeometry(), "UNCALIBRATED")
        self.assertIn("UNCALIBRATED", reasons)
        self.assertTrue(any("pick_z_mm" in r for r in reasons))
        self.assertTrue(any("place position" in r for r in reasons))
        self.assertTrue(any("z_limits_mm" in r for r in reasons))
        self.assertEqual(robot_reasons((0, 0), -300, (150, 0, -280), FIXTURE_GEOMETRY), [])
        self.assertTrue(robot_reasons((0, 0), -50, (150, 0, -280), FIXTURE_GEOMETRY))   # Z out of limits.


if __name__ == "__main__":
    unittest.main()
