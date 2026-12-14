"""Session gating tests: serial mode must refuse until everything is configured.

All robot values here are TEST FIXTURES written to a temporary folder.
"""

import json
import tempfile
import unittest
from pathlib import Path

from src.calibration import save_calibration
from src.robot_session import RobotSessionError, build_session
from src.safety import save_roi
from tests.test_pick_manager import SIZE, raw_pixel_transform
from tests.test_robot_communication import FakeSerial

PROJECT = Path(__file__).resolve().parents[1]


def fixture_robot_config(dry_run=False):
    cfg = json.loads((PROJECT / "config" / "robot_config.json").read_text(encoding="utf-8"))
    cfg.update(workspace_polygon=[[-200, -150], [200, -150], [200, 150], [-200, 150]],
               z_limits_mm=[-400, -100], pick_z_mm=-300, max_check_error_mm=2.0, dry_run=dry_run,
               place_positions_mm={"circle": [150, 100, -280], "square": [150, 0, -280],
                                   "triangle": [150, -100, -280]},
               serial={"port": "COMX", "baud_rate": 9600},
               product_height_mm=0.0, parallax_height_mm=None)   # fixture calibration is at the pick plane
    cfg["protocol"].update(command_template="T {seq} {pick_x:.1f} {pick_y:.1f}", done_pattern=r"^D (?P<seq>\d+)$",
                           done_timeout_s=10.0)
    return cfg


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "config").mkdir()
        self.pick = self.root / "config" / "pick_config.json"
        self.pick.write_text((PROJECT / "config" / "pick_config.json").read_text(encoding="utf-8"), encoding="utf-8")
        self.robot = self.root / "config" / "robot_config.json"
        self.cal = self.root / "calibration" / "homography.json"

    def tearDown(self):
        self.tmp.cleanup()

    def build(self, mode, robot_cfg, confirm="YES"):
        self.robot.write_text(json.dumps(robot_cfg), encoding="utf-8")
        return build_session(mode, self.root, self.robot, self.pick, self.cal, None, self.root / "logs",
                             confirm=lambda _: confirm, serial_factory=FakeSerial)

    def test_project_defaults_refuse_serial_and_list_everything(self):
        project = json.loads((PROJECT / "config" / "robot_config.json").read_text(encoding="utf-8"))
        with self.assertRaises(RobotSessionError) as ctx:    # project config: dry_run gate
            self.build("serial", dict(project, dry_run=True))
        self.assertIn("dry_run", str(ctx.exception))
        cfg = dict(project, dry_run=True, workspace_polygon=None, max_check_error_mm=None,
                   serial={"port": None, "baud_rate": None},
                   protocol={k: None for k in project["protocol"]})
        cfg["protocol"].update(encoding="ascii", line_ending="\n")
        with self.assertRaises(RobotSessionError) as ctx:
            self.build("serial", cfg)
        msg = str(ctx.exception)
        for needle in ("dry_run", "workspace_polygon", "pick_z_mm", "command_template", "serial port",
                       "UNCALIBRATED", "ROI"):
            self.assertIn(needle, msg)

    def test_dry_run_always_starts_and_logs(self):
        cfg = json.loads((PROJECT / "config" / "robot_config.json").read_text(encoding="utf-8"))
        session = self.build("dry-run", cfg)
        self.assertEqual(session.link.name, "dry-run")
        self.assertFalse(session.manager.auto)
        session.close()
        self.assertTrue(list((self.root / "logs").glob("picks_*.csv")))

    def test_serial_needs_validated_calibration_roi_and_typed_yes(self):
        cfg = fixture_robot_config()
        with self.assertRaises(RobotSessionError):          # No calibration, no ROI yet.
            self.build("serial", cfg)
        save_calibration(self.cal, raw_pixel_transform().calibration)
        save_roi(self.root / "config" / "workspace_roi.json", [[0, 0], [1920, 0], [1920, 1080], [0, 1080]], SIZE)
        with self.assertRaises(RobotSessionError):
            self.build("serial", cfg, confirm="yes please")
        with self.assertRaises(RobotSessionError) as ctx:    # height needs a camera position
            self.build("serial", dict(cfg, product_height_mm=19.0))
        self.assertIn("camera position", str(ctx.exception))
        session = self.build("serial", cfg)
        self.assertTrue(session.link.real_robot)
        self.assertFalse(session.manager.auto)
        session.close()

    def test_serial_refused_while_dry_run_flag_true(self):
        save_calibration(self.cal, raw_pixel_transform().calibration)
        save_roi(self.root / "config" / "workspace_roi.json", [[0, 0], [1920, 0], [1920, 1080], [0, 1080]], SIZE)
        with self.assertRaises(RobotSessionError) as ctx:
            self.build("serial", fixture_robot_config(dry_run=True))
        self.assertIn("dry_run", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
