"""Robot link tests. No serial port is opened: SerialLink gets a fake serial object.

The protocol strings below are TEST FIXTURES only; the real format is whatever the
user's STM32 firmware defines in config/robot_config.json.
"""

import tempfile
import unittest
from pathlib import Path

from src.robot_communication import (ACK, DONE, ERROR, INFO, DryRunLink, ProtocolConfig, RobotCommand,
                                     RobotLinkError, SerialLink, load_env_file, load_protocol,
                                     resolve_serial_settings)

FIXTURE = ProtocolConfig(command_template="T {seq} {pick_x:.1f} {pick_y:.1f} {pick_z:.1f} "
                                          "{place_x:.1f} {place_y:.1f} {place_z:.1f}",
                         stop_command="T_STOP", ack_pattern=r"^A (?P<seq>\d+)$",
                         done_pattern=r"^D (?P<seq>\d+)$", error_pattern=r"^E (?P<seq>\d+)",
                         ack_timeout_s=1.0, done_timeout_s=10.0)


def cmd(seq=1, complete=True):
    xy = (12.34, -5.0) if complete else (None, None)
    return RobotCommand(seq, 7, 1, "square", xy[0], xy[1], -300.0, 100.0, 50.0, -280.0)


class FakeSerial:
    def __init__(self, port, baud, timeout=None, write_timeout=None):
        self.port, self.baud, self.written, self.rx, self.closed = port, baud, [], b"", False

    @property
    def in_waiting(self):
        return len(self.rx)

    def read(self, n):
        data, self.rx = self.rx[:n], self.rx[n:]
        return data

    def write(self, data):
        self.written.append(data)

    def close(self):
        self.closed = True


class DryRunTests(unittest.TestCase):
    def test_ack_then_done_after_motion_time(self):
        link = DryRunLink(motion_seconds=2.0)
        link.send(cmd(), now=10.0)
        self.assertEqual([e.kind for e in link.poll(10.1)], [ACK])
        self.assertEqual(link.poll(11.0), [])
        events = link.poll(12.0)
        self.assertEqual([(e.kind, e.seq) for e in events], [(DONE, 1)])

    def test_incomplete_command_is_logged_as_blocked_preview(self):
        with tempfile.TemporaryDirectory() as tmp:
            link = DryRunLink(1.0, FIXTURE, Path(tmp) / "cmds.csv")
            self.assertIn("BLOCKED", link.send(cmd(complete=False), 0.0))
            self.assertEqual(link.send(cmd(2), 0.0), "T 2 12.3 -5.0 -300.0 100.0 50.0 -280.0")
            link.close()
            text = (Path(tmp) / "cmds.csv").read_text(encoding="utf-8")
        self.assertIn("BLOCKED", text)

    def test_one_command_runs_one_waits_and_a_third_is_refused(self):
        link = DryRunLink(motion_seconds=2.0)
        for seq in (1, 2, 3):
            link.send(cmd(seq), now=0.0)
        events = link.poll(0.1)
        self.assertEqual([e.raw for e in events], ["DRYRUN ACK 1", "DRYRUN QUEUED 2", "DRYRUN ERR BUSY 3"])
        self.assertEqual([link.is_queued_reply(e) for e in events[:2]], [False, True])
        self.assertEqual([(e.kind, e.seq) for e in link.poll(2.0)], [(DONE, 1), (ACK, 2)])   # 2 starts
        self.assertEqual(link.poll(3.9), [])
        self.assertEqual([(e.kind, e.seq) for e in link.poll(4.0)], [(DONE, 2)])

    def test_stop_cancels_pending_done(self):
        link = DryRunLink(1.0)
        link.send(cmd(), 0.0)
        link.stop(0.5)
        self.assertEqual(link.poll(5.0), [])


class ProtocolAndSerialTests(unittest.TestCase):
    def test_unconfigured_serial_link_refuses(self):
        with self.assertRaises(RobotLinkError) as ctx:
            SerialLink("COM5", 115200, ProtocolConfig())
        self.assertIn("command_template", str(ctx.exception))
        with self.assertRaises(RobotLinkError):
            SerialLink(None, None, FIXTURE)

    def test_send_formats_template_and_parses_replies(self):
        link = SerialLink("COMX", 9600, FIXTURE, serial_factory=FakeSerial).open()
        wire = link.send(cmd(3), 0.0)
        self.assertEqual(link._ser.written[-1], (wire + "\n").encode("ascii"))
        link._ser.rx = b"A 3\r\nhello\nD 3\nE 3 jam\npartial"
        events = link.poll(1.0)
        self.assertEqual([(e.kind, e.seq) for e in events], [(ACK, 3), (INFO, None), (DONE, 3), (ERROR, 3)])
        link._ser.rx = b" line\n"
        self.assertEqual(link.poll(2.0)[0].raw, "partial line")
        self.assertEqual(link.stop(3.0), "T_STOP")
        link.close()

    def test_incomplete_command_never_reaches_the_wire(self):
        link = SerialLink("COMX", 9600, FIXTURE, serial_factory=FakeSerial).open()
        with self.assertRaises(RobotLinkError):
            link.send(cmd(complete=False), 0.0)
        self.assertEqual(link._ser.written, [])

    def test_project_config_matches_the_user_format(self):
        """Firmware command set (docs/LOG_PHAN_HOI_LENH_UART.md): TRON/VUONG/TAMGIAC x y, STOP, HOME + CR.
        Replies: ACK PICK / QUEUED, then DONE PICK (DONE PLACE / DONE UP / DONE SORT are not "finished").
        No START over UART: clearing an E-STOP sends CANCEL (the paused job is dropped, not resumed)."""
        import json
        cfg = json.loads(Path("config/robot_config.json").read_text(encoding="utf-8"))
        proto = load_protocol(cfg)
        self.assertEqual(proto.missing(), [])
        self.assertEqual(proto.line_ending, "\r")
        self.assertEqual(proto.template_fields(), {"class_word", "pick_x", "pick_y"})
        for name, (x, y), wire in [("circle", (-100.0, 70.0), "TRON -100 70"),
                                   ("square", (-42.46, 61.04), "VUONG -42.5 61"),
                                   ("triangle", (-0.04, 0.31), "TAMGIAC 0 0.3")]:
            cmd = RobotCommand(1, 1, 0, name, x, y, None, None, None, None)
            self.assertEqual(proto.format_command(cmd), wire)
        with self.assertRaises(RobotLinkError):                 # unknown class never gets a command
            proto.format_command(RobotCommand(1, 1, 9, "star", 1.0, 2.0, None, None, None, None))
        link = SerialLink("COMX", 115200, proto, serial_factory=FakeSerial).open()
        link.send(RobotCommand(1, 1, 1, "square", -100.0, 70.0, None, None, None, None), 0.0)
        self.assertEqual(link._ser.written[-1], b"VUONG -100 70\r")
        self.assertEqual(link.control("home", 0.0), "HOME")
        self.assertEqual(link._ser.written[-1], b"HOME\r")
        self.assertEqual(link.control("start", 0.0), "CANCEL")
        link.stop(0.0)
        self.assertEqual(link._ser.written[-1], b"STOP\r")
        replies = ["> VUONG -100 70", "[SORT] H2 VUONG: vat tai (-100.00, 70.00) cao 15.00 mm -> hop (157.60, 12.90)",
                   "ACK PICK A tip=(-100.00, 70.00, -316.00) E0=(-100.00, 70.00, -271.00) | Z_travel=-217.00",
                   "QUEUED SORT H1 TRON (1/1)", "[PUMP] ON, hut 300 ms", "DONE PLACE | cho tai tip=(157.60, 12.90, -262.00)",
                   "DONE UP | tip=(1.00, 2.00, -217.00)", "DONE PICK 2.86 s | cho tai tip=(157.60, 12.90, -262.00)",
                   "DONE SORT H2 VUONG | da phan loai: H1=0 H2=1 H3=0", "READY | cho tai tip=(0.00, 0.00, -235.00)",
                   "ERR OUT_OF_WORKSPACE | chang APPROACH, diem 7 tip=(1, 2, 3)"]
        link._ser.rx = ("\r".join(replies) + "\r\n").encode("ascii")   # CR-only replies are still split into lines
        events = link.poll(0.1)
        self.assertEqual([e.raw for e in events], replies)
        self.assertEqual([e.kind for e in events],
                         [INFO, INFO, ACK, ACK, INFO, INFO, INFO, DONE, INFO, INFO, ERROR])
        # QUEUED = accepted while busy (firmware queue of 1): enables the 2-command pipeline
        self.assertTrue(link.supports_queue)
        self.assertEqual([link.is_queued_reply(e) for e in events if e.kind == ACK], [False, True])
        self.assertTrue(load_protocol({"protocol": {}}).missing())
        self.assertFalse(SerialLink("COMX", 1, FIXTURE, serial_factory=FakeSerial).supports_queue)

    def test_no_done_mode_and_template_driven_completeness(self):
        proto = ProtocolConfig(command_template="P,{seq},{pick_x:.1f},{pick_y:.1f}", no_done_wait_s=5.0)
        self.assertEqual(proto.missing(), [])
        with self.assertRaises(RobotLinkError):          # X unknown -> never formatted
            proto.format_command(RobotCommand(1, 1, 0, "circle", None, 2.0, None, None, None, None))
        full = ProtocolConfig(command_template="P,{seq},{pick_x},{pick_y},{pick_z}", done_pattern="D")
        self.assertIn("protocol.done_timeout_s", full.missing())
        with self.assertRaises(RobotLinkError):
            full.format_command(RobotCommand(1, 1, 0, "circle", 1.0, 2.0, None, None, None, None))

    def test_env_overrides_config_for_port_and_baud(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / ".env"
            p.write_text("# c\nROBOT_SERIAL_PORT=COM9\nROBOT_BAUD_RATE=57600\n", encoding="utf-8")
            env = load_env_file(p)
        port, baud = resolve_serial_settings({"serial": {"port": "COM1", "baud_rate": 9600}}, env)
        self.assertEqual((port, baud), ("COM9", 57600))
        self.assertEqual(resolve_serial_settings({"serial": {"port": None, "baud_rate": None}}, {}),
                         (None, None))


if __name__ == "__main__":
    unittest.main()
