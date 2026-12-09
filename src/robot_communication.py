"""PC -> STM32 robot link (Task 6 interface; transport only, no protocol invented).

Two links share one interface (``send`` / ``poll`` / ``stop`` / ``close``):

- ``DryRunLink``: no hardware. Records every command, answers ACK at once and DONE
  after ``motion_seconds`` so the whole pick workflow can be tested on the webcam
  (remove the product by hand while the "robot" moves).
- ``SerialLink``: real UART via pyserial. The wire format is NOT defined here:
  the command text, the reply patterns and the port/baud come from
  ``config/robot_config.json`` (``protocol`` / ``serial``) or ``.env`` and must
  match the STM32 firmware. While any required field is null the link refuses
  to open. The port is opened only when the user starts ``--robot serial``.
"""

from __future__ import annotations

import csv
import os
import re
import string
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

ACK = "ACK"
DONE = "DONE"
ERROR = "ERROR"
INFO = "INFO"


class RobotLinkError(RuntimeError):
    """The link is not configured, not open, or the command cannot be sent."""


COORDINATE_FIELDS = ("pick_x", "pick_y", "pick_z", "place_x", "place_y", "place_z")


@dataclass
class RobotCommand:
    """One pick-and-place request. Coordinates are robot-plane mm (None = unknown)."""

    seq: int
    track_id: int
    class_id: int
    class_name: str
    pick_x: float | None
    pick_y: float | None
    pick_z: float | None
    place_x: float | None
    place_y: float | None
    place_z: float | None

    def is_complete(self, needed: Iterable[str] | None = None) -> bool:
        """All coordinates (or only the ``needed`` field names) are known."""
        names = needed if needed is not None else COORDINATE_FIELDS
        return all(getattr(self, n) is not None for n in names if n in COORDINATE_FIELDS)

    def fields(self) -> dict[str, Any]:
        """Template fields; coordinates rounded to 0.1 mm (so "{pick_x:g}" gives -100 / -42.5)."""
        out = asdict(self)
        for name in COORDINATE_FIELDS:
            if out[name] is not None:
                out[name] = round(float(out[name]), 1) + 0.0      # + 0.0 turns -0.0 into 0.0
        return out


@dataclass
class RobotEvent:
    kind: str                 # ACK / DONE / ERROR / INFO
    seq: int | None
    raw: str
    time: float


# ----------------------------------------------------------------------- protocol
@dataclass
class ProtocolConfig:
    """Text-line protocol description supplied by the user (must match the firmware).

    ``command_template`` is a Python format string; available fields: {seq},
    {track_id}, {class_id}, {class_name}, {pick_x}, {pick_y}, {pick_z}, {place_x},
    {place_y}, {place_z} (e.g. ``{pick_x:.1f}``), and {class_word}: the firmware's word
    for the class from ``class_words`` (e.g. square -> "VUONG"). Patterns are regular expressions
    matched against each received line; a named group ``(?P<seq>\\d+)`` ties the
    reply to a command.
    """

    encoding: str = "ascii"
    line_ending: str = "\n"
    command_template: str | None = None
    stop_command: str | None = None
    start_command: str | None = None       # resume after STOP (sent when E-STOP is cleared)
    home_command: str | None = None        # key H
    class_words: dict[str, str] | None = None   # class_name -> command word, for {class_word}
    ack_pattern: str | None = None
    done_pattern: str | None = None
    error_pattern: str | None = None
    ack_timeout_s: float | None = None
    done_timeout_s: float | None = None
    no_done_wait_s: float | None = None   # firmware sends no DONE: assume done after this wait
    # Subset of the ACK lines meaning "accepted, waiting in the firmware queue" (e.g. "^QUEUED\b").
    # Set only if the firmware queues a command sent while the robot is busy: it enables
    # PickManager's pipeline (config pick_config.pipeline_depth = 2).
    queued_pattern: str | None = None

    def __post_init__(self) -> None:
        self._compiled = {}
        self.class_words = {str(k): str(v) for k, v in (self.class_words or {}).items() if v}
        if self.no_done_wait_s is not None and self.no_done_wait_s <= 0:
            raise RobotLinkError("protocol.no_done_wait_s must be > 0")
        for kind, pattern in ((ERROR, self.error_pattern), (DONE, self.done_pattern), (ACK, self.ack_pattern),
                              ("QUEUED", self.queued_pattern)):
            if pattern:
                try:
                    self._compiled[kind] = re.compile(pattern)
                except re.error as exc:
                    raise RobotLinkError(f"invalid {kind.lower()}_pattern {pattern!r}: {exc}") from exc
        if self.queued_pattern and not self.ack_pattern:
            raise RobotLinkError("protocol.queued_pattern needs ack_pattern (QUEUED lines are ACK lines)")

    def is_queued(self, line: str) -> bool:
        """True for an ACK line that means "accepted, queued behind the running command"."""
        rx = self._compiled.get("QUEUED")
        return bool(rx and rx.search(line))

    def missing(self) -> list[str]:
        """Fields required before a real robot may be driven."""
        need = []
        if not self.command_template:
            need.append("protocol.command_template")
        if not self.done_pattern and not self.no_done_wait_s:
            need.append("protocol.done_pattern (or no_done_wait_s if the firmware sends no DONE)")
        if self.done_pattern and not self.done_timeout_s:
            need.append("protocol.done_timeout_s")
        if self.ack_pattern and not self.ack_timeout_s:
            need.append("protocol.ack_timeout_s")
        if "class_word" in self.template_fields() and not self.class_words:
            need.append("protocol.class_words")
        return need

    def template_fields(self) -> set[str]:
        """Field names used by ``command_template`` (e.g. {"seq", "class_id", "pick_x"})."""
        if not self.command_template:
            return set()
        try:
            return {f.split(".")[0].split("[")[0] for _, f, _, _ in string.Formatter().parse(self.command_template)
                    if f}
        except ValueError as exc:
            raise RobotLinkError(f"command_template is not a valid format string: {exc}") from exc

    def needs(self, field_name: str) -> bool:
        return field_name in self.template_fields()

    def format_command(self, cmd: RobotCommand) -> str:
        if not self.command_template:
            raise RobotLinkError("protocol.command_template is not configured")
        if not cmd.is_complete(self.template_fields()):
            raise RobotLinkError("command has missing coordinates (calibration / Z / place position)")
        fields = cmd.fields()
        if "class_word" in self.template_fields():
            word = (self.class_words or {}).get(cmd.class_name)
            if not word:
                raise RobotLinkError(f"protocol.class_words has no command word for class {cmd.class_name!r}")
            fields["class_word"] = word
        try:
            return self.command_template.format(**fields)
        except (KeyError, IndexError, ValueError) as exc:
            raise RobotLinkError(f"command_template cannot be formatted: {exc}") from exc

    def parse_line(self, line: str, now: float) -> RobotEvent:
        for kind in (ERROR, DONE, ACK):
            rx = self._compiled.get(kind)
            match = rx.search(line) if rx else None
            if match:
                seq = match.groupdict().get("seq")
                return RobotEvent(kind, int(seq) if seq is not None else None, line, now)
        return RobotEvent(INFO, None, line, now)


def load_protocol(robot_config: dict[str, Any]) -> ProtocolConfig:
    raw = {k: v for k, v in (robot_config.get("protocol") or {}).items() if not k.startswith("_")}
    try:
        return ProtocolConfig(**raw)
    except TypeError as exc:
        raise RobotLinkError(f"unknown key in robot_config.protocol: {exc}") from exc


def load_env_file(path: str | Path) -> dict[str, str]:
    """Minimal KEY=VALUE reader for .env (no extra package)."""
    values: dict[str, str] = {}
    p = Path(path)
    if not p.is_file():
        return values
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def resolve_serial_settings(robot_config: dict[str, Any],
                            env: dict[str, str] | None = None) -> tuple[str | None, int | None]:
    """Port/baud from environment/.env (priority) or robot_config.serial. None if unset."""
    env = {**(env or {}), **{k: v for k, v in os.environ.items() if k.startswith("ROBOT_")}}
    serial_cfg = robot_config.get("serial") or {}
    port = env.get("ROBOT_SERIAL_PORT") or serial_cfg.get("port") or None
    baud_raw = env.get("ROBOT_BAUD_RATE") or serial_cfg.get("baud_rate")
    try:
        baud = int(baud_raw) if baud_raw not in (None, "") else None
    except (TypeError, ValueError) as exc:
        raise RobotLinkError(f"invalid baud rate {baud_raw!r}") from exc
    return port, baud


# --------------------------------------------------------------------------- links
class RobotLink:
    """Common interface. ``real_robot`` is True only for links that move hardware."""

    name = "base"
    real_robot = False

    @property
    def supports_queue(self) -> bool:
        """The robot queues one command sent while it is busy and says so (see is_queued_reply)."""
        return False

    def is_queued_reply(self, event: RobotEvent) -> bool:
        """ACK event meaning "queued" (the command starts later, with its own ACK)."""
        return False

    def send(self, cmd: RobotCommand, now: float) -> str:
        raise NotImplementedError

    def poll(self, now: float) -> list[RobotEvent]:
        raise NotImplementedError

    def stop(self, now: float) -> str | None:
        raise NotImplementedError

    def control(self, name: str, now: float) -> str | None:
        """Send a configured control command ("start" / "home"); None if not configured."""
        raise NotImplementedError

    def close(self) -> None:
        pass


class DryRunLink(RobotLink):
    """Simulated robot: ACK immediately, DONE after ``motion_seconds``. Nothing moves.

    Like the firmware it runs one command at a time and queues ONE more: a command sent
    while busy gets "DRYRUN QUEUED n", then "DRYRUN ACK n" when it starts; a third one
    gets "DRYRUN ERR BUSY n"."""

    name = "dry-run"
    QUEUE_SIZE = 1

    def __init__(self, motion_seconds: float = 4.0, protocol: ProtocolConfig | None = None,
                 log_path: str | Path | None = None) -> None:
        self.motion_seconds = float(motion_seconds)
        self.protocol = protocol
        self.sent: list[RobotCommand] = []
        self._pending: list[tuple[int, float]] = []       # (seq, done_at), running one first
        self._out: list[RobotEvent] = []
        self._log = None
        self._writer = None
        if log_path is not None:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            self._log = Path(log_path).open("w", newline="", encoding="utf-8")
            self._writer = csv.DictWriter(self._log, fieldnames=[
                "time_s", "seq", "track_id", "class_name", "pick_x", "pick_y", "pick_z",
                "place_x", "place_y", "place_z", "complete", "wire_preview"])
            self._writer.writeheader()

    def _preview(self, cmd: RobotCommand) -> str:
        if self.protocol is None or not self.protocol.command_template:
            return "(protocol.command_template not configured)"
        if not cmd.is_complete(self.protocol.template_fields()):
            return "(incomplete: would be BLOCKED on the real robot)"
        try:
            return self.protocol.format_command(cmd)
        except RobotLinkError as exc:
            return f"(template error: {exc})"

    @property
    def supports_queue(self) -> bool:
        return True

    def is_queued_reply(self, event: RobotEvent) -> bool:
        return event.raw.startswith("DRYRUN QUEUED")

    def send(self, cmd: RobotCommand, now: float) -> str:
        preview = self._preview(cmd)
        self.sent.append(cmd)
        if len(self._pending) > self.QUEUE_SIZE:
            self._out.append(RobotEvent(ERROR, cmd.seq, f"DRYRUN ERR BUSY {cmd.seq}", now))
        elif self._pending:
            self._pending.append((cmd.seq, self._pending[-1][1] + self.motion_seconds))
            self._out.append(RobotEvent(ACK, cmd.seq, f"DRYRUN QUEUED {cmd.seq}", now))
        else:
            self._pending.append((cmd.seq, now + self.motion_seconds))
            self._out.append(RobotEvent(ACK, cmd.seq, f"DRYRUN ACK {cmd.seq}", now))
        if self._writer is not None:
            self._writer.writerow({"time_s": f"{now:.3f}", **{k: cmd.fields()[k] for k in (
                "seq", "track_id", "class_name", "pick_x", "pick_y", "pick_z", "place_x", "place_y",
                "place_z")}, "complete": int(self.protocol is not None and cmd.is_complete(self.protocol.template_fields())), "wire_preview": preview})
            self._log.flush()
        return preview

    def poll(self, now: float) -> list[RobotEvent]:
        events, self._out = self._out, []
        while self._pending and now >= self._pending[0][1]:
            seq, _ = self._pending.pop(0)
            events.append(RobotEvent(DONE, seq, f"DRYRUN DONE {seq}", now))
            if self._pending:                       # the queued command starts right away
                events.append(RobotEvent(ACK, self._pending[0][0], f"DRYRUN ACK {self._pending[0][0]}", now))
        return events

    def stop(self, now: float) -> str | None:
        self._pending.clear()
        self._out.clear()
        return "DRYRUN STOP"

    def control(self, name: str, now: float) -> str | None:
        text = getattr(self.protocol, f"{name}_command", None) if self.protocol else None
        return None if not text else f"DRYRUN {text}"

    def close(self) -> None:
        if self._log is not None:
            self._log.close()
            self._log = None


class SerialLink(RobotLink):
    """UART link to the STM32. Opened explicitly with ``open()``; non-blocking reads."""

    name = "serial"
    real_robot = True

    def __init__(self, port: str | None, baud_rate: int | None, protocol: ProtocolConfig,
                 serial_factory: Callable[..., Any] | None = None) -> None:
        missing = list(protocol.missing())
        if not port:
            missing.append("serial port (ROBOT_SERIAL_PORT in .env or robot_config.serial.port)")
        if not baud_rate:
            missing.append("baud rate (ROBOT_BAUD_RATE in .env or robot_config.serial.baud_rate)")
        if missing:
            raise RobotLinkError("serial link not configured; missing: " + ", ".join(missing))
        self.port, self.baud_rate, self.protocol = port, int(baud_rate), protocol
        self._factory = serial_factory
        self._ser = None
        self._buffer = ""
        self.rx_log: list[str] = []

    def open(self) -> "SerialLink":
        if self._ser is not None:
            return self
        factory = self._factory
        if factory is None:
            try:
                import serial  # pyserial, listed in requirements.txt
            except ImportError as exc:
                raise RobotLinkError("pyserial is not installed in .venv") from exc
            factory = serial.Serial
        try:
            self._ser = factory(self.port, self.baud_rate, timeout=0, write_timeout=1.0)
        except Exception as exc:  # serial.SerialException and OS errors
            raise RobotLinkError(f"cannot open {self.port} @ {self.baud_rate}: {exc}") from exc
        return self

    def _write(self, text: str) -> None:
        if self._ser is None:
            raise RobotLinkError("serial link is not open")
        data = (text + self.protocol.line_ending).encode(self.protocol.encoding)
        try:
            self._ser.write(data)
            flush = getattr(self._ser, "flush", None)
            if flush:
                flush()
        except Exception as exc:
            raise RobotLinkError(f"serial write failed: {exc}") from exc

    @property
    def supports_queue(self) -> bool:
        return bool(self.protocol.queued_pattern)

    def is_queued_reply(self, event: RobotEvent) -> bool:
        return event.kind == ACK and self.protocol.is_queued(event.raw)

    def send(self, cmd: RobotCommand, now: float) -> str:
        wire = self.protocol.format_command(cmd)   # Raises if incomplete / not configured.
        self._write(wire)
        return wire

    def poll(self, now: float) -> list[RobotEvent]:
        if self._ser is None:
            return []
        try:
            waiting = int(getattr(self._ser, "in_waiting", 0) or 0)
            chunk = self._ser.read(waiting) if waiting else b""
        except Exception as exc:
            return [RobotEvent(ERROR, None, f"serial read failed: {exc}", now)]
        if chunk:
            self._buffer += chunk.decode(self.protocol.encoding, errors="replace")
        events = []
        self._buffer = self._buffer.replace("\r\n", "\n").replace("\r", "\n")   # CR-only firmware too
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            line = line.strip("\r").strip()
            if line:
                self.rx_log.append(line)
                del self.rx_log[:-50]
                events.append(self.protocol.parse_line(line, now))
        return events

    def control(self, name: str, now: float) -> str | None:
        text = getattr(self.protocol, f"{name}_command", None)
        if not text:
            return None
        self._write(text)
        return text

    def stop(self, now: float) -> str | None:
        if not self.protocol.stop_command:
            return None
        self._write(self.protocol.stop_command)
        return self.protocol.stop_command

    def close(self) -> None:
        if self._ser is not None:
            try:
                self._ser.close()
            finally:
                self._ser = None
