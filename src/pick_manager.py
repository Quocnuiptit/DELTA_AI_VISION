"""Task 5/7: pick job management - one command at a time, never twice for one product.

Lifecycle of a job (one product, one robot command)::

    SENT --ACK--> EXECUTING --DONE--> VERIFYING --product gone--> PICKED
                                                --still there--> FAILED_STILL_PRESENT
    SENT/EXECUTING --timeout--> TIMEOUT        --ERROR reply--> FAILED_ROBOT_ERROR
    any active --emergency stop--> ABORTED

Rules that prevent double picks (the robot arm hides products while it works):
- only one active job; nothing new is started until it is verified;
- a PICKED track ID is never picked again, and every finished job leaves an
  exclusion zone (``post_pick_exclusion_s``) where even a NEW track ID is not
  picked, so a re-detected or occluded product cannot trigger a second command;
- success is decided by looking at the scene after the robot reports DONE, never
  by the product merely disappearing (REMOVED != picked);
- timeouts, robot errors and the emergency stop disable auto mode and pause.

Commands are only started by the operator: key P (one pick) or auto mode (key A).
On the real robot every command must have calibrated X/Y inside the workspace,
pick Z and place position; in dry-run missing values are allowed and reported.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

try:
    from .coordinate_transform import OK, CoordinateTransform
    from .robot_communication import ACK, DONE, ERROR, RobotCommand, RobotEvent, RobotLink, RobotLinkError
    from .safety import (ExclusionZone, PickSafetyConfig, PixelROI, RobotGeometry, SceneMonitor,
                         robot_reasons, vision_reasons)
    from .tracking import LOCKED, REMOVED
except ImportError:  # Support running from inside src/.
    from coordinate_transform import OK, CoordinateTransform
    from robot_communication import ACK, DONE, ERROR, RobotCommand, RobotEvent, RobotLink, RobotLinkError
    from safety import (ExclusionZone, PickSafetyConfig, PixelROI, RobotGeometry, SceneMonitor,
                        robot_reasons, vision_reasons)
    from tracking import LOCKED, REMOVED


SENT = "SENT"
EXECUTING = "EXECUTING"
VERIFYING = "VERIFYING"
PICKED = "PICKED"
FAILED_STILL_PRESENT = "FAILED_STILL_PRESENT"
FAILED_ROBOT_ERROR = "FAILED_ROBOT_ERROR"
TIMEOUT = "TIMEOUT"
ABORTED = "ABORTED"
ACTIVE_STATES = (SENT, EXECUTING, VERIFYING)


@dataclass
class PickJob:
    job_id: int
    track_id: int
    class_id: int
    class_name: str
    pixel: tuple[int, int]
    robot_xy: tuple[float, float] | None
    pick_z: float | None
    place: tuple[float, float, float] | None
    manual: bool
    created_at: float
    state: str = SENT
    acked_at: float | None = None
    done_at: float | None = None
    finished_at: float | None = None
    presence_hits: int = 0
    verify_frames: int = 0          # analysed frames captured inside the verification window
    warnings: list[str] = field(default_factory=list)
    wire: str = ""
    message: str = ""

    @property
    def active(self) -> bool:
        return self.state in ACTIVE_STATES


class PickManager:
    """Selects products, drives the robot link and verifies each pick."""

    def __init__(self, link: RobotLink, transform: CoordinateTransform, geometry: RobotGeometry,
                 config: PickSafetyConfig, roi: PixelROI | None = None,
                 ack_timeout_s: float | None = None, done_timeout_s: float | None = None,
                 expect_ack: bool = True,
                 on_event: Callable[[dict[str, Any]], None] | None = None,
                 assume_done_after_s: float | None = None) -> None:
        self.link = link
        self.transform = transform
        self.geometry = geometry
        self.config = config
        self.roi = roi
        self.real_robot = bool(link.real_robot)
        self.ack_timeout_s = ack_timeout_s
        self.done_timeout_s = done_timeout_s
        self.expect_ack = expect_ack
        self.assume_done_after_s = assume_done_after_s   # firmware without a DONE reply
        self.on_event = on_event
        self.scene = SceneMonitor(config.scene_stable_s)
        self.auto = False
        self.paused = False
        self.estopped = False
        self.jobs: list[PickJob] = []
        self.active: PickJob | None = None
        self.picked_ids: set[int] = set()
        self.attempts: dict[int, int] = {}
        self.zones: list[ExclusionZone] = []
        self.blocked: dict[int, list[str]] = {}     # track_id -> reasons (last update)
        self.next_candidate: int | None = None
        # track_id -> {"xy": (X, Y) mm or None, "wire": command preview or None, "reasons": [...]}
        self.targets: dict[int, dict[str, Any]] = {}
        self.last_robot_line = ""
        # Set by the start-up / K calibration check: while not None, nothing is picked.
        self.calibration_gate: str | None = None
        self.message = "robot idle - press P (one pick) or A (auto)"
        self._seq = 0
        self._manual_request = False
        self._frame_size: tuple[int, int] | None = None

    # ------------------------------------------------------------ operator keys
    def request_pick(self) -> None:
        self._manual_request = True

    def toggle_auto(self) -> None:
        if self.estopped:
            self.message = "E-STOP active: press SPACE to clear before enabling auto"
            return
        self.auto = not self.auto
        self.paused = False if self.auto else self.paused
        self.message = f"auto mode {'ON' if self.auto else 'OFF'}"

    def home(self, now: float) -> None:
        """Operator key H: send the firmware HOME command (never during a job)."""
        if self.active is not None:
            self.message = f"busy with job #{self.active.job_id}: HOME refused"
            return
        try:
            sent = self.link.control("home", now)
        except RobotLinkError as exc:
            sent, self.message = None, f"HOME failed: {exc}"
        if sent:
            self.auto = False
            self.message = f"sent {sent} - auto OFF"
            self._emit(now, "home", None, message=sent)
        elif not self.message.startswith("HOME failed"):
            self.message = "protocol.home_command is not configured"

    def toggle_pause(self, now: float) -> None:
        if self.estopped:
            try:
                sent = self.link.control("start", now)
            except RobotLinkError as exc:
                sent = f"START failed: {exc}"
            if sent:
                self._emit(now, "start", None, message=sent)
            self.estopped = False
            self.paused = False
            self.message = "E-STOP cleared - auto stays OFF"
            self._emit(now, "estop_cleared", None)
            return
        self.paused = not self.paused
        self.message = "paused" if self.paused else "resumed"

    def emergency_stop(self, now: float) -> None:
        try:
            sent = self.link.stop(now)
        except RobotLinkError as exc:
            sent = f"stop failed: {exc}"
        self.estopped = True
        self.paused = True
        self.auto = False
        self._manual_request = False
        if self.active is not None:
            self._finish(self.active, ABORTED, now, "emergency stop")
        self.message = (f"E-STOP ({sent or 'no stop_command configured: use the hardware E-stop'})"
                        " - SPACE to clear")
        self._emit(now, "estop", None, message=str(sent))

    # ------------------------------------------------------------------ update
    def poll_link(self, now: float) -> None:
        """Read robot replies and check timeouts. Call as often as possible (every displayed
        frame), not only per inference, so ACK / DONE are seen within ~30 ms."""
        for event in self.link.poll(now):
            self._on_link_event(event, now)
        self._check_timeouts(now)

    def update(self, now: float, tracks: list[Any], tracker_stats: dict[str, Any],
               frame_size: tuple[int, int], frame_time: float | None = None) -> None:
        """Call once per inference with the tracker output.

        ``frame_time``: capture time of the analysed frame (perf_counter). Verification
        only counts frames captured after DONE + settle, so a slow inference can never
        judge the pick spot from a picture taken while the robot was still there.
        """
        self._frame_size = tuple(frame_size)
        self.scene.update(now, tracker_stats, tracks)
        self.poll_link(now)
        if self.active is not None and self.active.state == VERIFYING:
            self._verify(now if frame_time is None else frame_time, tracks, now)
        self.zones = [z for z in self.zones if z.until is None or now < z.until]

        candidates = self._evaluate(now, tracks)
        self.next_candidate = candidates[0].track_id if candidates else None
        manual, self._manual_request = self._manual_request, False
        if self.active is not None or self.estopped:
            if manual:
                self.message = ("E-STOP active" if self.estopped
                                else f"busy with job #{self.active.job_id}")
            return
        if manual:
            pool = [t for t in candidates if self.attempts.get(t.track_id, 0) < self.config.max_manual_attempts]
            if pool:
                self._start(pool[0], now, manual=True)
            else:
                self.message = "no pickable product: " + self._why_none(now)
                details = "; ".join(f"ID {tid} {'X %.1f Y %.1f' % self.targets[tid]['xy'] if self.targets.get(tid, {}).get('xy') else 'X/Y n/a'}"
                                    f" -> {', '.join(r)}" for tid, r in sorted(self.blocked.items()))
                self._emit(now, "pick_refused", None, message=details or "no LOCKED product")
        elif self.auto and not self.paused:
            pool = [t for t in candidates if self.attempts.get(t.track_id, 0) < self.config.max_auto_attempts]
            if pool:
                self._start(pool[0], now, manual=False)

    # --------------------------------------------------------------- selection
    def _evaluate(self, now: float, tracks: list[Any]) -> list[Any]:
        self.blocked = {}
        self.targets = {}
        live = [t for t in tracks if t.state != REMOVED]
        zones = list(self.zones)
        if self.active is not None:
            zones.append(ExclusionZone(self.active.pixel, self.config.exclusion_radius_px, None, "active pick"))
        ok = []
        for track in live:
            if track.state != LOCKED:
                continue
            if track.track_id in self.picked_ids:
                self.blocked[track.track_id] = ["already picked"]
                continue
            reasons = vision_reasons(track, now, self.config, self.roi, live, zones, self._frame_size)
            if self.calibration_gate:
                reasons.append(self.calibration_gate)
            if not self._command_uses_class():
                # The command does not carry the shape: a doubtful class cannot misroute the product.
                reasons = [r for r in reasons if r != "class uncertain"]
            if not self.scene.is_stable(now):
                reasons.append(self.scene.describe(now))
            (xy, z, place), robot_problems = self._robot_check(track)
            self.targets[track.track_id] = {"xy": xy, "wire": self._preview(track, xy, z, place),
                                            "reasons": reasons + (robot_problems if self.real_robot else [])}
            if self.real_robot:
                reasons += robot_problems
            if reasons:
                self.blocked[track.track_id] = reasons
            else:
                ok.append(track)
        order = self.config.selection_order
        if order == "left_to_right":
            ok.sort(key=lambda t: (t.locked_centroid[0], t.locked_centroid[1]))
        elif order == "top_to_bottom":
            ok.sort(key=lambda t: (t.locked_centroid[1], t.locked_centroid[0]))
        else:
            ok.sort(key=lambda t: (t.locked_at, t.track_id))
        return ok

    def _robot_check(self, track: Any) -> tuple[tuple, list[str]]:
        u, v = track.locked_centroid
        height = self.geometry.product_height_for(track.class_name)
        xy = self.transform.try_pixel_to_robot(u, v, self._frame_size, height or 0.0)
        why_no_xy = self.transform.message(self._frame_size)
        height_blocked = (xy is None and bool(height) and not self.transform.has_height_model
                          and self.transform.status(self._frame_size) == OK)
        if height_blocked:
            why_no_xy = (f"product height {height:g} mm needs the camera position "
                         "(calibrate with height points)")
        z = self.geometry.pick_z_for(track.class_name)
        place = self.geometry.place_for(track.class_name)
        need_z, need_place = self._command_needs()
        reasons = robot_reasons(xy, z, place, self.geometry, why_no_xy, need_z, need_place)
        if height is None:
            reasons.append("product_height_mm not configured (parallax not corrected)")
        return (xy, z, place), reasons

    def _command_needs(self) -> tuple[bool, bool]:
        """Does the configured command carry pick Z / place position? (unknown -> yes)"""
        protocol = getattr(self.link, "protocol", None)
        if protocol is None or not getattr(protocol, "command_template", None):
            return True, True
        used = protocol.template_fields()
        return "pick_z" in used, bool(used & {"place_x", "place_y", "place_z"})

    def _command_uses_class(self) -> bool:
        protocol = getattr(self.link, "protocol", None)
        if protocol is None or not getattr(protocol, "command_template", None):
            return True
        return bool(protocol.template_fields() & {"class_id", "class_name", "class_word"})

    def _preview(self, track: Any, xy, z, place) -> str | None:
        """Exactly what would be written to the serial port for this track (no sending)."""
        protocol = getattr(self.link, "protocol", None)
        if protocol is None or not getattr(protocol, "command_template", None) or xy is None:
            return None
        cmd = RobotCommand(self._seq + 1, track.track_id, track.class_id, track.class_name, xy[0], xy[1], z,
                           None if place is None else place[0], None if place is None else place[1],
                           None if place is None else place[2])
        try:
            return protocol.format_command(cmd)
        except RobotLinkError:
            return None

    def _why_none(self, now: float) -> str:
        if not self.blocked:
            return "no LOCKED product"
        tid, reasons = next(iter(sorted(self.blocked.items())))
        return f"ID {tid}: {reasons[0]}" + (f" (+{len(self.blocked) - 1} more)" if len(self.blocked) > 1 else "")

    # -------------------------------------------------------------- job control
    def _start(self, track: Any, now: float, manual: bool) -> None:
        (xy, z, place), robot_problems = self._robot_check(track)
        if self.real_robot and robot_problems:   # Defensive: _evaluate already filtered.
            self.message = f"ID {track.track_id} blocked: {robot_problems[0]}"
            return
        self._seq += 1
        job = PickJob(self._seq, track.track_id, track.class_id, track.class_name,
                      tuple(track.locked_centroid), xy, z, place, manual, now,
                      warnings=list(robot_problems))
        cmd = RobotCommand(job.job_id, track.track_id, track.class_id, track.class_name,
                           None if xy is None else xy[0], None if xy is None else xy[1], z,
                           None if place is None else place[0], None if place is None else place[1],
                           None if place is None else place[2])
        try:
            job.wire = self.link.send(cmd, now)
        except RobotLinkError as exc:
            self._seq -= 1
            self.paused, self.auto = True, False
            self.message = f"send failed: {exc} - auto OFF, paused"
            self._emit(now, "send_failed", None, message=str(exc), track=track)
            return
        self.attempts[track.track_id] = self.attempts.get(track.track_id, 0) + 1
        if not self.expect_ack:
            job.state, job.acked_at = EXECUTING, now
        self.jobs.append(job)
        self.active = job
        self.message = (f"job #{job.job_id}: ID {track.track_id} {track.class_name} sent"
                        + (f" [DRY-RUN warnings: {len(job.warnings)}]" if job.warnings else ""))
        self._emit(now, "sent", job, message=job.wire)

    def _on_link_event(self, event: RobotEvent, now: float) -> None:
        job = self.active
        self.last_robot_line = event.raw
        if event.kind not in (ACK, DONE, ERROR):
            # Plain firmware output (boot log, help, warnings): always logged and shown.
            self._emit(now, "robot_says", job, message=event.raw)
            return
        if job is None or (event.seq is not None and event.seq != job.job_id):
            self._emit(now, f"robot_{event.kind.lower()}_ignored", job, message=event.raw)
            return
        if event.kind == ERROR:
            self._finish(job, FAILED_ROBOT_ERROR, now, event.raw)
            self.auto, self.paused = False, True
        elif event.kind == ACK and job.state == SENT:
            job.state, job.acked_at = EXECUTING, now
            self._emit(now, "ack", job, message=event.raw)
        elif event.kind == DONE and job.state in (SENT, EXECUTING):
            job.state, job.done_at = VERIFYING, now
            self.message = f"job #{job.job_id}: robot DONE, verifying"
            self._emit(now, "done", job, message=event.raw)

    def _check_timeouts(self, now: float) -> None:
        job = self.active
        if job is None:
            return
        if job.state == EXECUTING and self.assume_done_after_s and \
                now - (job.acked_at or job.created_at) >= self.assume_done_after_s:
            job.state, job.done_at = VERIFYING, now
            self.message = f"job #{job.job_id}: no DONE reply configured, assumed done - verifying"
            self._emit(now, "assumed_done", job, message=f"after {self.assume_done_after_s:.1f}s")
            return
        if job.state == SENT and self.ack_timeout_s and now - job.created_at > self.ack_timeout_s:
            self._finish(job, TIMEOUT, now, f"no ACK within {self.ack_timeout_s:.1f}s")
        elif job.state == EXECUTING and self.done_timeout_s and \
                now - (job.acked_at or job.created_at) > self.done_timeout_s:
            self._finish(job, TIMEOUT, now, f"no DONE within {self.done_timeout_s:.1f}s")
        else:
            return
        self.auto, self.paused = False, True

    def _verify(self, seen_at: float, tracks: Iterable[Any], now: float | None = None) -> None:
        """After DONE + settle time, the product must be absent from the pick spot.

        ``seen_at`` is when the analysed frame was captured. The decision needs at least
        ``verify_min_hits`` analysed frames from the window; with slow inference the window
        is extended (up to 3x) instead of calling an unseen spot "empty".
        """
        now = seen_at if now is None else now
        job = self.active
        cfg = self.config
        start = job.done_at + cfg.verify_settle_s
        if seen_at < start:
            return
        enough = job.verify_frames >= cfg.verify_min_hits
        overdue = seen_at >= start + 3 * cfg.verify_window_s
        if seen_at < start + cfg.verify_window_s or (not enough and not overdue):
            job.verify_frames += 1
            if any(t.state != REMOVED and t.observed_this_update
                   and math.dist(t.current_centroid, job.pixel) <= cfg.verify_radius_px for t in tracks):
                job.presence_hits += 1
            return
        if not enough:
            self._finish(job, TIMEOUT, now, f"could not verify: only {job.verify_frames} frames analysed")
            self.auto, self.paused = False, True
            return
        if job.presence_hits >= cfg.verify_min_hits:
            self._finish(job, FAILED_STILL_PRESENT, now,
                         f"product still at pick spot ({job.presence_hits} sightings)")
        else:
            self.picked_ids.add(job.track_id)
            self._finish(job, PICKED, now, "pick spot empty after robot DONE")

    def _finish(self, job: PickJob, state: str, now: float, message: str) -> None:
        job.state, job.finished_at, job.message = state, now, message
        self.zones.append(ExclusionZone(job.pixel, self.config.exclusion_radius_px,
                                        now + self.config.post_pick_exclusion_s, f"job #{job.job_id}"))
        self.active = None
        self.message = f"job #{job.job_id} ID {job.track_id}: {state} - {message}"
        self._emit(now, state.lower(), job, message=message)

    # ---------------------------------------------------------------- display
    def track_tags(self) -> dict[int, str]:
        tags: dict[int, str] = {}
        for job in self.jobs:
            if job.state == PICKED:
                tags[job.track_id] = "PICKED"
            elif not job.active:
                tags[job.track_id] = f"{job.state} x{self.attempts.get(job.track_id, 0)}"
        if self.active is not None:
            tags[self.active.track_id] = f"TARGET #{self.active.job_id} {self.active.state}"
        if self.next_candidate is not None and self.next_candidate not in tags:
            tags[self.next_candidate] = "NEXT"
        return tags

    def status_lines(self, now: float) -> list[str]:
        mode = "SERIAL (REAL ROBOT)" if self.real_robot else "DRY-RUN (no robot)"
        flags = [f"AUTO {'ON' if self.auto else 'OFF'}"]
        if self.paused:
            flags.append("PAUSED")
        if self.estopped:
            flags.append("E-STOP")
        lines = [f"ROBOT {mode} | {' | '.join(flags)} | {self.scene.describe(now)}",
                 f"Calibration: {self.transform.message(self._frame_size)}"]
        if self.active is not None:
            j = self.active
            xy = "X/Y n/a" if j.robot_xy is None else f"X {j.robot_xy[0]:.1f} Y {j.robot_xy[1]:.1f} mm"
            lines.append(f"Job #{j.job_id}: ID {j.track_id} {j.class_name} {j.state} "
                         f"{now - j.created_at:.1f}s  pixel {j.pixel}  {xy}")
        done = [j for j in self.jobs if not j.active]
        picked = sum(j.state == PICKED for j in done)
        lines.append(f"Jobs: {len(done)} finished, {picked} picked, {len(done) - picked} failed/aborted")
        lines.append(self.message)
        if self.last_robot_line:
            lines.append(f"Robot says: {self.last_robot_line[:110]}")
        lines.append("P pick one | A auto | SPACE pause/clear(START) | X E-STOP | H HOME | G mm grid")
        return lines

    def _emit(self, now: float, event: str, job: PickJob | None, message: str = "",
              track: Any = None) -> None:
        if self.on_event is None:
            return
        row = {"time": now, "event": event, "message": message,
               "job_id": None, "track_id": None, "class_name": None, "state": None,
               "u": None, "v": None, "x_mm": None, "y_mm": None, "pick_z_mm": None,
               "place": None, "warnings": ""}
        if job is not None:
            row.update(job_id=job.job_id, track_id=job.track_id, class_name=job.class_name,
                       state=job.state, u=job.pixel[0], v=job.pixel[1],
                       x_mm=None if job.robot_xy is None else round(job.robot_xy[0], 2),
                       y_mm=None if job.robot_xy is None else round(job.robot_xy[1], 2),
                       pick_z_mm=job.pick_z, place=job.place, warnings="; ".join(job.warnings))
        elif track is not None:
            row.update(track_id=track.track_id, class_name=track.class_name)
        self.on_event(row)
