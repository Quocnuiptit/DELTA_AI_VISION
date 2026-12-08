"""Builds the robot side of a run (link + PickManager + logs) from the config files.

``--robot dry-run`` always starts (missing calibration / robot values are reported
on every command). ``--robot serial`` starts only when EVERYTHING is in place:

- robot_config.json ``dry_run`` set to false by the user,
- serial port + baud rate and protocol (command_template, done_pattern, timeouts),
- workspace polygon, Z limits, pick Z, place positions, pick tolerance,
- a calibration file that is VALIDATED (>= 2 check points within tolerance),
- the pick ROI,
and then the operator still has to type YES. Commands are only ever started with
key P (one pick) or after enabling auto mode with key A.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np

try:
    from .coordinate_transform import OK, CoordinateTransform
    from .pick_manager import PickManager
    from .robot_communication import (DryRunLink, RobotLink, RobotLinkError, SerialLink, load_env_file,
                                      load_protocol, resolve_serial_settings)
    from .safety import load_pick_config, load_robot_config, load_robot_geometry, load_roi
except ImportError:  # Support `python src/main.py`.
    from coordinate_transform import OK, CoordinateTransform
    from pick_manager import PickManager
    from robot_communication import (DryRunLink, RobotLink, RobotLinkError, SerialLink, load_env_file,
                                     load_protocol, resolve_serial_settings)
    from safety import load_pick_config, load_robot_config, load_robot_geometry, load_roi

PICK_LOG_FIELDS = ["time_s", "event", "job_id", "track_id", "class_name", "state", "u", "v",
                   "x_mm", "y_mm", "pick_z_mm", "place", "warnings", "message"]


class RobotSessionError(RuntimeError):
    pass


@dataclass
class RobotSession:
    mode: str
    manager: PickManager
    link: RobotLink
    transform: CoordinateTransform
    workspace_polygon: list | None
    log_file: Any = None
    start_time: float = 0.0
    _grid: list | None = None
    _grid_size: tuple | None = None

    def reload_calibration(self, calibration_path: Any, intrinsics_path: Any = None) -> str:
        """Use a new calibration file (after a check / fix) everywhere; returns its status message."""
        self.transform = CoordinateTransform.from_files(calibration_path, intrinsics_path)
        self.manager.transform = self.transform
        self._grid = None
        self._grid_size = None
        return self.transform.message()

    def grid_lines(self, frame_size: tuple[int, int]) -> list[np.ndarray]:
        """Robot mm grid projected into the image (cached), for visual verification."""
        if self.transform.status(frame_size) != OK:
            return []
        if self._grid is not None and self._grid_size == tuple(frame_size):
            return self._grid
        if self.workspace_polygon:
            pts = np.asarray(self.workspace_polygon, dtype=float)
        else:
            w, h = frame_size
            corners = [(0.15 * w, 0.15 * h), (0.85 * w, 0.15 * h), (0.85 * w, 0.85 * h), (0.15 * w, 0.85 * h)]
            pts = np.asarray([p for p in (self.transform.try_pixel_to_robot(u, v) for u, v in corners)
                              if p is not None])
        if len(pts) < 2:
            return []
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        span = float(max(hi - lo))
        step = next((s for s in (5, 10, 20, 25, 50, 100, 200) if span / s <= 12), 500)
        lo, hi = np.floor(lo / step) * step, np.ceil(hi / step) * step
        self._grid = self.transform.grid_polylines((lo[0], hi[0]), (lo[1], hi[1]), step)
        self._grid_size = tuple(frame_size)
        return self._grid

    def close(self) -> None:
        try:
            self.link.close()
        finally:
            if self.log_file is not None:
                self.log_file.close()
                self.log_file = None


def serial_problems(robot_cfg: dict[str, Any], transform: CoordinateTransform, pick_cfg, roi,
                    port: str | None, baud: int | None) -> list[str]:
    """Everything that must be configured before the real robot may receive commands."""
    problems = []
    if robot_cfg.get("dry_run", True):
        problems.append('robot_config.json: "dry_run" is true (set false only after testing)')
    geometry = load_robot_geometry(robot_cfg)
    need_z = need_place = True
    try:
        protocol = load_protocol(robot_cfg)
        problems += [f"robot_config.json: {m} is not set" for m in protocol.missing()]
        if protocol.command_template:
            used = protocol.template_fields()
            need_z, need_place = "pick_z" in used, bool(used & {"place_x", "place_y", "place_z"})
    except RobotLinkError as exc:
        problems.append(str(exc))
    problems += [f"robot_config.json: {m} is not set" for m in geometry.missing(need_z, need_place)]
    if not port:
        problems.append("serial port not set (ROBOT_SERIAL_PORT in .env or robot_config.serial.port)")
    if not baud:
        problems.append("baud rate not set (ROBOT_BAUD_RATE in .env or robot_config.serial.baud_rate)")
    if transform.status() != OK:
        problems.append(transform.message())
    else:
        ok, why = transform.calibration.validated(geometry.max_check_error_mm)
        if not ok:
            problems.append(f"calibration not validated: {why}")
        heights = [geometry.product_height_mm, *geometry.product_height_mm_by_class.values()]
        if any(h for h in heights if h is not None) and not transform.has_height_model:
            problems.append("product_height_mm > 0 but the calibration has no camera position "
                            "(add height points or --camera-mm, then re-run fit_homography.py)")
    if pick_cfg.require_roi and roi is None:
        problems.append("pick ROI missing: run tools/define_roi.py")
    return problems


def build_session(mode: str, project_root: Path, robot_config_path: Path, pick_config_path: Path,
                  calibration_path: Path, intrinsics_path: Path | None, log_dir: Path,
                  confirm: Callable[[str], str] = input,
                  serial_factory: Callable[..., Any] | None = None) -> RobotSession:
    if mode not in ("dry-run", "serial"):
        raise RobotSessionError(f"unknown robot mode {mode!r}")
    robot_cfg = load_robot_config(robot_config_path)
    pick_cfg = load_pick_config(pick_config_path)
    geometry = load_robot_geometry(robot_cfg)
    protocol = load_protocol(robot_cfg)
    transform = CoordinateTransform.from_files(calibration_path, intrinsics_path)
    roi_path = Path(pick_cfg.roi_path)
    roi = load_roi(roi_path if roi_path.is_absolute() else project_root / roi_path)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir.mkdir(parents=True, exist_ok=True)

    if mode == "serial":
        port, baud = resolve_serial_settings(robot_cfg, load_env_file(project_root / ".env"))
        problems = serial_problems(robot_cfg, transform, pick_cfg, roi, port, baud)
        if problems:
            raise RobotSessionError("--robot serial refused:\n  - " + "\n  - ".join(problems))
        print("\n=== REAL ROBOT MODE ===")
        print(f"port {port} @ {baud}, {transform.message()}")
        print(f"command template: {protocol.command_template!r}")
        print("Commands start ONLY with key P (one pick) or key A (auto). X = emergency stop message,")
        print("which does NOT replace the hardware E-stop. Keep the hardware E-stop in reach.")
        if confirm("Type YES to allow commands to the robot: ").strip() != "YES":
            raise RobotSessionError("not confirmed by the operator")
        link: RobotLink = SerialLink(port, baud, protocol, serial_factory).open()
        ack_timeout, done_timeout = protocol.ack_timeout_s, protocol.done_timeout_s
        expect_ack = bool(protocol.ack_pattern)
        assume_done = None if protocol.done_pattern else protocol.no_done_wait_s
    else:
        assume_done = None
        link = DryRunLink(pick_cfg.dry_run_motion_s, protocol, log_dir / f"robot_commands_{stamp}.csv")
        ack_timeout, done_timeout, expect_ack = 2.0, pick_cfg.dry_run_motion_s + 10.0, True

    log_file = (log_dir / f"picks_{stamp}.csv").open("w", newline="", encoding="utf-8")
    writer = csv.DictWriter(log_file, fieldnames=PICK_LOG_FIELDS, extrasaction="ignore")
    writer.writeheader()
    session = RobotSession(mode, None, link, transform, geometry.workspace_polygon, log_file)  # type: ignore[arg-type]

    def on_event(row: dict[str, Any]) -> None:
        row = dict(row, time_s=f"{row['time'] - session.start_time:.3f}")
        writer.writerow(row)
        log_file.flush()
        print(f"[robot] {row['event']}: job {row['job_id']} ID {row['track_id']} "
              f"{row['class_name'] or ''} {row['message'] or ''}".rstrip())

    session.manager = PickManager(link, transform, geometry, pick_cfg, roi, ack_timeout, done_timeout,
                                  expect_ack, on_event, assume_done_after_s=assume_done)
    print(f"Robot mode: {mode} | {transform.message()} | ROI: {'yes' if roi else 'NO'} | "
          f"pick log: {log_file.name}")
    need_z, need_place = session.manager._command_needs()
    missing = geometry.missing(need_z, need_place)
    if not transform.has_height_model and any(
            h for h in [geometry.product_height_mm, *geometry.product_height_mm_by_class.values()] if h):
        missing.append("camera position (calibration/camera_position.json) for the product height")
    if mode == "dry-run" and missing:
        print(f"  dry-run: robot values not set yet ({', '.join(missing)}) - commands are logged as incomplete")
    return session
