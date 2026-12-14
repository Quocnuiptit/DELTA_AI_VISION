"""Task 5: safety checks that decide whether a tracked product may be picked.

Two groups of checks:

- vision checks (always enforced): the product is LOCKED, freshly observed, not
  of uncertain class, locked for long enough, inside the pixel ROI, clear of
  neighbours and of exclusion zones, and the scene is stable (no hand / robot arm
  creating new tracks, no camera shift) - see ``SceneMonitor``;
- robot checks (enforced on the real robot; warnings in dry-run): calibrated
  X/Y inside the robot workspace polygon, pick Z and the class place position
  configured and inside the Z limits.

All robot geometry comes from ``config/robot_config.json`` and is null until the
user measures it. Nothing here is guessed.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Iterable, Sequence

try:
    from .tracking import LOCKED, MOVED, REMOVED
except ImportError:  # Support running from inside src/.
    from tracking import LOCKED, MOVED, REMOVED


# --------------------------------------------------------------------------- configs
# nearest_bin: product closest (robot mm) to the bin of its own class first (robot_config bin_positions_mm).
SELECTION_ORDERS = ("oldest_lock", "nearest_bin", "left_to_right", "top_to_bottom")


@dataclass
class PickSafetyConfig:
    """Operational pick rules in pixels/seconds (config/pick_config.json)."""

    min_lock_age_s: float = 1.0
    max_stale_s: float = 1.0
    min_lock_confidence: float = 0.5
    allow_uncertain_class: bool = False
    allowed_classes: list[str] = field(default_factory=lambda: ["circle", "square", "triangle"])
    require_roi: bool = True
    roi_path: str = "config/workspace_roi.json"
    min_neighbor_distance_px: float = 0.0
    scene_stable_s: float = 2.0
    exclusion_radius_px: float = 60.0
    post_pick_exclusion_s: float = 10.0
    verify_settle_s: float = 1.0
    verify_window_s: float = 2.0
    verify_radius_px: float = 40.0
    verify_min_hits: int = 2
    max_auto_attempts: int | None = 1          # None = retry until the product is gone
    max_manual_attempts: int = 3
    selection_order: str = "oldest_lock"       # or nearest_bin / left_to_right / top_to_bottom
    max_wait_s: float | None = None            # a product LOCKED this long is picked first (None = off)
    dry_run_motion_s: float = 4.0
    # Pipeline (needs a robot link that queues: protocol.queued_pattern / dry-run):
    pipeline_depth: int = 1                    # 1 = one command at a time; 2 = one running + one queued
    pipeline_min_distance_mm: float = 40.0     # queued product at least this far from the others in flight
    watch_after_pick_s: float = 6.0            # pipeline: PICKED spot still watched; product back -> retry
    stop_when_empty_s: float = 0.0             # auto OFF after the ROI stayed empty this long (0 = never)

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value < 0:
                raise ValueError(f"{f.name} must be non-negative")
        if self.selection_order not in SELECTION_ORDERS:
            raise ValueError("selection_order must be one of " + ", ".join(SELECTION_ORDERS))
        if self.verify_min_hits < 1 or self.max_manual_attempts < 1:
            raise ValueError("verify_min_hits >= 1, max_auto_attempts >= 0, max_manual_attempts >= 1")
        if self.pipeline_depth not in (1, 2):
            raise ValueError("pipeline_depth must be 1 or 2 (the firmware queues one command)")
        if self.verify_radius_px <= 0 or self.exclusion_radius_px <= 0:
            raise ValueError("verify_radius_px and exclusion_radius_px must be positive")


def load_pick_config(path: str | Path) -> PickSafetyConfig:
    raw = _read_json(path)
    known = {f.name for f in fields(PickSafetyConfig)}
    values = {k: v for k, v in raw.items() if not k.startswith("_")}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown pick config keys: {sorted(unknown)}")
    return PickSafetyConfig(**values)


@dataclass
class RobotGeometry:
    """Robot-side values measured by the user (config/robot_config.json). None = unknown."""

    workspace_polygon: list[list[float]] | None = None    # [[X, Y], ...] mm
    z_limits_mm: list[float] | None = None                # [z_min, z_max]
    pick_z_mm: float | None = None
    pick_z_mm_by_class: dict[str, float | None] = field(default_factory=dict)
    place_positions_mm: dict[str, list[float] | None] = field(default_factory=dict)  # class -> [X,Y,Z]
    max_check_error_mm: float | None = None
    dry_run: bool = True
    product_height_mm: float | None = None                 # product top above the calibration plane
    product_height_mm_by_class: dict[str, float | None] = field(default_factory=dict)
    # Height used for the parallax correction of the MASK CENTROID. The labels/masks cover
    # the top face AND the visible side faces, so the centroid lies between the images of the
    # bottom and top centres: a lower "effective" height (~10 mm for 19 mm products) gives the
    # true product centre. None = use the product height (centroid of the top face only).
    parallax_height_mm: float | None = None
    parallax_height_mm_by_class: dict[str, float | None] = field(default_factory=dict)
    # Centre of the sorting bin of each class, robot X, Y mm (firmware values; used to choose
    # the pick order "nearest_bin"). None = unknown.
    bin_positions_mm: dict[str, list[float] | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.workspace_polygon is not None and len(self.workspace_polygon) < 3:
            raise ValueError("workspace_polygon needs >= 3 [X, Y] vertices")
        if self.z_limits_mm is not None and (len(self.z_limits_mm) != 2
                                             or self.z_limits_mm[0] >= self.z_limits_mm[1]):
            raise ValueError("z_limits_mm must be [z_min, z_max] with z_min < z_max")
        for name, pos in self.place_positions_mm.items():
            if pos is not None and len(pos) != 3:
                raise ValueError(f"place_positions_mm[{name!r}] must be [X, Y, Z]")
        for name, pos in self.bin_positions_mm.items():
            if pos is not None and (len(pos) != 2 or not all(math.isfinite(float(v)) for v in pos)):
                raise ValueError(f"bin_positions_mm[{name!r}] must be [X, Y]")
        heights = [self.product_height_mm, *self.product_height_mm_by_class.values(),
                   self.parallax_height_mm, *self.parallax_height_mm_by_class.values()]
        if any(h is not None and float(h) < 0 for h in heights):
            raise ValueError("product / parallax heights must be >= 0 mm")

    def product_height_for(self, class_name: str) -> float | None:
        """Height of the product top above the calibration plane (None = unknown)."""
        h = self.product_height_mm_by_class.get(class_name)
        if h is not None:
            return float(h)
        return None if self.product_height_mm is None else float(self.product_height_mm)

    def parallax_height_for(self, class_name: str) -> float | None:
        """Height (mm) at which the mask centroid is lifted to remove parallax (None = unknown).

        Per-class value, else ``parallax_height_mm``, else the product height."""
        h = self.parallax_height_mm_by_class.get(class_name)
        if h is not None:
            return float(h)
        if self.parallax_height_mm is not None:
            return float(self.parallax_height_mm)
        return self.product_height_for(class_name)

    def heights_in_use(self) -> list[float]:
        """Every configured non-zero correction height (needs a camera position)."""
        values = [self.product_height_mm, *self.product_height_mm_by_class.values(),
                  self.parallax_height_mm, *self.parallax_height_mm_by_class.values()]
        return [float(h) for h in values if h]

    def bin_for(self, class_name: str) -> tuple[float, float] | None:
        pos = self.bin_positions_mm.get(class_name)
        return None if pos is None else (float(pos[0]), float(pos[1]))

    def pick_z_for(self, class_name: str) -> float | None:
        z = self.pick_z_mm_by_class.get(class_name)
        return float(z) if z is not None else (None if self.pick_z_mm is None else float(self.pick_z_mm))

    def place_for(self, class_name: str) -> tuple[float, float, float] | None:
        pos = self.place_positions_mm.get(class_name)
        return None if pos is None else (float(pos[0]), float(pos[1]), float(pos[2]))

    def missing(self, need_z: bool = True, need_place: bool = True) -> list[str]:
        """Unset values; Z / place values only count when the robot command carries them."""
        need = []
        if self.workspace_polygon is None:
            need.append("workspace_polygon")
        if self.z_limits_mm is None and (need_z or need_place):
            need.append("z_limits_mm")
        if need_z and self.pick_z_mm is None and not any(v is not None for v in self.pick_z_mm_by_class.values()):
            need.append("pick_z_mm")
        if need_place and not any(v is not None for v in self.place_positions_mm.values()):
            need.append("place_positions_mm")
        if self.max_check_error_mm is None:
            need.append("max_check_error_mm")
        if (self.product_height_mm is None and self.parallax_height_mm is None
                and not any(v is not None for v in self.product_height_mm_by_class.values())
                and not any(v is not None for v in self.parallax_height_mm_by_class.values())):
            need.append("product_height_mm")
        return need


def load_robot_geometry(robot_config: dict[str, Any]) -> RobotGeometry:
    keys = {f.name for f in fields(RobotGeometry)}
    return RobotGeometry(**{k: robot_config[k] for k in keys if k in robot_config
                            and robot_config[k] is not None})


def load_robot_config(path: str | Path) -> dict[str, Any]:
    return _read_json(path)


# ------------------------------------------------------------------------- geometry
def point_in_polygon(point: Sequence[float], polygon: Sequence[Sequence[float]]) -> bool:
    """Ray casting; points on an edge count as inside."""
    x, y = float(point[0]), float(point[1])
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = map(float, polygon[i])
        x2, y2 = map(float, polygon[(i + 1) % n])
        # On-segment test.
        cross = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
        if abs(cross) < 1e-9 and min(x1, x2) - 1e-9 <= x <= max(x1, x2) + 1e-9 \
                and min(y1, y2) - 1e-9 <= y <= max(y1, y2) + 1e-9:
            return True
        if (y1 > y) != (y2 > y):
            x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_cross:
                inside = not inside
    return inside


@dataclass
class PixelROI:
    """Pick area drawn on the camera image (tools/define_roi.py)."""

    polygon_px: list[list[float]]
    image_size: tuple[int, int]

    def contains(self, uv: Sequence[float]) -> bool:
        return point_in_polygon(uv, self.polygon_px)


def load_roi(path: str | Path) -> PixelROI | None:
    p = Path(path)
    if not p.is_file():
        return None
    data = _read_json(p)
    poly = data.get("polygon_px")
    if not poly or len(poly) < 3:
        raise ValueError(f"{path}: polygon_px needs >= 3 points")
    return PixelROI([list(map(float, pt)) for pt in poly], tuple(data["image_size"]))


def save_roi(path: str | Path, polygon_px: Sequence[Sequence[float]], image_size: tuple[int, int]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"type": "pixel_roi", "image_size": list(image_size),
                             "polygon_px": [list(map(float, pt)) for pt in polygon_px]}, indent=2) + "\n",
                 encoding="utf-8")


# ---------------------------------------------------------------------- scene state
class SceneMonitor:
    """'Stable' = no new tracks, no moved products and no scene shift for a while.

    A hand placing products or the robot arm crossing the view creates new tracks
    and MOVED states, so no pick is started while that happens. Revivals of a
    rarely detected product are not counted as activity.
    """

    def __init__(self, stable_seconds: float) -> None:
        self.stable_seconds = float(stable_seconds)
        self.last_activity: float | None = None
        self.last_reason = "startup"

    def update(self, now: float, tracker_stats: dict[str, Any], tracks: Iterable[Any]) -> None:
        reasons = []
        if tracker_stats.get("created"):
            reasons.append("new track")
        if tracker_stats.get("scene_shift"):
            reasons.append("scene shift")
        if tracker_stats.get("merged"):
            reasons.append("duplicate merged")
        if any(t.state == MOVED for t in tracks):
            reasons.append("product moving")
        if reasons or self.last_activity is None:
            self.last_activity = now
            self.last_reason = ", ".join(reasons) or "startup"

    def is_stable(self, now: float) -> bool:
        return self.last_activity is not None and now - self.last_activity >= self.stable_seconds

    def describe(self, now: float) -> str:
        if self.is_stable(now):
            return "scene stable"
        left = self.stable_seconds - (now - (self.last_activity or now))
        return f"scene busy ({self.last_reason}) {max(0.0, left):.1f}s"


# --------------------------------------------------------------------------- checks
@dataclass
class ExclusionZone:
    center_px: tuple[float, float]
    radius_px: float
    until: float | None          # None = while the job is active
    reason: str


def vision_reasons(track: Any, now: float, cfg: PickSafetyConfig, roi: PixelROI | None,
                   others: Iterable[Any], zones: Iterable[ExclusionZone],
                   frame_size: tuple[int, int] | None = None) -> list[str]:
    """Reasons why this track must not be picked now (empty list = OK)."""
    reasons: list[str] = []
    if track.state != LOCKED or track.locked_centroid is None:
        return [f"state {track.state}"]
    if now - track.last_seen > cfg.max_stale_s:
        reasons.append(f"not seen for {now - track.last_seen:.1f}s")
    if track.locked_at is None or now - track.locked_at < cfg.min_lock_age_s:
        reasons.append("lock too recent")
    if track.class_uncertain and not cfg.allow_uncertain_class:
        reasons.append("class uncertain")
    if track.class_name not in cfg.allowed_classes:
        reasons.append(f"class {track.class_name} not allowed")
    conf = (track.lock_confidence or {}).get("mean", track.confidence)
    if conf < cfg.min_lock_confidence:
        reasons.append(f"confidence {conf:.2f} < {cfg.min_lock_confidence:.2f}")
    uv = track.locked_centroid
    if roi is None:
        if cfg.require_roi:
            reasons.append("no pick ROI defined (tools/define_roi.py)")
    else:
        if frame_size is not None and tuple(roi.image_size) != tuple(frame_size):
            reasons.append("ROI was drawn for another image size")
        elif not roi.contains(uv):
            reasons.append("outside pick ROI")
    if cfg.min_neighbor_distance_px > 0:
        for other in others:
            if other is track or other.state == REMOVED:
                continue
            if math.dist(uv, other.current_centroid) < cfg.min_neighbor_distance_px:
                reasons.append(f"too close to ID {other.track_id}")
                break
    for zone in zones:
        if (zone.until is None or now < zone.until) and math.dist(uv, zone.center_px) <= zone.radius_px:
            reasons.append(f"exclusion zone ({zone.reason})")
            break
    return reasons


def robot_reasons(xy: tuple[float, float] | None, z: float | None,
                  place: tuple[float, float, float] | None, geometry: RobotGeometry,
                  calibration_message: str = "", need_z: bool = True, need_place: bool = True) -> list[str]:
    """Reasons why the robot target is not safe/complete (empty list = OK).

    ``need_z`` / ``need_place`` are False when the robot command does not carry them
    (the firmware then chooses pick height / drop position itself).
    """
    reasons: list[str] = []
    if not need_z:
        z = None
    if not need_place:
        place = None
    if xy is None:
        reasons.append(calibration_message or "no robot X/Y (uncalibrated)")
    elif geometry.workspace_polygon is None:
        reasons.append("robot workspace_polygon not configured")
    elif not point_in_polygon(xy, geometry.workspace_polygon):
        reasons.append(f"X/Y ({xy[0]:.1f}, {xy[1]:.1f}) outside robot workspace")
    if z is None and need_z:
        reasons.append("pick_z_mm not configured")
    if place is None and need_place:
        reasons.append("place position for this class not configured")
    elif place is not None and geometry.workspace_polygon is not None and not point_in_polygon(place[:2], geometry.workspace_polygon):
        reasons.append("place position outside robot workspace")
    if geometry.z_limits_mm is None:
        if need_z or need_place:
            reasons.append("z_limits_mm not configured")
    else:
        lo, hi = geometry.z_limits_mm
        for label, value in (("pick Z", z), ("place Z", None if place is None else place[2])):
            if value is not None and not lo <= value <= hi:
                reasons.append(f"{label} {value:.1f} outside z_limits_mm")
    return reasons


def _read_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data
