"""Automatic detection of the hand-drawn calibration marks on the robot plate.

The user drew coloured (yellow) lines on the plate, in robot millimetres:
- the two axes through the robot centre (X = 0 and Y = 0),
- concentric squares with corners at (+-s, +-s) for s in ``squares_mm`` (60, 70, 130).

Every crossing of two drawn lines is a calibration point with KNOWN robot X, Y:
the centre, the square corners and the points where the axes cross the square
sides. Given a rough guess of where the plate is in the image (the previous
calibration, or 4 clicked points), each crossing is measured precisely:
the two drawn lines are fitted locally (weighted total least squares on the
"yellowness" of the pixels) and intersected. Fitting short local segments keeps
lens distortion and slightly curved hand-drawn lines from biasing the result.

Nothing here invents robot coordinates: the mark layout is the user's drawing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

import cv2
import numpy as np

try:
    from .calibration import CHECK, FIT, CalibrationPoint
except ImportError:  # Support running from inside src/.
    from calibration import CHECK, FIT, CalibrationPoint

ProjectFn = Callable[[np.ndarray], np.ndarray]     # (N, 2) robot mm -> (N, 2) pixels

DEFAULT_SQUARES_MM = (60.0, 70.0, 130.0)
DEFAULT_CHECK_SQUARE_MM = 70.0                     # its 4 corners are independent check points


@dataclass(frozen=True)
class MarkLine:
    """A drawn straight line: X = value (axis "x") or Y = value (axis "y"), over [lo, hi]."""

    axis: str
    value: float
    lo: float
    hi: float

    def points(self, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=np.float64)
        const = np.full_like(t, self.value)
        return np.column_stack([const, t] if self.axis == "x" else [t, const])

    def along(self, xy: Sequence[float]) -> float:
        return float(xy[1] if self.axis == "x" else xy[0])


@dataclass(frozen=True)
class MarkPoint:
    name: str
    x_mm: float
    y_mm: float
    lines: tuple[MarkLine, MarkLine]
    role: str = FIT
    outer: bool = False          # well isolated: usable with a rough first guess


@dataclass
class PlateLayout:
    squares_mm: tuple[float, ...] = DEFAULT_SQUARES_MM
    check_square_mm: float | None = DEFAULT_CHECK_SQUARE_MM

    def __post_init__(self) -> None:
        self.squares_mm = tuple(sorted(float(s) for s in self.squares_mm))
        if not self.squares_mm or self.squares_mm[0] <= 0:
            raise ValueError("squares_mm must be positive half-sizes")

    @property
    def half_extent(self) -> float:
        return self.squares_mm[-1]

    def lines(self) -> list[MarkLine]:
        r = self.half_extent
        out = [MarkLine("x", 0.0, -r, r), MarkLine("y", 0.0, -r, r)]
        for s in self.squares_mm:
            for sign in (1, -1):
                out += [MarkLine("x", sign * s, -s, s), MarkLine("y", sign * s, -s, s)]
        return out

    def points(self) -> list[MarkPoint]:
        r = self.half_extent
        axis_x, axis_y = MarkLine("x", 0.0, -r, r), MarkLine("y", 0.0, -r, r)
        pts = [MarkPoint("O", 0.0, 0.0, (axis_x, axis_y), FIT, True)]
        for s in self.squares_mm:
            outer = s == r
            tag = f"{s:g}"
            for sx in (1, -1):                 # axis crossings
                vline = MarkLine("x", sx * s, -s, s)
                hline = MarkLine("y", sx * s, -s, s)
                sign = "+" if sx > 0 else "-"
                pts.append(MarkPoint(f"X{sign}{tag}", sx * s, 0.0, (vline, axis_y), FIT, outer))
                pts.append(MarkPoint(f"Y{sign}{tag}", 0.0, sx * s, (hline, axis_x), FIT, outer))
            role = CHECK if self.check_square_mm is not None and s == self.check_square_mm else FIT
            for sx in (1, -1):                 # corners
                for sy in (1, -1):
                    name = f"S{tag}{'+' if sx > 0 else '-'}{'+' if sy > 0 else '-'}"
                    pts.append(MarkPoint(name, sx * s, sy * s,
                                         (MarkLine("x", sx * s, -s, s), MarkLine("y", sy * s, -s, s)),
                                         role, outer))
        return pts


@dataclass
class DetectedMark:
    mark: MarkPoint
    u: float
    v: float
    support: tuple[int, int]
    moved_px: float                      # distance from the predicted position

    def to_point(self) -> CalibrationPoint:
        return CalibrationPoint(self.mark.name, self.u, self.v, self.mark.x_mm, self.mark.y_mm, self.mark.role)


@dataclass
class DetectionResult:
    marks: list[DetectedMark] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)      # name -> reason
    homography_mm_to_px: np.ndarray | None = None              # plain H refitted on the marks

    def points(self) -> list[CalibrationPoint]:
        return [m.to_point() for m in self.marks]


# ------------------------------------------------------------------ image response
def line_response(image_bgr: np.ndarray, blur_px: float = 25.0) -> np.ndarray:
    """How much more yellow each pixel is than its surroundings (Lab b* channel)."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    b = lab[:, :, 2].astype(np.float32)
    return b - cv2.GaussianBlur(b, (0, 0), blur_px)


def homography_projector(h_mm_to_px: np.ndarray) -> ProjectFn:
    h = np.asarray(h_mm_to_px, dtype=np.float64)

    def project(xy: np.ndarray) -> np.ndarray:
        p = np.column_stack([np.asarray(xy, np.float64).reshape(-1, 2), np.ones(len(np.asarray(xy).reshape(-1, 2)))])
        q = p @ h.T
        return q[:, :2] / q[:, 2:3]
    return project


BOOTSTRAP_ORDER = ("X+", "Y+", "X-", "Y-")


def bootstrap_homography(clicked_px: Sequence[Sequence[float]], layout: PlateLayout | None = None) -> np.ndarray:
    """mm -> px homography from 4 clicks where the axes cross the OUTER square, in the
    order X+, Y+, X-, Y- (no three of them are collinear)."""
    r = (layout or PlateLayout()).half_extent
    src = np.array([[r, 0], [0, r], [-r, 0], [0, -r]], np.float64)
    dst = np.asarray(clicked_px, np.float64).reshape(4, 2)
    h, _ = cv2.findHomography(src, dst, 0)
    if h is None:
        raise ValueError("the 4 clicked points are degenerate")
    return h


# ------------------------------------------------------------------------ fitting
def _local_line(project: ProjectFn, line: MarkLine, at: Sequence[float], half_mm: float) -> tuple[np.ndarray, np.ndarray] | None:
    """Predicted image line (point, unit direction) for the drawn segment near ``at``."""
    t0 = line.along(at)
    lo, hi = max(line.lo, t0 - half_mm), min(line.hi, t0 + half_mm)
    if hi - lo < 1e-6:
        return None
    px = project(line.points(np.linspace(lo, hi, 9)))
    if not np.all(np.isfinite(px)):
        return None
    m = px.mean(axis=0)
    _, _, vt = np.linalg.svd(px - m)
    return m, vt[0]


def _intersect(l1: tuple[np.ndarray, np.ndarray], l2: tuple[np.ndarray, np.ndarray]) -> np.ndarray | None:
    (p, d), (q, e) = l1, l2
    a = np.column_stack([d, -e])
    if abs(np.linalg.det(a)) < 1e-3:
        return None
    t = np.linalg.solve(a, q - p)
    return p + t[0] * d


def _segment_mask_px(project: ProjectFn, line: MarkLine, at: Sequence[float], half_mm: float) -> np.ndarray:
    t0 = line.along(at)
    lo, hi = max(line.lo, t0 - half_mm), min(line.hi, t0 + half_mm)
    return project(line.points(np.linspace(lo, hi, 25)))


def _dist_to_polyline(p: np.ndarray, poly: np.ndarray) -> np.ndarray:
    best = np.full(len(p), np.inf)
    for a, b in zip(poly[:-1], poly[1:]):
        ab = b - a
        t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
        best = np.minimum(best, np.linalg.norm(p - (a + t[:, None] * ab), axis=1))
    return best


def _fit_drawn_line(resp: np.ndarray, project: ProjectFn, line: MarkLine, mark: MarkPoint,
                    others: list[MarkLine], center: np.ndarray, search_px: float, radius_px: float,
                    half_mm: float, min_support: int) -> tuple[tuple[np.ndarray, np.ndarray] | None, int]:
    guess = _local_line(project, line, (mark.x_mm, mark.y_mm), half_mm)
    if guess is None:
        return None, 0
    p0, d = guess
    n = np.array([-d[1], d[0]])
    h, w = resp.shape
    r = int(math.ceil(radius_px))
    x0, x1 = max(0, int(center[0]) - r), min(w, int(center[0]) + r + 1)
    y0, y1 = max(0, int(center[1]) - r), min(h, int(center[1]) + r + 1)
    if x1 - x0 < 5 or y1 - y0 < 5:
        return None, 0
    patch = resp[y0:y1, x0:x1]
    thr = max(4.0, float(np.percentile(patch, 90)))
    ys, xs = np.nonzero(patch > thr)
    if len(xs) < min_support:
        return None, len(xs)
    pts = np.column_stack([xs + x0, ys + y0]).astype(np.float64)
    wts = patch[ys, xs].astype(np.float64) - thr + 1.0
    dist_c = np.linalg.norm(pts - center, axis=1)
    keep = (dist_c < radius_px) & (dist_c > 14.0)
    # Only the drawn part of this line (corners: one side only), not the other lines.
    seg = _segment_mask_px(project, line, (mark.x_mm, mark.y_mm), half_mm)
    keep &= _dist_to_polyline(pts, seg) < search_px + 4
    for other in others:
        if other == line:
            continue
        oseg = _segment_mask_px(project, other, (mark.x_mm, mark.y_mm), half_mm * 1.5)
        keep &= _dist_to_polyline(pts, oseg) > 9.0 if np.all(np.isfinite(oseg)) else True
    pts, wts = pts[keep], wts[keep]
    if len(pts) < min_support:
        return None, len(pts)
    # 1) locate the drawn line across the search band: the offset whose pixels cover
    #    the most of the window LENGTH (a long straight stroke), so handwritten digits
    #    or blobs next to a crossing are not mistaken for the line.
    off = (pts - p0) @ n
    inside = np.abs(off) <= search_px
    if inside.sum() < min_support:
        return None, int(inside.sum())
    along = np.floor(((pts - p0) @ d) / 4.0).astype(int)
    best, peak = -1.0, 0.0
    for b in np.arange(-search_px, search_px + 0.5, 1.0):
        near = inside & (np.abs(off - b) < 3.0)
        if not near.any():
            continue
        score = len(np.unique(along[near])) - 0.01 * abs(b)      # coverage, then closeness
        if score > best:
            best, peak = score, float(b)
    # 2) weighted total least squares on the pixels of that ridge, refined twice.
    sel = np.abs(off - peak) < 6.0
    for _ in range(3):
        if sel.sum() < min_support:
            return None, int(sel.sum())
        q, ww = pts[sel], wts[sel]
        m = (q * ww[:, None]).sum(0) / ww.sum()
        cov = ((q - m) * ww[:, None]).T @ (q - m)
        evals, evecs = np.linalg.eigh(cov)
        d_fit = evecs[:, 1]
        if abs(float(d_fit @ d)) < math.cos(math.radians(15)):
            return None, int(sel.sum())           # fitted something at the wrong angle
        n_fit = np.array([-d_fit[1], d_fit[0]])
        sel = np.abs((pts - m) @ n_fit) < 4.0
    return (m, d_fit), int(sel.sum())


def detect_marks(image_bgr: np.ndarray, project: ProjectFn, layout: PlateLayout | None = None,
                 search_px: float = 40.0, radius_px: float | None = None,
                 min_support: int = 25) -> DetectionResult:
    """Measure every visible mark crossing.

    Two passes: the well separated outer marks are found with a wide search window
    from the rough ``project`` guess, a homography refitted on them predicts the
    inner marks (nested squares only ~10 mm apart) for a narrow second pass.
    """
    layout = layout or PlateLayout()
    resp = line_response(image_bgr)
    h, w = resp.shape
    marks = layout.points()
    all_lines = layout.lines()
    result = DetectionResult()

    def run(selection: list[MarkPoint], proj: ProjectFn, search: float) -> list[DetectedMark]:
        found = []
        for mark in selection:
            pred = proj(np.array([[mark.x_mm, mark.y_mm]]))[0]
            if not np.all(np.isfinite(pred)) or not (8 <= pred[0] < w - 8 and 8 <= pred[1] < h - 8):
                result.skipped[mark.name] = "outside the image"
                continue
            # Window in px ~ 25 mm along each line around the crossing.
            scale = np.linalg.norm(proj(np.array([[mark.x_mm + 10, mark.y_mm]]))[0] - pred) / 10.0
            rad = radius_px or float(np.clip(25.0 * scale, 50.0, 140.0))
            nearby = [ln for ln in all_lines
                      if (ln.axis == "x" and abs(ln.value - mark.x_mm) < 40 and ln.lo - 5 <= mark.y_mm <= ln.hi + 5)
                      or (ln.axis == "y" and abs(ln.value - mark.y_mm) < 40 and ln.lo - 5 <= mark.x_mm <= ln.hi + 5)]
            fits, supports = [], []
            for line in mark.lines:
                fit, sup = _fit_drawn_line(resp, proj, line, mark, nearby, pred, search, rad,
                                           half_mm=25.0, min_support=min_support)
                fits.append(fit)
                supports.append(sup)
            if fits[0] is None or fits[1] is None:
                result.skipped[mark.name] = f"line not found (support {supports[0]}, {supports[1]})"
                continue
            pt = _intersect(fits[0], fits[1])
            if pt is None or np.linalg.norm(pt - pred) > search + 5:
                result.skipped[mark.name] = "lines do not cross near the expected place"
                continue
            result.skipped.pop(mark.name, None)
            found.append(DetectedMark(mark, float(pt[0]), float(pt[1]), (supports[0], supports[1]),
                                      float(np.linalg.norm(pt - pred))))
        return found

    outer = run([m for m in marks if m.outer], project, search_px)
    proj2 = project
    if len(outer) >= 4:
        src = np.array([[m.mark.x_mm, m.mark.y_mm] for m in outer])
        dst = np.array([[m.u, m.v] for m in outer])
        h_out, _ = cv2.findHomography(src, dst, 0)
        if h_out is not None:
            proj2 = homography_projector(h_out)
    # Second pass for ALL marks with the refined prediction (narrow band, accurate
    # exclusion of the neighbouring lines).
    if proj2 is project:
        result.marks = outer + run([m for m in marks if not m.outer], proj2, min(search_px, 12.0))
    else:
        result.skipped.clear()
        result.marks = (run([m for m in marks if m.outer], proj2, min(search_px, 20.0))
                        + run([m for m in marks if not m.outer], proj2, min(search_px, 12.0)))

    def refit() -> None:
        if len(result.marks) >= 4:
            src = np.array([[m.mark.x_mm, m.mark.y_mm] for m in result.marks])
            dst = np.array([[m.u, m.v] for m in result.marks])
            result.homography_mm_to_px, _ = cv2.findHomography(src, dst, 0)
    refit()
    # Third pass: retry the missing marks with the homography of everything found.
    missing = [m for m in marks if result.skipped.get(m.name, "outside the image") != "outside the image"]
    if missing and result.homography_mm_to_px is not None:
        result.marks += run(missing, homography_projector(result.homography_mm_to_px), min(search_px, 12.0))
        refit()
    order = {m.name: i for i, m in enumerate(marks)}
    result.marks.sort(key=lambda m: order[m.mark.name])
    return result


def draw_detection(image_bgr: np.ndarray, result: DetectionResult, project: ProjectFn | None = None) -> np.ndarray:
    """Overlay: found crossings (green fit / orange check) and predicted-but-missing ones (red)."""
    out = image_bgr.copy()
    for m in result.marks:
        c = (int(round(m.u)), int(round(m.v)))
        color = (0, 140, 255) if m.mark.role == CHECK else (0, 220, 0)
        cv2.drawMarker(out, c, color, cv2.MARKER_TILTED_CROSS, 18, 2)
        cv2.putText(out, m.mark.name, (c[0] + 8, c[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    if project is not None:
        names = {m.mark.name for m in result.marks}
        for mark in PlateLayout().points():
            if mark.name in names or result.skipped.get(mark.name) == "outside the image":
                continue
            p = project(np.array([[mark.x_mm, mark.y_mm]]))[0]
            if np.all(np.isfinite(p)):
                cv2.circle(out, (int(p[0]), int(p[1])), 10, (0, 0, 255), 2)
    return out
