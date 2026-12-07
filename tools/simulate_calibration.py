"""Monte Carlo simulation of the whole calibration procedure - NO webcam, NO robot.

    python tools/simulate_calibration.py
    python tools/simulate_calibration.py --trials 50 --product-height 15 --robot-nonlinear 1.0

A virtual tilted camera (with lens distortion) watches a virtual delta robot
(repeatability noise, non-linear kinematic error at the edge) that places
products of a given height. Each scenario runs the real project code
(calibrate_intrinsics, fit_homography, CoordinateTransform) and then measures the
END-TO-END pick error on random products: where the robot tip really goes versus
where the product really is. All world numbers are SIMULATION ASSUMPTIONS, never
values of the user's robot; they only show which procedure gives the least error.
Output: logs/simulation/ (report.txt, scenarios.png, residuals_*.png, camera_view.png).
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, replace
from pathlib import Path

from _common import imwrite, resolve

import cv2
import numpy as np

from calibration_report import diagnose, plot_residuals
from src.calibration import (CHECK, FIT, CalibrationError, CalibrationPoint, CameraIntrinsics,
                             calibrate_intrinsics, chessboard_object_points, fit_homography)
from src.coordinate_transform import CoordinateTransform

SIZE = (1920, 1080)


@dataclass
class World:
    """Simulation assumptions (edit with CLI flags). NOT measured robot data."""

    workspace_half_mm: float = 100.0        # calibrated square pick area: [-a, a] x [-a, a]
    product_height_mm: float = 20.0
    mask_height_fraction: float = 0.85      # mask centroid ~ point at 85% of height (side faces seen)
    cam_pos_mm: tuple = (0.0, -300.0, 420.0)
    fx: float = 1400.0
    dist: tuple = (-0.22, 0.07, 0.0, 0.0, 0.0)
    centroid_noise_px: float = 0.3          # locked (median) mask centroid noise
    click_noise_px: float = 0.15            # sub-pixel click on a printed mark
    robot_repeat_mm: float = 0.10
    robot_nonlinear_edge_mm: float = 0.3    # delta kinematic error at the corner of the area
    hold_offset_mm: float = 0.3             # product not exactly centred on the suction cup
    pen_offset_mm: float = 0.2              # marker pen vs suction axis
    ruler_noise_mm: float = 0.5             # placing a product by hand at a ruler position
    camera_bump_deg: float = 0.0            # camera tilt change AFTER calibration


class Sim:
    def __init__(self, w: World, rng: np.random.Generator) -> None:
        self.w, self.rng = w, rng
        self.k = np.array([[w.fx, 0, SIZE[0] / 2], [0, w.fx, SIZE[1] / 2], [0, 0, 1]], float)
        self.d = np.array([w.dist], float)
        c = np.array(w.cam_pos_mm, float)
        z = -c / np.linalg.norm(c)                       # Looks at the robot origin.
        x = np.cross(z, [0, 0, 1.0])
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        self.r = np.vstack([x, y, z])
        self.c = c

    def project(self, xyz: np.ndarray, bumped: bool = False) -> np.ndarray:
        r = self.r
        if bumped and self.w.camera_bump_deg:
            tilt, _ = cv2.Rodrigues(np.array([math.radians(self.w.camera_bump_deg), 0, 0]))
            r = tilt @ r
        rvec, _ = cv2.Rodrigues(r)
        tvec = -r @ self.c
        uv, _ = cv2.projectPoints(np.asarray(xyz, float).reshape(-1, 3), rvec, tvec, self.k, self.d)
        return uv.reshape(-1, 2)

    def robot_actual(self, cmd: np.ndarray) -> np.ndarray:
        """Where the tip really goes for a commanded X/Y (systematic + random error)."""
        cmd = np.asarray(cmd, float).reshape(-1, 2)
        a = self.w.workspace_half_mm * math.sqrt(2)
        r = np.hypot(cmd[:, 0], cmd[:, 1])[:, None]
        # Radial error of magnitude edge_mm * (r / a)^2: 0 at the centre, edge_mm at the corner.
        bowl = cmd * self.w.robot_nonlinear_edge_mm * r / a ** 2
        return cmd + bowl + self.rng.normal(0, self.w.robot_repeat_mm, cmd.shape)

    def product_pixels(self, centers: np.ndarray, bumped: bool = False) -> np.ndarray:
        h = self.w.product_height_mm * self.w.mask_height_fraction
        xyz = np.column_stack([centers, np.full(len(centers), h)])
        return self.project(xyz, bumped) + self.rng.normal(0, self.w.centroid_noise_px, (len(centers), 2))

    def intrinsics(self, views: int = 15) -> CameraIntrinsics:
        board = chessboard_object_points(9, 6, 25.0)
        sets = []
        while len(sets) < views:
            rvec = self.rng.uniform(-0.45, 0.45, 3)
            tvec = np.array([self.rng.uniform(-250, 50), self.rng.uniform(-150, 30), self.rng.uniform(380, 750)])
            uv, _ = cv2.projectPoints(board, rvec, tvec, self.k, self.d)
            uv = uv.reshape(-1, 2) + self.rng.normal(0, 0.2, (len(board), 2))
            if (uv > 5).all() and (uv[:, 0] < SIZE[0] - 5).all() and (uv[:, 1] < SIZE[1] - 5).all():
                sets.append(uv.reshape(-1, 1, 2).astype(np.float32))
        return calibrate_intrinsics(sets, 9, 6, 25.0, SIZE)


@dataclass
class Scenario:
    key: str
    label: str
    method: str = "product"          # product: robot places products | flat: robot-drawn marks on the table
    grid: int = 5                    # n x n fit points; 2 = only the 4 corners
    intrinsics: bool = True
    world: dict | None = None


def grid_points(a: float, n: int) -> np.ndarray:
    s = np.linspace(-a, a, n)
    return np.array([(x, y) for y in s for x in s])


def check_points(a: float) -> np.ndarray:
    """Between the grid nodes (never on a fit point), spread over all quadrants."""
    return a * np.array([(-0.75, -0.25), (0.25, -0.75), (0.75, 0.25), (-0.25, 0.75), (0.25, 0.25)])


def calibrate(sim: Sim, sc: Scenario, intr: CameraIntrinsics | None):
    a = sim.w.workspace_half_mm
    pts = []
    for role, cmds in ((FIT, grid_points(a, sc.grid)), (CHECK, check_points(a))):
        if sc.method == "product":
            true_c = sim.robot_actual(cmds) + sim.rng.normal(0, sim.w.hold_offset_mm, cmds.shape)
            uv = sim.product_pixels(true_c)
        elif sc.method == "ruler":
            # Product placed by hand at ruler-measured positions in a self-made frame that is
            # (ideally) aligned with the robot axes; the robot is never involved.
            true_c = cmds + sim.rng.normal(0, sim.w.ruler_noise_mm, cmds.shape)
            uv = sim.product_pixels(true_c)
        else:
            true_c = sim.robot_actual(cmds) + sim.rng.normal(0, sim.w.pen_offset_mm, cmds.shape)
            uv = sim.project(np.column_stack([true_c, np.zeros(len(true_c))]))
            uv += sim.rng.normal(0, sim.w.click_noise_px, uv.shape)
        pts += [CalibrationPoint(f"{role[0].upper()}{i + 1}", float(u), float(v), float(x), float(y), role)
                for i, ((u, v), (x, y)) in enumerate(zip(uv, cmds))]
    cal = fit_homography(pts, SIZE, intr if sc.intrinsics else None, ransac_threshold_mm=3.0)
    return cal, pts


def end_to_end(sim: Sim, transform: CoordinateTransform, n: int = 200) -> np.ndarray:
    a = sim.w.workspace_half_mm
    centers = sim.rng.uniform(-a, a, (n, 2))
    uv = sim.product_pixels(centers, bumped=True)
    cmd = np.array([transform.pixel_to_robot(u, v, SIZE) for u, v in uv])
    tip = sim.robot_actual(cmd)
    return np.hypot(*(tip - centers).T)


def run(scenarios, base: World, trials: int, out: Path) -> list[str]:
    lines = []
    summary = []
    for sc in scenarios:
        w = replace(base, **(sc.world or {}))
        check_max, check_rms, e_mean, e_p95, e_max, pooled = [], [], [], [], [], []
        for t in range(trials):
            sim = Sim(w, np.random.default_rng(1000 + t))
            intr = sim.intrinsics() if sc.intrinsics else None
            try:
                cal, pts = calibrate(sim, sc, intr)
            except CalibrationError as exc:
                lines.append(f"{sc.label}: calibration failed ({exc})")
                break
            transform = CoordinateTransform(cal, intr if sc.intrinsics else None)
            err = end_to_end(sim, transform)
            check_max.append(cal.check_max_mm)
            check_rms.append(cal.check_rms_mm)
            e_mean.append(err.mean())
            e_p95.append(np.percentile(err, 95))
            e_max.append(err.max())
            pooled.append(err)
            if t == 0:
                hints = diagnose(pts, cal.residuals)
                plot_residuals(pts, cal.residuals, f"SIMULATION - {sc.label}", out / f"residuals_{sc.key}.png", hints)
        if not pooled:
            continue
        allerr = np.concatenate(pooled)
        summary.append((sc, float(np.mean(check_max)), float(np.mean(check_rms)), float(allerr.mean()),
                        float(np.percentile(allerr, 95)), float(allerr.max())))
    lines.append(f"{'scenario':<52} {'check max':>9} {'check rms':>9} | {'pick mean':>9} {'pick p95':>9} {'pick max':>9}")
    lines.append(f"{'':<52} {'(what the tool reports)':>19} | {'(real end-to-end error, mm)':>29}")
    for sc, cmax, crms, mean, p95, emax in summary:
        lines.append(f"{sc.label:<52} {cmax:9.2f} {crms:9.2f} | {mean:9.2f} {p95:9.2f} {emax:9.2f}")
    plot_summary(summary, out / "scenarios.png")
    return lines


def plot_summary(summary, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = [s[0].label for s in summary]
    y = np.arange(len(summary))
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(summary) + 1.6), dpi=110)
    ax.barh(y - 0.2, [s[3] for s in summary], 0.4, label="mean pick error", color="#4c78a8")
    ax.barh(y + 0.2, [s[4] for s in summary], 0.4, label="95% of picks below", color="#f58518")
    for i, s in enumerate(summary):
        ax.text(s[4] + 0.05, i + 0.2, f"{s[4]:.2f}", va="center", fontsize=8)
    ax.set_yticks(y, labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("end-to-end pick error (mm) - SIMULATION")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def camera_view(base: World, path: Path) -> float:
    """Synthetic camera image of the calibration layout; returns mm per pixel at the centre."""
    sim = Sim(base, np.random.default_rng(0))
    a = base.workspace_half_mm
    img = np.full((SIZE[1], SIZE[0], 3), 90, np.uint8)
    plate = np.array([(-1.6 * a, -1.6 * a), (1.6 * a, -1.6 * a), (1.6 * a, 1.6 * a), (-1.6 * a, 1.6 * a)])
    edge = np.vstack([np.linspace(plate[i], plate[(i + 1) % 4], 40) for i in range(4)])
    poly = sim.project(np.column_stack([edge, np.zeros(len(edge))])).astype(np.int32)
    cv2.fillPoly(img, [poly], (235, 235, 235))
    for x in np.linspace(-a, a, 9):                  # Robot mm grid lines (curved by distortion).
        for line in (np.column_stack([np.full(30, x), np.linspace(-a, a, 30)]),
                     np.column_stack([np.linspace(-a, a, 30), np.full(30, x)])):
            pl = sim.project(np.column_stack([line, np.zeros(30)])).astype(np.int32)
            cv2.polylines(img, [pl], False, (200, 170, 140), 1, cv2.LINE_AA)
    h = base.product_height_mm
    for role, pts, color in ((FIT, grid_points(a, 5), (0, 160, 0)), (CHECK, check_points(a), (0, 140, 255))):
        for x, y in pts:
            top = sim.project(np.array([[x, y, h]]))[0]
            base_pt = sim.project(np.array([[x, y, 0.0]]))[0]
            cv2.circle(img, tuple(np.round(top).astype(int)), 14, color, -1)
            cv2.line(img, tuple(np.round(base_pt).astype(int)), tuple(np.round(top).astype(int)), (60, 60, 60), 1)
    for text, yy in (("SIMULATED camera view (assumed geometry)", 40),
                     ("green = 5x5 fit points, orange = check points, dot = product top; "
                      "thin line = shift from table to product top (parallax)", 75)):
        cv2.putText(img, text, (20, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2, cv2.LINE_AA)
    imwrite(path, img)
    p0, p1 = sim.project(np.array([[0, 0, h], [1, 0, h]]))
    return 1.0 / float(np.hypot(*(p1 - p0)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--product-height", type=float, default=20.0)
    ap.add_argument("--area-half", type=float, default=100.0, help="half side of the calibrated area (mm)")
    ap.add_argument("--robot-nonlinear", type=float, default=0.3, help="delta error at area corner (mm)")
    ap.add_argument("--out", type=Path, default=Path("logs/simulation"))
    args = ap.parse_args()
    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base = World(workspace_half_mm=args.area_half, product_height_mm=args.product_height,
                 robot_nonlinear_edge_mm=args.robot_nonlinear)
    scenarios = [
        Scenario("recommended", "1 RECOMMENDED: robot places product, 5x5, lens fix"),
        Scenario("grid3", "2 robot places product, 3x3 grid, lens fix", grid=3),
        Scenario("corners", "3 only 4 corner points", grid=2),
        Scenario("nolens", "4 5x5 but NO lens correction", intrinsics=False),
        Scenario("flat", "5 marks drawn on the TABLE (Z=0), not product top", method="flat"),
        Scenario("offcentre", "6 product held off-centre 1.0 mm when placing", world={"hold_offset_mm": 1.0}),
        Scenario("badrobot", "7 robot kinematic error 2 mm at corners", world={"robot_nonlinear_edge_mm": 2.0}),
        Scenario("bump", "8 camera tilted 0.2 deg AFTER calibration", world={"camera_bump_deg": 0.2}),
        Scenario("ruler", "9 RULER frame (perfectly aligned!) + robot error 2 mm", method="ruler",
                 world={"robot_nonlinear_edge_mm": 2.0}),
    ]
    mmpx = camera_view(base, out / "camera_view.png")
    header = [
        "SIMULATION ONLY - assumed geometry, not the user's robot.",
        f"assumptions: area +/-{base.workspace_half_mm:.0f} mm, product height {base.product_height_mm:.0f} mm, "
        f"camera at {base.cam_pos_mm} mm, k1={base.dist[0]}, ~{mmpx:.2f} mm/px at centre",
        f"noise: centroid {base.centroid_noise_px} px, robot repeat {base.robot_repeat_mm} mm, "
        f"robot non-linear {base.robot_nonlinear_edge_mm} mm at corner, hold offset {base.hold_offset_mm} mm",
        f"trials per scenario: {args.trials}, 200 random products each", ""]
    lines = header + run(scenarios, base, args.trials, out)
    text = "\n".join(lines)
    print(text)
    (out / "report.txt").write_text(text + "\n", encoding="utf-8")
    print(f"\nsaved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
