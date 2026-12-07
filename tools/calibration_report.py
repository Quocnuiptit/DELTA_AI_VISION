"""Calibration residual report: error arrows per point + automatic diagnosis.

    python tools/calibration_report.py
    python tools/calibration_report.py --image calibration/frame_xxx.png   # other camera frame

Reads calibration/points.json + calibration/homography.json (+ intrinsics named
inside it). Writes logs/calibration_report.png (arrows in robot mm, exaggerated)
and prints the pattern of the errors, which tells WHY the calibration is off:
uniform shift (suction offset), radial pattern (lens / delta kinematics),
isolated outliers (typing or placement mistakes). No webcam or robot is used.

On the camera frame (--image, default: the frame the points were clicked on) it also
draws logs/calibration_axes.jpg: origin, X+ / Y+ arrows, the table mm grid and the
outline of the product-top plane, so anyone can see where the axes are.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Sequence

from _common import imread, imwrite, resolve

import cv2
import numpy as np

from src.calibration import (CHECK, CalibrationPoint, PointResidual, evaluate_points, load_calibration,
                             load_points)
from src.coordinate_transform import OK, CoordinateTransform
from src.safety import load_robot_config


def diagnose(points: Sequence[CalibrationPoint], residuals: Sequence[PointResidual]) -> list[str]:
    """Plain-language hints from the error pattern (inliers only)."""
    used = [(p, r) for p, r in zip(points, residuals) if r.inlier]
    if len(used) < 3:
        return ["too few points to diagnose"]
    d = np.array([(r.dx_mm, r.dy_mm) for _, r in used])
    xy = np.array([(p.x_mm, p.y_mm) for p, _ in used])
    err = np.hypot(d[:, 0], d[:, 1])
    rms = float(np.sqrt(np.mean(err ** 2)))
    hints = [f"inlier RMS {rms:.2f} mm, max {err.max():.2f} mm over {len(used)} points"]
    mean = d.mean(axis=0)
    if np.hypot(*mean) > 0.3 and np.hypot(*mean) > 0.5 * rms:
        hints.append(f"UNIFORM SHIFT ({mean[0]:+.2f}, {mean[1]:+.2f}) mm: every point off the same way -> "
                     "suction cup not concentric / product held off-centre / origin offset")
    centered = xy - xy.mean(axis=0)
    r = np.hypot(centered[:, 0], centered[:, 1])
    if r.max() > 0:
        radial = np.einsum("ij,ij->i", d - mean, centered / np.maximum(r[:, None], 1e-9))
        if len(r) >= 5 and np.std(r) > 0 and np.std(radial) > 0:
            corr = float(np.corrcoef(r, radial)[0, 1])
            if abs(corr) > 0.6 and np.abs(radial).max() > 0.5:
                hints.append(f"RADIAL PATTERN (corr {corr:+.2f}): error grows towards the edge -> lens "
                             "distortion (run calibrate_intrinsics) or delta kinematic error (check robot "
                             "with a ruler; shrink the ROI)")
    med = float(np.median(err))
    bad = [p.name for (p, _), e in zip(used, err) if e > max(3 * med, 1.0)]
    if bad:
        hints.append(f"OUTLIERS {bad}: re-measure these points (typing mistake / product slipped)")
    if len(hints) == 1:
        hints.append("no systematic pattern: remaining error is random (to reduce it: place/centre the "
                     "product more carefully, measure each point twice, add points)")
    return hints


def plot_residuals(points: Sequence[CalibrationPoint], residuals: Sequence[PointResidual], title: str,
                   out_path: str | Path, hints: Sequence[str] = ()) -> None:
    """Arrows in robot mm, scaled so the largest error is clearly visible."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xy = np.array([(p.x_mm, p.y_mm) for p in points])
    d = np.array([(r.dx_mm, r.dy_mm) for r in residuals])
    span = float(np.ptp(xy, axis=0).max()) or 1.0
    biggest = float(np.hypot(d[:, 0], d[:, 1]).max()) or 1.0
    scale = 0.12 * span / biggest
    fig, ax = plt.subplots(figsize=(8, 7.5), dpi=110)
    for p, r in zip(points, residuals):
        color = "#d62728" if not r.inlier else ("#ff7f0e" if p.role == CHECK else "#2ca02c")
        ax.plot(p.x_mm, p.y_mm, "o", color=color, ms=6)
        ax.annotate("", (p.x_mm + r.dx_mm * scale, p.y_mm + r.dy_mm * scale), (p.x_mm, p.y_mm),
                    arrowprops=dict(arrowstyle="->", color=color, lw=1.6))
        ax.text(p.x_mm, p.y_mm - 0.035 * span, f"{p.name}\n{r.error_mm:.2f}", ha="center", va="top",
                fontsize=7, color=color)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_xlabel("robot X (mm)")
    ax.set_ylabel("robot Y (mm)")
    ax.set_title(f"{title}\narrows x{scale:.0f} (green=fit, orange=check, red=outlier; numbers = error mm)",
                 fontsize=9)
    if hints:
        fig.text(0.01, 0.005, "\n".join(hints), fontsize=7, va="bottom", family="monospace")
        fig.subplots_adjust(bottom=0.08 + 0.025 * len(hints))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def draw_on_image(image: np.ndarray, points, residuals, transform: CoordinateTransform) -> np.ndarray:
    """Measured pixel -> where the calibration puts that robot point, arrows x10."""
    out = image.copy()
    for p, r in zip(points, residuals):
        pred = transform.robot_to_pixel(p.x_mm + r.dx_mm, p.y_mm + r.dy_mm, p.z_mm)
        true = transform.robot_to_pixel(p.x_mm, p.y_mm, p.z_mm)
        if pred is None or true is None:
            continue
        color = (0, 0, 255) if not r.inlier else ((0, 140, 255) if p.role == CHECK else (0, 200, 0))
        a = (int(round(p.u)), int(round(p.v)))
        b = (int(round(a[0] + 10 * (pred[0] - true[0]))), int(round(a[1] + 10 * (pred[1] - true[1]))))
        cv2.circle(out, a, 6, color, 2)
        cv2.arrowedLine(out, a, b, color, 2, tipLength=0.3)
        cv2.putText(out, f"{p.name} {r.error_mm:.2f}mm", (a[0] + 8, a[1] - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, color, 1, cv2.LINE_AA)
    return out


def _px(transform: CoordinateTransform, x: float, y: float, z: float = 0.0) -> tuple[int, int] | None:
    uv = transform.robot_to_pixel(x, y, z)
    return None if uv is None else (int(round(uv[0])), int(round(uv[1])))


def _label(img: np.ndarray, msg: str, org: tuple[int, int], color, scale: float = 0.6) -> None:
    (tw, th), base = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    x, y = org
    cv2.rectangle(img, (x - 3, y - th - 4), (x + tw + 3, y + base + 2), (20, 20, 20), -1)
    cv2.putText(img, msg, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def draw_axes(image: np.ndarray, transform: CoordinateTransform, points: Sequence[CalibrationPoint],
              residuals: Sequence[PointResidual], product_height_mm: float | None = None,
              grid_mm: float = 10.0) -> np.ndarray:
    """Robot frame drawn on the camera image: grid, origin, X+ / Y+ arrows, points."""
    out = image.copy()
    xs = [p.x_mm for p in points] + [0.0]
    ys = [p.y_mm for p in points] + [0.0]
    lo_x, hi_x = math.floor(min(xs) / 50) * 50 - 20, math.ceil(max(xs) / 50) * 50 + 20
    lo_y, hi_y = math.floor(min(ys) / 50) * 50 - 20, math.ceil(max(ys) / 50) * 50 + 20
    overlay = out.copy()
    for line in transform.grid_polylines((lo_x, hi_x), (lo_y, hi_y), grid_mm, samples=30):
        cv2.polylines(overlay, [np.round(line).astype(np.int32)], False, (200, 200, 200), 1, cv2.LINE_AA)
    for line in transform.grid_polylines((lo_x, hi_x), (lo_y, hi_y), 50.0, samples=30):
        cv2.polylines(overlay, [np.round(line).astype(np.int32)], False, (255, 255, 0), 1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.55, out, 0.45, 0, out)
    for v in range(int(lo_x // 50 * 50), int(hi_x) + 1, 50):          # mm labels along the axes
        a = _px(transform, v, 0)
        if a is not None and v:
            _label(out, f"{v:+d}", (a[0] + 4, a[1] + 18), (255, 255, 0), 0.45)
    for v in range(int(lo_y // 50 * 50), int(hi_y) + 1, 50):
        a = _px(transform, 0, v)
        if a is not None and v:
            _label(out, f"{v:+d}", (a[0] + 4, a[1] - 6), (255, 255, 0), 0.45)
    cal = transform.calibration
    if product_height_mm and cal is not None and cal.has_height_model:
        box = [(lo_x + 20, lo_y + 20), (hi_x - 20, lo_y + 20), (hi_x - 20, hi_y - 20), (lo_x + 20, hi_y - 20)]
        for z, color in ((0.0, (255, 255, 0)), (product_height_mm, (255, 0, 255))):
            pts = [_px(transform, x, y, z) for x, y in box]
            if None not in pts:
                cv2.polylines(out, [np.asarray(pts, np.int32)], True, color, 2, cv2.LINE_AA)
        corner = _px(transform, box[2][0], box[2][1], product_height_mm)
        if corner is not None:
            _label(out, f"magenta = same square seen at product top (Z={product_height_mm:g} mm)",
                   (corner[0] - 200, corner[1] - 12), (255, 0, 255), 0.5)
    o, ax, ay = _px(transform, 0, 0), _px(transform, 100, 0), _px(transform, 0, 100)
    if None not in (o, ax, ay):
        cv2.arrowedLine(out, o, ax, (0, 0, 255), 4, cv2.LINE_AA, tipLength=0.12)
        cv2.arrowedLine(out, o, ay, (0, 220, 0), 4, cv2.LINE_AA, tipLength=0.12)
        cv2.circle(out, o, 7, (0, 255, 255), -1)
        _label(out, "X+ (100 mm)", (ax[0] + 8, ax[1] + 6), (0, 0, 255), 0.7)
        _label(out, "Y+ (100 mm)", (ay[0] + 8, ay[1] + 6), (0, 220, 0), 0.7)
        _label(out, "O (0,0)", (o[0] + 10, o[1] + 26), (0, 255, 255), 0.6)
    for p, r in zip(points, residuals):
        c = (int(round(p.u)), int(round(p.v)))
        color = (0, 0, 255) if not r.inlier else ((0, 140, 255) if p.role == CHECK else (0, 200, 0))
        if p.elevated:
            color = (255, 0, 255) if p.role != CHECK else (255, 160, 255)
        cv2.drawMarker(out, c, color, cv2.MARKER_TILTED_CROSS, 18, 2)
        z = f" z{p.z_mm:g}" if p.elevated else ""
        _label(out, f"{p.name} ({p.x_mm:g},{p.y_mm:g}{z}) {r.error_mm:.2f}mm", (c[0] + 10, c[1] - 10), color, 0.45)
    if cal is not None and cal.camera_center_mm is not None:
        cx, cy, cz = cal.camera_center_mm
        nadir = _px(transform, cx, cy)
        h, w = out.shape[:2]
        if nadir is not None and 0 <= nadir[0] < w and 0 <= nadir[1] < h:
            cv2.drawMarker(out, nadir, (255, 255, 255), cv2.MARKER_STAR, 24, 2)
            _label(out, "camera nadir", (nadir[0] + 10, nadir[1] + 20), (255, 255, 255), 0.5)
        _label(out, f"camera X={cx:.0f} Y={cy:.0f} H={cz:.0f} mm", (12, out.shape[0] - 40), (255, 255, 255))
    _label(out, "grid 10 mm (cyan 50 mm) on the TABLE plane | green=fit red=outlier orange=check "
                "magenta=height points", (12, out.shape[0] - 12), (255, 255, 255), 0.55)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--points", type=Path, default=Path("calibration/points.json"))
    ap.add_argument("--calibration", type=Path, default=Path("calibration/homography.json"))
    ap.add_argument("--image", type=Path, help="optional camera frame to draw the arrows on")
    ap.add_argument("--out", type=Path, default=Path("logs/calibration_report.png"))
    args = ap.parse_args()
    try:
        points, meta = load_points(resolve(args.points))
        cal = load_calibration(resolve(args.calibration))
    except FileNotFoundError as exc:
        print(f"missing file: {exc.filename} - run collect_points.py and fit_homography.py first")
        return 1
    transform = CoordinateTransform.from_files(resolve(args.calibration))
    if transform.status() != OK:
        print(transform.message())
        return 1
    inliers = {r.name: r.inlier for r in cal.residuals}
    residuals = evaluate_points(cal, points, transform.intrinsics, inliers)
    hints = diagnose(points, residuals)
    print("\n".join(hints))
    plot_residuals(points, residuals, "Calibration residuals", resolve(args.out), hints)
    print(f"saved {resolve(args.out)}")
    image_path = args.image or (Path(meta["frame"]) if meta.get("frame") else None)
    if image_path is None:
        print("no camera frame (use --image calibration/frame_xxx.png) - axes image skipped")
        return 0
    img = imread(resolve(image_path)) if resolve(image_path).is_file() else None
    if img is None:
        print(f"cannot read {image_path}")
        return 0
    if (img.shape[1], img.shape[0]) != tuple(cal.image_size):
        print(f"{image_path} is {img.shape[1]}x{img.shape[0]}, calibration is for {cal.image_size}: skipped")
        return 0
    try:
        height = load_robot_config(resolve("config/robot_config.json")).get("product_height_mm")
    except (OSError, ValueError):
        height = None
    out = resolve(args.out).with_name("calibration_report_on_image.jpg")
    imwrite(out, draw_on_image(img, points, residuals, transform))
    axes = resolve(args.out).with_name("calibration_axes.jpg")
    imwrite(axes, draw_axes(img, transform, points, residuals, height))
    print(f"saved {out}\nsaved {axes}  <- send this image to check the X / Y axes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
