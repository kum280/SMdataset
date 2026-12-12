#!/usr/bin/env python3
"""12_render_cardb_pcd_snapshots.py
Render CloudCompare-style dark-mode 3-view PNGs (Top-Down XY, Side Elevation XZ, 3D Isometric)
for each of the 11 FULL merged Card B colored PCDs so they can be cleanly uploaded to Notion!
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

matplotlib.rcParams["axes.unicode_minus"] = False


def read_rgb_pcd(path: Path):
    with path.open("rb") as f:
        lines = []
        while True:
            line = f.readline()
            if not line:
                raise RuntimeError(f"Bad PCD: {path}")
            lines.append(line)
            if line.startswith(b"DATA"):
                break
        offset = f.tell()
    points = int(next(x for x in lines if x.startswith(b"POINTS")).decode().split()[1])
    with path.open("rb") as f:
        f.seek(offset)
        rec = np.fromfile(f, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<f4")], count=points)
    xyz = np.column_stack([rec["x"], rec["y"], rec["z"]]).astype(np.float64)
    u32 = rec["rgb"].view(np.uint32)
    rgb = np.column_stack([(u32 >> 16) & 255, (u32 >> 8) & 255, u32 & 255]).astype(np.uint8)
    ok = np.isfinite(xyz).all(axis=1)
    return xyz[ok], rgb[ok]


def align_xy_horizontal(xyz: np.ndarray):
    """Rotate around Z so the longest corridor direction runs horizontally left->right (+X)."""
    xy = xyz[:, :2]
    med = np.median(xy, axis=0)
    c = xy - med
    # Use core 2..98 percentile points for stable PCA
    r = np.linalg.norm(c, axis=1)
    core = c[r < np.percentile(r, 97)]
    cov = (core.T @ core) / max(len(core), 1)
    _, eigvecs = np.linalg.eigh(cov)
    vx = eigvecs[:, 1]
    if vx[0] < 0:
        vx = -vx
    vy = np.array([-vx[1], vx[0]])
    R2 = np.vstack([vx, vy])
    out = xyz.copy()
    out[:, :2] = (R2 @ c.T).T
    out[:, 0] -= np.percentile(out[:, 0], 1)
    out[:, 2] -= np.percentile(out[:, 2], 2)
    return out


def subsample(arr, max_n, rng):
    if len(arr) <= max_n:
        return arr
    idx = rng.choice(len(arr), max_n, replace=False)
    return arr[idx]


def render_single_pcd(pcd_path: Path, out_png: Path, label: str, metrics: dict):
    xyz, rgb = read_rgb_pcd(pcd_path)
    xyz = align_xy_horizontal(xyz)

    # Split classes cleanly by RGB signature
    is_red = (rgb[:, 0] > 200) & (rgb[:, 1] < 80)
    is_cyan = (rgb[:, 2] > 200) & (rgb[:, 0] < 80)
    is_yel = (rgb[:, 0] > 200) & (rgb[:, 1] > 180) & (rgb[:, 2] < 100)
    is_gray = ~(is_red | is_cyan | is_yel)

    rng = np.random.default_rng(42)
    g_pts = subsample(xyz[is_gray], 110000, rng)
    y_pts = subsample(xyz[is_yel], 35000, rng)
    c_pts = subsample(xyz[is_cyan], 35000, rng)
    r_pts = subsample(xyz[is_red], 55000, rng)

    # Robust display limits (ignore extreme 0.3% outlier rays)
    x0, x1 = np.percentile(xyz[:, 0], [0.3, 99.7])
    y0, y1 = np.percentile(xyz[:, 1], [0.3, 99.7])
    z0, z1 = np.percentile(xyz[:, 2], [0.5, 99.5])
    dx = max(x1 - x0, 1.0)
    dy = max(y1 - y0, 1.0)
    dz = max(z1 - z0, 1.0)
    mx, my, mz = 0.03 * dx, 0.06 * dy, 0.08 * dz

    bg = "#0d1117"
    panel_bg = "#11161f"
    fg = "#e6edf3"
    sub_fg = "#9ba3b0"

    fig = plt.figure(figsize=(18, 6.6), facecolor=bg)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.35, 1.35, 1.15], height_ratios=[1.12, 0.88],
                          hspace=0.34, wspace=0.14, left=0.04, right=0.985, top=0.84, bottom=0.13)

    ax_top = fig.add_subplot(gs[0, :2], facecolor=panel_bg)
    ax_side = fig.add_subplot(gs[1, :2], facecolor=panel_bg)
    ax_3d = fig.add_subplot(gs[:, 2], projection="3d", facecolor=panel_bg)

    layers = [
        (g_pts, "#9aa4b2", 0.5, 0.38),
        (y_pts, "#ffd93d", 0.9, 0.72),
        (c_pts, "#00c8ff", 1.3, 0.88),
        (r_pts, "#ff2e2e", 1.3, 0.92),
    ]

    # 1) Top-Down XY
    for pts, col, sz, al in layers:
        if len(pts):
            ax_top.scatter(pts[:, 0], pts[:, 1], s=sz, c=col, alpha=al, linewidths=0, rasterized=True)
    ax_top.set_xlim(x0 - mx, x1 + mx)
    ax_top.set_ylim(y0 - my, y1 + my)
    ax_top.set_aspect("equal", adjustable="datalim")
    ax_top.set_title("Top-Down View (XY)  —  Corridor Shape & Double-Walls", color=fg, fontsize=11, fontweight="bold", pad=6)
    ax_top.set_xlabel("Longitudinal X (m)", color=sub_fg, fontsize=9)
    ax_top.set_ylabel("Lateral Y (m)", color=sub_fg, fontsize=9)
    ax_top.tick_params(colors=sub_fg, labelsize=8)
    ax_top.grid(color="#263040", linestyle="--", linewidth=0.5, alpha=0.5)
    for sp in ax_top.spines.values():
        sp.set_color("#2d3748")

    # 2) Side Elevation XZ
    for pts, col, sz, al in layers:
        if len(pts):
            ax_side.scatter(pts[:, 0], pts[:, 2], s=sz, c=col, alpha=al, linewidths=0, rasterized=True)
    ax_side.set_xlim(x0 - mx, x1 + mx)
    ax_side.set_ylim(z0 - mz, z1 + mz)
    ax_side.set_title("Side Elevation (XZ)  —  Floor / Ceiling & Double-Floor Ghost Sheets", color=fg, fontsize=11, fontweight="bold", pad=6)
    ax_side.set_xlabel("Longitudinal X (m)", color=sub_fg, fontsize=9)
    ax_side.set_ylabel("Height Z (m)", color=sub_fg, fontsize=9)
    ax_side.tick_params(colors=sub_fg, labelsize=8)
    ax_side.grid(color="#263040", linestyle="--", linewidth=0.5, alpha=0.5)
    for sp in ax_side.spines.values():
        sp.set_color("#2d3748")

    # 3) 3D Perspective View (CloudCompare-like)
    layers_3d = [
        (subsample(g_pts, 45000, rng), "#9aa4b2", 0.35, 0.28),
        (subsample(y_pts, 12000, rng), "#ffd93d", 0.7, 0.65),
        (subsample(c_pts, 15000, rng), "#00c8ff", 1.1, 0.85),
        (subsample(r_pts, 25000, rng), "#ff2e2e", 1.1, 0.90),
    ]
    for pts, col, sz, al in layers_3d:
        if len(pts):
            ax_3d.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=sz, c=col, alpha=al, linewidths=0, depthshade=False)
    ax_3d.set_xlim(x0 - mx, x1 + mx)
    ax_3d.set_ylim(y0 - my, y1 + my)
    ax_3d.set_zlim(z0 - mz, z1 + mz)
    ax_3d.set_box_aspect((dx, max(dy, 0.25 * dx), max(dz * 2.2, 0.18 * dx)))
    ax_3d.view_init(elev=26, azim=-58)
    ax_3d.set_title("3D Isometric View", color=fg, fontsize=11, fontweight="bold", pad=4)
    ax_3d.tick_params(colors=sub_fg, labelsize=7)
    ax_3d.xaxis.pane.fill = False
    ax_3d.yaxis.pane.fill = False
    ax_3d.zaxis.pane.fill = False
    ax_3d.xaxis.pane.set_edgecolor("#263040")
    ax_3d.yaxis.pane.set_edgecolor("#263040")
    ax_3d.zaxis.pane.set_edgecolor("#263040")
    ax_3d.grid(color="#263040", linewidth=0.4)

    # Header with exact Card A & Card B metrics
    wh = metrics.get("card_a_adaptive_wheel") or {}
    cb = metrics.get("card_b_disagreement") or {}
    wheel_str = f"Wheel beta={wh.get('beta_hat_pct_per_submap', 0):+.2f}%/sub (rms {wh.get('wheel_rms_pct', 0):.2f}%)" if wh else "Wheel: N/A"
    ghost_str = f"Ghost Sheets: {cb.get('total_ghost_sheets', 0)} ({cb.get('mean_ghost_sheet_ratio_pct', 0):.2f}%, {cb.get('total_ghost_area_m2', 0):.1f}m²)"
    blob_str = f"Dynamic Blobs: {cb.get('total_dynamic_blobs', 0)} ({cb.get('mean_dynamic_blob_ratio_pct', 0):.2f}%)"
    pts_str = f"Full Merged: {len(xyz):,} pts | Red Ghost: {int(is_red.sum()):,} pts"

    fig.suptitle(f"{label}  —  Full Merged Card B Disagreement Visualization", color=fg, fontsize=15, fontweight="bold", y=0.965)
    fig.text(0.5, 0.905, f"{wheel_str}   |   {ghost_str}   |   {blob_str}   |   {pts_str}",
             ha="center", color="#79c0ff", fontsize=10.5, fontweight="medium")

    legend_handles = [
        Patch(facecolor="#9aa4b2", label="Static Agreement (Gray)"),
        Patch(facecolor="#ff2e2e", label="Ghost Sheet: Double-Floor/Wall (Red)"),
        Patch(facecolor="#00c8ff", label="Dynamic Blob: Pedestrians (Cyan)"),
        Patch(facecolor="#ffd93d", label="Noise Disagreement (Yellow)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=4, frameon=False,
               labelcolor=fg, fontsize=9.5, bbox_to_anchor=(0.5, 0.005))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160, facecolor=bg)
    plt.close(fig)
    print(f"  [PNG] {out_png.name} ({out_png.stat().st_size // 1024} KB)")


def main():
    report_path = Path("/home/jiji/Desktop/MAP test/card_ab_results/card_ab_report.json")
    full_dir = Path("/home/jiji/Desktop/MAP test/card_ab_results/pcd_visual/00_전체합본_FULL")
    out_dir = Path("/home/jiji/Desktop/MAP test/card_ab_results/pcd_visual/01_렌더링_이미지")
    out_dir.mkdir(parents=True, exist_ok=True)

    reports = json.loads(report_path.read_text(encoding="utf-8"))
    for rep in reports:
        label = rep["label"]
        pcd_path = full_dir / f"{label}_FULL_cardB_colored.pcd"
        if not pcd_path.exists():
            continue
        out_png = out_dir / f"{label}_FULL_cardB_3view.png"
        render_single_pcd(pcd_path, out_png, label, rep)

    print(f"\n[DONE] Rendered all 11 FULL PCD 3-view PNGs -> {out_dir}")


if __name__ == "__main__":
    main()
