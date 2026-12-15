#!/usr/bin/env python3
"""26d_seoul1_ultimate_clean_merge.py
Ultimate seoul_1 TRUE-RGB Clean Map:
  Method C (Per-Submap Drift-Free 3D Ray-Carving + 2D GPU DeepLabV3 Person/Vehicle Removal)
  + WeylTopo Card B (Ghost Sheets / Double Floors / Noise Removal)
  + 3D Voxel Density Filter (Stray Distant/Floating Glass-Reflection Outlier Removal)
"""
import importlib.util
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

OUT_PCD_DIR = Path("/home/jiji/Desktop/MAP test/04_서울역_정제맵_PCD")
OUT_RES_DIR = Path("/home/jiji/SMdataset/results/phase4_seoul1_cleaned")
P_METHOD_C = OUT_PCD_DIR / "04_seoul1_FASTLIVO2_C_광선+AI하이브리드_사람제거_RGB.pcd"
P_METHOD_C_REM = OUT_PCD_DIR / "04b_seoul1_FASTLIVO2_C_제거된동적객체만_RGB.pcd"
CARDB_PCD = Path("/home/jiji/Desktop/MAP test/card_ab_seoul1_pcd/seoul_1_fastlivo2_raw_FULL_cardB_colored.pcd")
CACHE_A = OUT_RES_DIR / "cache_seoul1_raycarving.npz"


def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


snap = _load("snap", "/home/jiji/SMdataset/scripts/12_render_cardb_pcd_snapshots.py")
cardB = _load("cardB", "/home/jiji/SMdataset/scripts/10_topology_of_disagreement.py")


def classify_cardb_rgb(rgb: np.ndarray):
    r, g, b = rgb[:, 0].astype(int), rgb[:, 1].astype(int), rgb[:, 2].astype(int)
    is_red = (r > 200) & (g < 80) & (b < 80)
    is_cyan = (r < 50) & (g > 150) & (b > 200)
    is_yel = (r > 200) & (g > 180) & (b < 80)
    is_gray = ~(is_red | is_cyan | is_yel)
    return is_gray, is_cyan, is_red, is_yel


def mask_near_points(xyz: np.ndarray, bad_pts: np.ndarray, radius: float) -> np.ndarray:
    hit = np.zeros(len(xyz), dtype=bool)
    if len(bad_pts) == 0:
        return hit
    lo = bad_pts.min(axis=0) - radius
    hi = bad_pts.max(axis=0) + radius
    cand = (
        (xyz[:, 0] >= lo[0]) & (xyz[:, 0] <= hi[0])
        & (xyz[:, 1] >= lo[1]) & (xyz[:, 1] <= hi[1])
        & (xyz[:, 2] >= lo[2]) & (xyz[:, 2] <= hi[2])
    )
    cidx = np.flatnonzero(cand)
    if len(cidx) == 0:
        return hit
    tree = cKDTree(bad_pts)
    d, _ = tree.query(xyz[cidx], k=1, distance_upper_bound=radius, workers=-1)
    hit[cidx[np.isfinite(d)]] = True
    return hit


def remove_isolated_outliers(xyz: np.ndarray, voxel_size: float = 0.30, min_pts_in_3x3: int = 8) -> np.ndarray:
    q = np.floor(xyz / voxel_size).astype(np.int64)
    uniq, inv, counts = np.unique(q, axis=0, return_inverse=True, return_counts=True)
    vox_map = {tuple(v): int(c) for v, c in zip(uniq, counts)}
    keep_vox = np.zeros(len(uniq), dtype=bool)
    for i, (vx, vy, vz) in enumerate(uniq):
        if counts[i] >= min_pts_in_3x3:
            keep_vox[i] = True
            continue
        tot = counts[i]
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    c = vox_map.get((vx + dx, vy + dy, vz + dz), 0)
                    if c:
                        tot += c
                        if tot >= min_pts_in_3x3:
                            break
                if tot >= min_pts_in_3x3:
                    break
            if tot >= min_pts_in_3x3:
                break
        keep_vox[i] = (tot >= min_pts_in_3x3)
    return keep_vox[inv]


def main():
    t0 = time.time()
    print("[1/4] Loading Method C clean TRUE-RGB cloud & Card B diagnostic cloud...", flush=True)
    xyz_c, rgb_c = snap.read_rgb_pcd(P_METHOD_C)
    xyz_crem, rgb_crem = snap.read_rgb_pcd(P_METHOD_C_REM)
    xyz_cb, rgb_cb = snap.read_rgb_pcd(CARDB_PCD)
    n_orig = len(xyz_c) + len(xyz_crem)
    print(f"  Original total: {n_orig:,} | After Method C (People removed): {len(xyz_c):,}", flush=True)

    is_gray, is_cyan, is_red, is_yel = classify_cardb_rgb(rgb_cb)
    bad_cb = xyz_cb[is_red | is_yel | is_cyan]
    print(f"  Card B artifact seeds: Red(Ghost)={is_red.sum():,}, Yellow(Noise)={is_yel.sum():,}, Cyan={is_cyan.sum():,}", flush=True)

    # 2) Remove Card B Ghost Sheets / Double Floors / Noise
    print("[2/4] Removing Card B Ghost Sheets & Noise (radius=0.16 m)...", flush=True)
    hit_cb = mask_near_points(xyz_c, bad_cb, radius=0.16)
    xyz_step2 = xyz_c[~hit_cb]
    rgb_step2 = rgb_c[~hit_cb]
    print(f"  Card B removed additional {hit_cb.sum():,} pts -> {len(xyz_step2):,} pts", flush=True)

    # 3) Remove stray floating/distant glass-reflection outliers
    print("[3/4] Removing floating & distant stray outliers (30cm voxel 3x3x3 < 8 pts)...", flush=True)
    dense_m = remove_isolated_outliers(xyz_step2, voxel_size=0.30, min_pts_in_3x3=8)
    xyz_ult = xyz_step2[dense_m]
    rgb_ult = rgb_step2[dense_m]
    n_stray = int((~dense_m).sum())
    n_tot_rem = n_orig - len(xyz_ult)
    print(
        f"  Stray outliers removed: {n_stray:,} pts\n"
        f"[ULTIMATE] Original {n_orig:,} -> Kept {len(xyz_ult):,} ({len(xyz_ult)/n_orig*100:.2f}%) | "
        f"Total removed: {n_tot_rem:,} ({n_tot_rem/n_orig*100:.2f}%): "
        f"People/Cars(Method C)={len(xyz_crem):,} + CardB(Ghost/Noise)={hit_cb.sum():,} + Stray={n_stray:,}",
        flush=True,
    )

    p_ult = OUT_PCD_DIR / "05_seoul1_FASTLIVO2_최종완전체_사람+고스트+노이즈전부제거_RGB.pcd"
    p_ult_rem_cb = OUT_PCD_DIR / "05b_seoul1_FASTLIVO2_제거된고스트+노이즈만_RGB.pcd"
    cardB.write_rgb_pcd(p_ult, xyz_ult, rgb_ult)
    xyz_rem_cb = np.concatenate([xyz_c[hit_cb], xyz_step2[~dense_m]], axis=0)
    rgb_rem_cb = np.concatenate([rgb_c[hit_cb], rgb_step2[~dense_m]], axis=0)
    cardB.write_rgb_pcd(p_ult_rem_cb, xyz_rem_cb, rgb_rem_cb)
    print(f"[EXPORT] {p_ult.name} ({p_ult.stat().st_size/1e6:.1f} MB) | {p_ult_rem_cb.name} ({p_ult_rem_cb.stat().st_size/1e6:.1f} MB)", flush=True)

    # 4) Render clean 3-column Top-Down + Side-Elevation TRUE-RGB comparison PNG
    print("[4/4] Rendering ultimate TRUE-RGB comparison figure...", flush=True)
    pose_t = np.load(CACHE_A)["pose_t"]
    c0 = np.median(pose_t[:, :2], axis=0)
    _, _, vt = np.linalg.svd(pose_t[:, :2] - c0, full_matrices=False)
    R2 = vt
    if np.linalg.det(R2) < 0:
        R2[1] *= -1

    def tf(p):
        o = p.copy()
        o[:, :2] = (p[:, :2] - c0) @ R2.T
        return o

    xyz_orig = np.concatenate([xyz_c, xyz_crem], axis=0)
    rgb_orig = np.concatenate([rgb_c, rgb_crem], axis=0)

    BG, PBG, FG, SUB, GRID = "#0d1117", "#11161f", "#e6edf3", "#9ba3b0", "#263042"
    fig, axes = plt.subplots(2, 3, figsize=(19.5, 9.2), dpi=170, facecolor=BG)
    fig.suptitle(
        "Seoul Station (seoul_1) ULTIMATE TRUE-RGB Clean Map — Method C (Ray+2D AI) + WeylTopo Card B (Ghost/Noise)",
        color=FG, fontsize=14.0, fontweight="bold", y=0.975,
    )
    fig.text(
        0.5, 0.935,
        f"Original {n_orig:,} pts  ->  Method C People Removed (-{len(xyz_crem):,})  ->  "
        f"Ultimate Static Clean: {len(xyz_ult):,} pts (-{hit_cb.sum():,} CardB Ghost/Noise, -{n_stray:,} Stray Outliers)",
        color=SUB, fontsize=10.1, ha="center",
    )

    p_ref = tf(xyz_ult)
    xlo, xhi = np.percentile(p_ref[:, 0], [0.5, 99.5])
    ylo, yhi = np.percentile(p_ref[:, 1], [0.5, 99.5])
    zlo, zhi = np.percentile(p_ref[:, 2], [0.5, 99.5])
    px, py, pz = 0.05 * (xhi - xlo), 0.08 * (yhi - ylo), 0.08 * (zhi - zlo)

    cols = [
        ("0. Original TRUE-RGB\n(People + Ghosts + Stray Outliers)", xyz_orig, rgb_orig, "#f87171"),
        (f"1. Method C: People Removed\n(-{len(xyz_crem):,} pts, -{len(xyz_crem)/n_orig*100:.1f}%)", xyz_c, rgb_c, "#38bdf8"),
        (f"2. ULTIMATE Clean Static (C + Card B)\n({len(xyz_ult):,} pts, -{n_tot_rem/n_orig*100:.1f}% total)", xyz_ult, rgb_ult, "#4ade80"),
    ]
    rng = np.random.default_rng(7)
    for ci, (title, pts, rgb, tcol) in enumerate(cols):
        pt = tf(pts)
        m = (
            (pt[:, 0] >= xlo - px) & (pt[:, 0] <= xhi + px)
            & (pt[:, 1] >= ylo - py) & (pt[:, 1] <= yhi + py)
            & (pt[:, 2] >= zlo - pz) & (pt[:, 2] <= zhi + pz)
        )
        pt, rgb_s = pt[m], rgb[m]
        if len(pt) > 160000:
            idx = rng.choice(len(pt), 160000, replace=False)
            pt, rgb_s = pt[idx], rgb_s[idx]
        cf = np.clip(rgb_s.astype(np.float32) / 255.0 * 1.38 + 0.04, 0.0, 1.0)
        for ri, (xi, yi, di, ylab) in enumerate([(0, 1, 2, "Top-Down Y (m)"), (0, 2, 1, "Side Elevation Z (m)")]):
            ax = axes[ri, ci]
            ax.set_facecolor(PBG)
            order = np.argsort(pt[:, di]) if ri == 0 else np.argsort(-pt[:, di])
            ax.scatter(pt[order, xi], pt[order, yi], c=cf[order], s=0.45, alpha=0.90, edgecolors="none", rasterized=True)
            if ri == 0:
                ax.set_title(title, color=tcol, fontsize=10.0, fontweight="bold", pad=7)
            ax.set_xlabel("Longitudinal X (m)" if ri == 1 else "", color=SUB, fontsize=8.8)
            ax.set_ylabel(ylab if ci == 0 else "", color=SUB, fontsize=8.8)
            ax.tick_params(colors=SUB, labelsize=8.0)
            ax.grid(True, color=GRID, alpha=0.45, lw=0.5)
            ax.set_aspect("equal", adjustable="datalim")
            for sp in ax.spines.values():
                sp.set_color("#2e3a4e")

    plt.subplots_adjust(left=0.045, right=0.985, top=0.855, bottom=0.07, hspace=0.22, wspace=0.14)
    out_png = OUT_RES_DIR / "seoul1_final_ultimate_RGB_comparison.png"
    fig.savefig(out_png, dpi=170, facecolor=BG)
    plt.close(fig)
    print(f"[FIG] Saved -> {out_png} | Total elapsed: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
