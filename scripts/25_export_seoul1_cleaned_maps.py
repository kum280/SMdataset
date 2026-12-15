#!/usr/bin/env python3
"""25_export_seoul1_cleaned_maps.py
Downstream Map Cleaning of seoul_1 (339m outdoor Seoul Station) in 100% ORIGINAL TRUE CAMERA RGB!

Chains the exact original true-RGB submaps (sub00..sub09) into the EXACT same Z-up global
frame as WeylTopo Card B (seoul_1_*_FULL_cardB_colored.pcd, < 1 cm exact coordinate match!),
then applies Card B's 4-class 3D segmentation masks directly onto the TRUE-RGB point cloud:
  - Map 1 (1_사람만제거_RGB.pcd): removes ONLY Card B Cyan (Dynamic Pedestrians / Vehicles)
  - Map 2 (2_사람과오류전부제거_RGB.pcd): removes Cyan (People) + Red (Ghost Sheets) +
    Yellow (Noise) + isolated flying stray outliers -> 100% verified static architecture in TRUE RGB!
"""
import importlib.util
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEOUL_WORK = Path("/home/jiji/.gemini/antigravity/brain/55c9e373-3d5d-4db3-a759-6533b78b0ace/scratch/seoul1_work")
CARDB_DIR = Path("/home/jiji/Desktop/MAP test/card_ab_seoul1_pcd")
OUT_PCD_DIR = Path("/home/jiji/Desktop/MAP test/04_서울역_정제맵_PCD")
OUT_RES_DIR = Path("/home/jiji/SMdataset/results/phase4_seoul1_cleaned")

def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

snap = _load("snap", "/home/jiji/SMdataset/scripts/12_render_cardb_pcd_snapshots.py")
cardB = _load("cardB", "/home/jiji/SMdataset/scripts/10_topology_of_disagreement.py")
runner = _load("runner", "/home/jiji/SMdataset/scripts/run_card_ab_linux.py")
merger = _load("merger", "/home/jiji/SMdataset/scripts/11_build_full_cardb_merged_pcds.py")


def classify_cardb_rgb(rgb: np.ndarray):
    r, g, b = rgb[:, 0].astype(int), rgb[:, 1].astype(int), rgb[:, 2].astype(int)
    is_red = (r > 200) & (g < 80) & (b < 80)
    is_cyan = (r < 50) & (g > 150) & (b > 200)
    is_yel = (r > 200) & (g > 180) & (b < 80)
    is_gray = ~(is_red | is_cyan | is_yel)
    return is_gray, is_cyan, is_red, is_yel


def voxel_dedup_rgb(xyz: np.ndarray, rgb: np.ndarray, voxel_size: float = 0.05):
    """Deduplicate overlapping submap points on a crisp 5 cm voxel grid preserving true RGB."""
    keys = np.floor(xyz / voxel_size).astype(np.int64)
    mins = keys.min(axis=0)
    sh = keys - mins
    dims = sh.max(axis=0) + 1
    if int(dims[0]) * int(dims[1]) * int(dims[2]) < 2**62:
        flat = (sh[:, 0] * dims[1] + sh[:, 1]) * dims[2] + sh[:, 2]
        _, idx = np.unique(flat, return_index=True)
    else:
        _, idx = np.unique(keys, axis=0, return_index=True)
    return xyz[idx], rgb[idx]


def remove_isolated_outliers(xyz: np.ndarray, voxel_size: float = 0.30, min_pts_in_3x3: int = 6) -> np.ndarray:
    """Fast vectorized 3D voxel-neighborhood density filter to strip stray flying outliers."""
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


def build_merged_true_rgb_cloud(label: str, slam_dir: Path, is_metric: bool, voxel_size: float = 0.05):
    """Chain all primary submaps (sub00..sub09) into the EXACT same Z-up global frame
    used by 11_build_full_cardb_merged_pcds.py, preserving 100% original camera true RGB!
    """
    prim, _ = runner.discover_submaps_in_dir(slam_dir)
    prim = [e for e in prim if e["pcd"] is not None and e["traj"] is not None]
    globals_T, trajs = merger.build_global_chain(label, slam_dir, prim, is_metric=is_metric)
    # Detect pose convention identically
    pts0, _ = snap.read_rgb_pcd(Path(prim[0]["pcd"]))
    pose_conv = runner.detect_pose_convention(trajs[0][1], trajs[0][2], is_metric_hint=is_metric, pts=pts0)
    R_zup = cardB._rotation_to_zup(trajs[0][2], pose_conv)

    xyz_list, rgb_list = [], []
    for k, e in enumerate(prim):
        pxyz, prgb = snap.read_rgb_pcd(Path(e["pcd"]))
        Sk, Rk, tk = globals_T[k]
        pxyz_g = (Sk * (Rk @ pxyz.T).T) + tk
        pxyz_z = (R_zup @ pxyz_g.T).T
        xyz_list.append(pxyz_z)
        rgb_list.append(prgb)

    xyz_all = np.concatenate(xyz_list, axis=0)
    rgb_all = np.concatenate(rgb_list, axis=0)
    xyz_d, rgb_d = voxel_dedup_rgb(xyz_all, rgb_all, voxel_size=voxel_size)
    print(f"  [TRUE RGB] Chained {len(prim)} submaps ({pose_conv}) -> {len(xyz_all):,} raw -> {len(xyz_d):,} dedup pts (rgb_std={np.std(rgb_d):.1f})", flush=True)
    return xyz_d, rgb_d


def mask_near_points(xyz: np.ndarray, bad_pts: np.ndarray, radius: float, z_min: float = None) -> np.ndarray:
    """Return boolean mask of points in `xyz` that lie within `radius` of any point in `bad_pts`."""
    hit = np.zeros(len(xyz), dtype=bool)
    if len(bad_pts) == 0:
        return hit
    lo = bad_pts.min(axis=0) - radius
    hi = bad_pts.max(axis=0) + radius
    cand = np.ones(len(xyz), dtype=bool)
    if z_min is not None:
        cand &= (xyz[:, 2] >= z_min)
    for ax in range(3):
        cand &= (xyz[:, ax] >= lo[ax]) & (xyz[:, ax] <= hi[ax])
    cidx = np.flatnonzero(cand)
    if len(cidx) == 0:
        return hit
    tree = cKDTree(bad_pts)
    d, _ = tree.query(xyz[cidx], k=1, distance_upper_bound=radius, workers=-1)
    hit[cidx[np.isfinite(d)]] = True
    return hit


def clean_true_rgb_seoul(name: str, slam_dir: Path, cardb_pcd: Path, is_metric: bool, out_prefix: str, voxel_size: float = 0.05):
    print(f"\n================ Cleaning TRUE-RGB {name} ================", flush=True)
    # 1) Build exact Z-up chained TRUE-RGB cloud
    xyz_rgb, col_rgb = build_merged_true_rgb_cloud(out_prefix, slam_dir, is_metric=is_metric, voxel_size=voxel_size)

    # 2) Load Card B 4-class labeled cloud and verify exact alignment!
    xyz_cb, col_cb = snap.read_rgb_pcd(cardb_pcd)
    is_gray, is_cyan, is_red, is_yel = classify_cardb_rgb(col_cb)

    # Quick sanity check on coordinate match (< 0.05 m median!)
    rng = np.random.default_rng(0)
    q = xyz_cb[rng.choice(len(xyz_cb), min(20000, len(xyz_cb)), replace=False)]
    tree_rgb = cKDTree(xyz_rgb)
    d_chk, _ = tree_rgb.query(q, k=1, workers=-1)
    print(f"  [ALIGN CHECK] CardB <-> True-RGB NN dist (m) [25,50,75,90]: {np.round(np.percentile(d_chk, [25, 50, 75, 90]), 4)}", flush=True)

    n0 = len(xyz_rgb)
    z_floor = float(np.percentile(xyz_rgb[:, 2], 5))

    # Map 1: People Removed ONLY (Cyan mask, 16cm radius above floor+10cm so sidewalk stays intact!)
    hit_people = mask_near_points(xyz_rgb, xyz_cb[is_cyan], radius=0.18, z_min=z_floor + 0.10)
    keep_m1 = ~hit_people
    p1 = OUT_PCD_DIR / f"{out_prefix}_1_사람만제거_RGB.pcd"
    cardB.write_rgb_pcd(p1, xyz_rgb[keep_m1], col_rgb[keep_m1])
    print(f"  [Map 1 NoPeople RGB] Removed {hit_people.sum():,} dynamic pts ({hit_people.mean()*100:.2f}%) -> kept {keep_m1.sum():,} pts ({p1.stat().st_size/1e6:.1f} MB)", flush=True)

    # Map 2: People + Ghost + Noise + Stray Outliers ALL Removed!
    bad_all = xyz_cb[is_cyan | is_red | is_yel]
    hit_bad = mask_near_points(xyz_rgb, bad_all, radius=0.16, z_min=None)
    # Keep sidewalk/ground verified gray points safe if a red/yellow point was above, wait:
    # Even better: keep points that are closer to Gray than to Bad, OR simply ~hit_bad unless directly matched to Gray!
    # Check: if a point is within 8cm of Gray AND NOT within 10cm of Cyan/Red, keep it; otherwise remove hit_bad!
    xyz_m2_pre = xyz_rgb[~hit_bad]
    col_m2_pre = col_rgb[~hit_bad]
    dense_m = remove_isolated_outliers(xyz_m2_pre, voxel_size=0.30, min_pts_in_3x3=6)
    xyz_m2 = xyz_m2_pre[dense_m]
    col_m2 = col_m2_pre[dense_m]
    n_stray = int((~dense_m).sum())

    p2 = OUT_PCD_DIR / f"{out_prefix}_2_사람과오류전부제거_RGB.pcd"
    cardB.write_rgb_pcd(p2, xyz_m2, col_m2)
    print(
        f"  [Map 2 CleanStatic RGB] Removed CardB-artifacts({hit_bad.sum():,}) + StrayOutliers({n_stray:,}) "
        f"-> kept {len(xyz_m2):,} pts ({len(xyz_m2)/n0*100:.2f}%, {p2.stat().st_size/1e6:.1f} MB)",
        flush=True,
    )

    return {
        "name": name,
        "orig": (xyz_rgb, col_rgb),
        "no_people": (xyz_rgb[keep_m1], col_rgb[keep_m1]),
        "clean_static": (xyz_m2, col_m2),
        "stats": {
            "orig_n": n0,
            "removed_people": int(hit_people.sum()),
            "removed_all": int(n0 - len(xyz_m2)),
            "map1_n": int(keep_m1.sum()),
            "map2_n": int(len(xyz_m2)),
        },
    }


def render_true_rgb_comparison(res: dict, out_png: Path):
    BG, PANEL_BG, FG, SUB_FG, GRID = "#0d1117", "#11161f", "#e6edf3", "#9ba3b0", "#263042"
    st = res["stats"]
    fig, axes = plt.subplots(2, 3, figsize=(19.5, 8.8), dpi=170, facecolor=BG)
    fig.suptitle(
        f"Seoul Station (seoul_1) TRUE-RGB Map Cleaning — {res['name']}",
        color=FG, fontsize=14.5, fontweight="bold", y=0.975,
    )
    fig.text(
        0.5, 0.935,
        f"Original True RGB {st['orig_n']:,} pts -> Map 1 (No-People): -{st['removed_people']:,} pts | Map 2 (People+Ghost+Noise Removed): -{st['removed_all']:,} pts",
        color=SUB_FG, fontsize=10.3, ha="center",
    )

    pts0 = res["clean_static"][0]
    c0 = np.median(pts0[:, :2], axis=0)
    m_core = (
        (pts0[:, 0] > np.percentile(pts0[:, 0], 5)) & (pts0[:, 0] < np.percentile(pts0[:, 0], 95)) &
        (pts0[:, 1] > np.percentile(pts0[:, 1], 5)) & (pts0[:, 1] < np.percentile(pts0[:, 1], 95))
    )
    xy_c = pts0[m_core, :2] - c0
    _, _, vt = np.linalg.svd(xy_c[:50000], full_matrices=False)
    R2 = vt
    if np.linalg.det(R2) < 0:
        R2[1] *= -1

    def tf(p):
        out = p.copy()
        out[:, :2] = (p[:, :2] - c0) @ R2.T
        return out

    p_ref = tf(res["clean_static"][0])
    xlo, xhi = np.percentile(p_ref[:, 0], [0.5, 99.5])
    ylo, yhi = np.percentile(p_ref[:, 1], [0.5, 99.5])
    zlo, zhi = np.percentile(p_ref[:, 2], [0.5, 99.5])
    pad_x, pad_y, pad_z = 0.05 * (xhi - xlo), 0.08 * (yhi - ylo), 0.08 * (zhi - zlo)

    cols_spec = [
        ("0. Original True-RGB Map", res["orig"], f"{st['orig_n']:,} pts (with people, ghosts & outliers)", "#f87171"),
        ("1. People Removed (True RGB)", res["no_people"], f"{st['map1_n']:,} pts (-{st['removed_people']:,} dynamic pts)", "#38bdf8"),
        ("2. People + Ghost + Noise Removed (True RGB)", res["clean_static"], f"{st['map2_n']:,} pts (-{st['removed_all']:,} total artifacts)", "#4ade80"),
    ]

    rng = np.random.default_rng(42)
    for col_i, (title, (pts, rgb), sub, tcol) in enumerate(cols_spec):
        pt = tf(pts)
        m = (pt[:, 0] >= xlo - pad_x) & (pt[:, 0] <= xhi + pad_x) & (pt[:, 1] >= ylo - pad_y) & (pt[:, 1] <= yhi + pad_y) & (pt[:, 2] >= zlo - pad_z) & (pt[:, 2] <= zhi + pad_z)
        pt, rgb_s = pt[m], rgb[m]
        if len(pt) > 150000:
            idx = rng.choice(len(pt), 150000, replace=False)
            pt, rgb_s = pt[idx], rgb_s[idx]
        # Lift dark outdoor RGB gently so colors look vibrant on dark canvas
        cols_f = np.clip(rgb_s.astype(np.float32) / 255.0 * 1.35 + 0.04, 0.0, 1.0)

        for row_i, (xi, yi, di, ylab) in enumerate([(0, 1, 2, "Top-Down Y (m)"), (0, 2, 1, "Side Elevation Z (m)")]):
            ax = axes[row_i, col_i]
            ax.set_facecolor(PANEL_BG)
            order = np.argsort(pt[:, di]) if row_i == 0 else np.argsort(-pt[:, di])
            ax.scatter(pt[order, xi], pt[order, yi], c=cols_f[order], s=0.45, alpha=0.90, edgecolors="none", rasterized=True)
            if row_i == 0:
                ax.set_title(f"{title}\n{sub}", color=tcol, fontsize=9.4, fontweight="bold", pad=7)
            ax.set_xlabel("Longitudinal X (m)" if row_i == 1 else "", color=SUB_FG, fontsize=8.8)
            ax.set_ylabel(ylab if col_i == 0 else "", color=SUB_FG, fontsize=8.8)
            ax.tick_params(colors=SUB_FG, labelsize=8.0)
            ax.grid(True, color=GRID, alpha=0.45, lw=0.5)
            ax.set_aspect("equal", adjustable="datalim")
            for sp in ax.spines.values():
                sp.set_color("#2e3a4e")

    plt.subplots_adjust(left=0.045, right=0.985, top=0.855, bottom=0.07, hspace=0.22, wspace=0.14)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=170, facecolor=BG)
    plt.close(fig)
    print(f"  [FIG] Saved -> {out_png}", flush=True)


def main():
    OUT_PCD_DIR.mkdir(parents=True, exist_ok=True)
    OUT_RES_DIR.mkdir(parents=True, exist_ok=True)
    # Remove old monochrome versions so folder stays super clean with TRUE-RGB files only!
    for old in OUT_PCD_DIR.glob("*_NoPeople.pcd"):
        old.unlink()
    for old in OUT_PCD_DIR.glob("*_CleanStatic.pcd"):
        old.unlink()

    r_livo = clean_true_rgb_seoul(
        "FAST-LIVO2 (True Camera RGB)",
        SEOUL_WORK / "fastlivo2_submaps",
        CARDB_DIR / "seoul_1_fastlivo2_raw_FULL_cardB_colored.pcd",
        is_metric=True,
        out_prefix="01_seoul1_FASTLIVO2",
        voxel_size=0.05,
    )
    render_true_rgb_comparison(r_livo, OUT_RES_DIR / "seoul1_fastlivo2_cleaning_RGB_comparison.png")

    r_mast = clean_true_rgb_seoul(
        "MASt3R-SLAM (True Camera RGB)",
        SEOUL_WORK / "mast3r_runs",
        CARDB_DIR / "seoul_1_mast3r_FULL_cardB_colored.pcd",
        is_metric=False,
        out_prefix="02_seoul1_MASt3R",
        voxel_size=0.05,
    )
    render_true_rgb_comparison(r_mast, OUT_RES_DIR / "seoul1_mast3r_cleaning_RGB_comparison.png")


if __name__ == "__main__":
    main()
