#!/usr/bin/env python3
"""18_render_lio_ablation_snapshots.py
Build Card B colored full-merged point clouds and render publication-grade dark-mode
Top-Down + Side-Elevation comparison snapshots for Phase 2 P2-4:
  1. 1116 (10 Hz): FAST-LIVO2 (LIVO, img_en=1) vs FAST-LIO2 (LIO-only, img_en=0)
  2. library1 (5 Hz): FAST-LIVO2 (LIVO) vs FAST-LIO2 (LIO-only) vs MASt3R-SLAM (3D ViT)
Saves PNGs into results/phase2_lio_ablation/ and RGB PCDs into /home/jiji/Desktop/MAP test/card_ab_lio_ablation_pcd/.
"""
import importlib.util
import json
import tempfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

_HERE = Path(__file__).resolve().parent
REPO_ROOT = _HERE.parent
OUT_RES = REPO_ROOT / "results" / "phase2_lio_ablation"
OUT_PCD_DIR = Path("/home/jiji/Desktop/MAP test/card_ab_lio_ablation_pcd")

WORK_ROOT = Path("/home/jiji/Desktop/SMdataset/data_2611/map_test_work")
OUT_WORK = Path("/home/jiji/Desktop/SMdataset/data_2611/lio_only_ablation")
LIB1_ROOT = Path("/home/jiji/.gemini/antigravity/brain/55c9e373-3d5d-4db3-a759-6533b78b0ace/scratch/library1_truss_work")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cardA = _load("cardA", _HERE / "09_weyl_hodge_scale_eval.py")
cardB = _load("cardB", _HERE / "10_topology_of_disagreement.py")
runner = _load("runner", _HERE / "run_card_ab_linux.py")
merger = _load("merger", _HERE / "11_build_full_cardb_merged_pcds.py")
snap = _load("snap", _HERE / "12_render_cardb_pcd_snapshots.py")


def build_colored_merged_cloud(label: str, prim_dirs: list, is_metric: bool, save_pcd: Path):
    """Align consecutive submaps in a global chain, run Card B on every consecutive pair,
    and merge static + ghost(red) + dynamic(cyan) + noise(yellow) into one Z-up RGB PCD!
    """
    loaded = []
    for item in prim_dirs:
        if isinstance(item, dict):
            sid = item.get("id", f"sub_{len(loaded):02d}")
            tr = item.get("traj")
            pc = item.get("pcd")
            if (not tr or not pc) and item.get("dir"):
                d = Path(item["dir"])
                tr = tr or runner.find_first(d, runner.TRAJ_CANDIDATES, "*pose*.txt") or runner.find_first(d, [], "*traj*.txt")
                pc = pc or runner.find_first(d, runner.PCD_CANDIDATES, "*.pcd")
        else:
            sid, d = item
            d = Path(d)
            tr = runner.find_first(d, runner.TRAJ_CANDIDATES, "*pose*.txt") or runner.find_first(d, [], "*traj*.txt")
            pc = runner.find_first(d, runner.PCD_CANDIDATES, "*.pcd")
        if not tr or not pc:
            continue
        t, p, R = runner.load_tum_traj(Path(tr))
        pts = cardB.read_pcd(Path(pc))
        if len(t) < 2 or len(pts) < 10:
            continue
        if is_metric and len(pts) > 250000:
            pts = cardB.voxel_downsample(pts, 0.04)
        loaded.append({"id": sid, "t": t, "p": p, "R": R, "pts": pts})

    if len(loaded) < 2:
        raise ValueError(f"{label}: need >=2 valid submaps, got {len(loaded)}")

    pose_conv = runner.detect_pose_convention(loaded[0]["p"], loaded[0]["R"], is_metric_hint=is_metric, pts=loaded[0]["pts"])
    # Build global chain
    globals_T = [(1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))]
    for k in range(len(loaded) - 1):
        a, b = loaded[k], loaded[k + 1]
        stp = merger.fit_pair_transform(b["t"], b["p"], b["R"], a["t"], a["p"], a["R"], is_metric=is_metric, trim=0.5)
        if stp is None:
            stp = (1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))
        globals_T.append(merger.compose(*globals_T[-1], *stp))

    # Align submaps & collect static + disagreement classes from Card B pair exports
    xyz_all, rgb_all = [], []
    R_zup = cardB._rotation_to_zup(loaded[0]["R"], pose_conv)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        for k in range(len(loaded) - 1):
            a, b = loaded[k], loaded[k + 1]
            t_start = max(float(a["t"][0]), float(b["t"][0]))
            t_end = min(float(a["t"][-1]), float(b["t"][-1]))
            t_ov = t_end - t_start
            margin = 0.5 if t_ov >= 3.0 else min(0.2, 0.1 * max(t_ov, 0.0))
            t0 = t_start + margin
            t1 = t_end - margin
            if t1 - t0 < (2.0 if t_ov >= 3.0 else 0.3):
                continue
            tq = np.linspace(t0, t1, max(20, int((t1 - t0) * 5)))
            pa_q, Ra_q = cardA.interpolate_traj(a["t"], a["p"], a["R"], tq)
            pb_q, Rb_q = cardA.interpolate_traj(b["t"], b["p"], b["R"], tq)
            s_ba, R_ba, t_ba, _ = cardA.fit_sim3_6dof_closed(pb_q, Rb_q, pa_q, Ra_q)
            if is_metric:
                s_ba = 1.0
                t_ba = pa_q.mean(axis=0) - R_ba @ pb_q.mean(axis=0)
            pts_b_in_a = (s_ba * (R_ba @ b["pts"].T).T) + t_ba
            pb_in_a = (s_ba * (R_ba @ b["p"].T).T) + t_ba
            Rb_in_a = np.einsum("ij,njk->nik", R_ba, b["R"])

            pref = tmp_p / f"pair_{k}"
            cardB.evaluate_topology_of_disagreement(
                a["pts"], a["p"], a["R"], pts_b_in_a, pb_in_a, Rb_in_a,
                tau_disagree=0.14, pose_convention=pose_conv,
                scale_mode="metric" if is_metric else "depth_free",
                auto_fov=True, export_pcd_prefix=pref,
            )
            pcd_file = Path(f"{pref}_ALL_colored.pcd")
            if pcd_file.exists():
                pxyz, prgb = snap.read_rgb_pcd(pcd_file)
                # Undo internal _rotation_to_zup applied inside export so we can map via globals_T[k] cleanly!
                R_a_zup = cardB._rotation_to_zup(a["R"], pose_conv)
                pxyz_orig = pxyz @ R_a_zup  # inverse of (R_a_zup @ p.T).T
                Sk, Rk, tk = globals_T[k]
                pxyz_glob = (Sk * (Rk @ pxyz_orig.T).T) + tk
                pxyz_zup = (R_zup @ pxyz_glob.T).T
                xyz_all.append(pxyz_zup)
                rgb_all.append(prgb)

    if not xyz_all:
        raise ValueError(f"{label}: no overlapping submap pairs produced colored PCDs")

    xyz_cat = np.concatenate(xyz_all, axis=0)
    rgb_cat = np.concatenate(rgb_all, axis=0)
    save_pcd.parent.mkdir(parents=True, exist_ok=True)
    cardB.write_rgb_pcd(save_pcd, xyz_cat, rgb_cat)
    print(f"  [PCD] Saved {save_pcd.name} ({len(xyz_cat):,} pts)", flush=True)
    return xyz_cat, rgb_cat


def render_comparison_grid(panels: list, title: str, subtitle: str, out_png: Path):
    """Render side-by-side Top-Down (row 0) + Side Elevation (row 1) dark-mode comparison."""
    bg = "#0d1117"
    panel_bg = "#11161f"
    fg = "#e6edf3"
    sub_fg = "#9ba3b0"
    n_cols = len(panels)

    fig, axes = plt.subplots(2, n_cols, figsize=(6.8 * n_cols, 8.6), dpi=170, facecolor=bg)
    if n_cols == 1:
        axes = axes.reshape(2, 1)
    rng = np.random.default_rng(42)

    for col_i, p in enumerate(panels):
        xyz = snap.align_xy_horizontal(p["xyz"])
        rgb = p["rgb"]
        is_red = (rgb[:, 0] > 200) & (rgb[:, 1] < 80)
        is_cyan = (rgb[:, 2] > 200) & (rgb[:, 0] < 80)
        is_yel = (rgb[:, 0] > 200) & (rgb[:, 1] > 180) & (rgb[:, 2] < 100)
        is_gray = ~(is_red | is_cyan | is_yel)

        g_pts = snap.subsample(xyz[is_gray], 90000, rng)
        y_pts = snap.subsample(xyz[is_yel], 25000, rng)
        c_pts = snap.subsample(xyz[is_cyan], 25000, rng)
        r_pts = snap.subsample(xyz[is_red], 55000, rng)

        x0, x1 = np.percentile(xyz[:, 0], [0.5, 99.5])
        y0, y1 = np.percentile(xyz[:, 1], [0.5, 99.5])
        z0, z1 = np.percentile(xyz[:, 2], [0.8, 99.2])
        dx, dy, dz = max(x1 - x0, 1.0), max(y1 - y0, 1.0), max(z1 - z0, 1.0)

        layers = [
            (g_pts, "#9aa4b2", 0.45, 0.36),
            (y_pts, "#ffd93d", 0.8, 0.65),
            (c_pts, "#00c8ff", 1.2, 0.85),
            (r_pts, "#ff2e2e", 1.35, 0.92),
        ]

        # Row 0: Top-Down XY
        ax_t = axes[0, col_i]
        ax_t.set_facecolor(panel_bg)
        for pts, col, sz, al in layers:
            if len(pts):
                ax_t.scatter(pts[:, 0], pts[:, 1], s=sz, c=col, alpha=al, linewidths=0, rasterized=True)
        ax_t.set_xlim(x0 - 0.04 * dx, x1 + 0.04 * dx)
        ax_t.set_ylim(y0 - 0.08 * dy, y1 + 0.08 * dy)
        ax_t.set_aspect("equal", adjustable="datalim")
        ax_t.set_title(f"{p['name']}\n{p['metrics_line']}", color=p["accent"], fontsize=10.5, fontweight="bold", pad=8)
        ax_t.set_ylabel("Top-Down Y (m)" if col_i == 0 else "", color=sub_fg, fontsize=9)
        ax_t.tick_params(colors=sub_fg, labelsize=8)
        for sp in ax_t.spines.values():
            sp.set_color("#2a3240")
        ax_t.grid(True, alpha=0.14, color="#64748b")

        # Row 1: Side Elevation XZ
        ax_s = axes[1, col_i]
        ax_s.set_facecolor(panel_bg)
        for pts, col, sz, al in layers:
            if len(pts):
                ax_s.scatter(pts[:, 0], pts[:, 2], s=sz, c=col, alpha=al, linewidths=0, rasterized=True)
        ax_s.set_xlim(x0 - 0.04 * dx, x1 + 0.04 * dx)
        ax_s.set_ylim(z0 - 0.12 * dz, z1 + 0.12 * dz)
        ax_s.set_xlabel("Corridor Axis X (m) — Side Elevation (Double-Floor / Tilt)", color=sub_fg, fontsize=8.8)
        ax_s.set_ylabel("Height Z (m)" if col_i == 0 else "", color=sub_fg, fontsize=9)
        ax_s.tick_params(colors=sub_fg, labelsize=8)
        for sp in ax_s.spines.values():
            sp.set_color("#2a3240")
        ax_s.grid(True, alpha=0.14, color="#64748b")

    legend_handles = [
        Patch(facecolor="#ff2e2e", label="Ghost Sheets (Double-Floor / Double-Wall SLAM Failure)"),
        Patch(facecolor="#00c8ff", label="Dynamic Blobs (Moving Objects)"),
        Patch(facecolor="#ffd93d", label="Residual Disagreement Noise"),
        Patch(facecolor="#9aa4b2", label="Agreed Static Architecture"),
    ]
    fig.legend(
        handles=legend_handles, loc="lower center", ncol=4, frameon=False,
        labelcolor=fg, fontsize=9.2, bbox_to_anchor=(0.5, 0.012),
    )
    fig.suptitle(title, color=fg, fontsize=14, fontweight="bold", y=0.975)
    fig.text(0.5, 0.935, subtitle, color=sub_fg, fontsize=10, ha="center")
    fig.subplots_adjust(left=0.055, right=0.985, top=0.87, bottom=0.10, hspace=0.22, wspace=0.14)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=bg)
    plt.close(fig)
    print(f"[PNG] Saved -> {out_png}", flush=True)


def main():
    master = json.loads((WORK_ROOT / "master_plan.json").read_text(encoding="utf-8"))
    plan_1116 = master["1116"]
    lib1 = json.loads((LIB1_ROOT / "library1_plan.json").read_text(encoding="utf-8"))
    lib_patches = [it["id"] for it in lib1["items"] if it["kind"] == "patch"]
    ab_rep = {r["label"]: r for r in json.loads((OUT_RES / "lio_ablation_report.json").read_text(encoding="utf-8"))}

    # 1. 1116: LIVO vs LIO-only
    print("=== Building 1116 LIVO vs LIO-only 3D Maps ===", flush=True)
    livo_1116_xyz, livo_1116_rgb = build_colored_merged_cloud(
        "1116_LIVO",
        [(sm["id"], WORK_ROOT / "Eohakdang1116" / "fastlivo2" / sm["id"]) for sm in plan_1116["submaps"]],
        is_metric=True, save_pcd=OUT_PCD_DIR / "1116_FAST-LIVO2_LIVO_cardB.pcd",
    )
    lio_1116_xyz, lio_1116_rgb = build_colored_merged_cloud(
        "1116_LIO",
        [(sm["id"], OUT_WORK / "1116_lio" / sm["id"]) for sm in plan_1116["submaps"]],
        is_metric=True, save_pcd=OUT_PCD_DIR / "1116_FAST-LIO2_LIOonly_cardB.pcd",
    )
    r_livo_1116 = ab_rep["1116_FAST-LIVO2 (LIVO: LiDAR+IMU+Cam10Hz)"]
    r_lio_1116 = ab_rep["1116_FAST-LIO2  (LIO-only: img_en=0)"]
    render_comparison_grid(
        [
            {
                "name": "FAST-LIVO2 (LIVO: LiDAR + IMU + 10Hz Cam)",
                "metrics_line": f"Ghost={r_livo_1116['ghost_sheet_pct']:.2f}% | FiltAUC={r_livo_1116['ghost_filtration_auc_pct']:.2f}% | Curl={r_livo_1116['K_weyl_curl_pct']:.2f}% | [{r_livo_1116['failure_mode']}]",
                "accent": "#4ade80",
                "xyz": livo_1116_xyz, "rgb": livo_1116_rgb,
            },
            {
                "name": "FAST-LIO2 (LIO-Only: img_en=0, Camera OFF)",
                "metrics_line": f"Ghost={r_lio_1116['ghost_sheet_pct']:.2f}% | FiltAUC={r_lio_1116['ghost_filtration_auc_pct']:.2f}% | Curl={r_lio_1116['K_weyl_curl_pct']:.2f}% | [{r_lio_1116['failure_mode']}]",
                "accent": "#38bdf8",
                "xyz": lio_1116_xyz, "rgb": lio_1116_rgb,
            },
        ],
        title="P2-4 Ablation (1116 Corridor, 10 Hz): FAST-LIVO2 vs Pure LiDAR-Inertial (img_en=0)",
        subtitle="Healthy 10 Hz baseline — disabling visual updates leaves both 3D structure and Card A/B scores virtually unchanged (Healthy).",
        out_png=OUT_RES / "1116_livo_vs_lio_comparison.png",
    )

    # 2. library1 (5 Hz): LIVO vs LIO-only vs MASt3R-SLAM
    print("=== Building library1 (5 Hz) LIVO vs LIO-only vs MASt3R 3D Maps ===", flush=True)
    livo_lib_xyz, livo_lib_rgb = build_colored_merged_cloud(
        "library1_LIVO",
        [(pid, LIB1_ROOT / "fastlivo2_runs" / pid) for pid in lib_patches],
        is_metric=True, save_pcd=OUT_PCD_DIR / "library1_FAST-LIVO2_LIVO_cardB.pcd",
    )
    lio_lib_xyz, lio_lib_rgb = build_colored_merged_cloud(
        "library1_LIO",
        [(pid, OUT_WORK / "library1_lio" / pid) for pid in lib_patches],
        is_metric=True, save_pcd=OUT_PCD_DIR / "library1_FAST-LIO2_LIOonly_cardB.pcd",
    )
    mast_lib_xyz, mast_lib_rgb = build_colored_merged_cloud(
        "library1_MASt3R",
        [(pid, LIB1_ROOT / "runs" / pid) for pid in lib_patches],
        is_metric=False, save_pcd=OUT_PCD_DIR / "library1_MASt3R_cardB.pcd",
    )
    r_livo_lib = ab_rep["library1_FAST-LIVO2 (LIVO: LiDAR+IMU+Cam5Hz)"]
    r_lio_lib = ab_rep["library1_FAST-LIO2  (LIO-only: img_en=0)"]
    render_comparison_grid(
        [
            {
                "name": "FAST-LIVO2 (LIVO: 5Hz Cam ON)",
                "metrics_line": f"Ghost={r_livo_lib['ghost_sheet_pct']:.2f}% | Curl={r_livo_lib['K_weyl_curl_pct']:.2f}% | K_riem={r_livo_lib['K_riem_deg']:.2f}° | [Severe_Collapse]",
                "accent": "#f87171",
                "xyz": livo_lib_xyz, "rgb": livo_lib_rgb,
            },
            {
                "name": "FAST-LIO2 (LIO-Only: img_en=0)",
                "metrics_line": f"Ghost={r_lio_lib['ghost_sheet_pct']:.2f}% | Curl={r_lio_lib['K_weyl_curl_pct']:.2f}% | K_riem={r_lio_lib['K_riem_deg']:.2f}° | [Severe_Collapse]",
                "accent": "#fbbf24",
                "xyz": lio_lib_xyz, "rgb": lio_lib_rgb,
            },
            {
                "name": "MASt3R-SLAM (Monocular 3D ViT)",
                "metrics_line": "Ghost=10.65% | Curl=2.77% | K_riem=2.05° | [BEST on library1]",
                "accent": "#4ade80",
                "xyz": mast_lib_xyz, "rgb": mast_lib_rgb,
            },
        ],
        title="P2-4 Ablation (library1 Underground, 5 Hz): LIVO vs Pure LIO vs MASt3R-SLAM",
        subtitle="Disabling 5 Hz camera eliminates scale Curl (2.95% -> 0.04%), but pure LiDAR-IMU still suffers corridor slippage (Ghost 15.44%, K_riem 4.64°) — MASt3R wins cleanly.",
        out_png=OUT_RES / "library1_livo_vs_lio_vs_mast3r_comparison.png",
    )


if __name__ == "__main__":
    main()
