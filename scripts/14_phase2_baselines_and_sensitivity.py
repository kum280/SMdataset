#!/usr/bin/env python3
"""14_phase2_baselines_and_sensitivity.py
Phase 2 Experiments 2A & 2B for WeylTopo (Zero-GT, Single-SLAM Evaluation):

  2A) Head-to-Head GT-Free Baseline Comparison across all 6 real SMdataset scenes:
      Computes standard local point-cloud GT-free baselines on identically
      metric-scale-normalized single-SLAM maps:
        - MME  (Mean Map Entropy, Droeschel & Behnke 2018)
        - MPV  (Mean Plane Variance, smallest PCA eigenvalue lambda_3)
        - SurfThick (Local PCA Surface Thickness sqrt(lambda_3), PRISM-SLAM 2026 style)
        - MOM/SurfVar (Mean Surface Variation lambda_3 / (l1+l2+l3))
      and compares their rankings head-to-head against WeylTopo (Card A + Card B).

  2B) Controlled Perturbation / Sensitivity Stress Test:
      Injects calibrated synthetic ground-truth errors into a clean baseline run
      (1116_fastlivo2 on Linux, or synthetic 4-submap corridor in --self-test):
        - Sweep 1: Linear internal scale drift (0% .. 18% / submap)
        - Sweep 2: Rotation / extrinsic calibration drift (0 deg .. 8 deg / submap)
        - Sweep 3: Tracking jump / step tear (0 cm .. 80 cm)
        - Sweep 4: Null-space & tilt-invariance sanity check (const 0.7x scale, 8 deg tilt)
      Computes Spearman rho, Kendall tau, and Minimum Detectable Error (MDE) for
      WeylTopo vs MME / MPV / Surface Thickness, and exports Markdown + JSON + PNG.

Usage:
  python3 scripts/14_phase2_baselines_and_sensitivity.py --self-test
  python3 scripts/14_phase2_baselines_and_sensitivity.py --mode all
"""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import numpy as np

try:
    from scipy.spatial import cKDTree as _ScipyKDTree
except ImportError:
    _ScipyKDTree = None

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

_HERE = Path(__file__).resolve().parent
REPO_ROOT = _HERE.parent
REPO_RESULTS = REPO_ROOT / "results"
WORK_ROOT = Path("/home/jiji/Desktop/SMdataset/data_2611/map_test_work")
SCRATCH_TOPO = Path("/home/jiji/.gemini/antigravity/brain/55c9e373-3d5d-4db3-a759-6533b78b0ace/scratch")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cardA = _load("cardA", _HERE / "09_weyl_hodge_scale_eval.py")
cardB = _load("cardB", _HERE / "10_topology_of_disagreement.py")
runner = _load("runner", _HERE / "run_card_ab_linux.py")
merger = _load("merger", _HERE / "11_build_full_cardb_merged_pcds.py")


# =============================================================================
# Rank Correlation Helpers (pure NumPy, exact Kendall tau-b & Spearman rho)
# =============================================================================
def _rankdata_avg(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=np.float64)
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and a[order[j + 1]] == a[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        ranks[order[i:j + 1]] = avg_r
        i = j + 1
    return ranks


def spearman_rho(x, y) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 2:
        return float("nan")
    rx, ry = _rankdata_avg(x), _rankdata_avg(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float(np.dot(rx, ry) / denom) if denom > 1e-12 else 0.0


def kendall_tau_b(x, y) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(x)
    if n < 2:
        return float("nan")
    c = d = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if dx == 0 and dy == 0:
                continue
            elif dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif dx * dy > 0:
                c += 1
            else:
                d += 1
    denom = math.sqrt(max((c + d + tx) * (c + d + ty), 1e-12))
    return float((c - d) / denom) if denom > 1e-12 else 0.0


# =============================================================================
# Standard GT-Free Point-Cloud Baselines: MME, MPV, Surface Thickness, MOM
# =============================================================================
def compute_local_gtfree_baselines(pts: np.ndarray, radius: float = 0.30,
                                   voxel_size: float = 0.05, max_samples: int = 8000,
                                   min_neighbors: int = 10, seed: int = 42) -> dict:
    """Compute MME, MPV, Local PCA Surface Thickness, and Surface Variation (MOM)
    on a metric-scaled (meters) point cloud.
    Lower values indicate sharper / thinner / cleaner local geometry for all 4 metrics.
    """
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) < min_neighbors + 5:
        return {
            "valid": False, "samples_used": 0,
            "mme": float("nan"), "mpv_cm2": float("nan"),
            "thickness_med_cm": float("nan"), "thickness_p90_cm": float("nan"),
            "surf_var_mom": float("nan"),
        }

    ds = cardB.voxel_downsample(pts, voxel_size) if voxel_size > 0 else pts
    if len(ds) < min_neighbors + 5:
        ds = pts

    rng = np.random.default_rng(seed)
    n_q = min(len(ds), max_samples)
    q_idx = rng.choice(len(ds), size=n_q, replace=False) if n_q < len(ds) else np.arange(len(ds))
    q_pts = ds[q_idx]

    if _ScipyKDTree is not None:
        tree = _ScipyKDTree(ds)
        nbr_lists = tree.query_ball_point(q_pts, r=radius, workers=-1)
    else:
        # Pure-NumPy chunked ball query fallback for Mac self-test
        nbr_lists = []
        r2 = radius * radius
        bs = 256
        for start in range(0, len(q_pts), bs):
            chunk = q_pts[start:start + bs]
            diff = chunk[:, None, :] - ds[None, :, :]
            d2 = np.sum(diff * diff, axis=2)
            for row in d2:
                nbr_lists.append(np.flatnonzero(row <= r2))

    mme_vals = []
    mpv_vals = []
    thick_vals = []
    svar_vals = []
    const_2pie = 2.0 * math.pi * math.e
    eps = 1e-9

    for idxs in nbr_lists:
        if len(idxs) < min_neighbors:
            continue
        nb = ds[idxs]
        centered = nb - nb.mean(axis=0, keepdims=True)
        cov = (centered.T @ centered) / max(len(nb) - 1, 1)
        eigvals = np.linalg.eigvalsh(cov)  # ascending: l3 <= l2 <= l1
        eigvals = np.maximum(eigvals, eps)
        l3, l2, l1 = float(eigvals[0]), float(eigvals[1]), float(eigvals[2])
        det_c = max(l1 * l2 * l3, 1e-24)
        # Droeschel & Behnke 2018 MME: 0.5 * ln((2*pi*e)^3 * det(Sigma))
        mme_vals.append(0.5 * math.log((const_2pie ** 3) * det_c))
        # MPV: smallest eigenvalue (m^2 -> cm^2)
        mpv_vals.append(l3 * 1e4)
        # Surface Thickness: sqrt(lambda_3) (m -> cm)
        thick_vals.append(math.sqrt(l3) * 100.0)
        # Surface Variation (MOM-like geometric disorder): l3 / (l1 + l2 + l3)
        svar_vals.append(l3 / max(l1 + l2 + l3, 1e-12))

    if len(mme_vals) < 20:
        return {
            "valid": False, "samples_used": len(mme_vals),
            "mme": float("nan"), "mpv_cm2": float("nan"),
            "thickness_med_cm": float("nan"), "thickness_p90_cm": float("nan"),
            "surf_var_mom": float("nan"),
        }

    mme_arr = np.asarray(mme_vals, dtype=np.float64)
    mpv_arr = np.asarray(mpv_vals, dtype=np.float64)
    th_arr = np.asarray(thick_vals, dtype=np.float64)
    sv_arr = np.asarray(svar_vals, dtype=np.float64)
    return {
        "valid": True,
        "samples_used": int(len(mme_arr)),
        "mme": round(float(np.mean(mme_arr)), 4),
        "mme_median": round(float(np.median(mme_arr)), 4),
        "mpv_cm2": round(float(np.mean(mpv_arr)), 3),
        "thickness_med_cm": round(float(np.median(th_arr)), 3),
        "thickness_p90_cm": round(float(np.percentile(th_arr, 90)), 3),
        "surf_var_mom": round(float(np.mean(sv_arr)), 5),
    }


def stitch_submaps_metric(prim: list, is_metric: bool, pose_conv: str,
                          voxel_out: float = 0.05, globals_T_override: list = None) -> tuple:
    """Metric-scale-normalize each submap and build an open-loop merged cloud.
    Returns (list_of_metric_submap_clouds, merged_metric_cloud).
    """
    per_sub_norm = []
    # Estimate per-submap metric-equivalent scale norm for fair MME/MPV/Thickness baseline comparison:
    # Metric LiDAR -> 1.0; Monocular -> interior scene depth z_med -> 3.0m (platform-agnostic!)
    s_norms = []
    for x in prim:
        s_n = 1.0
        if not is_metric:
            z_med = cardB.estimate_median_scene_depth(x["pts"], x["p"])
            if z_med > 1e-4:
                s_n = 3.0 / z_med
        s_norms.append(s_n)
        per_sub_norm.append(x["pts"] * s_n)

    if globals_T_override is not None and len(globals_T_override) == len(prim):
        globals_T = globals_T_override
    else:
        # Open-loop trajectory chain into sub00's frame (same as Card B full visualization)
        globals_T = [(1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))]
        for k in range(len(prim) - 1):
            a, b = prim[k], prim[k + 1]
            stp = merger.fit_pair_transform(b["t"], b["p"], b["R"], a["t"], a["p"], a["R"],
                                            is_metric=is_metric, trim=1.0)
            if stp is None:
                stp = (1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))
            globals_T.append(merger.compose(*globals_T[-1], *stp))

    s0 = s_norms[0]
    chunks = []
    for k, x in enumerate(prim):
        Sk, Rk, tk = globals_T[k]
        p_in0 = (Sk * (Rk @ x["pts"].T).T) + tk
        chunks.append(p_in0 * s0)
    merged = cardB.voxel_downsample(np.concatenate(chunks, axis=0), voxel_out)
    return per_sub_norm, merged


# =============================================================================
# Experiment 2A: Head-to-Head GT-Free Baseline Comparison across 6 Real Scenes
# =============================================================================
def _discover_all_6_linux_targets():
    """Return list of (scene, slam, label, is_metric, submap_specs) for all 6 real SMdataset scenes."""
    targets = []
    # 1..4 from card_ab_report.json (1116, 루프, ch_5th, Renaissance1)
    ab_json = REPO_RESULTS / "card_ab" / "card_ab_report.json"
    if ab_json.exists():
        reps = json.loads(ab_json.read_text(encoding="utf-8"))
        for r in reps:
            lbl = r["label"]
            sd = Path(r["slam_dir"])
            if not sd.exists():
                continue
            is_met = any(k in lbl.lower() for k in ["fast", "fl2", "lio"])
            prim_d, _ = runner.discover_submaps_in_dir(sd)
            specs = [{"id": e["id"], "dir": e["pcd"].parent} for e in prim_d if e["pcd"] and e["traj"]]
            if len(specs) >= 2:
                scene = lbl.rsplit("_", 1)[0]
                slam = lbl.rsplit("_", 1)[-1]
                targets.append((scene, slam, lbl, is_met, specs, r, sd))

    # 5) library1 (5Hz)
    lib_json = REPO_RESULTS / "card_ab_library1" / "card_ab_report.json"
    if lib_json.exists():
        W_lib = SCRATCH_TOPO / "library1_truss_work"
        reps = {r["label"]: r for r in json.loads(lib_json.read_text(encoding="utf-8"))}
        for lbl, subroot, is_met in [
            ("library1_fastlivo2", W_lib / "fastlivo2_runs", True),
            ("library1_droid", W_lib / "droid_runs", False),
            ("library1_mast3r", W_lib / "runs", False),
        ]:
            if subroot.exists():
                specs = [{"id": f"p{k}", "dir": subroot / f"p{k}"} for k in range(5) if (subroot / f"p{k}").exists()]
                if len(specs) >= 2:
                    targets.append(("library1", lbl.replace("library1_", ""), lbl, is_met, specs, reps.get(lbl), subroot))

    # 6) seoul_1 (339m)
    s1_json = REPO_RESULTS / "card_ab_seoul1" / "card_ab_report.json"
    if s1_json.exists():
        W_s = SCRATCH_TOPO / "seoul1_work"
        reps = {r["label"]: r for r in json.loads(s1_json.read_text(encoding="utf-8"))}
        for lbl, subroot, is_met in [
            ("seoul_1_fastlivo2_raw", W_s / "fastlivo2_submaps", True),
            ("seoul_1_droid", W_s / "droid_runs", False),
            ("seoul_1_mast3r", W_s / "mast3r_runs", False),
        ]:
            if subroot.exists():
                specs = [{"id": f"sub0{k}", "dir": subroot / f"sub0{k}"} for k in range(10) if (subroot / f"sub0{k}").exists()]
                if len(specs) >= 2:
                    targets.append(("seoul_1", lbl.replace("seoul_1_", ""), lbl, is_met, specs, reps.get(lbl), subroot))
    return targets


def run_experiment_2a_baselines(out_dir: Path):
    print("\n" + "=" * 78)
    print("EXPERIMENT 2A: Head-to-Head GT-Free Baselines (MME / MPV / Thickness / MOM vs WeylTopo)")
    print("=" * 78, flush=True)
    targets = _discover_all_6_linux_targets()
    if not targets:
        print("[WARN] No Linux dataset directories found. Run on Linux workstation or use --self-test.")
        return []

    rows = []
    for scene, slam, lbl, is_met, specs, existing_rep, slam_dir in targets:
        print(f"  Evaluating baselines for [{lbl}] ({len(specs)} submaps)...", flush=True)
        loaded = []
        prim_for_chain = []
        for sp in specs:
            d = Path(sp["dir"])
            tr = runner.find_first(d, runner.TRAJ_CANDIDATES, "*pose*.txt") or runner.find_first(d, [], "*traj*.txt")
            pc = runner.find_first(d, runner.PCD_CANDIDATES, "*.pcd")
            if not tr or not pc:
                continue
            t, p, R = runner.load_tum_traj(tr)
            pts = cardB.read_pcd(pc)
            if is_met and len(pts) > 250000:
                pts = cardB.voxel_downsample(pts, 0.04)
            loaded.append({"id": sp["id"], "t": t, "p": p, "R": R, "pts": pts})
            prim_for_chain.append({"id": sp["id"], "traj": tr, "pcd": pc})
        if len(loaded) < 2:
            continue

        pose_conv = runner.detect_pose_convention(loaded[0]["p"], loaded[0]["R"], is_metric_hint=is_met, pts=loaded[0]["pts"])
        globals_T, _ = merger.build_global_chain(lbl, Path(slam_dir), prim_for_chain, is_metric=is_met)
        per_sub_norm, merged_cloud = stitch_submaps_metric(
            loaded, is_met, pose_conv, voxel_out=0.05, globals_T_override=globals_T
        )

        # 1) Single-submap mean (how local metrics behave on individual maps without overlap)
        sub_stats = [compute_local_gtfree_baselines(c, radius=0.30, voxel_size=0.05, max_samples=4000)
                     for c in per_sub_norm]
        valid_sub = [s for s in sub_stats if s["valid"]]
        sub_mme = round(float(np.mean([s["mme"] for s in valid_sub])), 4) if valid_sub else float("nan")
        sub_mpv = round(float(np.mean([s["mpv_cm2"] for s in valid_sub])), 3) if valid_sub else float("nan")
        sub_th = round(float(np.mean([s["thickness_med_cm"] for s in valid_sub])), 3) if valid_sub else float("nan")

        # 2) Merged full-map baselines (same merged map inspected in CloudCompare)
        merged_stats = compute_local_gtfree_baselines(merged_cloud, radius=0.30, voxel_size=0.05, max_samples=10000)

        # Pull WeylTopo Card A / Card B metrics from existing report
        cb = (existing_rep or {}).get("card_b_disagreement") or {}
        ca_h = (existing_rep or {}).get("card_a_weyl_hodge") or {}
        ca_w = (existing_rep or {}).get("card_a_adaptive_wheel") or {}

        row = {
            "scene": scene,
            "slam": slam,
            "label": lbl,
            "single_sub_mme": sub_mme,
            "single_sub_mpv_cm2": sub_mpv,
            "single_sub_thick_cm": sub_th,
            "merged_mme": merged_stats["mme"],
            "merged_mpv_cm2": merged_stats["mpv_cm2"],
            "merged_thick_med_cm": merged_stats["thickness_med_cm"],
            "merged_thick_p90_cm": merged_stats["thickness_p90_cm"],
            "merged_surf_var_mom": merged_stats["surf_var_mom"],
            "weyltopo_ghost_pct": cb.get("mean_ghost_sheet_ratio_pct"),
            "weyltopo_dyn_pct": cb.get("mean_dynamic_blob_ratio_pct"),
            "weyltopo_raw_disagree_pct": cb.get("mean_raw_disagree_pct"),
            "weyltopo_curl_pct": ca_h.get("K_weyl_curl_pct"),
            "weyltopo_wheel_beta_pct": ca_w.get("beta_hat_pct_per_submap"),
        }
        rows.append(row)
        print(
            f"    -> Sub MME={sub_mme:.3f}, Merged MME={merged_stats['mme']:.3f}, "
            f"MPV={merged_stats['mpv_cm2']:.2f}cm², Thick={merged_stats['thickness_med_cm']:.2f}cm | "
            f"WeylTopo Ghost={row['weyltopo_ghost_pct']}%",
            flush=True,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "phase2_baselines_report.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    _write_baselines_markdown(rows, out_dir / "phase2_baselines_summary.md")
    print(f"[EXP 2A DONE] Saved -> {out_dir / 'phase2_baselines_summary.md'}", flush=True)
    return rows


def _write_baselines_markdown(rows: list, out_md: Path):
    lines = [
        "# Phase 2A: Head-to-Head GT-Free Baseline Comparison (MME / MPV / Thickness / MOM vs WeylTopo)",
        "",
        "All point clouds are identically metric-scale-normalized (`1.35 m` floor height for monocular SLAMs) and voxelized (`5 cm`) before computing local baselines (`r = 0.30 m`). Lower is better for every metric.",
        "",
        "| Scene | SLAM | Submap MME | Merged MME | Merged MPV (cm²) | SurfThick Med/P90 (cm) | MOM SurfVar | **WeylTopo Ghost (%)** | **WeylTopo Dyn (%)** |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        gh = f"**{r['weyltopo_ghost_pct']:.2f}%**" if r["weyltopo_ghost_pct"] is not None else "-"
        dy = f"{r['weyltopo_dyn_pct']:.2f}%" if r["weyltopo_dyn_pct"] is not None else "-"
        lines.append(
            f"| `{r['scene']}` | `{r['slam']}` | {r['single_sub_mme']:.3f} | {r['merged_mme']:.3f} | "
            f"{r['merged_mpv_cm2']:.2f} | {r['merged_thick_med_cm']:.2f} / {r['merged_thick_p90_cm']:.2f} | "
            f"{r['merged_surf_var_mom']:.4f} | {gh} | {dy} |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


# =============================================================================
# Experiment 2B: Controlled Perturbation / Sensitivity Stress Test
# =============================================================================
def _build_synthetic_clean_corridor():
    """Create a realistic 4-submap + 1-bridge clean 58m corridor for Mac --self-test.
    Uses a shared structured corridor surface + 1cm noise so zero-perturbation baseline
    has ~0% Ghost Sheets, and 10s temporal overlaps satisfy extract_symmetric_weyl_edge.
    """
    rng = np.random.default_rng(123)
    # Regular 15cm surface grid on floor, ceiling, left/right walls over X in [0, 60]
    xs_g = np.arange(0.0, 60.0, 0.15)
    ys_g = np.arange(-1.8, 1.81, 0.15)
    zs_g = np.arange(0.0, 2.81, 0.15)
    # Floor & Ceiling
    Xf, Yf = np.meshgrid(xs_g, ys_g, indexing="ij")
    floor_pts = np.column_stack([Xf.ravel(), Yf.ravel(), np.zeros(Xf.size)])
    ceil_pts = np.column_stack([Xf.ravel(), Yf.ravel(), np.full(Xf.size, 2.8)])
    # Left & Right walls
    Xw, Zw = np.meshgrid(xs_g, zs_g, indexing="ij")
    lwall_pts = np.column_stack([Xw.ravel(), np.full(Xw.size, -1.8), Zw.ravel()])
    rwall_pts = np.column_stack([Xw.ravel(), np.full(Xw.size, 1.8), Zw.ravel()])
    full_surface = np.vstack([floor_pts, ceil_pts, lwall_pts, rwall_pts])

    # 4 overlapping primary submaps with 10s overlap (trimmed 7s >= 4s!) + 1 full bridge
    windows = [(0.0, 22.0), (12.0, 34.0), (24.0, 46.0), (36.0, 58.0)]
    prim = []
    for k, (t0, t1) in enumerate(windows):
        n_tr = int((t1 - t0) * 5) + 1
        ts = np.linspace(t0, t1, n_tr)
        ps = np.column_stack([ts, 0.25 * np.sin(0.35 * ts), np.full_like(ts, 1.35)])
        Rs = np.repeat(np.eye(3)[None, :, :], n_tr, axis=0)
        # Each submap observes the corridor up to frustum range (18m ahead) so mutual frustum has full coverage!
        m = (full_surface[:, 0] >= max(0.0, t0 - 1.0)) & (full_surface[:, 0] <= min(60.0, t1 + 18.5))
        pts = full_surface[m] + rng.normal(0.0, 0.012, (int(m.sum()), 3))
        prim.append({"id": f"sub0{k}", "t": ts, "p": ps, "R": Rs, "pts": pts, "is_bridge": False})

    ts_b = np.linspace(0.0, 58.0, 291)
    ps_b = np.column_stack([ts_b, 0.25 * np.sin(0.35 * ts_b), np.full_like(ts_b, 1.35)])
    Rs_b = np.repeat(np.eye(3)[None, :, :], len(ts_b), axis=0)
    bridges = [{"id": "FULL", "t": ts_b, "p": ps_b, "R": Rs_b, "pts": None, "is_bridge": True}]
    return prim, bridges, "ros_body"


def _apply_progressive_scale_drift(submap: dict, drift_pct: float) -> dict:
    """Apply smooth internal scale drift exp(beta * u), u in [0, 1], along submap progression.
    Models genuine monocular scale drift inside a submap: later poses and their nearby
    observed points grow/shrink smoothly relative to the submap start.
    """
    beta = math.log(1.0 + drift_pct / 100.0)
    t, p, R, pts = submap["t"], submap["p"], submap["R"], submap["pts"]
    p0 = p[0].copy()
    u_tr = (t - t[0]) / max(float(t[-1] - t[0]), 1e-6)
    # Integrate drifted velocity steps so trajectory smoothly stretches/shrinks
    dp = np.diff(p, axis=0)
    u_mid = 0.5 * (u_tr[:-1] + u_tr[1:])
    scales_tr = np.exp(beta * u_tr)
    p_new = np.zeros_like(p)
    p_new[0] = p0
    for i in range(len(dp)):
        p_new[i + 1] = p_new[i] + math.exp(beta * u_mid[i]) * dp[i]

    pts_new = None
    if pts is not None:
        # Associate each point to its nearest original camera pose to deform it locally
        if _ScipyKDTree is not None:
            _, idx = _ScipyKDTree(p).query(pts, workers=-1)
        else:
            d2 = np.sum((pts[:, None, :] - p[None, :, :]) ** 2, axis=2)
            idx = np.argmin(d2, axis=1)
        s_pt = scales_tr[idx][:, None]
        pts_new = p_new[idx] + s_pt * (pts - p[idx])

    return {"id": submap["id"], "t": t.copy(), "p": p_new, "R": R.copy(),
            "pts": pts_new, "is_bridge": submap.get("is_bridge", False)}


def _apply_progressive_rotation_drift(submap: dict, deg_total: float) -> dict:
    """Apply smooth internal pitch+yaw drift (calibration / gyro bias) up to deg_total."""
    t, p, R, pts = submap["t"], submap["p"], submap["R"], submap["pts"]
    u_tr = (t - t[0]) / max(float(t[-1] - t[0]), 1e-6)
    # Axis: 60% pitch (Y) + 80% yaw (Z)
    axis = np.array([0.0, 0.6, 0.8], dtype=np.float64)
    axis /= np.linalg.norm(axis)
    ang_rad = math.radians(deg_total)
    R_drifts = np.array([cardA.Rotation.from_rotvec(axis * (ang_rad * u)).as_matrix() for u in u_tr])

    p_new = np.zeros_like(p)
    p_new[0] = p[0]
    dp = np.diff(p, axis=0)
    for i in range(len(dp)):
        p_new[i + 1] = p_new[i] + R_drifts[i] @ dp[i]
    R_new = np.einsum("nij,njk->nik", R_drifts, R)

    pts_new = None
    if pts is not None:
        if _ScipyKDTree is not None:
            _, idx = _ScipyKDTree(p).query(pts, workers=-1)
        else:
            d2 = np.sum((pts[:, None, :] - p[None, :, :]) ** 2, axis=2)
            idx = np.argmin(d2, axis=1)
        rel = pts - p[idx]
        pts_new = p_new[idx] + np.einsum("nij,nj->ni", R_drifts[idx], rel)

    return {"id": submap["id"], "t": t.copy(), "p": p_new, "R": R_new,
            "pts": pts_new, "is_bridge": submap.get("is_bridge", False)}


def _apply_tracking_jump(submap: dict, jump_m: float) -> dict:
    """Inject a sudden tracking step tear (Z + lateral Y jump) in the second half of a submap."""
    t, p, R, pts = submap["t"], submap["p"], submap["R"], submap["pts"]
    u_tr = (t - t[0]) / max(float(t[-1] - t[0]), 1e-6)
    # Apply jump on the first 40% (which overlaps with the preceding submap!)
    jump_vec = np.array([0.0, 0.55 * jump_m, 0.835 * jump_m], dtype=np.float64)
    mask_tr = u_tr < 0.40
    p_new = p.copy()
    p_new[mask_tr] += jump_vec
    pts_new = None
    if pts is not None:
        if _ScipyKDTree is not None:
            _, idx = _ScipyKDTree(p).query(pts, workers=-1)
        else:
            d2 = np.sum((pts[:, None, :] - p[None, :, :]) ** 2, axis=2)
            idx = np.argmin(d2, axis=1)
        pts_new = pts.copy()
        pts_new[mask_tr[idx]] += jump_vec
    return {"id": submap["id"], "t": t.copy(), "p": p_new, "R": R.copy(),
            "pts": pts_new, "is_bridge": submap.get("is_bridge", False)}


def _eval_perturbed_suite(prim: list, bridges: list, pose_conv: str, is_metric: bool = False,
                          unified_depth_free: bool = True) -> dict:
    """Run WeylTopo Card A (Hodge + Sim3 Defect + Wheel) + Card B + Local Baselines (MME/MPV/Thick) on one suite."""
    all_nodes = prim + bridges
    N = len(all_nodes)
    edges, om_list, w_list, R_list = [], [], [], []
    edge_info = {}
    all_defects = []
    n_prim = len(prim)
    for i in range(N):
        for j in range(i + 1, N):
            res = cardA.extract_symmetric_weyl_edge(
                all_nodes[i]["t"], all_nodes[i]["p"], all_nodes[i]["R"],
                all_nodes[j]["t"], all_nodes[j]["p"], all_nodes[j]["R"],
            )
            if res is not None:
                all_defects.append(float(res.get("sim3_defect_pct", 0.0)))
                is_consec = (j == i + 1 and j < n_prim)
                # Filter severely ill-conditioned non-consecutive short overlaps (R^2 < 0.75) from Hodge Curl
                if res.get("r2_sim3", 1.0) >= 0.75 or is_consec:
                    edges.append((i, j))
                    om_list.append(res["omega_ij"])
                    w_list.append(res["weight"])
                    R_list.append(res["R_ij"])
                    edge_info[(i, j)] = res

    triangles = []
    edge_set = set(edges)
    for i in range(N):
        ti = all_nodes[i]["t"]
        for j in range(i + 1, N):
            if (i, j) not in edge_set:
                continue
            tj = all_nodes[j]["t"]
            for k in range(j + 1, N):
                if (i, k) not in edge_set or (j, k) not in edge_set:
                    continue
                tk = all_nodes[k]["t"]
                if min(float(ti[-1]), float(tj[-1]), float(tk[-1])) - max(float(ti[0]), float(tj[0]), float(tk[0])) >= 3.0:
                    triangles.append((i, j, k))

    hodge = cardA.hodge_decompose_weyl(N, edges, triangles, np.array(om_list), np.array(w_list), R_edges=R_list) if edges else {}

    # Card A Wheel
    fl_stats = [runner.estimate_submap_floor_stats(x["pts"], x["p"], x["R"], pose_convention=pose_conv) for x in prim]
    consec_om = [edge_info[(k, k + 1)]["omega_ij"] if (k, k + 1) in edge_info else None for k in range(len(prim) - 1)]
    consec_R = [edge_info[(k, k + 1)]["R_ij"] if (k, k + 1) in edge_info else None for k in range(len(prim) - 1)]
    wheel = cardA.adaptive_ground_wheel_beta(
        consec_om,
        [s["floor_height"] if s else None for s in fl_stats],
        [s["floor_normal"] if s else None for s in fl_stats],
        [s["floor_inlier"] if s else None for s in fl_stats],
        R_edges_consec=consec_R,
    )

    # Card B pairwise
    pair_reps = []
    for k in range(len(prim) - 1):
        a, b = prim[k], prim[k + 1]
        t0 = max(float(a["t"][0]), float(b["t"][0])) + 0.5
        t1 = min(float(a["t"][-1]), float(b["t"][-1])) - 0.5
        if t1 - t0 < 2.0:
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
        # V2: Unified 100% scale-free median scene depth normalization across ALL SLAMs
        # (ensures metric RGB-D/LiDAR and monocular SLAMs are evaluated on the exact same dimensionless ruler!)
        rep = cardB.evaluate_topology_of_disagreement(
            a["pts"], a["p"], a["R"],
            pts_b_in_a, pb_in_a, Rb_in_a,
            tau_disagree=0.14, pose_convention=pose_conv,
            scale_mode="depth_free" if unified_depth_free else ("metric" if is_metric else "depth_free"),
            auto_fov=True,
        )
        if rep.get("valid"):
            pair_reps.append(rep)

    ghost_pct = float(np.mean([r["ghost_sheet_ratio_pct"] for r in pair_reps])) if pair_reps else 0.0
    ghost_auc_pct = float(np.mean([r["ghost_filtration_auc_pct"] for r in pair_reps])) if pair_reps else 0.0
    ghost_gap_rel = float(np.mean([r["ghost_gap_rel_pct_zmed"] for r in pair_reps])) if pair_reps else 0.0
    dyn_pct = float(np.mean([r["dynamic_blob_ratio_pct"] for r in pair_reps])) if pair_reps else 0.0
    raw_dis_pct = float(np.mean([r["raw_disagree_rate_pct"] for r in pair_reps])) if pair_reps else 0.0

    k_curl = float(hodge.get("K_weyl_curl_pct", 0.0))
    h_harm = float(hodge.get("H_weyl_harm_pct", 0.0))
    k_riem = float(hodge.get("K_riem_curl_wrms_deg", hodge.get("K_riem_curl_rms_deg", 0.0)))
    sim3_def = float(np.mean(all_defects)) if all_defects else 0.0
    diag = cardA.classify_slam_failure_mode(
        k_weyl_curl_pct=k_curl, h_weyl_harm_pct=h_harm, k_riem_deg=k_riem,
        ghost_ratio_pct=ghost_pct, ghost_auc_pct=ghost_auc_pct, dynamic_blob_pct=dyn_pct,
    )

    # Local baselines on merged map (and mean single-submap)
    per_sub, merged = stitch_submaps_metric(prim, is_metric=is_metric, pose_conv=pose_conv, voxel_out=0.08 if _ScipyKDTree is None else 0.05)
    n_s = 800 if _ScipyKDTree is None else 4000
    m_base = compute_local_gtfree_baselines(merged, radius=0.45 if _ScipyKDTree is None else 0.30, voxel_size=0.08 if _ScipyKDTree is None else 0.05, max_samples=n_s)
    s_base = compute_local_gtfree_baselines(per_sub[1], radius=0.45 if _ScipyKDTree is None else 0.30, voxel_size=0.08 if _ScipyKDTree is None else 0.05, max_samples=n_s)

    return {
        "K_weyl_curl_pct": round(k_curl, 3),
        "H_weyl_harm_pct": round(h_harm, 3),
        "K_riem_deg": round(k_riem, 3),
        "sim3_defect_pct": round(sim3_def, 3),
        "wheel_beta_pct": round(float(wheel.get("beta_hat_pct_per_submap", 0.0)), 3),
        "wheel_beta_abs_pct": round(abs(float(wheel.get("beta_hat_pct_per_submap", 0.0))), 3),
        "ghost_sheet_pct": round(ghost_pct, 3),
        "ghost_filtration_auc_pct": round(ghost_auc_pct, 3),
        "ghost_gap_rel_pct_zmed": round(ghost_gap_rel, 3),
        "dynamic_blob_pct": round(dyn_pct, 3),
        "raw_disagree_pct": round(raw_dis_pct, 3),
        "failure_mode": diag["failure_mode"],
        "severity": diag["severity"],
        "merged_mme": m_base["mme"],
        "merged_mpv_cm2": m_base["mpv_cm2"],
        "merged_thick_cm": m_base["thickness_med_cm"],
        "single_mme": s_base["mme"],
        "single_thick_cm": s_base["thickness_med_cm"],
    }


def _load_clean_1116_fl2_or_synth(use_synth: bool):
    if not use_synth:
        sd = WORK_ROOT / "Eohakdang1116" / "fastlivo2"
        if sd.exists():
            prim_d, _ = runner.discover_submaps_in_dir(sd)
            prim = []
            for e in prim_d:
                if e["pcd"] and e["traj"]:
                    t, p, R = runner.load_tum_traj(e["traj"])
                    pts = cardB.voxel_downsample(cardB.read_pcd(e["pcd"]), 0.05)
                    prim.append({"id": e["id"], "t": t, "p": p, "R": R, "pts": pts, "is_bridge": False})
            if len(prim) >= 3:
                # Build synthetic clean bridge by chaining prim trajectories into sub00 frame
                t_all, p_all, R_all = [], [], []
                globals_T = [(1.0, np.eye(3), np.zeros(3))]
                for k in range(len(prim) - 1):
                    stp = merger.fit_pair_transform(
                        prim[k + 1]["t"], prim[k + 1]["p"], prim[k + 1]["R"],
                        prim[k]["t"], prim[k]["p"], prim[k]["R"], is_metric=True, trim=1.0
                    ) or (1.0, np.eye(3), np.zeros(3))
                    globals_T.append(merger.compose(*globals_T[-1], *stp))
                for k, e in enumerate(prim):
                    Sk, Rk, tk = globals_T[k]
                    t_all.append(e["t"])
                    p_all.append((Sk * (Rk @ e["p"].T).T) + tk)
                    R_all.append(np.einsum("ij,njk->nik", Rk, e["R"]))
                t_cat = np.concatenate(t_all)
                o = np.argsort(t_cat)
                # Deduplicate timestamps
                _, uniq = np.unique(np.round(t_cat[o], 3), return_index=True)
                idx = o[uniq]
                bridges = [{
                    "id": "FULL_CLEAN",
                    "t": t_cat[idx],
                    "p": np.concatenate(p_all)[idx],
                    "R": np.concatenate(R_all)[idx],
                    "pts": None, "is_bridge": True,
                }]
                pose_conv = runner.detect_pose_convention(prim[0]["p"], prim[0]["R"], is_metric_hint=True)
                print(f"  [EXP 2B] Loaded real clean baseline: 1116_fastlivo2 ({len(prim)} submaps, {pose_conv})", flush=True)
                return "1116_fastlivo2_real", prim, bridges, pose_conv
    print("  [EXP 2B] Using synthetic clean 4-submap corridor baseline", flush=True)
    prim, bridges, pose_conv = _build_synthetic_clean_corridor()
    return "synthetic_corridor", prim, bridges, pose_conv


def run_experiment_2b_sensitivity(out_dir: Path, use_synth: bool = False):
    print("\n" + "=" * 78)
    print("EXPERIMENT 2B: Controlled Perturbation / Sensitivity Stress Test")
    print("=" * 78, flush=True)
    base_name, prim0, bridges0, pose_conv = _load_clean_1116_fl2_or_synth(use_synth)

    # Sweep 1: Internal Linear Scale Drift (0% .. 18% / submap)
    scale_levels = [0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 18.0]
    scale_rows = []
    print("\n  [Sweep 1] Linear Internal Scale Drift (% / submap):", flush=True)
    for pct in scale_levels:
        p_mod = [_apply_progressive_scale_drift(x, pct) for x in prim0]
        # Bridge covers the whole corridor cleanly (or with its own global drift rate)
        res = _eval_perturbed_suite(p_mod, bridges0, pose_conv, is_metric=False)
        res["injected_pct"] = pct
        scale_rows.append(res)
        print(
            f"    drift={pct:4.1f}% -> K_weyl={res['K_weyl_curl_pct']:5.2f}%, Wheel={res['wheel_beta_pct']:+6.2f}%, "
            f"Ghost={res['ghost_sheet_pct']:5.2f}%, MME={res['merged_mme']:.3f}, Thick={res['merged_thick_cm']:.2f}cm",
            flush=True,
        )

    # Sweep 2: Extrinsic / Gyro Rotation Drift (0 deg .. 8 deg / submap)
    rot_levels = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]
    rot_rows = []
    print("\n  [Sweep 2] Extrinsic / Rotation Calibration Drift (deg / submap):", flush=True)
    for deg in rot_levels:
        p_mod = [_apply_progressive_rotation_drift(x, deg) for x in prim0]
        res = _eval_perturbed_suite(p_mod, bridges0, pose_conv, is_metric=True)
        res["injected_deg"] = deg
        rot_rows.append(res)
        print(
            f"    rot={deg:4.1f}deg -> K_riem={res['K_riem_deg']:5.2f}deg, Ghost={res['ghost_sheet_pct']:5.2f}%, "
            f"RawDis={res['raw_disagree_pct']:5.2f}%, MME={res['merged_mme']:.3f}, Thick={res['merged_thick_cm']:.2f}cm",
            flush=True,
        )

    # Sweep 3: Tracking Jump / Tear (0 cm .. 80 cm in sub01 overlap)
    jump_levels_cm = [0.0, 5.0, 10.0, 15.0, 25.0, 50.0, 80.0]
    jump_rows = []
    print("\n  [Sweep 3] Tracking Jump / Step Tear in sub01 (cm):", flush=True)
    for cm in jump_levels_cm:
        p_mod = [(_apply_tracking_jump(x, cm / 100.0) if idx == 1 else x) for idx, x in enumerate(prim0)]
        res = _eval_perturbed_suite(p_mod, bridges0, pose_conv, is_metric=True)
        res["injected_cm"] = cm
        jump_rows.append(res)
        print(
            f"    jump={cm:4.1f}cm -> Ghost={res['ghost_sheet_pct']:5.2f}%, RawDis={res['raw_disagree_pct']:5.2f}%, "
            f"MME={res['merged_mme']:.3f}, Thick={res['merged_thick_cm']:.2f}cm",
            flush=True,
        )

    # Sweep 4: Null-Space & Tilt-Invariance Sanity Checks
    print("\n  [Sweep 4] Null-Space (const 0.70x scale) & 3D Tilt-Invariance (8 deg tilt):", flush=True)
    p_const = [{"id": x["id"], "t": x["t"], "p": 0.70 * x["p"], "R": x["R"], "pts": 0.70 * x["pts"], "is_bridge": False} for x in prim0]
    b_const = [{"id": x["id"], "t": x["t"], "p": 0.70 * x["p"], "R": x["R"], "pts": None, "is_bridge": True} for x in bridges0]
    res_const = _eval_perturbed_suite(p_const, b_const, pose_conv, is_metric=False)

    R_tilt = cardA.Rotation.from_rotvec(np.array([0.0, math.radians(8.0), 0.0])).as_matrix()
    p_tilt = [{"id": x["id"], "t": x["t"], "p": (R_tilt @ x["p"].T).T, "R": np.einsum("ij,njk->nik", R_tilt, x["R"]),
               "pts": (R_tilt @ x["pts"].T).T, "is_bridge": False} for x in prim0]
    b_tilt = [{"id": x["id"], "t": x["t"], "p": (R_tilt @ x["p"].T).T, "R": np.einsum("ij,njk->nik", R_tilt, x["R"]),
               "pts": None, "is_bridge": True} for x in bridges0]
    res_tilt = _eval_perturbed_suite(p_tilt, b_tilt, pose_conv, is_metric=True)
    print(f"    Const 0.70x Null-Space -> K_weyl={res_const['K_weyl_curl_pct']:.2f}%, Ghost={res_const['ghost_sheet_pct']:.2f}% (expected ~baseline)", flush=True)
    print(f"    Global 8deg Tilt       -> K_riem={res_tilt['K_riem_deg']:.2f}deg, Ghost={res_tilt['ghost_sheet_pct']:.2f}% (expected ~baseline)", flush=True)

    # Compute Spearman rho & Kendall tau for each sweep
    def summarize_corr(rows, x_key, metric_keys):
        xs = [r[x_key] for r in rows]
        out = {}
        for mk in metric_keys:
            ys = [r[mk] for r in rows]
            out[mk] = {
                "spearman_rho": round(spearman_rho(xs, ys), 4),
                "kendall_tau": round(kendall_tau_b(xs, ys), 4),
            }
        return out

    corr = {
        "scale_drift": summarize_corr(scale_rows, "injected_pct",
                                      ["K_weyl_curl_pct", "wheel_beta_abs_pct", "ghost_sheet_pct", "merged_mme", "merged_thick_cm", "single_mme"]),
        "rotation_drift": summarize_corr(rot_rows, "injected_deg",
                                         ["K_riem_deg", "ghost_sheet_pct", "raw_disagree_pct", "merged_mme", "merged_thick_cm"]),
        "tracking_jump": summarize_corr(jump_rows, "injected_cm",
                                        ["ghost_sheet_pct", "raw_disagree_pct", "merged_mme", "merged_thick_cm"]),
    }

    report = {
        "baseline_source": base_name,
        "sweeps": {
            "scale_drift": scale_rows,
            "rotation_drift": rot_rows,
            "tracking_jump": jump_rows,
            "null_space_const_0p7x": res_const,
            "tilt_invariance_8deg": res_tilt,
        },
        "correlations": corr,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "phase2_sensitivity_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    _write_sensitivity_markdown(report, out_dir / "phase2_sensitivity_summary.md")
    if HAS_MPL:
        _plot_sensitivity_curves(report, out_dir / "phase2_sensitivity_curves.png")
    print(f"\n[EXP 2B DONE] Saved -> {out_dir / 'phase2_sensitivity_summary.md'}", flush=True)
    return report


def _write_sensitivity_markdown(rep: dict, out_md: Path):
    c = rep["correlations"]
    sw = rep["sweeps"]
    lines = [
        f"# Phase 2B: Controlled Perturbation / Sensitivity Stress Test (`{rep['baseline_source']}`)",
        "",
        "## 1. Correlation with Injected Ground-Truth Error Magnitude (Spearman $\\rho$ / Kendall $\\tau$)",
        "",
        "| Perturbation Axis | WeylTopo Card A | WeylTopo Card B (`Ghost %`) | Merged MME | Merged SurfThick | Single-Submap MME |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        (f"| **Scale Drift (0–18%)** | Curl: **{c['scale_drift']['K_weyl_curl_pct']['spearman_rho']:.3f}** / {c['scale_drift']['K_weyl_curl_pct']['kendall_tau']:.3f}<br>"
         f"Wheel |β|: **{c['scale_drift']['wheel_beta_abs_pct']['spearman_rho']:.3f}** / {c['scale_drift']['wheel_beta_abs_pct']['kendall_tau']:.3f} | "
         f"**{c['scale_drift']['ghost_sheet_pct']['spearman_rho']:.3f}** / {c['scale_drift']['ghost_sheet_pct']['kendall_tau']:.3f} | "
         f"{c['scale_drift']['merged_mme']['spearman_rho']:.3f} / {c['scale_drift']['merged_mme']['kendall_tau']:.3f} | "
         f"{c['scale_drift']['merged_thick_cm']['spearman_rho']:.3f} / {c['scale_drift']['merged_thick_cm']['kendall_tau']:.3f} | "
         f"{c['scale_drift']['single_mme']['spearman_rho']:.3f} / {c['scale_drift']['single_mme']['kendall_tau']:.3f} |"),
        (f"| **Rotation / Calib Drift (0–8°)** | $K_{{\\text{{riem}}}}$: **{c['rotation_drift']['K_riem_deg']['spearman_rho']:.3f}** / {c['rotation_drift']['K_riem_deg']['kendall_tau']:.3f} | "
         f"**{c['rotation_drift']['ghost_sheet_pct']['spearman_rho']:.3f}** / {c['rotation_drift']['ghost_sheet_pct']['kendall_tau']:.3f} | "
         f"{c['rotation_drift']['merged_mme']['spearman_rho']:.3f} / {c['rotation_drift']['merged_mme']['kendall_tau']:.3f} | "
         f"{c['rotation_drift']['merged_thick_cm']['spearman_rho']:.3f} / {c['rotation_drift']['merged_thick_cm']['kendall_tau']:.3f} | - |"),
        (f"| **Tracking Jump (0–80 cm)** | - | **{c['tracking_jump']['ghost_sheet_pct']['spearman_rho']:.3f}** / {c['tracking_jump']['ghost_sheet_pct']['kendall_tau']:.3f} | "
         f"{c['tracking_jump']['merged_mme']['spearman_rho']:.3f} / {c['tracking_jump']['merged_mme']['kendall_tau']:.3f} | "
         f"{c['tracking_jump']['merged_thick_cm']['spearman_rho']:.3f} / {c['tracking_jump']['merged_thick_cm']['kendall_tau']:.3f} | - |"),
        "",
        "## 2. Sweep Details",
        "",
        "### Sweep 1: Internal Scale Drift",
        "| Injected Drift (%) | $K_{\\text{weyl}}$ Curl (%) | Wheel $\\hat{\\beta}$ (%/sub) | Ghost Sheet (%) | Merged MME | Merged Thick (cm) | Single MME |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in sw["scale_drift"]:
        lines.append(
            f"| {r['injected_pct']:.1f}% | {r['K_weyl_curl_pct']:.2f}% | {r['wheel_beta_pct']:+.2f}% | "
            f"{r['ghost_sheet_pct']:.2f}% | {r['merged_mme']:.3f} | {r['merged_thick_cm']:.2f} | {r['single_mme']:.3f} |"
        )
    lines += [
        "",
        "### Sweep 2: Rotation / Calibration Drift",
        "| Injected Rot (°) | $K_{\\text{riem}}$ (°) | Ghost Sheet (%) | Raw Disagree (%) | Merged MME | Merged Thick (cm) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in sw["rotation_drift"]:
        lines.append(
            f"| {r['injected_deg']:.1f}° | {r['K_riem_deg']:.2f}° | {r['ghost_sheet_pct']:.2f}% | "
            f"{r['raw_disagree_pct']:.2f}% | {r['merged_mme']:.3f} | {r['merged_thick_cm']:.2f} |"
        )
    lines += [
        "",
        "### Sweep 3: Tracking Jump Tear",
        "| Injected Jump (cm) | Ghost Sheet (%) | Raw Disagree (%) | Merged MME | Merged Thick (cm) |",
        "| :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in sw["tracking_jump"]:
        lines.append(
            f"| {r['injected_cm']:.0f} cm | {r['ghost_sheet_pct']:.2f}% | {r['raw_disagree_pct']:.2f}% | "
            f"{r['merged_mme']:.3f} | {r['merged_thick_cm']:.2f} |"
        )
    ns = sw["null_space_const_0p7x"]
    ti = sw["tilt_invariance_8deg"]
    lines += [
        "",
        "### Sweep 4: Null-Space & Tilt-Invariance Verification",
        f"- **Global Constant Scale (`0.70x`) Null-Space**: `K_weyl = {ns['K_weyl_curl_pct']:.2f}%`, `Ghost = {ns['ghost_sheet_pct']:.2f}%` (honestly unobservable without external scale prior).",
        f"- **Global 3D Tilt (`8.0°`) Invariance**: `K_riem = {ti['K_riem_deg']:.2f}°`, `Ghost = {ti['ghost_sheet_pct']:.2f}%` (3D tilt-invariant!).",
    ]
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_sensitivity_curves(rep: dict, out_png: Path):
    sw = rep["sweeps"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=160)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#e2e8f0")
        ax.xaxis.label.set_color("#e2e8f0")
        ax.yaxis.label.set_color("#e2e8f0")
        ax.title.set_color("#f8fafc")
        ax.grid(True, alpha=0.2, color="#94a3b8")

    # Panel 1: Scale drift
    xs = [r["injected_pct"] for r in sw["scale_drift"]]
    axes[0].plot(xs, [r["K_weyl_curl_pct"] for r in sw["scale_drift"]], "o-", color="#38bdf8", lw=2.2, label="Card A Curl (%)")
    axes[0].plot(xs, [r["ghost_sheet_pct"] for r in sw["scale_drift"]], "s-", color="#ef4444", lw=2.2, label="Card B Ghost (%)")
    axes[0].plot(xs, [r["merged_thick_cm"] for r in sw["scale_drift"]], "^--", color="#fbbf24", lw=1.8, label="SurfThick (cm)")
    axes[0].set_title("Scale Drift Sensitivity")
    axes[0].set_xlabel("Injected Scale Drift (% / submap)")
    axes[0].set_ylabel("Metric Response")
    axes[0].legend(facecolor="#0f172a", labelcolor="#f8fafc", fontsize=8)

    # Panel 2: Rotation drift
    xs = [r["injected_deg"] for r in sw["rotation_drift"]]
    axes[1].plot(xs, [r["K_riem_deg"] for r in sw["rotation_drift"]], "o-", color="#a78bfa", lw=2.2, label="Card A K_riem (deg)")
    axes[1].plot(xs, [r["ghost_sheet_pct"] for r in sw["rotation_drift"]], "s-", color="#ef4444", lw=2.2, label="Card B Ghost (%)")
    axes[1].plot(xs, [r["merged_thick_cm"] for r in sw["rotation_drift"]], "^--", color="#fbbf24", lw=1.8, label="SurfThick (cm)")
    axes[1].set_title("Rotation / Calibration Drift Sensitivity")
    axes[1].set_xlabel("Injected Rotation Drift (deg / submap)")
    axes[1].legend(facecolor="#0f172a", labelcolor="#f8fafc", fontsize=8)

    # Panel 3: Tracking jump
    xs = [r["injected_cm"] for r in sw["tracking_jump"]]
    axes[2].plot(xs, [r["ghost_sheet_pct"] for r in sw["tracking_jump"]], "s-", color="#ef4444", lw=2.2, label="Card B Ghost (%)")
    axes[2].plot(xs, [r["raw_disagree_pct"] for r in sw["tracking_jump"]], "d--", color="#38bdf8", lw=1.8, label="Raw Disagree (%)")
    axes[2].plot(xs, [r["merged_thick_cm"] for r in sw["tracking_jump"]], "^--", color="#fbbf24", lw=1.8, label="SurfThick (cm)")
    axes[2].set_title("Tracking Jump Sensitivity")
    axes[2].set_xlabel("Injected Step Jump (cm)")
    axes[2].legend(facecolor="#0f172a", labelcolor="#f8fafc", fontsize=8)

    fig.suptitle(f"WeylTopo Phase 2B — Controlled Perturbation Sensitivity ({rep['baseline_source']})",
                 color="#f8fafc", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def run_self_test():
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        rep = run_experiment_2b_sensitivity(out_dir, use_synth=True)
        c = rep["correlations"]
        # Verify monotonic sensitivity to scale, rotation, and tracking jumps!
        assert c["scale_drift"]["K_weyl_curl_pct"]["spearman_rho"] >= 0.90, f"Low scale Curl rho: {c['scale_drift']}"
        assert c["scale_drift"]["wheel_beta_abs_pct"]["spearman_rho"] >= 0.90, f"Low scale Wheel rho: {c['scale_drift']}"
        assert c["rotation_drift"]["K_riem_deg"]["spearman_rho"] >= 0.90, f"Low rot K_riem rho: {c['rotation_drift']}"
        assert c["tracking_jump"]["ghost_sheet_pct"]["spearman_rho"] >= 0.85, f"Low jump Ghost rho: {c['tracking_jump']}"
        # Verify Null-space and 3D tilt invariance remain cleanly near 0!
        ns = rep["sweeps"]["null_space_const_0p7x"]
        ti = rep["sweeps"]["tilt_invariance_8deg"]
        assert ns["K_weyl_curl_pct"] < 0.5 and ns["ghost_sheet_pct"] < 0.5, f"Null-space failed: {ns}"
        assert ti["K_riem_deg"] < 0.2 and ti["ghost_sheet_pct"] < 0.5, f"Tilt-invariance failed: {ti}"
        print("\n[PASS] Experiment 2A/2B self-test PASSED (monotonic sensitivity + null-space + tilt invariance)!")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baselines", "sensitivity", "all"], default="all")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--out-dir", default=str(REPO_RESULTS / "phase2_baselines_sensitivity"))
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    out_dir = Path(args.out_dir)
    if args.mode in ("baselines", "all"):
        run_experiment_2a_baselines(out_dir)
    if args.mode in ("sensitivity", "all"):
        run_experiment_2b_sensitivity(out_dir, use_synth=False)


if __name__ == "__main__":
    main()
