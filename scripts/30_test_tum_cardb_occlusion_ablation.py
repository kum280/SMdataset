#!/usr/bin/env python3
"""30_test_tum_cardb_occlusion_ablation.py
Hypothesis-driven ablation on ALL 44 external GT runs (20 EuRoC + 24 TUM) in /home/jiji/Desktop/external_gt_bench:

Tests whether Z-Buffer Occlusion-Aware Visibility Filtering (Card B-Vis) eliminates close-range
desk/monitor/chair occlusion false positives in TUM RGB-D WITHOUT hurting EuRoC MAV!

Physical principle (100% Zero-GT, Zero-Fusion):
  In standard Card B, a point p in submap A is checked against submap B whenever p falls inside
  B's camera frustum (ignoring occlusion). On close-range cluttered desks (TUM), surfaces hidden
  behind monitors/chairs/desks from B's viewpoint get falsely counted as Ghost Sheets!
  With a lightweight coarse Z-buffer (48x36 angular bins per camera pose of B built from B's own points):
    - If z_p > z_B_front(u,v) + margin: p is OCCLUDED behind a foreground object in B -> NOT a ghost!
    - If z_p <= z_B_front(u,v) + margin: p is UNOCCLUDED (visible or ray-penetrated!) -> TRUE disagreement!
"""
import importlib.util
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

SCRIPTS_DIR = Path("/home/jiji/SMdataset/scripts")
BENCH_ROOT = Path("/home/jiji/Desktop/external_gt_bench")
OUT_DIR = Path("/home/jiji/SMdataset/results/phase4_tum_cardb_ablation")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cardB = _load("cardB", SCRIPTS_DIR / "10_topology_of_disagreement.py")
weyl = _load("weyl", SCRIPTS_DIR / "09_weyl_hodge_scale_eval.py")
runner = _load("runner", SCRIPTS_DIR / "run_card_ab_linux.py")
p2base = _load("p2base", SCRIPTS_DIR / "14_phase2_baselines_and_sensitivity.py")
e15 = _load("e15", SCRIPTS_DIR / "15_phase2_external_gt_eval.py")


def occlusion_aware_visibility_mask(
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    cam_pos_b: np.ndarray,
    cam_rot_b: np.ndarray,
    z_med: float,
    fov_h_deg: float = 75.0,
    fov_v_deg: float = 60.0,
    max_poses: int = 32,
    pose_convention: str = "pinhole",
    grid_w: int = 48,
    grid_h: int = 36,
) -> tuple:
    """For every point p in pts_a, check against submap B's camera poses + coarse Z-buffer of pts_b:
      - unoccluded_vis[i]: True if at least one pose of B sees p inside frustum AND NOT behind a closer B surface
      - ray_violated[i]  : True if at least one pose of B sees a B surface strictly BEHIND p (free-space violation!)
    100% scale-covariant via z_med!
    """
    n_a = len(pts_a)
    unocc = np.zeros(n_a, dtype=bool)
    violated = np.zeros(n_a, dtype=bool)
    if n_a == 0 or len(pts_b) == 0 or len(cam_pos_b) == 0:
        return unocc, violated

    min_r = 0.08 * z_med
    max_r = 3.5 * z_med
    occ_tol = 0.08 * z_med     # point behind B surface by > 8% z_med is occluded
    viol_tol = 0.06 * z_med    # point in front of B surface by > 6% z_med violates free-space!

    step = max(1, len(cam_pos_b) // max_poses)
    pos_sub = cam_pos_b[::step]
    rot_sub = cam_rot_b[::step]
    if pose_convention == "ros_body":
        rot_sub = np.einsum("nij,jk->nik", rot_sub, cardB.R_ROS_BODY_TO_PINHOLE)

    # Subsample pts_b mildly for fast Z-buffer construction
    pb_sub = pts_b if len(pts_b) <= 25000 else pts_b[np.linspace(0, len(pts_b) - 1, 25000, dtype=int)]

    tan_h = math.tan(math.radians(0.5 * fov_h_deg))
    tan_v = math.tan(math.radians(0.5 * fov_v_deg))

    for pc, Rc in zip(pos_sub, rot_sub):
        # 1) Build coarse Z-buffer (min depth AND 80%-far depth) from pts_b at pose (pc, Rc)
        dp_b = pb_sub - pc
        r2_b = np.sum(dp_b * dp_b, axis=1)
        mb = (r2_b >= min_r * min_r) & (r2_b <= max_r * max_r)
        if not np.any(mb):
            continue
        pc_b = dp_b[mb] @ Rc
        zb = pc_b[:, 2]
        in_b = (zb > min_r) & (zb < max_r) & (np.abs(pc_b[:, 0]) <= tan_h * zb) & (np.abs(pc_b[:, 1]) <= tan_v * zb)
        if not np.any(in_b):
            continue
        pc_b = pc_b[in_b]; zb = zb[in_b]
        ub = np.clip(((pc_b[:, 0] / (tan_h * zb) + 1.0) * 0.5 * grid_w).astype(np.int32), 0, grid_w - 1)
        vb = np.clip(((pc_b[:, 1] / (tan_v * zb) + 1.0) * 0.5 * grid_h).astype(np.int32), 0, grid_h - 1)

        z_min_buf = np.full((grid_h, grid_w), np.inf, dtype=np.float64)
        z_max_buf = np.zeros((grid_h, grid_w), dtype=np.float64)
        np.minimum.at(z_min_buf, (vb, ub), zb)
        np.maximum.at(z_max_buf, (vb, ub), zb)

        # 2) Project pts_a into this same camera frustum
        dp_a = pts_a - pc
        r2_a = np.sum(dp_a * dp_a, axis=1)
        ma = (r2_a >= min_r * min_r) & (r2_a <= max_r * max_r)
        if not np.any(ma):
            continue
        idx_ma = np.flatnonzero(ma)
        pc_a = dp_a[idx_ma] @ Rc
        za = pc_a[:, 2]
        in_a = (za > min_r) & (za < max_r) & (np.abs(pc_a[:, 0]) <= tan_h * za) & (np.abs(pc_a[:, 1]) <= tan_v * za)
        if not np.any(in_a):
            continue
        idx_a = idx_ma[in_a]
        pc_a = pc_a[in_a]; za = za[in_a]
        ua = np.clip(((pc_a[:, 0] / (tan_h * za) + 1.0) * 0.5 * grid_w).astype(np.int32), 0, grid_w - 1)
        va = np.clip(((pc_a[:, 1] / (tan_v * za) + 1.0) * 0.5 * grid_h).astype(np.int32), 0, grid_h - 1)

        zf = z_min_buf[va, ua]
        zb_far = z_max_buf[va, ua]
        has_b = np.isfinite(zf)
        # Unoccluded: either B observed nothing blocking it OR za <= zf + occ_tol (not behind closer B surface!)
        is_unocc = has_b & (za <= zf + occ_tol)
        # Free-space ray violation: B strictly observed a surface BEHIND za along the same ray!
        is_viol = has_b & (za < zb_far - viol_tol)

        unocc[idx_a[is_unocc]] = True
        violated[idx_a[is_viol]] = True

    return unocc, violated


def eval_pair_ablation(sub_a, sub_b, is_metric: bool, pose_conv: str):
    """Align sub_b -> sub_a using common timestamps and compute Standard vs Occlusion-Aware Card B metrics."""
    ta, tb = sub_a["t"], sub_b["t"]
    t0 = max(float(ta[0]), float(tb[0])) + 0.5
    t1 = min(float(ta[-1]), float(tb[-1])) - 0.5
    if t1 - t0 < 2.0:
        return None
    tq = np.linspace(t0, t1, max(20, int((t1 - t0) * 5)))
    pa_q, Ra_q = weyl.interpolate_traj(ta, sub_a["p"], sub_a["R"], tq)
    pb_q, Rb_q = weyl.interpolate_traj(tb, sub_b["p"], sub_b["R"], tq)
    s_ab, R_ab, t_ab, _ = weyl.fit_sim3_6dof_closed(pb_q, Rb_q, pa_q, Ra_q)
    if is_metric:
        s_ab = 1.0
        t_ab = np.mean(pa_q - (R_ab @ pb_q.T).T, axis=0)
    pts_a = sub_a["pts"]
    pts_b = (s_ab * (R_ab @ sub_b["pts"].T).T) + t_ab
    pos_a, rot_a = sub_a["p"], sub_a["R"]
    pos_b = (s_ab * (R_ab @ sub_b["p"].T).T) + t_ab
    rot_b = np.einsum("ij,njk->nik", R_ab, sub_b["R"])

    # Downsample to scale-covariant voxel size ~ 0.02 * z_med
    z_med = cardB.estimate_median_scene_depth(pts_a, pos_a)
    vox = max(0.015 * z_med, 1e-4)
    pa = cardB.voxel_downsample(pts_a, vox)
    pb = cardB.voxel_downsample(pts_b, vox)
    if len(pa) > 35000:
        pa = pa[np.linspace(0, len(pa) - 1, 35000, dtype=int)]
    if len(pb) > 35000:
        pb = pb[np.linspace(0, len(pb) - 1, 35000, dtype=int)]

    # 1) Occlusion-aware visibility BOTH ways (A seen by B, B seen by A)
    unocc_ab, viol_ab = occlusion_aware_visibility_mask(pa, pb, pos_b, rot_b, z_med, pose_convention=pose_conv)
    unocc_ba, viol_ba = occlusion_aware_visibility_mask(pb, pa, pos_a, rot_a, z_med, pose_convention=pose_conv)

    # Nearest-neighbor distances
    da_b, _ = cKDTree(pb).query(pa, workers=-1)
    db_a, _ = cKDTree(pa).query(pb, workers=-1)

    tau = 0.055 * z_med
    sr = z_med / 4.0
    eps_c = 0.075 * z_med

    # --- Metric 1: Occlusion-Aware Unoccluded Disagreement % (all non-occluded pts with d > tau) ---
    n_vis_a, n_vis_b = int(unocc_ab.sum()), int(unocc_ba.sum())
    if n_vis_a + n_vis_b < 200:
        return None
    dis_a = unocc_ab & (da_b > tau)
    dis_b = unocc_ba & (db_a > tau)
    vis_dis_pct = 100.0 * (dis_a.sum() + dis_b.sum()) / (n_vis_a + n_vis_b)

    # --- Metric 2: Free-Space Ray-Violation % (strictly penetrated by opposite submap's rays AND d > tau!) ---
    rv_a = viol_ab & (da_b > tau)
    rv_b = viol_ba & (db_a > tau)
    ray_viol_pct = 100.0 * (rv_a.sum() + rv_b.sum()) / (n_vis_a + n_vis_b)

    # --- Metric 3: Occlusion-Aware Ghost Sheet % (same PCA shape classifier, but ONLY on unoccluded disagreements!) ---
    # --- Metric 4: Occlusion-Aware Structural % (Ghost Sheets + large non-planar clusters, excl. small dynamic/noise) ---
    D_vis = np.concatenate([pa[dis_a], pb[dis_b]], axis=0)
    ghost_vis_pts = 0
    struct_vis_pts = 0
    if len(D_vis) >= 25:
        comps, _ = cardB.cluster_3d_h0_components(D_vis, eps=eps_c, min_pts=12)
        for cpts in comps:
            info = cardB.classify_disagreement_component(cpts, scale_ref=sr)
            if info["label"] == "ghost_sheet":
                ghost_vis_pts += len(cpts)
                struct_vis_pts += len(cpts)
            elif len(cpts) >= 40 and info["area_m2"] >= 0.8 * (sr ** 2):
                # Large coherent 3D structure (e.g. shifted desk/monitor/furniture cluster in TUM!)
                struct_vis_pts += len(cpts)
    ghost_vis_pct = 100.0 * ghost_vis_pts / (n_vis_a + n_vis_b)
    struct_vis_pct = 100.0 * struct_vis_pts / (n_vis_a + n_vis_b)

    # --- Metric 5: Multi-threshold Occlusion-Aware Ray-Violation AUC (tau in [0.03, 0.05, 0.08, 0.12] * z_med) ---
    taus = [0.035 * z_med, 0.055 * z_med, 0.085 * z_med, 0.12 * z_med]
    vis_auc = float(np.mean([
        100.0 * ((unocc_ab & (da_b > t)).sum() + (unocc_ba & (db_a > t)).sum()) / (n_vis_a + n_vis_b)
        for t in taus
    ]))
    rv_auc = float(np.mean([
        100.0 * ((viol_ab & (da_b > t)).sum() + (viol_ba & (db_a > t)).sum()) / (n_vis_a + n_vis_b)
        for t in taus
    ]))

    # --- Metric 6: Normalized Median Unoccluded Surface Error (% of z_med) ---
    d_unocc = np.concatenate([da_b[unocc_ab], db_a[unocc_ba]])
    p75_err_pct = 100.0 * float(np.percentile(d_unocc, 75)) / z_med
    p90_err_pct = 100.0 * float(np.percentile(d_unocc, 90)) / z_med

    return {
        "vis_dis_pct": vis_dis_pct,
        "ray_viol_pct": ray_viol_pct,
        "ghost_vis_pct": ghost_vis_pct,
        "struct_vis_pct": struct_vis_pct,
        "vis_auc": vis_auc,
        "rv_auc": rv_auc,
        "p75_err_pct": p75_err_pct,
        "p90_err_pct": p90_err_pct,
        "z_med": z_med,
    }


def within_seq_pairwise_acc(rows, key, min_gap_m=0.0):
    by_seq = {}
    for r in rows:
        by_seq.setdefault(r["sequence"], []).append(r)
    ok = tot = 0
    for seq, srows in by_seq.items():
        for i in range(len(srows)):
            for j in range(i + 1, len(srows)):
                a, b = srows[i], srows[j]
                if abs(a["gt_ate_m"] - b["gt_ate_m"]) < min_gap_m:
                    continue
                if (a["gt_ate_m"] < b["gt_ate_m"]) == (a[key] < b[key]):
                    ok += 1
                tot += 1
    return (100.0 * ok / tot, ok, tot) if tot else (0.0, 0, 0)


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load existing Legacy 44-run GT + WeylTopo report for exact apples-to-apples comparison on the SAME submaps!
    leg_rep_candidates = list(Path("/home/jiji/SMdataset/results").glob("**/phase2_external_gt_report.json"))
    print("Found reports:", [str(p) for p in leg_rep_candidates])
    leg_rep_p = Path("/home/jiji/SMdataset/results/phase2_external_gt/phase2_external_gt_report.json")
    if not leg_rep_p.exists():
        # Fallback to any non-m3 non-m4 report
        for p in leg_rep_candidates:
            if "m3" not in str(p) and "m4" not in str(p):
                leg_rep_p = p; break
    leg_raw = json.loads(leg_rep_p.read_text(encoding="utf-8"))
    leg_map = {(r["sequence"], r["slam"]): r for r in leg_raw["runs"]}
    print(f"Loaded baseline Legacy 44-run report: {leg_rep_p} ({len(leg_map)} runs)", flush=True)

    out_rows = []
    for (seq, slam), base_r in sorted(leg_map.items()):
        sdir = BENCH_ROOT / seq / slam
        if not sdir.exists():
            continue
        is_met = bool(base_r["is_metric"])
        prim_dirs, _ = runner.discover_submaps_in_dir(sdir)
        prim = []
        for item in prim_dirs:
            tr, pc = Path(item["traj"]), Path(item["pcd"])
            t, p, R = runner.load_tum_traj(tr)
            pts = cardB.read_pcd(pc)
            prim.append({"id": item["id"], "t": t, "p": p, "R": R, "pts": pts})
        if len(prim) < 2:
            continue
        pose_conv = base_r["pose_convention"]

        pair_metrics = []
        for k in range(len(prim) - 1):
            pm = eval_pair_ablation(prim[k], prim[k + 1], is_metric=is_met, pose_conv=pose_conv)
            if pm is not None:
                pair_metrics.append(pm)
        if not pair_metrics:
            continue

        agg = {k: float(np.mean([m[k] for m in pair_metrics])) for k in pair_metrics[0].keys()}
        w = base_r["weyltopo"]
        g = base_r["gt"]
        # Composite variants combining Card A + new Card B-Vis!
        cardA_score = w["K_weyl_curl_pct"] + 1.5 * w["K_riem_deg"] + 0.5 * w["sim3_defect_pct"]
        row = {
            "dataset": base_r["dataset"],
            "sequence": seq,
            "slam": slam,
            "gt_ate_m": g["ate_sim3_rmse_m"],
            "gt_rel_ate_pct": g["ate_sim3_rel_pct"],
            "gt_scale_pct": g["gt_scale_drift_pct"],
            # Existing baseline metrics
            "orig_ghost_pct": w["ghost_sheet_pct"],
            "orig_filt_auc": w["ghost_filtration_auc_pct"],
            "orig_composite": w["composite_pct"],
            "cardA_curl": w["K_weyl_curl_pct"],
            "cardA_kriem": w["K_riem_deg"],
            "cardA_sim3def": w["sim3_defect_pct"],
            # New Occlusion-Aware Card B-Vis metrics
            **agg,
            "comp_A_plus_vis_auc": cardA_score + agg["vis_auc"],
            "comp_A_plus_rv_auc": cardA_score + agg["rv_auc"],
            "comp_A_plus_struct_vis": cardA_score + agg["struct_vis_pct"],
            "comp_A_plus_p75": cardA_score + agg["p75_err_pct"],
        }
        out_rows.append(row)
        print(
            f"  [{seq:22s} / {slam:11s}] ATE={g['ate_sim3_rmse_m']*100:5.1f}cm | "
            f"OrigGhost={w['ghost_sheet_pct']:5.2f}% -> GhostVis={agg['ghost_vis_pct']:5.2f}% "
            f"StructVis={agg['struct_vis_pct']:5.2f}% VisAUC={agg['vis_auc']:5.2f}% RayViol={agg['rv_auc']:5.2f}% p75={agg['p75_err_pct']:4.2f}%",
            flush=True,
        )

    (OUT_DIR / "tum_cardb_occlusion_ablation.json").write_text(json.dumps(out_rows, indent=2), encoding="utf-8")

    # Summary Table across ALL 44 / EuRoC 20 / TUM 24!
    metrics = [
        ("orig_ghost_pct", "Baseline: Card B Ghost %"),
        ("orig_filt_auc", "Baseline: Card B FiltAUC %"),
        ("orig_composite", "Baseline: Composite (A+B)"),
        ("ghost_vis_pct", "NEW: Occlusion-Aware Ghost %"),
        ("struct_vis_pct", "NEW: Occl-Aware Structural % (Planar+3D)"),
        ("vis_auc", "NEW: Occl-Aware VisDis AUC %"),
        ("rv_auc", "NEW: Free-Space Ray-Violation AUC %"),
        ("p75_err_pct", "NEW: Occl-Aware p75 Surface Err (%z)"),
        ("comp_A_plus_vis_auc", "NEW: Composite (A + VisAUC)"),
        ("comp_A_plus_rv_auc", "NEW: Composite (A + RayViolAUC)"),
        ("comp_A_plus_struct_vis", "NEW: Composite (A + StructVis)"),
        ("comp_A_plus_p75", "NEW: Composite (A + p75Err)"),
    ]

    md = ["# Phase 4 Ablation: Occlusion-Aware Card B-Vis (44 External GT Runs: 20 EuRoC + 24 TUM)", ""]
    for gname, flt in [("ALL 44 Runs", lambda r: True), ("EuRoC MAV (20 Runs)", lambda r: r["sequence"].startswith("euroc")), ("TUM RGB-D (24 Runs)", lambda r: r["sequence"].startswith("tum"))]:
        sub = [r for r in out_rows if flt(r)]
        rel = np.array([r["gt_rel_ate_pct"] for r in sub])
        ate = np.array([r["gt_ate_m"] for r in sub])
        sc = np.array([r["gt_scale_pct"] for r in sub])
        print(f"\n================ {gname} (n={len(sub)}) ================")
        md.append(f"## {gname} (n={len(sub)})")
        md.append("| Metric | $\\rho_{\\text{Rel-ATE}}$ ($p$) | $\\rho_{\\text{ATE}}$ ($p$) | $\\rho_{\\text{Scale}}$ ($p$) | Pair Acc (All) | Pair Acc (>=2cm) |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for k, label in metrics:
            v = np.array([r[k] for r in sub])
            r1, p1 = spearmanr(v, rel)
            r2, p2 = spearmanr(v, ate)
            r3, p3 = spearmanr(v, sc)
            pa_all, ok1, t1 = within_seq_pairwise_acc(sub, k, 0.0)
            pa_2cm, ok2, t2 = within_seq_pairwise_acc(sub, k, 0.02)
            print(f"  {label:40s} | Rel={r1:+.3f}({p1:.4f}) | ATE={r2:+.3f}({p2:.4f}) | Sc={r3:+.3f}({p3:.4f}) | All={pa_all:5.1f}% | >=2cm={pa_2cm:5.1f}%")
            md.append(f"| {label} | {r1:+.3f} (`{p1:.4f}`) | {r2:+.3f} (`{p2:.4f}`) | {r3:+.3f} (`{p3:.4f}`) | {pa_all:.1f}% ({ok1}/{t1}) | {pa_2cm:.1f}% ({ok2}/{t2}) |")
        md.append("")

    (OUT_DIR / "tum_cardb_occlusion_ablation.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved ablation report in {time.time()-t0:.1f}s -> {OUT_DIR / 'tum_cardb_occlusion_ablation.md'}", flush=True)


if __name__ == "__main__":
    main()
