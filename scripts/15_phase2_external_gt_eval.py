#!/usr/bin/env python3
"""15_phase2_external_gt_eval.py
Phase 2 Experiment 2C — True External Ground-Truth Validation for WeylTopo.

Evaluates WeylTopo (Card A + Card B) and standard GT-free baselines
(MME, MPV, Local PCA Surface Thickness, MOM Surface Variation) against
TRUE EXTERNAL GROUND TRUTH (EuRoC MAV Vicon/Leica, TUM RGB-D MoCap,
Hilti SLAM Challenge, ScaleMaster ICRA 2026) to eliminate circular
FAST-LIVO2 pseudo-GT criticism.

Outputs:
  - phase2_external_gt_report.json
  - phase2_external_gt_summary.md  (Per-run table + Global/Per-Seq Kendall tau & Spearman rho)
  - phase2_external_gt_correlation.png (True GT ATE vs WeylTopo / MME / SurfThick)

Usage:
  python3 scripts/15_phase2_external_gt_eval.py --self-test
  python3 scripts/15_phase2_external_gt_eval.py --manifest path/to/manifest.json
  python3 scripts/15_phase2_external_gt_eval.py --auto-root /home/jiji/Desktop/external_gt_bench
"""
import argparse
import csv
import importlib.util
import json
import math
from pathlib import Path
import numpy as np

_HERE = Path(__file__).resolve().parent
REPO_ROOT = _HERE.parent
REPO_RESULTS = REPO_ROOT / "results"

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cardA = _load("cardA", _HERE / "09_weyl_hodge_scale_eval.py")
cardB = _load("cardB", _HERE / "10_topology_of_disagreement.py")
runner = _load("runner", _HERE / "run_card_ab_linux.py")
merger = _load("merger", _HERE / "11_build_full_cardb_merged_pcds.py")
p2base = _load("p2base", _HERE / "14_phase2_baselines_and_sensitivity.py")


# =============================================================================
# 1. Universal Ground-Truth Trajectory Loader (TUM + EuRoC CSV)
# =============================================================================
def load_gt_trajectory(path: Path):
    """Load ground-truth trajectory (t_sec, xyz, R_3x3) from either:
      - TUM format: timestamp tx ty tz qx qy qz qw (space-delimited)
      - EuRoC CSV:  timestamp_ns, px, py, pz, qw, qx, qy, qz, ... (comma-delimited)
    """
    path = Path(path)
    if path.suffix.lower() == ".csv":
        ts, ps, qs = [], [], []
        header_is_ns = False
        header_is_us = False
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            reader = csv.reader(f)
            for row in reader:
                if not row:
                    continue
                if row[0].strip().startswith("#"):
                    hdr = ",".join(row).lower()
                    if "[ns]" in hdr or "nsec" in hdr or "nanosec" in hdr:
                        header_is_ns = True
                    elif "[us]" in hdr or "usec" in hdr:
                        header_is_us = True
                    continue
                try:
                    vals = [float(x.strip()) for x in row[:8]]
                except ValueError:
                    continue
                t_val = vals[0]
                if header_is_ns or t_val > 1e15:
                    t_val *= 1e-9
                elif header_is_us or t_val > 1e12:
                    t_val *= 1e-6
                ts.append(t_val)
                ps.append(vals[1:4])
                # EuRoC quaternion order is (qw, qx, qy, qz) -> convert to (qx, qy, qz, qw)
                qs.append([vals[5], vals[6], vals[7], vals[4]])
        t = np.asarray(ts, dtype=np.float64)
        p = np.asarray(ps, dtype=np.float64)
        R = cardA.Rotation.from_quat(np.asarray(qs, dtype=np.float64)).as_matrix()
        o = np.argsort(t)
        return t[o], p[o], R[o]
    else:
        return runner.load_tum_traj(path)


# =============================================================================
# 2. Exact Ground-Truth Accuracy Metrics (Sim(3) ATE, SE(3) ATE, GT Scale Drift)
# =============================================================================
def _umeyama_align(src: np.ndarray, dst: np.ndarray, with_scale: bool = True):
    ms, md = src.mean(axis=0), dst.mean(axis=0)
    X, Y = src - ms, dst - md
    cov = (Y.T @ X) / max(len(src), 1)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        S[-1, -1] = -1.0
    R = U @ S @ Vt
    if with_scale:
        var_x = float(np.sum(X * X) / max(len(src), 1))
        s = max(float(np.sum(D * np.diag(S)) / max(var_x, 1e-12)), 1e-6)
    else:
        s = 1.0
    t = md - s * (R @ ms)
    aligned = (s * (R @ src.T).T) + t
    errs = np.linalg.norm(aligned - dst, axis=1)
    rmse = float(np.sqrt(np.mean(errs ** 2)))
    return s, R, t, rmse, errs


def evaluate_against_true_gt(est_t: np.ndarray, est_p: np.ndarray, est_R: np.ndarray,
                             gt_t: np.ndarray, gt_p: np.ndarray, gt_R: np.ndarray,
                             num_scale_windows: int = 5) -> dict:
    """Compute exact external GT metrics on the shared time interval:
      - ate_sim3_rmse_m : Sim(3)-aligned ATE RMSE (m) — global geometric distortion
      - ate_se3_rmse_m  : SE(3)-aligned ATE RMSE (m) — metric scale + drift error
      - gt_scale_drift_pct : std(log(local_scale_k)) * 100% across K trajectory segments
      - gt_rpe_rot_deg  : RMS relative rotation error over 5s lag (deg)
    """
    t0 = max(float(est_t[0]), float(gt_t[0]))
    t1 = min(float(est_t[-1]), float(gt_t[-1]))
    if t1 - t0 < 2.0:
        return {"valid": False, "reason": "insufficient time overlap with GT"}

    n_q = max(50, min(2000, int((t1 - t0) * 10)))
    tq = np.linspace(t0, t1, n_q)
    # Exclude timestamps inside MoCap/Vicon GT dropout gaps (e.g. TUM fr2_large_no_loop 90s gap!)
    # Standard TUM associate.py rule: only evaluate where nearest actual GT pose is within <= 0.15s!
    gt_idx = np.clip(np.searchsorted(gt_t, tq), 0, len(gt_t) - 1)
    gt_idx_prev = np.clip(gt_idx - 1, 0, len(gt_t) - 1)
    dt_gt = np.minimum(np.abs(gt_t[gt_idx] - tq), np.abs(gt_t[gt_idx_prev] - tq))
    valid_q = dt_gt <= 0.15
    tq = tq[valid_q]
    n_q = len(tq)
    if n_q < 25:
        return {"valid": False, "reason": "insufficient valid GT timestamps outside dropout gaps"}

    pe, Re = cardA.interpolate_traj(est_t, est_p, est_R, tq)
    pg, Rg = cardA.interpolate_traj(gt_t, gt_p, gt_R, tq)

    s_sim, R_sim, t_sim, ate_sim3, errs_sim = _umeyama_align(pe, pg, with_scale=True)
    _, _, _, ate_se3, _ = _umeyama_align(pe, pg, with_scale=False)

    # Local scale drift across K equal-count valid segments via local Umeyama Sim(3) scale s_k!
    # Unlike raw polyline length ratio (len_e / len_g), local Sim(3) scale is 100% invariant to
    # keyframe chord-shortening and high-frequency Leica/MoCap vibration (fixes MH_05 stereo bias!).
    dt_step_arr = np.diff(tq)
    step_ok = dt_step_arr <= 0.5
    seg_log_s = []
    edges = np.linspace(0, n_q, num_scale_windows + 1, dtype=int)
    for k in range(num_scale_windows):
        a, b = edges[k], edges[k + 1]
        if b - a < 12:
            continue
        pe_k, pg_k = pe[a:b], pg[a:b]
        # Require meaningful 3D spatial spread in GT window (>= 0.25m RMS) so local Sim(3) scale is well-conditioned
        sp_g = float(np.sqrt(np.mean(np.sum((pg_k - pg_k.mean(axis=0)) ** 2, axis=1))))
        sp_e = float(np.sqrt(np.mean(np.sum((pe_k - pe_k.mean(axis=0)) ** 2, axis=1))))
        if sp_g >= 0.25 and sp_e > 1e-4:
            s_k, _, _, _, _ = _umeyama_align(pe_k, pg_k, with_scale=True)
            if s_k > 1e-5:
                seg_log_s.append(math.log(s_k))
    gt_scale_drift_pct = float(np.std(seg_log_s) * 100.0) if len(seg_log_s) >= 2 else 0.0

    # Relative rotation error over ~5s continuous lag (never crossing a GT dropout gap)
    dt_med = float(np.median(dt_step_arr[step_ok])) if step_ok.any() else 0.1
    lag = max(1, int(round(5.0 / max(dt_med, 1e-3))))
    rpe_angs = []
    if lag < n_q - 2:
        for i in range(0, n_q - lag, max(1, lag // 2)):
            if tq[i + lag] - tq[i] > 8.0:
                continue
            dRe = Re[i].T @ Re[i + lag]
            dRg = Rg[i].T @ Rg[i + lag]
            rpe_angs.append(cardA.rot_angle_deg(dRe.T @ dRg))
    gt_rpe_rot_deg = float(np.sqrt(np.mean(np.square(rpe_angs)))) if rpe_angs else 0.0
    gt_path_len_m = float(np.sum(np.linalg.norm(np.diff(pg, axis=0)[step_ok], axis=1))) if step_ok.any() else 0.0

    return {
        "valid": True,
        "overlap_sec": round(float(t1 - t0), 2),
        "gt_path_len_m": round(gt_path_len_m, 2),
        "sim3_global_scale": round(float(s_sim), 4),
        "ate_sim3_rmse_m": round(ate_sim3, 4),
        "ate_sim3_rel_pct": round(float(ate_sim3 / max(gt_path_len_m, 1.0) * 100.0), 3),
        "ate_se3_rmse_m": round(ate_se3, 4),
        "gt_scale_drift_pct": round(gt_scale_drift_pct, 3),
        "gt_rpe_rot_deg": round(gt_rpe_rot_deg, 3),
    }


def chain_submap_trajectories(prim: list, is_metric: bool):
    """Chain overlapping submaps open-loop into one global trajectory for GT ATE evaluation
    when a separate full-sequence trajectory is not provided.
    """
    globals_T = [(1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))]
    for k in range(len(prim) - 1):
        a, b = prim[k], prim[k + 1]
        stp = merger.fit_pair_transform(b["t"], b["p"], b["R"], a["t"], a["p"], a["R"],
                                        is_metric=is_metric, trim=0.8)
        if stp is None:
            stp = (1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))
        globals_T.append(merger.compose(*globals_T[-1], *stp))

    # Stitch non-overlapping mid-split segments cleanly so timestamps are strictly increasing
    t_parts, p_parts, R_parts = [], [], []
    for k, x in enumerate(prim):
        Sk, Rk, tk = globals_T[k]
        t_lo = -1e18 if k == 0 else 0.5 * (float(prim[k - 1]["t"][-1]) + float(x["t"][0]))
        t_hi = +1e18 if k == len(prim) - 1 else 0.5 * (float(x["t"][-1]) + float(prim[k + 1]["t"][0]))
        m = (x["t"] >= t_lo) & (x["t"] <= t_hi)
        if m.sum() == 0:
            m = np.ones(len(x["t"]), dtype=bool)
        t_parts.append(x["t"][m])
        p_parts.append((Sk * (Rk @ x["p"][m].T).T) + tk)
        R_parts.append(np.einsum("ij,njk->nik", Rk, x["R"][m]))
    t_all = np.concatenate(t_parts)
    o = np.argsort(t_all)
    _, uniq = np.unique(np.round(t_all[o], 4), return_index=True)
    idx = o[uniq]
    return t_all[idx], np.concatenate(p_parts)[idx], np.concatenate(R_parts)[idx]


# =============================================================================
# 3. Evaluate One External-GT (Sequence x SLAM) Run
# =============================================================================
def evaluate_single_external_run(entry: dict) -> dict:
    """Evaluate one (sequence, slam) entry against true external GT + WeylTopo + Baselines."""
    seq = entry["sequence"]
    slam = entry["slam"]
    is_metric = bool(entry.get("is_metric", False))
    gt_t, gt_p, gt_R = load_gt_trajectory(Path(entry["gt_traj"]))

    # Load primary submaps (+ optional bridges)
    prim, bridges = [], []
    if "submaps_dir" in entry and entry["submaps_dir"]:
        prim_d, bridge_d = runner.discover_submaps_in_dir(Path(entry["submaps_dir"]))
        for e in prim_d:
            if e["pcd"] and e["traj"]:
                t, p, R = runner.load_tum_traj(e["traj"])
                pts = cardB.read_pcd(e["pcd"])
                if is_metric and len(pts) > 250000:
                    pts = cardB.voxel_downsample(pts, 0.04)
                prim.append({"id": e["id"], "t": t, "p": p, "R": R, "pts": pts, "is_bridge": False})
        for e in bridge_d:
            if e["traj"]:
                t, p, R = runner.load_tum_traj(e["traj"])
                bridges.append({"id": e["id"], "t": t, "p": p, "R": R, "pts": None, "is_bridge": True})
    elif "loaded_prim" in entry:
        prim = entry["loaded_prim"]
        bridges = entry.get("loaded_bridges", [])

    if len(prim) < 2:
        raise RuntimeError(f"{seq}/{slam}: need >= 2 overlapping submaps, got {len(prim)}")

    pose_conv = entry.get("pose_convention") or runner.detect_pose_convention(
        prim[0]["p"], prim[0]["R"], is_metric_hint=is_metric, pts=prim[0]["pts"]
    )

    # Optional full trajectory for GT evaluation (and as bridge if no bridge exists)
    if entry.get("full_traj") and Path(entry["full_traj"]).exists():
        ft, fp, fR = runner.load_tum_traj(Path(entry["full_traj"]))
        est_t, est_p, est_R = ft, fp, fR
        if not bridges:
            bridges = [{"id": "FULL", "t": ft, "p": fp, "R": fR, "pts": None, "is_bridge": True}]
    else:
        est_t, est_p, est_R = chain_submap_trajectories(prim, is_metric=is_metric)

    # 1) True External GT Error
    gt_eval = evaluate_against_true_gt(est_t, est_p, est_R, gt_t, gt_p, gt_R)

    # 2) WeylTopo V2 (3-Core-Axis: Card A Curl/Harm/Sim3-Defect + Card B Scale-Free Ghost/Filtration/Gap) + Baselines
    wt = p2base._eval_perturbed_suite(prim, bridges, pose_conv=pose_conv, is_metric=is_metric, unified_depth_free=True)
    # Balanced Composite WeylTopo V2 score: Card B Filtration AUC + 0.5*(Card A Curl + Harm) + 0.25*Sim3_Defect
    wt_comp = round(float(
        wt["ghost_filtration_auc_pct"]
        + 0.5 * (wt["K_weyl_curl_pct"] + wt["H_weyl_harm_pct"])
        + 0.25 * wt.get("sim3_defect_pct", 0.0)
    ), 3)

    return {
        "dataset": entry.get("dataset", "external"),
        "sequence": seq,
        "slam": slam,
        "is_metric": is_metric,
        "pose_convention": pose_conv,
        "num_submaps": len(prim),
        "num_bridges": len(bridges),
        "gt": gt_eval,
        "weyltopo": {
            "K_weyl_curl_pct": wt["K_weyl_curl_pct"],
            "H_weyl_harm_pct": wt["H_weyl_harm_pct"],
            "K_riem_deg": wt["K_riem_deg"],
            "sim3_defect_pct": wt.get("sim3_defect_pct", 0.0),
            "wheel_beta_abs_pct": wt["wheel_beta_abs_pct"],
            "ghost_sheet_pct": wt["ghost_sheet_pct"],
            "ghost_filtration_auc_pct": wt["ghost_filtration_auc_pct"],
            "ghost_gap_rel_pct_zmed": wt["ghost_gap_rel_pct_zmed"],
            "dynamic_blob_pct": wt["dynamic_blob_pct"],
            "raw_disagree_pct": wt["raw_disagree_pct"],
            "composite_pct": wt_comp,
            "failure_mode": wt["failure_mode"],
            "severity": wt["severity"],
        },
        "baselines": {
            "merged_mme": wt["merged_mme"],
            "merged_mpv_cm2": wt["merged_mpv_cm2"],
            "merged_thick_cm": wt["merged_thick_cm"],
            "single_mme": wt["single_mme"],
            "single_thick_cm": wt["single_thick_cm"],
        },
    }


# =============================================================================
# 4. Aggregate Rank Correlations & Per-Sequence Pairwise Accuracy vs True GT
# =============================================================================
def summarize_external_gt_correlations(runs: list) -> dict:
    valid = [r for r in runs if r["gt"].get("valid")]
    if len(valid) < 2:
        return {"valid_runs": len(valid)}

    gt_ate = [r["gt"]["ate_sim3_rmse_m"] for r in valid]
    gt_ate_rel = [r["gt"]["ate_sim3_rel_pct"] for r in valid]
    gt_scale = [r["gt"]["gt_scale_drift_pct"] for r in valid]

    metric_extractors = {
        "WeylTopo_CardB_Ghost": lambda r: r["weyltopo"]["ghost_sheet_pct"],
        "WeylTopo_CardB_FiltrationAUC": lambda r: r["weyltopo"]["ghost_filtration_auc_pct"],
        "WeylTopo_CardA_Sim3Defect": lambda r: r["weyltopo"].get("sim3_defect_pct", 0.0),
        "WeylTopo_CardA_Riem": lambda r: r["weyltopo"].get("K_riem_deg", 0.0),
        "WeylTopo_CardA_Curl": lambda r: r["weyltopo"]["K_weyl_curl_pct"],
        "Baseline_Merged_MME": lambda r: r["baselines"]["merged_mme"],
        "Baseline_Merged_MPV": lambda r: r["baselines"]["merged_mpv_cm2"],
        "Baseline_Merged_Thick": lambda r: r["baselines"]["merged_thick_cm"],
        "Baseline_Single_MME": lambda r: r["baselines"]["single_mme"],
        "Baseline_Single_Thick": lambda r: r["baselines"]["single_thick_cm"],
    }

    # Group by sequence for per-sequence pairwise ranking accuracy (all pairs & >=2cm meaningful pairs)
    by_seq = {}
    for r in valid:
        by_seq.setdefault(r["sequence"], []).append(r)

    summary = {}
    for name, fn in metric_extractors.items():
        vals = [fn(r) for r in valid]
        correct = total = 0
        correct_2cm = total_2cm = 0
        for seq_runs in by_seq.values():
            for i in range(len(seq_runs)):
                for j in range(i + 1, len(seq_runs)):
                    dg = seq_runs[i]["gt"]["ate_sim3_rmse_m"] - seq_runs[j]["gt"]["ate_sim3_rmse_m"]
                    if abs(dg) < 1e-4:
                        continue
                    dm = fn(seq_runs[i]) - fn(seq_runs[j])
                    total += 1
                    if dg * dm > 0:
                        correct += 1
                    if abs(dg) >= 0.02:
                        total_2cm += 1
                        if dg * dm > 0:
                            correct_2cm += 1
        pair_acc = (correct / total * 100.0) if total > 0 else float("nan")
        pair_acc_2cm = (correct_2cm / total_2cm * 100.0) if total_2cm > 0 else float("nan")
        p_ate, p_ate_rel, p_scale = None, None, None
        try:
            from scipy.stats import spearmanr
            p_ate = float(spearmanr(gt_ate, vals).pvalue)
            p_ate_rel = float(spearmanr(gt_ate_rel, vals).pvalue)
            p_scale = float(spearmanr(gt_scale, vals).pvalue)
        except Exception:
            pass
        summary[name] = {
            "rho_vs_ate": round(p2base.spearman_rho(gt_ate, vals), 4),
            "p_vs_ate": round(p_ate, 5) if p_ate is not None and not math.isnan(p_ate) else None,
            "tau_vs_ate": round(p2base.kendall_tau_b(gt_ate, vals), 4),
            "rho_vs_ate_rel": round(p2base.spearman_rho(gt_ate_rel, vals), 4),
            "p_vs_ate_rel": round(p_ate_rel, 5) if p_ate_rel is not None and not math.isnan(p_ate_rel) else None,
            "tau_vs_ate_rel": round(p2base.kendall_tau_b(gt_ate_rel, vals), 4),
            "rho_vs_gt_scale": round(p2base.spearman_rho(gt_scale, vals), 4),
            "p_vs_gt_scale": round(p_scale, 5) if p_scale is not None and not math.isnan(p_scale) else None,
            "tau_vs_gt_scale": round(p2base.kendall_tau_b(gt_scale, vals), 4),
            "per_seq_pair_acc_pct": round(pair_acc, 1) if not math.isnan(pair_acc) else None,
            "per_seq_pairs_correct": f"{correct}/{total}",
            "per_seq_pair_acc_2cm_pct": round(pair_acc_2cm, 1) if not math.isnan(pair_acc_2cm) else None,
            "per_seq_pairs_2cm_correct": f"{correct_2cm}/{total_2cm}",
        }
    return {"valid_runs": len(valid), "num_sequences": len(by_seq), "metrics": summary}


def _infer_benchmark_group(seq_name: str) -> str:
    s = seq_name.lower()
    if s.startswith("euroc") or s.startswith("mh_") or s.startswith("v1_") or s.startswith("v2_"):
        return "EuRoC_MAV"
    if s.startswith("tum"):
        return "TUM_RGBD"
    if s.startswith("hilti"):
        return "Hilti"
    return "Other"


def _format_corr_table_md(title: str, stats: dict, note: str = "") -> list:
    lines = [
        f"## {title}",
        "",
        f"Evaluated **{stats.get('valid_runs', 0)} runs** across **{stats.get('num_sequences', 0)} sequences**.",
    ]
    if note:
        lines += ["", f"> {note}"]
    lines += [
        "",
        "| Metric (Zero-GT, Single-SLAM) | Spearman $\\rho$ vs Rel-ATE (%L) ($p$) | Spearman $\\rho$ vs GT ATE (m) ($p$) | Kendall $\\tau$ (ATE) | Spearman $\\rho$ vs GT Scale ($p$) | Pairwise Acc (All / $|\\Delta\\text{ATE}|\\ge 2\\text{cm}$) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, m in (stats.get("metrics") or {}).items():
        bold = "**" if name.startswith("WeylTopo") else ""
        acc_all = f"{m['per_seq_pair_acc_pct']:.1f}% ({m['per_seq_pairs_correct']})" if m.get("per_seq_pair_acc_pct") is not None else "-"
        acc_2cm = f"{m['per_seq_pair_acc_2cm_pct']:.1f}% ({m['per_seq_pairs_2cm_correct']})" if m.get("per_seq_pair_acc_2cm_pct") is not None else "-"
        p_r = f" ({m['p_vs_ate_rel']:.4f})" if m.get("p_vs_ate_rel") is not None else ""
        p_a = f" ({m['p_vs_ate']:.4f})" if m.get("p_vs_ate") is not None else ""
        p_s = f" ({m['p_vs_gt_scale']:.4f})" if m.get("p_vs_gt_scale") is not None else ""
        lines.append(
            f"| {bold}{name}{bold} | {bold}{m['rho_vs_ate_rel']:+.3f}{p_r}{bold} | {bold}{m['rho_vs_ate']:+.3f}{p_a}{bold} | {bold}{m['tau_vs_ate']:+.3f}{bold} | "
            f"{bold}{m['rho_vs_gt_scale']:+.3f}{p_s}{bold} | {bold}{acc_all} / {acc_2cm}{bold} |"
        )
    lines.append("")
    return lines


def write_external_gt_report(runs: list, stats: dict, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    # Compute stratified correlations per benchmark group (e.g. EuRoC_MAV vs TUM_RGBD)
    groups = {}
    for r in runs:
        groups.setdefault(_infer_benchmark_group(r["sequence"]), []).append(r)
    stratified = {}
    if len(groups) > 1:
        for gname, gruns in sorted(groups.items()):
            if len(gruns) >= 3:
                stratified[gname] = summarize_external_gt_correlations(gruns)

    payload = {"runs": runs, "correlations": stats, "stratified_correlations": stratified}
    (out_dir / "phase2_external_gt_report.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    lines = [
        "# Phase 2C / 3: True External Ground-Truth Validation (WeylTopo V2.2 vs Standard GT-Free Baselines)",
        "",
    ]
    comb_note = (
        "**Cross-Scale Normalization Note**: Because pooled runs span 2 m desktop rooms (`TUM`) and 50–130 m aerial halls (`EuRoC`), "
        "raw metric `ATE (m)` suffers from **Simpson's paradox** across datasets. Path-normalized **`Rel-ATE (%L)`** and **stratified per-benchmark tables (§1B)** "
        "provide scale-consistent evaluation."
    ) if len(stratified) > 1 else ""
    lines += _format_corr_table_md("1. Overall Combined External True-GT Rank Correlation", stats, note=comb_note)
    for gname, gstats in stratified.items():
        lines += _format_corr_table_md(f"1B. Stratified Benchmark: `{gname}`", gstats)

    lines += [
        "## 2. Per-Run Breakdown (True GT vs WeylTopo V2.2 3-Axis Profile vs Baselines)",
        "",
        "| Sequence | SLAM | **GT ATE Sim3 (m)** | **GT Scale (%)** | Ghost (%) | Filt AUC (%) | Gap (%z) | Curl (%) | $K_{\\text{riem}}$ (°) | Sim3Def (%) | Status | Single Thick (cm) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in runs:
        g, w, b = r["gt"], r["weyltopo"], r["baselines"]
        lines.append(
            f"| `{r['sequence']}` | `{r['slam']}` | **{g['ate_sim3_rmse_m']:.3f}** | **{g['gt_scale_drift_pct']:.2f}%** | "
            f"{w['ghost_sheet_pct']:.2f}% | **{w['ghost_filtration_auc_pct']:.2f}%** | {w['ghost_gap_rel_pct_zmed']:.1f}% | "
            f"{w['K_weyl_curl_pct']:.2f}% | {w.get('K_riem_deg', 0.0):.2f}° | {w.get('sim3_defect_pct', 0.0):.2f}% | "
            f"`{w['failure_mode']}` | {b['single_thick_cm']:.2f} |"
        )
    (out_dir / "phase2_external_gt_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    if HAS_MPL and len(runs) >= 3:
        _plot_external_gt_scatter(runs, stats, out_dir / "phase2_external_gt_correlation.png")


def _plot_external_gt_scatter(runs: list, stats: dict, out_png: Path):
    valid = [r for r in runs if r["gt"].get("valid")]
    gt_ate = [r["gt"]["ate_sim3_rmse_m"] for r in valid]
    m_stats = stats.get("metrics", {})

    fig, axes = plt.subplots(1, 4, figsize=(18.5, 4.7), dpi=160)
    fig.patch.set_facecolor("#0f172a")
    panels = [
        ("WeylTopo_CardB_Ghost", [r["weyltopo"]["ghost_sheet_pct"] for r in valid], "WeylTopo Card B Ghost (%)", "#38bdf8"),
        ("WeylTopo_CardA_Sim3Defect", [r["weyltopo"].get("sim3_defect_pct", 0.0) for r in valid], "WeylTopo Card A Sim3Defect (%)", "#34d399"),
        ("WeylTopo_CardA_Riem", [r["weyltopo"].get("K_riem_deg", 0.0) for r in valid], "WeylTopo Card A K_riem (deg)", "#a78bfa"),
        ("Baseline_Single_Thick", [r["baselines"]["single_thick_cm"] for r in valid], "Single-Map SurfThick (cm)", "#f472b6"),
    ]
    for ax, (key, ys, ylabel, col) in zip(axes, panels):
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#e2e8f0")
        ax.xaxis.label.set_color("#e2e8f0")
        ax.yaxis.label.set_color("#e2e8f0")
        ax.title.set_color("#f8fafc")
        ax.grid(True, alpha=0.2, color="#94a3b8")
        ax.scatter(gt_ate, ys, c=col, s=65, edgecolors="#f8fafc", linewidths=0.8)
        for x, y, r in zip(gt_ate, ys, valid):
            short_seq = r["sequence"].replace("tum_", "").replace("euroc_", "")
            ax.annotate(f"{short_seq}:{r['slam'][:5]}", (x, y), fontsize=5.6, color="#cbd5e1", xytext=(3, 2), textcoords="offset points")
        ms = m_stats.get(key, {})
        p_txt = f", p={ms['p_vs_ate']:.4f}" if ms.get("p_vs_ate") is not None else ""
        ax.set_title(f"{key}\nrho={ms.get('rho_vs_ate', 0):+.3f}{p_txt}, Acc={ms.get('per_seq_pair_acc_pct', 0):.0f}%", fontsize=9.2)
        ax.set_xlabel("True External GT ATE Sim(3) RMSE (m)")
        ax.set_ylabel(ylabel)
    fig.suptitle(f"External True-GT Validation ({len(valid)} Runs across {stats.get('num_sequences', 0)} Sequences): True GT ATE vs WeylTopo V2.2 & Baselines", color="#f8fafc", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


# =============================================================================
# 5. Auto-Discovery & Self-Test
# =============================================================================
def discover_from_root(root: Path) -> list:
    """Auto-discover manifest entries under:
      <root>/<seq_name>/gt.{txt,csv}  (or mav0/state_groundtruth_estimate0/data.csv)
      <root>/<seq_name>/<slam_name>/sub00..
    """
    entries = []
    for seq_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        gt_cand = [
            seq_dir / "gt.txt", seq_dir / "groundtruth.txt", seq_dir / "gt_tum.txt",
            seq_dir / "mav0/state_groundtruth_estimate0/data.csv",
            seq_dir / "state_groundtruth_estimate0/data.csv",
        ]
        gt_file = next((g for g in gt_cand if g.exists()), None)
        if gt_file is None:
            continue
        for slam_dir in sorted(p for p in seq_dir.iterdir() if p.is_dir() and p.name != "mav0"):
            prim_d, _ = runner.discover_submaps_in_dir(slam_dir)
            if len([e for e in prim_d if e["pcd"] and e["traj"]]) < 2:
                continue
            is_met = any(k in slam_dir.name.lower() for k in ["fast", "fl2", "lio", "rgbd", "stereo"])
            full_tr = None
            for cand in ["full_traj.txt", "traj_full.txt", "full/traj_epoch.txt", "full/lidar_poses.txt"]:
                if (slam_dir / cand).exists():
                    full_tr = str(slam_dir / cand)
                    break
            entries.append({
                "dataset": root.name,
                "sequence": seq_dir.name,
                "slam": slam_dir.name,
                "gt_traj": str(gt_file),
                "submaps_dir": str(slam_dir),
                "full_traj": full_tr,
                "is_metric": is_met,
            })
    return entries


def run_self_test():
    """Simulate 2 external-GT sequences x 4 SLAM behaviors (8 runs), including a smooth
    neural SLAM with real scale drift (which fools MME/Thickness!) to verify exact
    GT ATE computation, Kendall tau, Spearman rho, and WeylTopo superiority.
    """
    import tempfile
    print("\n" + "=" * 78)
    print("PHASE 2C SELF-TEST: External True-GT Correlation (8 Synthetic SLAM Runs)")
    print("=" * 78, flush=True)
    prim0, bridges0, pose_conv = p2base._build_synthetic_clean_corridor()
    gt_t, gt_p, gt_R = bridges0[0]["t"], bridges0[0]["p"], bridges0[0]["R"]

    def add_surface_noise(submaps, sigma_m):
        rng = np.random.default_rng(99)
        out = []
        for s in submaps:
            out.append({
                **s,
                "pts": s["pts"] + rng.normal(0.0, sigma_m, s["pts"].shape) if s["pts"] is not None else None,
            })
        return out

    # 4 SLAM profiles per sequence:
    #   1) Clean_Metric (tiny noise 1.2cm, 0% scale drift)          -> GT ATE ~ 0.00m
    #   2) Noisy_Rigid (higher sensor noise 3.5cm, 1% drift)        -> GT ATE ~ 0.08m (MME penalizes noise!)
    #   3) Smooth_Neural_Drift (ultra-smooth 0.5cm, 12% scale drift)-> GT ATE ~ 0.80m (FOOLS Single MME/Thick!)
    #   4) Broken_SLAM (18% scale drift + 40cm jump tear)           -> GT ATE ~ 1.50m
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        gt_path = tmp_p / "gt_euroc.csv"
        # Write true GT in EuRoC CSV format (nanoseconds + qw,qx,qy,qz) to test CSV loader too!
        with gt_path.open("w", encoding="utf-8") as f:
            f.write("#timestamp [ns],p_RS_R_x [m],p_RS_R_y [m],p_RS_R_z [m],q_RS_w [],q_RS_x [],q_RS_y [],q_RS_z []\n")
            for t, p in zip(gt_t, gt_p):
                f.write(f"{int(round(t * 1e9))},{p[0]:.6f},{p[1]:.6f},{p[2]:.6f},1.0,0.0,0.0,0.0\n")

        runs = []
        for seq_name, mult in [("SeqA_Corridor", 1.0), ("SeqB_LongHall", 1.25)]:
            profiles = [
                ("Clean_Metric", True, 0.0, 0.0, 0.0),
                ("Noisy_Rigid", True, 1.5 * mult, 0.0, 0.032),
                ("Smooth_Neural_Drift", False, 11.0 * mult, 0.0, 0.0),
                ("Broken_SLAM", False, 17.0 * mult, 0.35 * mult, 0.015),
            ]
            for slam_name, is_met, sc_pct, jmp_m, extra_noise in profiles:
                p_mod = [p2base._apply_progressive_scale_drift(x, sc_pct) for x in prim0]
                if jmp_m > 0:
                    p_mod = [(p2base._apply_tracking_jump(x, jmp_m) if idx == 1 else x) for idx, x in enumerate(p_mod)]
                if extra_noise > 0:
                    p_mod = add_surface_noise(p_mod, extra_noise)
                # Build matching drifted bridge (full SLAM run) so Card A triangles are realistic
                b_mod = [p2base._apply_progressive_scale_drift(bridges0[0], sc_pct * 0.45)]
                r = evaluate_single_external_run({
                    "dataset": "synthetic_euroc_csv",
                    "sequence": seq_name,
                    "slam": slam_name,
                    "gt_traj": str(gt_path),
                    "loaded_prim": p_mod,
                    "loaded_bridges": b_mod,
                    "is_metric": is_met,
                    "pose_convention": pose_conv,
                })
                runs.append(r)
                print(
                    f"  [{seq_name:13s} | {slam_name:19s}] GT_ATE={r['gt']['ate_sim3_rmse_m']:.3f}m, "
                    f"GT_Scale={r['gt']['gt_scale_drift_pct']:.2f}% | "
                    f"WeylTopo Comp={r['weyltopo']['composite_pct']:5.2f}% (Ghost={r['weyltopo']['ghost_sheet_pct']:4.1f}%, Curl={r['weyltopo']['K_weyl_curl_pct']:4.2f}%) | "
                    f"SingleThick={r['baselines']['single_thick_cm']:.2f}cm",
                    flush=True,
                )

        stats = summarize_external_gt_correlations(runs)
        write_external_gt_report(runs, stats, tmp_p / "out")
        wt_m = stats["metrics"]["WeylTopo_CardA_Curl"]
        gh_m = stats["metrics"]["WeylTopo_CardB_Ghost"]
        th_m = stats["metrics"]["Baseline_Single_Thick"]
        print(f"\n  WeylTopo_CardA_Curl  : rho={wt_m['rho_vs_ate']:+.3f}, tau={wt_m['tau_vs_ate']:+.3f}, PairAcc={wt_m['per_seq_pair_acc_pct']}%")
        print(f"  WeylTopo_CardB_Ghost : rho={gh_m['rho_vs_ate']:+.3f}, tau={gh_m['tau_vs_ate']:+.3f}, PairAcc={gh_m['per_seq_pair_acc_pct']}%")
        print(f"  Baseline_Single_Thick: rho={th_m['rho_vs_ate']:+.3f}, tau={th_m['tau_vs_ate']:+.3f}, PairAcc={th_m['per_seq_pair_acc_pct']}%")
        assert wt_m["rho_vs_ate"] >= 0.90, f"Expected WeylTopo Curl rho >= 0.90, got {wt_m}"
        assert wt_m["per_seq_pair_acc_pct"] == 100.0, f"Expected 100% pair rank accuracy, got {wt_m}"
        assert gh_m["rho_vs_ate"] > th_m["rho_vs_ate"], "Expected WeylTopo Ghost to beat Single-Map Thickness!"
        print("[PASS] Phase 2C/3 External GT V2.2 self-test PASSED (EuRoC CSV + 3-axis reporting + stratified stats + 100% rank accuracy)!")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", help="Path to JSON manifest listing external-GT runs")
    ap.add_argument("--auto-root", help="Root folder containing <seq>/gt.{txt,csv} and <seq>/<slam>/sub*")
    ap.add_argument("--out-dir", default=str(REPO_RESULTS / "phase2_external_gt"))
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    entries = []
    if args.manifest:
        entries = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    elif args.auto_root:
        entries = discover_from_root(Path(args.auto_root))
    else:
        raise SystemExit("Provide --self-test, --manifest <json>, or --auto-root <dir>")

    runs = []
    for e in entries:
        print(f"Evaluating external-GT run: {e['sequence']} / {e['slam']} ...", flush=True)
        runs.append(evaluate_single_external_run(e))
    stats = summarize_external_gt_correlations(runs)
    write_external_gt_report(runs, stats, Path(args.out_dir))
    print(f"[EXP 2C DONE] Saved -> {Path(args.out_dir) / 'phase2_external_gt_summary.md'}")


if __name__ == "__main__":
    main()
