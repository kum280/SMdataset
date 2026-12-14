#!/usr/bin/env python3
"""23_run_full_m4_topo_anchor_44runs.py
Full 44-Run M4 (Pure Raw-Measurement Topological Anchor / Good-Cover Slicing) Evaluation + CloudCompare PCDs.

Design Philosophy (100% SLAM-Independent, Zero Circularity):
  Unlike M3 (cumulative LK optical-flow turnover) or SLAM front-end feature matching,
  M4 relies strictly on RAW SENSOR MEASUREMENTS (pixel sharpness, spatial gradient entropy,
  and raw illumination-invariant gradient-patch similarity on the measurement manifold):
    1) Per-frame Raw Signal Reliability q(t) in [0, 1]:
         Combines normalized Laplacian sharpness (blur rejection), 4x4 spatial gradient
         entropy (blank-wall rejection), and exposure health.
    2) Raw Measurement-Space Geodesic Manifold G(t):
         L2-normalized multi-channel raw image/gradient descriptor f(t) -> cosine similarity
         S(i, j) = max(0, <f_i, f_j>) and geodesic arc step d_k = sqrt(max(0, 1 - S(k-1, k))).
    3) Topological Anchor / Good-Cover Snapping:
         Instead of cutting blindly at uniform cumulative intervals, every submap anchor and
         overlap boundary snaps to the local maximum of:
           AnchorScore(j) = q(j) * (0.5 + 0.5 * min(S(j-d, j), S(j, j+d)))
         ensuring every overlap U_i ∩ U_j sits on a crisp, information-rich, strongly connected
         topological bridge (Leray Good Cover) that naturally adapts to curves and room changes.

Outputs:
  - /home/jiji/SMdataset/results/phase4_m4_topo_44runs/
      per_seq/<seq>.json
      phase2_external_gt_report.json
      phase2_external_gt_summary.md
      phase4_legacy_vs_m3_vs_m4_44runs.md
  - /home/jiji/Desktop/MAP test/02_M4_위상앵커_컬러맵_PCD/<EuRoC_MAV|TUM_RGBD>/<seq>_<slam>_M4_cardB.pcd
"""
import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
ORIG_ROOT = Path("/home/jiji/Desktop/external_gt_bench")
STREAM_ROOT = Path("/home/jiji/Desktop/external_gt_bench_m4_stream")
OUT_DIR = Path("/home/jiji/SMdataset/results/phase4_m4_topo_44runs")
PCD_EXPORT_ROOT = Path("/home/jiji/Desktop/MAP test/02_M4_위상앵커_컬러맵_PCD")

DROID_PY = "/home/jiji/Desktop/SMdataset/.venv-droid/bin/python"
MAST3R_PY = "/home/jiji/miniconda3/envs/mast3r-slam/bin/python"
VGGT_PY = "/home/jiji/miniconda3/envs/vggt-slam/bin/python"
VGGT_REPO = "/home/jiji/VGGT-SLAM"

ALL_11_SEQS = [
    "euroc_MH_01_easy",
    "euroc_MH_03_medium",
    "euroc_MH_05_difficult",
    "euroc_V1_02_medium",
    "euroc_V2_02_medium",
    "tum_fr1_floor",
    "tum_fr1_plant",
    "tum_fr1_room",
    "tum_fr2_desk",
    "tum_fr2_large_no_loop",
    "tum_fr3_long_office",
]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compute_raw_measurement_topology(
    img_paths: List[str],
    timestamps: np.ndarray,
    sample_hz: float = 5.0,
) -> Dict:
    """Compute pure raw-image signal reliability q(t), raw descriptors f(t), and geodesic arc G(t).
    ZERO SLAM, ZERO feature tracking, ZERO RANSAC, ZERO pose estimation!
    """
    n = len(img_paths)
    if n < 2:
        return {
            "sel_idx": np.arange(n),
            "sel_ts": timestamps,
            "q": np.ones(n),
            "g_cum_all": np.zeros(n),
            "q_all": np.ones(n),
            "anchor_score_all": np.ones(n),
        }

    # Subsample at ~5 Hz for frame-rate invariance (5Hz / 20Hz / 30Hz)
    sel = [0]
    min_dt = 1.0 / max(sample_hz, 0.5)
    for i in range(1, n):
        if timestamps[i] - timestamps[sel[-1]] >= min_dt - 1e-4:
            sel.append(i)
    if sel[-1] != n - 1:
        sel.append(n - 1)
    sel_arr = np.asarray(sel, dtype=np.int64)
    sel_ts = timestamps[sel_arr]

    m = len(sel)
    lap_raw = np.zeros(m, dtype=np.float64)
    ent_raw = np.zeros(m, dtype=np.float64)
    exp_raw = np.zeros(m, dtype=np.float64)
    feats = np.zeros((m, 16 * 12 * 4), dtype=np.float32)

    for k, idx in enumerate(sel):
        img = cv2.imread(img_paths[idx], cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        sm = cv2.resize(img, (160, 120), interpolation=cv2.INTER_AREA)
        sm_f = sm.astype(np.float32)

        # 1) Raw Sharpness (Laplacian variance)
        lap = cv2.Laplacian(sm_f, cv2.CV_32F, ksize=3)
        lap_raw[k] = float(np.var(lap))

        # 2) Raw Spatial Gradient Entropy across 4x4 grid (rejects blank walls / corner-only clutter)
        gx = cv2.Sobel(sm_f, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(sm_f, cv2.CV_32F, 0, 1, ksize=3)
        gmag = np.sqrt(gx * gx + gy * gy)
        grid = gmag.reshape(4, 30, 4, 40).mean(axis=(1, 3)).reshape(-1)
        gsum = float(grid.sum())
        if gsum > 1e-6:
            prob = grid / gsum
            nz = prob > 1e-9
            ent = float(-np.sum(prob[nz] * np.log(prob[nz])) / np.log(16.0))
            active = float(np.mean(grid > 5.0))
            ent_raw[k] = 0.6 * ent + 0.4 * active
        else:
            ent_raw[k] = 0.0

        # 3) Raw Exposure health (penalizes pitch-black or blown-out frames)
        mean_val = float(sm_f.mean())
        if mean_val < 25.0:
            exp_raw[k] = max(0.0, mean_val / 25.0)
        elif mean_val > 230.0:
            exp_raw[k] = max(0.0, (255.0 - mean_val) / 25.0)
        else:
            exp_raw[k] = 1.0

        # 4) Illumination-invariant raw measurement descriptor on 16x12 grid:
        #    [normalized intensity, gx, gy, gmag]
        p_int = cv2.resize(sm_f, (16, 12), interpolation=cv2.INTER_AREA).reshape(-1)
        p_int = p_int - p_int.mean()
        p_gx = cv2.resize(gx, (16, 12), interpolation=cv2.INTER_AREA).reshape(-1)
        p_gy = cv2.resize(gy, (16, 12), interpolation=cv2.INTER_AREA).reshape(-1)
        p_gm = cv2.resize(gmag, (16, 12), interpolation=cv2.INTER_AREA).reshape(-1)
        for vec in (p_int, p_gx, p_gy, p_gm):
            nv = float(np.linalg.norm(vec))
            if nv > 1e-6:
                vec /= nv
        desc = np.concatenate([0.35 * p_int, 0.55 * p_gx, 0.55 * p_gy, 0.55 * p_gm]).astype(np.float32)
        nd = float(np.linalg.norm(desc))
        if nd > 1e-6:
            desc /= nd
        feats[k] = desc

    # Normalize Laplacian sharpness robustly within sequence (90th pct = 1.0)
    lap_scale = max(float(np.percentile(lap_raw, 90)), 1e-6)
    lap_norm = np.clip(lap_raw / lap_scale, 0.0, 1.0)
    q = np.clip(0.50 * lap_norm + 0.35 * ent_raw + 0.15 * exp_raw, 0.0, 1.0)

    # Geodesic arc length on raw measurement hypersphere (step dissimilarity)
    # Ignore tiny static jitter below noise floor (sim > 0.992)
    step_sim = np.ones(m, dtype=np.float64)
    g_cum = np.zeros(m, dtype=np.float64)
    for k in range(1, m):
        sim = float(np.clip(np.dot(feats[k - 1], feats[k]), 0.0, 1.0))
        step_sim[k] = sim
        if sim < 0.992:
            # Geodesic chord length on unit sphere (radians / sqrt(2))
            dg = float(np.sqrt(max(0.0, 1.0 - sim)))
            # Smoothly clamp isolated corrupt/flash frames
            g_cum[k] = g_cum[k - 1] + min(dg, 0.65)
        else:
            g_cum[k] = g_cum[k - 1]

    # Local topological bridge connectivity around each frame (~1.0s backward & forward = 5 samples at 5Hz)
    bridge_conn = np.zeros(m, dtype=np.float64)
    lag = max(1, min(5, m // 10))
    for k in range(m):
        k_prev = max(0, k - lag)
        k_next = min(m - 1, k + lag)
        s_prev = float(np.clip(np.dot(feats[k_prev], feats[k]), 0.0, 1.0))
        s_next = float(np.clip(np.dot(feats[k], feats[k_next]), 0.0, 1.0))
        bridge_conn[k] = min(s_prev, s_next)

    # Combined Topological Anchor Score: high raw signal reliability AND strong local bridge continuity!
    anchor_score = q * (0.45 + 0.55 * bridge_conn)

    # Interpolate back to all original frame timestamps
    g_cum_all = np.interp(timestamps, sel_ts, g_cum)
    q_all = np.interp(timestamps, sel_ts, q)
    anchor_score_all = np.interp(timestamps, sel_ts, anchor_score)

    return {
        "sel_idx": sel_arr,
        "sel_ts": sel_ts,
        "q": q,
        "bridge_conn": bridge_conn,
        "anchor_score": anchor_score,
        "g_cum": g_cum,
        "g_cum_all": g_cum_all,
        "q_all": q_all,
        "anchor_score_all": anchor_score_all,
    }


def _snap_to_best_anchor(
    center_idx: int,
    lo_idx: int,
    hi_idx: int,
    anchor_score: np.ndarray,
    ts: np.ndarray,
) -> int:
    """Snap a candidate submap anchor/boundary onto the highest-confidence raw measurement frame
    within [lo_idx, hi_idx], with a mild quadratic preference for staying near center_idx.
    """
    lo = max(0, int(lo_idx))
    hi = min(len(ts) - 1, int(hi_idx))
    if hi <= lo:
        return int(np.clip(center_idx, 0, len(ts) - 1))
    seg = anchor_score[lo : hi + 1]
    span = max(float(ts[hi] - ts[lo]), 1e-3)
    dist_pen = ((ts[lo : hi + 1] - ts[center_idx]) / (0.5 * span)) ** 2
    # Strong preference for high raw measurement confidence + bridge continuity, mild centering
    obj = seg - 0.08 * dist_pen
    return int(lo + int(np.argmax(obj)))


def slice_m4_topo_good_cover(
    ts: np.ndarray,
    topo: Dict,
    min_dur_sec: float = 18.0,
    max_dur_sec: float = 60.0,
    min_frames: int = 40,
    min_submaps: int = 4,
    max_submaps: int = 8,
) -> Dict:
    """M4 Pure Raw-Measurement Topological Anchor / Good-Cover Slicer:
    1) Computes target Good-Cover radius G_win on the raw measurement geodesic manifold G(t).
    2) Chains overlapping submaps with ~1/3 geodesic stride (ensuring rich 3-way overlaps).
    3) Snaps EVERY submap start and end boundary onto the highest-confidence raw measurement
       anchor frame within a +/-20% local transition zone (avoiding motion blur, blank walls,
       and discontinuous blind jumps!).
    """
    g_cum = topo["g_cum_all"]
    anchor_score = topo["anchor_score_all"]
    q_all = topo["q_all"]

    g_total = float(g_cum[-1] - g_cum[0])
    t_total = float(ts[-1] - ts[0])
    n = len(ts)
    if n < min_frames * 2 or t_total < min_dur_sec or g_total < 0.5:
        return {
            "status": "TOO_SHORT",
            "windows": [],
            "g_total": round(g_total, 2),
            "g_win": 0.0,
            "mean_boundary_q": 0.0,
            "mean_seq_q": round(float(q_all.mean()), 3),
        }

    # Target ~5-7 overlapping Good-Cover submaps scaling cleanly with manifold arc length & duration
    # Roughly: stride = G_win / 3 -> K submaps covers (1 + (K-1)/3) * G_win
    # Pick target K in [min_submaps, max_submaps] based on both raw geodesic turnover and duration
    k_by_geo = int(round(3.0 + g_total / 12.0))
    k_by_dur = int(round(t_total / 18.0))
    k_target = int(np.clip(min(k_by_geo, max(min_submaps, k_by_dur)), min_submaps, max_submaps))
    g_win = g_total / (1.0 + (k_target - 1) / 3.0)
    g_stride = g_win / 3.0

    g0 = float(g_cum[0])
    g1 = float(g_cum[-1])
    t_end = float(ts[-1])

    wins = []
    cur_g = g0
    while cur_g < g1 - 1e-6:
        raw_a = int(np.searchsorted(g_cum, cur_g, side="left"))
        if raw_a >= n - min_frames:
            break

        # Snap start boundary to highest-confidence raw anchor (keep first submap anchored near 0)
        if len(wins) == 0:
            a = _snap_to_best_anchor(
                raw_a, 0, int(np.searchsorted(ts, min(ts[0] + 2.0, t_end))), anchor_score, ts
            )
        else:
            snap_lo = int(np.searchsorted(g_cum, max(g0, cur_g - 0.20 * g_stride), side="left"))
            snap_hi = int(np.searchsorted(g_cum, min(g1, cur_g + 0.20 * g_stride), side="right"))
            a = _snap_to_best_anchor(raw_a, snap_lo, snap_hi, anchor_score, ts)
            # Ensure strict forward progress from previous start
            if a <= wins[-1][0] + max(10, min_frames // 3):
                a = min(n - min_frames, wins[-1][0] + max(15, min_frames // 2))

        hi_g = min(float(g_cum[a]) + g_win, g1)
        raw_b = int(np.searchsorted(g_cum, hi_g, side="right"))
        b_min_t = int(np.searchsorted(ts, min(ts[a] + min_dur_sec, t_end), side="right"))
        raw_b = max(raw_b, b_min_t)
        raw_b = min(raw_b, n)

        if raw_b < n:
            snap_b_lo = int(np.searchsorted(ts, max(ts[a] + min_dur_sec, ts[raw_b - 1] - 2.5), side="left"))
            snap_b_hi = int(np.searchsorted(ts, min(ts[a] + max_dur_sec, ts[raw_b - 1] + 2.5, t_end), side="right"))
            b = _snap_to_best_anchor(raw_b - 1, snap_b_lo, snap_b_hi, anchor_score, ts) + 1
        else:
            b = n

        # Enforce hard duration & frame bounds
        if (ts[b - 1] - ts[a]) > max_dur_sec:
            b = int(np.searchsorted(ts, ts[a] + max_dur_sec, side="right"))
        if b - a < min_frames:
            b = min(n, a + min_frames)

        # Guarantee clean overlap >= 3.0s with previous submap!
        if wins:
            prev_b = wins[-1][1]
            ov_sec = float(ts[prev_b - 1] - ts[a])
            if ov_sec < 4.0:
                a_target = int(np.searchsorted(ts, max(ts[wins[-1][0]] + 3.0, ts[prev_b - 1] - 5.0), side="left"))
                a = min(a, a_target)
                b = max(b, int(np.searchsorted(ts, min(ts[a] + min_dur_sec, t_end), side="right")))

        if b - a >= min_frames and (not wins or (a, b) != wins[-1]):
            wins.append((int(a), int(b)))
        if b >= n or hi_g >= g1 - 1e-6 or len(wins) >= max_submaps + 1:
            break

        next_g = float(g_cum[a]) + g_stride
        a_next = int(np.searchsorted(g_cum, next_g, side="left"))
        if a_next <= a:
            a_next = min(n - 1, a + max(15, min_frames // 2))
            next_g = float(g_cum[a_next])

        rem_t = t_end - float(ts[a_next])
        rem_g = g1 - next_g
        if (rem_t < 1.15 * min_dur_sec or rem_g < 0.70 * g_win) and len(wins) >= 3:
            raw_last_a = min(
                int(np.searchsorted(g_cum, max(g0, g1 - g_win), side="left")),
                int(np.searchsorted(ts, max(float(ts[0]), t_end - min_dur_sec), side="left")),
            )
            a_last = _snap_to_best_anchor(
                raw_last_a,
                max(wins[-1][0] + 10, raw_last_a - 25),
                min(wins[-1][1] - 20, raw_last_a + 25),
                anchor_score,
                ts,
            )
            if n - a_last >= min_frames and (a_last, n) != wins[-1]:
                wins.append((int(a_last), int(n)))
            break

        cur_g = next_g

    # Quality stats at chosen boundaries vs sequence average
    b_idxs = []
    for a, b in wins:
        b_idxs.extend([a, min(n - 1, b - 1)])
    mean_bq = float(np.mean(q_all[b_idxs])) if b_idxs else 0.0
    mean_ba = float(np.mean(anchor_score[b_idxs])) if b_idxs else 0.0

    return {
        "status": "OK" if len(wins) >= 4 else "FEW_SUBMAPS",
        "windows": wins,
        "g_total": round(g_total, 2),
        "g_win": round(g_win, 2),
        "g_stride": round(g_stride, 2),
        "mean_seq_q": round(float(q_all.mean()), 3),
        "mean_boundary_q": round(mean_bq, 3),
        "mean_seq_anchor": round(float(anchor_score.mean()), 3),
        "mean_boundary_anchor": round(mean_ba, 3),
    }


def prepare_one_sequence(seq_name: str, materialize_files: bool = True) -> Dict:
    orig_seq = ORIG_ROOT / seq_name
    orig_plan = json.loads((orig_seq / "plan.json").read_text(encoding="utf-8"))
    full = orig_plan["full"]
    rgb_paths = full["rgb_paths"]
    epochs = np.asarray(full["epochs"], dtype=np.float64)
    is_euroc = seq_name.startswith("euroc_")

    topo = compute_raw_measurement_topology(rgb_paths, epochs, sample_hz=5.0)
    sl = slice_m4_topo_good_cover(epochs, topo)
    wins = sl["windows"]
    durs = [round(float(epochs[b - 1] - epochs[a]), 1) for a, b in wins]
    ovs = [round(float(epochs[wins[k][1] - 1] - epochs[wins[k + 1][0]]), 1) for k in range(len(wins) - 1)]

    info = {
        "seq": seq_name,
        "orig_n_sub": len(orig_plan["submaps"]),
        "m4_n_sub": len(wins),
        "g_total": sl["g_total"],
        "g_win": sl["g_win"],
        "dur_min": min(durs) if durs else 0.0,
        "dur_mean": round(float(np.mean(durs)), 1) if durs else 0.0,
        "dur_max": max(durs) if durs else 0.0,
        "ov_min": min(ovs) if ovs else 0.0,
        "durs": durs,
        "ovs": ovs,
        "mean_seq_q": sl["mean_seq_q"],
        "mean_boundary_q": sl["mean_boundary_q"],
        "mean_seq_anchor": sl["mean_seq_anchor"],
        "mean_boundary_anchor": sl["mean_boundary_anchor"],
    }
    if not materialize_files:
        return info

    seq_dir = STREAM_ROOT / seq_name
    if seq_dir.exists():
        shutil.rmtree(seq_dir)
    seq_dir.mkdir(parents=True, exist_ok=True)
    os.symlink(orig_seq / "gt.txt", seq_dir / "gt.txt")

    def materialize(name, a, b):
        idir = seq_dir / "_frames" / name
        idir.mkdir(parents=True, exist_ok=True)
        ts_file = seq_dir / "_frames" / f"{name}_timestamps.txt"
        sub_rgb = rgb_paths[a:b]
        sub_ep = epochs[a:b]
        for idx, r_p in enumerate(sub_rgb):
            os.symlink(r_p, idir / f"{idx:06d}.png")
        with ts_file.open("w", encoding="utf-8") as f:
            f.write("# idx raw_idx epoch_sec\n")
            for idx, t_ep in enumerate(sub_ep):
                f.write(f"{idx} {idx} {float(t_ep):.9f}\n")
        seg = {
            "id": name,
            "img_dir": str(idir),
            "ts_file": str(ts_file),
            "rgb_paths": sub_rgb,
            "epochs": [float(x) for x in sub_ep],
        }
        if is_euroc:
            seg["right_paths"] = full["right_paths"][a:b]
        else:
            seg["depth_paths"] = full["depth_paths"][a:b]
        return seg

    new_plan = dict(orig_plan)
    new_plan["slicing_method"] = "M4_RawMeasurement_TopoAnchor_GoodCover"
    new_plan["m4_meta"] = info
    new_plan["submaps"] = [
        materialize(f"sub0{k}" if k < 10 else f"sub{k}", a, b)
        for k, (a, b) in enumerate(wins)
    ]
    slam_names = (
        ["droid_stereo", "droid_mono", "mast3r_mono", "vggt_mono"]
        if is_euroc
        else ["droid_rgbd", "droid_mono", "mast3r_mono", "vggt_mono"]
    )
    for sn in slam_names:
        src_ft = orig_seq / sn / "full_traj.txt"
        if src_ft.exists():
            dst_dir = seq_dir / sn
            dst_dir.mkdir(parents=True, exist_ok=True)
            os.symlink(src_ft, dst_dir / "full_traj.txt")

    (seq_dir / "plan.json").write_text(json.dumps(new_plan, indent=2), encoding="utf-8")
    return info


def run_droid_for_seq(seq_name: str):
    m16a = _load("m16a", SCRIPTS_DIR / "16a_run_tum_droid.py")
    m18a = _load("m18a", SCRIPTS_DIR / "18a_run_euroc_droid.py")
    seq_dir = STREAM_ROOT / seq_name
    plan = json.loads((seq_dir / "plan.json").read_text(encoding="utf-8"))
    is_euroc = seq_name.startswith("euroc_")
    calib = plan["calib"]
    modes = [("droid_stereo", True), ("droid_mono", False)] if is_euroc else [("droid_rgbd", True), ("droid_mono", False)]
    for mode_name, flag in modes:
        print(f"  [DROID] {seq_name} / {mode_name} ({len(plan['submaps'])} submaps)", flush=True)
        for sm in plan["submaps"]:
            out_d = seq_dir / mode_name / sm["id"]
            if is_euroc:
                m18a.run_droid_euroc_segment(sm, calib, out_d, use_stereo=flag, export_pcd=True)
            else:
                m16a.run_droid_segment(sm, calib, out_d, use_depth=flag, export_pcd=True)
            pth = out_d / "reconstruction.pth"
            if pth.exists():
                pth.unlink()


def mast3r_worker_one_seq(seq_name: str):
    import torch
    import torch.multiprocessing as mp
    mast3r_root = Path("/home/jiji/MASt3R-SLAM")
    os.chdir(mast3r_root)
    sys.path.insert(0, str(mast3r_root))
    tum_m3 = _load("tum_m3", SCRIPTS_DIR / "16b_run_tum_mast3r.py")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_grad_enabled(False)
    device = "cuda:0"
    tum_m3.load_config("config/eval_calib.yaml")
    tum_m3.config["dataset"]["subsample"] = 1
    model = tum_m3.load_mast3r(device=device)
    retriever = tum_m3.load_retriever(model, device=device)

    seq_dir = STREAM_ROOT / seq_name
    plan = json.loads((seq_dir / "plan.json").read_text(encoding="utf-8"))
    slam_root = seq_dir / "mast3r_mono"
    print(f"  [MASt3R] {seq_name} / mast3r_mono ({len(plan['submaps'])} submaps)", flush=True)
    with mp.Manager() as manager:
        for sm in plan["submaps"]:
            tum_m3.run_segment(model, retriever, manager, plan, sm, slam_root / sm["id"], device, export_pcd=True)


def export_compact_cardb_pcds(seq_name: str):
    r18 = _load("r18", SCRIPTS_DIR / "18_render_lio_ablation_snapshots.py")
    cardB = _load("cardB", SCRIPTS_DIR / "10_topology_of_disagreement.py")
    runner = _load("runner", SCRIPTS_DIR / "run_card_ab_linux.py")

    seq_dir = STREAM_ROOT / seq_name
    is_euroc = seq_name.startswith("euroc_")
    domain_dir = PCD_EXPORT_ROOT / ("EuRoC_MAV" if is_euroc else "TUM_RGBD")
    domain_dir.mkdir(parents=True, exist_ok=True)

    slam_specs = (
        [("droid_stereo", True), ("droid_mono", False), ("mast3r_mono", False), ("vggt_mono", False)]
        if is_euroc
        else [("droid_rgbd", True), ("droid_mono", False), ("mast3r_mono", False), ("vggt_mono", False)]
    )
    for sn, is_met in slam_specs:
        sdir = seq_dir / sn
        if not sdir.exists():
            continue
        prim, _ = runner.discover_submaps_in_dir(sdir)
        if len(prim) < 2:
            continue
        out_pcd = domain_dir / f"{seq_name}_{sn}_M4_cardB.pcd"
        try:
            xyz, rgb = r18.build_colored_merged_cloud(f"{seq_name}_{sn}", prim, is_metric=is_met, save_pcd=out_pcd)
            if len(xyz) > 320000:
                rng = np.random.default_rng(42)
                is_gray = (rgb[:, 0] == rgb[:, 1]) & (rgb[:, 1] == rgb[:, 2])
                idx_col = np.flatnonzero(~is_gray)
                idx_gry = np.flatnonzero(is_gray)
                keep_col = idx_col if len(idx_col) <= 160000 else rng.choice(idx_col, 160000, replace=False)
                budget_gry = max(80000, 320000 - len(keep_col))
                keep_gry = idx_gry if len(idx_gry) <= budget_gry else rng.choice(idx_gry, budget_gry, replace=False)
                keep = np.concatenate([keep_gry, keep_col])
                cardB.write_rgb_pcd(out_pcd, xyz[keep], rgb[keep])
                print(f"    [COMPACT PCD] {out_pcd.name}: {len(xyz):,} -> {len(keep):,} pts ({out_pcd.stat().st_size/1e6:.1f} MB)", flush=True)
        except Exception as e:
            print(f"    [WARN PCD] {seq_name}/{sn} export failed: {e}", flush=True)


def eval_one_sequence(seq_name: str) -> List[Dict]:
    tmp_out = STREAM_ROOT / f"_eval_{seq_name}"
    if tmp_out.exists():
        shutil.rmtree(tmp_out)
    tmp_out.mkdir(parents=True, exist_ok=True)
    single_root = STREAM_ROOT / f"_root_{seq_name}"
    if single_root.exists():
        shutil.rmtree(single_root)
    single_root.mkdir(parents=True, exist_ok=True)
    os.symlink(STREAM_ROOT / seq_name, single_root / seq_name)

    subprocess.run(
        [DROID_PY, str(SCRIPTS_DIR / "15_phase2_external_gt_eval.py"),
         "--auto-root", str(single_root), "--out-dir", str(tmp_out)],
        check=True,
    )
    rep = json.loads((tmp_out / "phase2_external_gt_report.json").read_text(encoding="utf-8"))
    shutil.rmtree(tmp_out, ignore_errors=True)
    shutil.rmtree(single_root, ignore_errors=True)
    return rep["runs"]


def aggregate_all_44():
    p15 = _load("p15", SCRIPTS_DIR / "15_phase2_external_gt_eval.py")
    per_seq_dir = OUT_DIR / "per_seq"
    all_runs = []
    for sq in ALL_11_SEQS:
        fp = per_seq_dir / f"{sq}.json"
        if fp.exists():
            all_runs.extend(json.loads(fp.read_text(encoding="utf-8")))
    print(f"\n=== AGGREGATING {len(all_runs)} M4 RUNS ===", flush=True)

    stats = p15.summarize_external_gt_correlations(all_runs)
    p15.write_external_gt_report(all_runs, stats, OUT_DIR)
    m4_rep = json.loads((OUT_DIR / "phase2_external_gt_report.json").read_text(encoding="utf-8"))

    orig_p = Path("/home/jiji/SMdataset/results/phase2_external_gt/phase2_external_gt_report.json")
    m3_p = Path("/home/jiji/SMdataset/results/phase4_m3_44runs/phase2_external_gt_report.json")
    if orig_p.exists() and len(all_runs) >= 40:
        orig_rep = json.loads(orig_p.read_text(encoding="utf-8"))
        m3_rep = json.loads(m3_p.read_text(encoding="utf-8")) if m3_p.exists() else None
        metrics = [
            ("WeylTopo_CardB_Ghost", "Card B Ghost (%)"),
            ("WeylTopo_CardB_FiltrationAUC", "Card B FiltAUC (%)"),
            ("WeylTopo_CardA_Curl", "Card A Curl (%)"),
            ("WeylTopo_CardA_Riem", "Card A K_riem (°)"),
            ("WeylTopo_CardA_Sim3Defect", "Card A Sim3Defect (%)"),
        ]
        md = [
            f"# Full 44-Run 3-Way Slicing Comparison: Legacy (Time) vs M3 (Optical-Flow FOV) vs M4 (Raw-Measurement Topo Anchor) ({len(all_runs)} Runs)",
            "",
            "## 1. Combined 44 Runs — Dimensionless GT Scale Drift Correlation & Rel-ATE (%L) & Pairwise Acc",
            "| Metric | Legacy ρ_Scale | M3 ρ_Scale | **M4 ρ_Scale** | Legacy PairAcc | M3 PairAcc | **M4 PairAcc** |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        oc = orig_rep["correlations"]["metrics"]
        m3c = m3_rep["correlations"]["metrics"] if m3_rep else None
        m4c = m4_rep["correlations"]["metrics"]
        for mk, lbl in metrics:
            o = oc[mk]
            m4 = m4c[mk]
            m3_s = f"{m3c[mk]['rho_vs_gt_scale']:+.3f}" if m3c else "—"
            m3_p_acc = f"{m3c[mk]['per_seq_pair_acc_2cm_pct']:.1f}%" if m3c else "—"
            md.append(
                f"| **{lbl}** | {o['rho_vs_gt_scale']:+.3f} | {m3_s} | **{m4['rho_vs_gt_scale']:+.3f}** | "
                f"{o['per_seq_pair_acc_2cm_pct']:.1f}% | {m3_p_acc} | **{m4['per_seq_pair_acc_2cm_pct']:.1f}%** |"
            )

        for grp, title in [
            ("EuRoC_MAV", "2. EuRoC MAV (20 Runs — Main Benchmark)"),
            ("TUM_RGBD", "3. TUM RGB-D (24 Runs — Close-Range Stress Test)"),
        ]:
            osg = orig_rep["stratified_correlations"][grp]["metrics"]
            m3g = m3_rep["stratified_correlations"][grp]["metrics"] if m3_rep else None
            m4g = m4_rep["stratified_correlations"][grp]["metrics"]
            md += [
                "",
                f"## {title}",
                "| Metric | Legacy ρ_ATE | M3 ρ_ATE | **M4 ρ_ATE** | Legacy ρ_Scale | M3 ρ_Scale | **M4 ρ_Scale** | Legacy PairAcc | M3 PairAcc | **M4 PairAcc** |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
            for mk, lbl in metrics:
                o = osg[mk]
                m4 = m4g[mk]
                m3_ate = f"{m3g[mk]['rho_vs_ate']:+.3f}" if m3g else "—"
                m3_sc = f"{m3g[mk]['rho_vs_gt_scale']:+.3f}" if m3g else "—"
                m3_pa = f"{m3g[mk]['per_seq_pair_acc_2cm_pct']:.1f}%" if m3g else "—"
                md.append(
                    f"| **{lbl}** | {o['rho_vs_ate']:+.3f} | {m3_ate} | **{m4['rho_vs_ate']:+.3f}** | "
                    f"{o['rho_vs_gt_scale']:+.3f} | {m3_sc} | **{m4['rho_vs_gt_scale']:+.3f}** | "
                    f"{o['per_seq_pair_acc_2cm_pct']:.1f}% | {m3_pa} | **{m4['per_seq_pair_acc_2cm_pct']:.1f}%** |"
                )
        out_md = OUT_DIR / "phase4_legacy_vs_m3_vs_m4_44runs.md"
        out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
        print(f"Saved Legacy vs M3 vs M4 44-run comparison -> {out_md}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="Inspect M4 raw-measurement topo plans for all 11 seqs (CPU-only)")
    ap.add_argument("--seqs", nargs="+", default=ALL_11_SEQS)
    ap.add_argument("--droid-one", default=None, help="Internal worker: run DROID on a single sequence in isolated process")
    ap.add_argument("--mast3r-one", default=None, help="Internal worker: run MASt3R on a single sequence")
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()

    if args.droid_one is not None:
        run_droid_for_seq(args.droid_one)
        return

    if args.mast3r_one is not None:
        mast3r_worker_one_seq(args.mast3r_one)
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    per_seq_dir = OUT_DIR / "per_seq"
    per_seq_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        print("=== DRY RUN: M4 (Pure Raw-Measurement Topo Anchor Good-Cover) across all 11 seqs ===", flush=True)
        tot_orig, tot_m4 = 0, 0
        for sq in args.seqs:
            info = prepare_one_sequence(sq, materialize_files=False)
            tot_orig += info["orig_n_sub"]
            tot_m4 += info["m4_n_sub"]
            print(
                f"  {sq:24s}: orig={info['orig_n_sub']:2d} -> M4={info['m4_n_sub']:2d} submaps | "
                f"G_tot={info['g_total']:5.1f} | dur={info['dur_min']:.1f}~{info['dur_max']:.1f}s (min_ov={info['ov_min']:.1f}s) | "
                f"AnchorScore seq={info['mean_seq_anchor']:.3f} -> bnd={info['mean_boundary_anchor']:.3f}",
                flush=True,
            )
        print(f"TOTAL submaps: orig={tot_orig} -> M4={tot_m4}", flush=True)
        return

    if args.aggregate_only:
        aggregate_all_44()
        return

    t_all = time.time()
    for idx, sq in enumerate(args.seqs, 1):
        done_json = per_seq_dir / f"{sq}.json"
        if done_json.exists():
            print(f"[{idx}/{len(args.seqs)}] [SKIP DONE] {sq}", flush=True)
            continue
        t0 = time.time()
        print(f"\n================ [M4 {idx}/{len(args.seqs)}] {sq} ================", flush=True)
        info = prepare_one_sequence(sq, materialize_files=True)
        print(
            f"  [M4 PLAN] {sq}: {info['m4_n_sub']} submaps (G_tot={info['g_total']}, dur={info['dur_min']}~{info['dur_max']}s, "
            f"min_ov={info['ov_min']}s, AnchorScore {info['mean_seq_anchor']:.3f}->{info['mean_boundary_anchor']:.3f})",
            flush=True,
        )

        sub_env = dict(os.environ)
        sub_env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        # 1) DROID (stereo/rgbd + mono) in isolated subprocess so 100% VRAM is freed before MASt3R!
        subprocess.run([DROID_PY, str(Path(__file__).resolve()), "--droid-one", sq], check=True, env=sub_env)
        # 2) MASt3R-SLAM (in mast3r-slam conda env)
        subprocess.run([MAST3R_PY, str(Path(__file__).resolve()), "--mast3r-one", sq], check=True, env=sub_env)
        # 3) VGGT-SLAM 2.0 (in vggt-slam conda env)
        subprocess.run(
            [VGGT_PY, str(SCRIPTS_DIR / "19_run_vggt_slam_submaps.py"),
             "--vggt-repo", VGGT_REPO, "--vggt-python", VGGT_PY,
             "--bench-root", str(STREAM_ROOT), "--seqs", sq, "--skip-full"],
            check=True,
            env=sub_env,
        )
        # 4) Evaluate WeylTopo + True-GT on this sequence
        runs = eval_one_sequence(sq)
        done_json.write_text(json.dumps(runs, indent=2), encoding="utf-8")
        # 5) Export 4 CloudCompare-ready Card B RGB Colored PCDs to Desktop!
        export_compact_cardb_pcds(sq)
        # 6) Immediately clean heavy raw submap scratch for this sequence to keep disk lean!
        shutil.rmtree(STREAM_ROOT / sq, ignore_errors=True)
        print(f"  [COMPLETE M4 {sq}] {len(runs)} runs evaluated & 4 PCDs exported in {(time.time()-t0)/60:.1f} min!", flush=True)

    aggregate_all_44()
    print(f"\n[ALL DONE M4] Full 44-run M4 Topological Anchor batch finished in {(time.time()-t_all)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
