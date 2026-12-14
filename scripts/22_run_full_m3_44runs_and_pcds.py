#!/usr/bin/env python3
"""22_run_full_m3_44runs_and_pcds.py
Phase 4 Full Unification:
Run ALL 11 External True-GT sequences (5 EuRoC MAV + 6 TUM RGB-D) x 4 SLAMs = 44 runs
under the unified Zero-GT Dimensionless Scene-Turnover slicing rule:
  M3 + min_dur=18s:
    U_win = clip(U_total / 3.0, 3.0, 8.0) FOV, U_stride = U_win / 3.0
    min_dur_sec = 18.0, max_dur_sec = 60.0, min_frames = 40

Streams ONE sequence at a time to protect disk (< 2 GB peak scratch):
  1) Prepare M3 plan + symlinked frames + identical full_traj.txt GT targets
  2) Run DROID (stereo/rgbd + mono), MASt3R-SLAM, VGGT-SLAM 2.0
  3) Evaluate full WeylTopo V2.2 + Baselines + True-GT via 15_phase2_external_gt_eval.py
  4) Export compact CloudCompare Z-up Card B RGB Colored PCDs (~4-6 MB each) to:
       /home/jiji/Desktop/MAP test/01_M3_전체_컬러맵_PCD/<EuRoC_MAV|TUM_RGBD>/
  5) Save per-sequence JSON (resumable!) and remove heavy temporary raw submaps.
  6) Aggregate all 44 runs into final report + stratified 2-row figure + Old vs M3 comparison!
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

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPTS_DIR = Path(__file__).resolve().parent
ORIG_ROOT = Path("/home/jiji/Desktop/external_gt_bench")
STREAM_ROOT = Path("/home/jiji/Desktop/external_gt_bench_m3_stream")
OUT_DIR = Path("/home/jiji/SMdataset/results/phase4_m3_44runs")
PCD_EXPORT_ROOT = Path("/home/jiji/Desktop/MAP test/01_M3_전체_컬러맵_PCD")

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


def slice_m3_unified(
    ts: np.ndarray,
    u_cum: np.ndarray,
    u_win_min: float = 3.0,
    u_win_max: float = 8.0,
    u_min_total: float = 3.5,
    min_dur_sec: float = 18.0,
    max_dur_sec: float = 60.0,
    min_frames: int = 40,
) -> Dict:
    """Official WeylTopo V2.3 Unified M3 Dimensionless Scene-Turnover 3-overlap slicer:
      U_win = clip(U_total / 3.0, 3.0, 8.0) FOV, U_stride = U_win / 3.0
      with min_dur_sec = 18.0s (prevents short-room over-chopping),
      max_dur_sec = 60.0s, min_frames = 40, and U_total < 3.5 TOO_SHORT guard.
    """
    u_total = float(u_cum[-1] - u_cum[0])
    t_total = float(ts[-1] - ts[0])
    if u_total < u_min_total or len(ts) < min_frames * 2 or t_total < min_dur_sec:
        return {"status": "TOO_SHORT", "windows": [], "u_win": 0.0, "u_stride": 0.0, "u_total": round(u_total, 2)}

    u_win = float(np.clip(u_total / 3.0, u_win_min, u_win_max))
    u_stride = u_win / 3.0
    u0 = float(u_cum[0]) + 0.02
    u1 = float(u_cum[-1]) - 0.02
    t_end = float(ts[-1])

    wins = []
    cur = u0
    while cur < u1 - 1e-6:
        a = int(np.searchsorted(u_cum, cur, side="left"))
        if a >= len(ts) - min_frames:
            break
        hi_u = min(cur + u_win, u1)
        b_u = int(np.searchsorted(u_cum, hi_u, side="right"))
        # Enforce min_dur_sec floor (if remaining sequence allows)
        b_min_t = int(np.searchsorted(ts, min(ts[a] + min_dur_sec, t_end), side="right"))
        b = max(b_u, b_min_t)
        b = min(b, len(ts))
        # Enforce max_dur_sec ceiling
        if (ts[b - 1] - ts[a]) > max_dur_sec:
            b = int(np.searchsorted(ts, ts[a] + max_dur_sec, side="right"))
        if b - a < min_frames:
            b = min(len(ts), a + min_frames)
        if b - a >= min_frames and (not wins or (a, b) != wins[-1]):
            wins.append((a, b))
        if b >= len(ts) or hi_u >= u1 - 1e-6:
            break
        # Advance by U_stride, ensuring we don't advance less than ~4.5s on very dense clips
        next_cur = cur + u_stride
        a_next = int(np.searchsorted(u_cum, next_cur, side="left"))
        if a_next <= a:
            a_next = min(len(ts) - 1, a + max(10, min_frames // 3))
            next_cur = float(u_cum[a_next])
        # Avoid tiny tail window; snap clean final window if remaining time < 1.15 * min_dur and remaining U < 0.75 * u_win
        rem_t = t_end - float(ts[a_next])
        rem_u = u1 - next_cur
        if (rem_t < 1.15 * min_dur_sec or rem_u < 0.70 * u_win) and len(wins) >= 3:
            a_last_u = int(np.searchsorted(u_cum, max(u0, u1 - u_win), side="left"))
            a_last_t = int(np.searchsorted(ts, max(float(ts[0]), t_end - min_dur_sec), side="left"))
            a_last = min(a_last_u, a_last_t)
            b_last = len(ts)
            if b_last - a_last >= min_frames and (a_last, b_last) != wins[-1]:
                wins.append((a_last, b_last))
            break
        cur = next_cur

    return {
        "status": "OK" if len(wins) >= 4 else "FEW_SUBMAPS",
        "windows": wins,
        "u_win": round(u_win, 2),
        "u_stride": round(u_stride, 2),
        "u_total": round(u_total, 2),
    }


def prepare_one_sequence(seq_name: str, materialize_files: bool = True) -> Dict:
    m20 = _load("m20", SCRIPTS_DIR / "20_test_auto_slicing_criteria.py")
    orig_seq = ORIG_ROOT / seq_name
    orig_plan = json.loads((orig_seq / "plan.json").read_text(encoding="utf-8"))
    full = orig_plan["full"]
    rgb_paths = full["rgb_paths"]
    epochs = np.asarray(full["epochs"], dtype=np.float64)
    is_euroc = seq_name.startswith("euroc_")

    flow = m20.compute_optical_flow_turnover(rgb_paths, epochs, orig_plan.get("calib"))
    sl = slice_m3_unified(epochs, flow["u_cum"])
    wins = sl["windows"]
    durs = [round(float(epochs[b - 1] - epochs[a]), 1) for a, b in wins]

    info = {
        "seq": seq_name,
        "orig_n_sub": len(orig_plan["submaps"]),
        "m3_n_sub": len(wins),
        "u_total": sl["u_total"],
        "u_win": sl["u_win"],
        "dur_min": min(durs) if durs else 0.0,
        "dur_mean": round(float(np.mean(durs)), 1) if durs else 0.0,
        "dur_max": max(durs) if durs else 0.0,
        "durs": durs,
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
    new_plan["slicing_method"] = "M3_Dimensionless_Scene_Turnover_minDur18s"
    new_plan["m3_meta"] = info
    new_plan["submaps"] = [
        materialize(f"sub0{k}" if k < 10 else f"sub{k}", a, b)
        for k, (a, b) in enumerate(wins)
    ]
    slam_names = ["droid_stereo", "droid_mono", "mast3r_mono", "vggt_mono"] if is_euroc else ["droid_rgbd", "droid_mono", "mast3r_mono", "vggt_mono"]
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
    """Export 4 CloudCompare-ready compact Z-up Card B RGB Colored PCDs (~4-6 MB each) for user inspection."""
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
        out_pcd = domain_dir / f"{seq_name}_{sn}_M3_cardB.pcd"
        try:
            xyz, rgb = r18.build_colored_merged_cloud(f"{seq_name}_{sn}", prim, is_metric=is_met, save_pcd=out_pcd)
            # Keep CloudCompare PCD crisp & compact (~300k pts max -> ~5 MB) while preserving red/cyan/yellow!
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
    """Run 15_phase2_external_gt_eval.py on STREAM_ROOT/<seq> and return its 4 run dicts."""
    tmp_out = STREAM_ROOT / f"_eval_{seq_name}"
    if tmp_out.exists():
        shutil.rmtree(tmp_out)
    tmp_out.mkdir(parents=True, exist_ok=True)
    # Create single-seq root view so 15_phase2_external_gt_eval evaluates only this seq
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
    """Aggregate all per-sequence JSONs into full 44-run report, stratified plot, and Old vs M3 comparison."""
    p15 = _load("p15", SCRIPTS_DIR / "15_phase2_external_gt_eval.py")
    per_seq_dir = OUT_DIR / "per_seq"
    all_runs = []
    for sq in ALL_11_SEQS:
        fp = per_seq_dir / f"{sq}.json"
        if fp.exists():
            all_runs.extend(json.loads(fp.read_text(encoding="utf-8")))
    print(f"\n=== AGGREGATING {len(all_runs)} M3 RUNS ===", flush=True)

    stats = p15.summarize_external_gt_correlations(all_runs)
    p15.write_external_gt_report(all_runs, stats, OUT_DIR)
    m3_rep = json.loads((OUT_DIR / "phase2_external_gt_report.json").read_text(encoding="utf-8"))

    # Compare 44-run Legacy (Manual Time) vs 44-run New (M3 + min_dur=18s)
    orig_p = Path("/home/jiji/SMdataset/results/phase2_external_gt/phase2_external_gt_report.json")
    if orig_p.exists() and len(all_runs) >= 40:
        orig_rep = json.loads(orig_p.read_text(encoding="utf-8"))
        metrics = [
            ("WeylTopo_CardB_Ghost", "Card B Ghost (%)"),
            ("WeylTopo_CardB_FiltrationAUC", "Card B FiltAUC (%)"),
            ("WeylTopo_CardA_Curl", "Card A Curl (%)"),
            ("WeylTopo_CardA_Riem", "Card A K_riem (°)"),
            ("WeylTopo_CardA_Sim3Defect", "Card A Sim3Defect (%)"),
        ]
        md = [
            f"# Full 44-Run Comparison: Legacy (Manual Time) vs Unified `M3 + min_dur=18s` ({len(all_runs)} Runs)",
            "",
            "## 1. Combined 44 Runs — Dimensionless GT Scale Drift Correlation & Pairwise Acc",
            "| Metric | Legacy ρ_Scale (p) | **M3 ρ_Scale (p)** | Legacy PairAcc (≥2cm) | **M3 PairAcc (≥2cm)** |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
        oc, mc = orig_rep["correlations"]["metrics"], m3_rep["correlations"]["metrics"]
        for mk, lbl in metrics:
            o, m = oc[mk], mc[mk]
            md.append(
                f"| **{lbl}** | {o['rho_vs_gt_scale']:+.3f} ({o['p_vs_gt_scale']:.4f}) | **{m['rho_vs_gt_scale']:+.3f} ({m['p_vs_gt_scale']:.4f})** | "
                f"{o['per_seq_pair_acc_2cm_pct']:.1f}% | **{m['per_seq_pair_acc_2cm_pct']:.1f}%** |"
            )

        for grp, title in [("EuRoC_MAV", "2. EuRoC MAV (20 Runs — Main Benchmark)"), ("TUM_RGBD", "3. TUM RGB-D (24 Runs — Close-Range Stress Test)")]:
            osg = orig_rep["stratified_correlations"][grp]["metrics"]
            msg = m3_rep["stratified_correlations"][grp]["metrics"]
            md += [
                "",
                f"## {title}",
                "| Metric | Legacy ρ_ATE | **M3 ρ_ATE** | Legacy ρ_Scale | **M3 ρ_Scale** | Legacy PairAcc (≥2cm) | **M3 PairAcc (≥2cm)** |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
            for mk, lbl in metrics:
                o, m = osg[mk], msg[mk]
                md.append(
                    f"| **{lbl}** | {o['rho_vs_ate']:+.3f} | **{m['rho_vs_ate']:+.3f}** | "
                    f"{o['rho_vs_gt_scale']:+.3f} | **{m['rho_vs_gt_scale']:+.3f}** | "
                    f"{o['per_seq_pair_acc_2cm_pct']:.1f}% | **{m['per_seq_pair_acc_2cm_pct']:.1f}%** |"
                )
        (OUT_DIR / "phase4_legacy_vs_m3_44runs.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        print(f"Saved Legacy vs M3 44-run comparison -> {OUT_DIR / 'phase4_legacy_vs_m3_44runs.md'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="Only inspect M3+minDur18s plans for all 11 seqs")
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
        print("=== DRY RUN: M3 + min_dur=18s plans across all 11 External True-GT sequences ===", flush=True)
        tot_orig, tot_m3 = 0, 0
        for sq in args.seqs:
            info = prepare_one_sequence(sq, materialize_files=False)
            tot_orig += info["orig_n_sub"]
            tot_m3 += info["m3_n_sub"]
            print(
                f"  {sq:24s}: orig={info['orig_n_sub']:2d} -> M3={info['m3_n_sub']:2d} submaps "
                f"(U_tot={info['u_total']:5.1f}, U_win={info['u_win']:.2f}, dur={info['dur_min']:.1f}~{info['dur_max']:.1f}s, avg={info['dur_mean']:.1f}s)",
                flush=True,
            )
        print(f"TOTAL submaps: orig={tot_orig} -> M3={tot_m3}", flush=True)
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
        print(f"\n================ [{idx}/{len(args.seqs)}] {sq} ================", flush=True)
        info = prepare_one_sequence(sq, materialize_files=True)
        print(f"  [PLAN] {sq}: {info['m3_n_sub']} submaps (U_win={info['u_win']}, dur={info['dur_min']}~{info['dur_max']}s)", flush=True)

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
        print(f"  [COMPLETE {sq}] {len(runs)} runs evaluated & 4 PCDs exported in {(time.time()-t0)/60:.1f} min!", flush=True)

    aggregate_all_44()
    print(f"\n[ALL DONE] Full 44-run M3 unification finished in {(time.time()-t_all)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
