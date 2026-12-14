#!/usr/bin/env python3
"""21_ab_slicing_full_eval.py
Definitive end-to-end A/B comparison:
  Current (Manual Time-Based Slicing)  vs  New (M3 Dimensionless Scene-Turnover Slicing)
across 4 contrasting True-GT sequences x 4 SLAMs = 16 real full runs:
  - euroc_MH_05_difficult  (variable-speed difficult MAV)
  - euroc_V1_02_medium     (fast-spinning agile MAV, high U/s)
  - tum_fr1_room           (short 45s rapid-turning indoor room)
  - tum_fr2_desk           (slow 99s close-range desktop orbit)
All 4 SLAMs: droid_stereo/rgbd, droid_mono, mast3r_mono, vggt_mono.

Reuses symlinked images + identical full_traj.txt GT targets for exact apples-to-apples
comparison, removes bulky DROID reconstruction.pth after PCD export to keep disk < 500 MB.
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
from scipy.stats import spearmanr

SCRIPTS_DIR = Path(__file__).resolve().parent
ORIG_ROOT = Path("/home/jiji/Desktop/external_gt_bench")
M3_ROOT = Path("/home/jiji/Desktop/external_gt_bench_m3")
OUT_DIR = Path("/home/jiji/SMdataset/results/phase4_auto_slicing")

DROID_PY = "/home/jiji/Desktop/SMdataset/.venv-droid/bin/python"
MAST3R_PY = "/home/jiji/miniconda3/envs/mast3r-slam/bin/python"
VGGT_PY = "/home/jiji/miniconda3/envs/vggt-slam/bin/python"
VGGT_REPO = "/home/jiji/VGGT-SLAM"

TARGET_SEQS = [
    "euroc_MH_05_difficult",
    "euroc_V1_02_medium",
    "tum_fr1_room",
    "tum_fr2_desk",
]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def slice_scene_turnover_v2(
    ts: np.ndarray,
    u_cum: np.ndarray,
    u_win_min: float = 3.0,
    u_win_max: float = 8.0,
    u_min_total: float = 3.5,
    max_dur_sec: float = 60.0,
    min_frames: int = 40,
) -> Dict:
    """Refined M3 Dimensionless Scene-Turnover 3-overlap slicer:
      U_win = clip(U_total / 3.0, 3.0, 8.0) FOV, U_stride = U_win / 3.0
      with max_dur_sec=60s safety cap and min_frames=40 guard.
    """
    u_total = float(u_cum[-1] - u_cum[0])
    if u_total < u_min_total or len(ts) < min_frames * 2:
        return {"status": "TOO_SHORT", "windows": [], "u_win": 0.0, "u_stride": 0.0}

    u_win = float(np.clip(u_total / 3.0, u_win_min, u_win_max))
    u_stride = u_win / 3.0
    u0 = float(u_cum[0]) + 0.02
    u1 = float(u_cum[-1]) - 0.02

    wins = []
    cur = u0
    while cur < u1 - 1e-6:
        hi = min(cur + u_win, u1)
        a = int(np.searchsorted(u_cum, cur, side="left"))
        b = int(np.searchsorted(u_cum, hi, side="right"))
        b = min(b, len(ts))
        # Safety max duration cap (still preserving >= min_frames)
        if b - a >= min_frames and (ts[b - 1] - ts[a]) > max_dur_sec:
            b = int(np.searchsorted(ts, ts[a] + max_dur_sec, side="right"))
        if b - a < min_frames:
            mid = (a + b) // 2
            a = max(0, mid - min_frames // 2)
            b = min(len(ts), a + min_frames)
        if b - a >= min_frames and (not wins or (a, b) != wins[-1]):
            wins.append((a, b))
        if hi >= u1 - 1e-6:
            break
        cur += u_stride
        if u1 - cur < 0.65 * u_win and len(wins) >= 3:
            a_last = int(np.searchsorted(u_cum, max(u0, u1 - u_win), side="left"))
            b_last = min(int(np.searchsorted(u_cum, u1, side="right")), len(ts))
            if b_last - a_last >= min_frames and (a_last, b_last) != wins[-1]:
                wins.append((a_last, b_last))
            break

    return {
        "status": "OK" if len(wins) >= 4 else "FEW_SUBMAPS",
        "windows": wins,
        "u_win": round(u_win, 2),
        "u_stride": round(u_stride, 2),
        "u_total": round(u_total, 2),
    }


def stage_prepare_plans():
    """Materialize M3_ROOT/<seq>/plan.json + symlinked frames + gt.txt + symlinked full_traj.txt."""
    m20 = _load("m20", SCRIPTS_DIR / "20_test_auto_slicing_criteria.py")
    M3_ROOT.mkdir(parents=True, exist_ok=True)
    plan_summary = {}

    for seq_name in TARGET_SEQS:
        orig_seq = ORIG_ROOT / seq_name
        orig_plan = json.loads((orig_seq / "plan.json").read_text(encoding="utf-8"))
        full = orig_plan["full"]
        rgb_paths = full["rgb_paths"]
        epochs = np.asarray(full["epochs"], dtype=np.float64)
        is_euroc = seq_name.startswith("euroc_")

        flow = m20.compute_optical_flow_turnover(rgb_paths, epochs, orig_plan.get("calib"))
        sl = slice_scene_turnover_v2(epochs, flow["u_cum"])
        wins = sl["windows"]
        durs = [round(float(epochs[b - 1] - epochs[a]), 1) for a, b in wins]

        seq_dir = M3_ROOT / seq_name
        seq_dir.mkdir(parents=True, exist_ok=True)
        # Symlink gt.txt
        gt_dst = seq_dir / "gt.txt"
        if gt_dst.exists() or gt_dst.is_symlink():
            gt_dst.unlink()
        os.symlink(orig_seq / "gt.txt", gt_dst)

        def materialize(name, a, b):
            idir = seq_dir / "_frames" / name
            if idir.exists():
                shutil.rmtree(idir)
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
        new_plan["slicing_method"] = "M3_Dimensionless_Scene_Turnover"
        new_plan["m3_meta"] = {
            "u_total_fov": sl["u_total"],
            "u_win_fov": sl["u_win"],
            "u_stride_fov": sl["u_stride"],
            "dur_mean_sec": round(float(np.mean(durs)), 1),
            "dur_list_sec": durs,
        }
        new_plan["submaps"] = [
            materialize(f"sub0{k}" if k < 10 else f"sub{k}", a, b)
            for k, (a, b) in enumerate(wins)
        ]
        # Reuse original full_traj.txt for every SLAM (apples-to-apples identical GT targets!)
        slam_names = ["droid_stereo", "droid_mono", "mast3r_mono", "vggt_mono"] if is_euroc else ["droid_rgbd", "droid_mono", "mast3r_mono", "vggt_mono"]
        for sn in slam_names:
            src_ft = orig_seq / sn / "full_traj.txt"
            if src_ft.exists():
                dst_dir = seq_dir / sn
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst_ft = dst_dir / "full_traj.txt"
                if dst_ft.exists() or dst_ft.is_symlink():
                    dst_ft.unlink()
                os.symlink(src_ft, dst_ft)

        (seq_dir / "plan.json").write_text(json.dumps(new_plan, indent=2), encoding="utf-8")
        plan_summary[seq_name] = {
            "orig_n_sub": len(orig_plan["submaps"]),
            "m3_n_sub": len(wins),
            "u_total": sl["u_total"],
            "u_win": sl["u_win"],
            "m3_dur_mean": round(float(np.mean(durs)), 1),
            "m3_durs": durs,
        }
        print(
            f"[PLAN M3] {seq_name:24s}: orig={len(orig_plan['submaps'])} sub -> "
            f"M3={len(wins)} sub (U_total={sl['u_total']}, U_win={sl['u_win']}, avgW={np.mean(durs):.1f}s)",
            flush=True,
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "ab_m3_plans.json").write_text(json.dumps(plan_summary, indent=2), encoding="utf-8")


def stage_run_droid():
    """Run DROID (stereo/rgbd + mono) on all 4 M3 sequences and delete heavy reconstruction.pth."""
    m16a = _load("m16a", SCRIPTS_DIR / "16a_run_tum_droid.py")
    m18a = _load("m18a", SCRIPTS_DIR / "18a_run_euroc_droid.py")

    for seq_name in TARGET_SEQS:
        seq_dir = M3_ROOT / seq_name
        plan = json.loads((seq_dir / "plan.json").read_text(encoding="utf-8"))
        is_euroc = seq_name.startswith("euroc_")
        calib = plan["calib"]

        modes = [("droid_stereo", True), ("droid_mono", False)] if is_euroc else [("droid_rgbd", True), ("droid_mono", False)]
        for mode_name, flag in modes:
            print(f"\n=== [M3 DROID] {seq_name} / {mode_name} ({len(plan['submaps'])} submaps) ===", flush=True)
            for sm in plan["submaps"]:
                out_d = seq_dir / mode_name / sm["id"]
                if (out_d / "points.pcd").exists() and (out_d / "traj_epoch.txt").exists():
                    print(f"  [SKIP] {mode_name}/{sm['id']} exists", flush=True)
                else:
                    if is_euroc:
                        m18a.run_droid_euroc_segment(sm, calib, out_d, use_stereo=flag, export_pcd=True)
                    else:
                        m16a.run_droid_segment(sm, calib, out_d, use_depth=flag, export_pcd=True)
                # Free heavy reconstruction.pth immediately to protect disk space
                pth = out_d / "reconstruction.pth"
                if pth.exists() and (out_d / "points.pcd").exists():
                    pth.unlink()


def stage_run_mast3r_worker():
    """Executed inside mast3r-slam conda env: run MASt3R-SLAM on all 4 M3 sequences."""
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

    print("\nLoading MASt3R + Retriever once for M3 A/B test...", flush=True)
    model = tum_m3.load_mast3r(device=device)
    retriever = tum_m3.load_retriever(model, device=device)

    with mp.Manager() as manager:
        for seq_name in TARGET_SEQS:
            seq_dir = M3_ROOT / seq_name
            plan = json.loads((seq_dir / "plan.json").read_text(encoding="utf-8"))
            slam_root = seq_dir / "mast3r_mono"
            print(f"\n=== [M3 MASt3R] {seq_name} / mast3r_mono ({len(plan['submaps'])} submaps) ===", flush=True)
            for sm in plan["submaps"]:
                out_d = slam_root / sm["id"]
                if (out_d / "points.pcd").exists() and (out_d / "traj_epoch.txt").exists():
                    print(f"  [SKIP] mast3r_mono/{sm['id']} exists", flush=True)
                else:
                    tum_m3.run_segment(model, retriever, manager, plan, sm, out_d, device, export_pcd=True)


def stage_compare():
    """Run 15_phase2_external_gt_eval.py on M3_ROOT (if needed) and produce exact head-to-head A/B comparison."""
    m3_eval_dir = OUT_DIR / "m3_eval_raw"
    m3_eval_dir.mkdir(parents=True, exist_ok=True)
    m3_json = m3_eval_dir / "phase2_external_gt_report.json"
    if not m3_json.exists():
        subprocess.run(
            [DROID_PY, str(SCRIPTS_DIR / "15_phase2_external_gt_eval.py"),
             "--auto-root", str(M3_ROOT), "--out-dir", str(m3_eval_dir)],
            check=True,
        )

    orig_rep = json.loads(Path("/home/jiji/SMdataset/results/phase2_external_gt/phase2_external_gt_report.json").read_text(encoding="utf-8"))
    m3_rep = json.loads(m3_json.read_text(encoding="utf-8"))

    # Match the exact 16 runs (4 sequences x 4 SLAMs)
    orig_map = {(r["sequence"], r["slam"]): r for r in orig_rep["runs"] if r["sequence"] in TARGET_SEQS}
    m3_map = {(r["sequence"], r["slam"]): r for r in m3_rep["runs"] if r["sequence"] in TARGET_SEQS}
    keys = sorted(set(orig_map.keys()) & set(m3_map.keys()))

    metrics = [
        ("ghost_sheet_pct", "Card B Ghost (%)"),
        ("ghost_filtration_auc_pct", "Card B FiltAUC (%)"),
        ("K_weyl_curl_pct", "Card A Curl (%)"),
        ("K_riem_deg", "Card A K_riem (°)"),
        ("sim3_defect_pct", "Card A Sim3Defect (%)"),
    ]

    def eval_subset(sub_keys, rep_map):
        out = {}
        ates = [rep_map[k]["gt"]["ate_sim3_rmse_m"] * 100.0 for k in sub_keys]
        scls = [rep_map[k]["gt"]["gt_scale_drift_pct"] for k in sub_keys]
        for mk, _ in metrics:
            vals = [rep_map[k]["weyltopo"].get(mk) for k in sub_keys]
            ok_a = [(v, a) for v, a in zip(vals, ates) if v is not None and a is not None and np.isfinite(v) and np.isfinite(a)]
            ok_s = [(v, s) for v, s in zip(vals, scls) if v is not None and s is not None and np.isfinite(v) and np.isfinite(s)]
            ra, pa = spearmanr([x[0] for x in ok_a], [x[1] for x in ok_a]) if len(ok_a) >= 4 else (np.nan, np.nan)
            rs, ps = spearmanr([x[0] for x in ok_s], [x[1] for x in ok_s]) if len(ok_s) >= 4 else (np.nan, np.nan)

            # Within-sequence pairwise rank accuracy (|ΔATE| >= 2cm and All)
            all_tot, all_hit, sig_tot, sig_hit = 0, 0, 0, 0
            by_seq = {}
            for k in sub_keys:
                by_seq.setdefault(k[0], []).append(rep_map[k])
            for sq, rlist in by_seq.items():
                for i in range(len(rlist)):
                    for j in range(i + 1, len(rlist)):
                        vi, vj = rlist[i]["weyltopo"].get(mk), rlist[j]["weyltopo"].get(mk)
                        ai, aj = rlist[i]["gt"]["ate_sim3_rmse_m"] * 100.0, rlist[j]["gt"]["ate_sim3_rmse_m"] * 100.0
                        if None in (vi, vj, ai, aj) or not all(np.isfinite([vi, vj, ai, aj])):
                            continue
                        if abs(ai - aj) < 1e-6:
                            continue
                        hit = int((vi - vj) * (ai - aj) > 0)
                        all_tot += 1
                        all_hit += hit
                        if abs(ai - aj) >= 2.0:
                            sig_tot += 1
                            sig_hit += hit
            out[mk] = {
                "rho_ate": round(float(ra), 3) if np.isfinite(ra) else None,
                "p_ate": round(float(pa), 4) if np.isfinite(pa) else None,
                "rho_scale": round(float(rs), 3) if np.isfinite(rs) else None,
                "p_scale": round(float(ps), 4) if np.isfinite(ps) else None,
                "pair_all": f"{100.0*all_hit/max(all_tot,1):.1f}% ({all_hit}/{all_tot})",
                "pair_2cm": f"{100.0*sig_hit/max(sig_tot,1):.1f}% ({sig_hit}/{sig_tot})",
                "pair_2cm_pct": round(100.0 * sig_hit / max(sig_tot, 1), 1),
            }
        return out

    euroc_keys = [k for k in keys if k[0].startswith("euroc_")]
    tum_keys = [k for k in keys if k[0].startswith("tum_")]

    # Cross-slicing score stability (Spearman between Orig score and M3 score)
    stability = {}
    for mk, _ in metrics:
        vo = [orig_map[k]["weyltopo"].get(mk) for k in keys]
        vm = [m3_map[k]["weyltopo"].get(mk) for k in keys]
        ok = [(a, b) for a, b in zip(vo, vm) if a is not None and b is not None and np.isfinite(a) and np.isfinite(b)]
        r_st, p_st = spearmanr([x[0] for x in ok], [x[1] for x in ok]) if len(ok) >= 4 else (np.nan, np.nan)
        stability[mk] = {"rho": round(float(r_st), 3), "p": round(float(p_st), 5)}

    res = {
        "n_matched_runs": len(keys),
        "all_16": {"orig": eval_subset(keys, orig_map), "m3": eval_subset(keys, m3_map)},
        "euroc_8": {"orig": eval_subset(euroc_keys, orig_map), "m3": eval_subset(euroc_keys, m3_map)},
        "tum_8": {"orig": eval_subset(tum_keys, orig_map), "m3": eval_subset(tum_keys, m3_map)},
        "cross_slicing_stability": stability,
    }
    (OUT_DIR / "ab_slicing_head2head.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    md = [
        f"# Head-to-Head A/B Benchmark: Current (Time-Based) vs New (M3 Scene-Turnover `U`) — {len(keys)} Matched True-GT Runs",
        "",
        "## 1. Combined 16 Matched Runs (2 EuRoC + 2 TUM × 4 SLAMs)",
        "| Metric | Current ρ_ATE | **M3 ρ_ATE** | Current ρ_Scale | **M3 ρ_Scale** | Current PairAcc (≥2cm) | **M3 PairAcc (≥2cm)** | Current↔M3 Stability ρ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mk, lbl in metrics:
        o = res["all_16"]["orig"][mk]
        m = res["all_16"]["m3"][mk]
        st = stability[mk]["rho"]
        md.append(
            f"| **{lbl}** | {o['rho_ate']:+.3f} (p={o['p_ate']:.3f}) | **{m['rho_ate']:+.3f}** (p={m['p_ate']:.3f}) | "
            f"{o['rho_scale']:+.3f} (p={o['p_scale']:.3f}) | **{m['rho_scale']:+.3f}** (p={m['p_scale']:.3f}) | "
            f"{o['pair_2cm']} | **{m['pair_2cm']}** | **{st:+.3f}** |"
        )

    for tag, sub_name in [("euroc_8", "2. EuRoC MAV Subset (8 Runs: MH_05 + V1_02)"), ("tum_8", "3. TUM RGB-D Subset (8 Runs: fr1_room + fr2_desk)")]:
        md += [
            "",
            f"## {sub_name}",
            "| Metric | Current ρ_ATE | **M3 ρ_ATE** | Current ρ_Scale | **M3 ρ_Scale** | Current PairAcc (≥2cm) | **M3 PairAcc (≥2cm)** |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for mk, lbl in metrics:
            o = res[tag]["orig"][mk]
            m = res[tag]["m3"][mk]
            md.append(
                f"| **{lbl}** | {o['rho_ate']:+.3f} | **{m['rho_ate']:+.3f}** | "
                f"{o['rho_scale']:+.3f} | **{m['rho_scale']:+.3f}** | "
                f"{o['pair_2cm']} | **{m['pair_2cm']}** |"
            )

    md += [
        "",
        "## 4. Per-Run Score Side-by-Side (Current → M3)",
        "| Seq | SLAM | GT ATE (cm) | GT Scale (%) | Ghost (Cur→M3) | Curl (Cur→M3) | K_riem (Cur→M3) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for k in keys:
        o, m = orig_map[k], m3_map[k]
        om, mm = o["weyltopo"], m["weyltopo"]
        md.append(
            f"| `{k[0]}` | `{k[1]}` | {o['gt']['ate_sim3_rmse_m']*100:.2f} | {o['gt']['gt_scale_drift_pct']:.2f} | "
            f"{om['ghost_sheet_pct']:.2f}% → {mm['ghost_sheet_pct']:.2f}% | "
            f"{om['K_weyl_curl_pct']:.2f}% → {mm['K_weyl_curl_pct']:.2f}% | "
            f"{om['K_riem_deg']:.2f}° → {mm['K_riem_deg']:.2f}° |"
        )
    out_md = OUT_DIR / "ab_slicing_head2head.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n=== SAVED HEAD-TO-HEAD A/B REPORT: {out_md} ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "prepare", "droid", "mast3r", "vggt", "compare"], default="all")
    args = ap.parse_args()
    t0 = time.time()

    if args.stage in ("all", "prepare"):
        stage_prepare_plans()
    if args.stage in ("all", "droid"):
        stage_run_droid()
    if args.stage == "mast3r":
        stage_run_mast3r_worker()
    elif args.stage == "all":
        subprocess.run([MAST3R_PY, str(Path(__file__).resolve()), "--stage", "mast3r"], check=True)
    if args.stage in ("all", "vggt"):
        subprocess.run(
            [VGGT_PY, str(SCRIPTS_DIR / "19_run_vggt_slam_submaps.py"),
             "--vggt-repo", VGGT_REPO, "--vggt-python", VGGT_PY,
             "--bench-root", str(M3_ROOT), "--seqs", *TARGET_SEQS, "--skip-full"],
            check=True,
        )
    if args.stage in ("all", "compare"):
        stage_compare()

    print(f"\n[DONE stage={args.stage}] elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
