#!/usr/bin/env python3
"""18b_run_euroc_mast3r.py
Phase 3 Task A: Run MASt3R-SLAM (monocular 3D ViT) on all prepared EuRoC MAV sequences
in /home/jiji/Desktop/external_gt_bench/euroc_*/plan.json, loading models ONCE for speed.

Run with:
  /home/jiji/miniconda3/envs/mast3r-slam/bin/python scripts/18b_run_euroc_mast3r.py
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
import numpy as np

MAST3R_ROOT = Path("/home/jiji/MASt3R-SLAM")
BENCH_ROOT = Path("/home/jiji/Desktop/external_gt_bench")

DEFAULT_EUROC_SEQS = [
    "euroc_MH_01_easy",
    "euroc_MH_03_medium",
    "euroc_MH_05_difficult",
    "euroc_V1_02_medium",
    "euroc_V2_02_medium",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", default=DEFAULT_EUROC_SEQS)
    ap.add_argument("--skip-full", action="store_true", help="Skip full-sequence run if VRAM constrained")
    args = ap.parse_args()

    # Reuse Neon's exact battle-tested MASt3R-SLAM segment runner from 16b_run_tum_mast3r.py!
    import importlib.util
    import torch
    import torch.multiprocessing as mp

    os.chdir(MAST3R_ROOT)
    sys.path.insert(0, str(MAST3R_ROOT))
    spec = importlib.util.spec_from_file_location("tum_m3", Path(__file__).resolve().parent / "16b_run_tum_mast3r.py")
    tum_m3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tum_m3)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_grad_enabled(False)
    device = "cuda:0"
    tum_m3.load_config("config/eval_calib.yaml")
    tum_m3.config["dataset"]["subsample"] = 1

    print("Loading MASt3R + Retriever once for EuRoC MAV benchmark...", flush=True)
    model = tum_m3.load_mast3r(device=device)
    retriever = tum_m3.load_retriever(model, device=device)

    with mp.Manager() as manager:
        for seq_name in args.seqs:
            plan_p = BENCH_ROOT / seq_name / "plan.json"
            if not plan_p.exists():
                print(f"[SKIP] Missing EuRoC plan: {plan_p} (run 18a_run_euroc_droid.py --download --prepare-only first)")
                continue
            plan = json.loads(plan_p.read_text(encoding="utf-8"))
            slam_root = BENCH_ROOT / seq_name / "mast3r_mono"
            print(f"\n=== Running {seq_name} / mast3r_mono ({len(plan['submaps'])} submaps) ===", flush=True)
            for sm in plan["submaps"]:
                tum_m3.run_segment(model, retriever, manager, plan, sm, slam_root / sm["id"], device, export_pcd=True)
            if not args.skip_full and plan.get("full"):
                full_dir = slam_root / "_full_run"
                try:
                    tum_m3.run_segment(model, retriever, manager, plan, plan["full"], full_dir, device, export_pcd=False)
                    shutil.copy2(full_dir / "traj_epoch.txt", slam_root / "full_traj.txt")
                except Exception as e:
                    print(f"  [WARN] {seq_name} full_run failed ({e}); 15_phase2_external_gt_eval.py will chain submaps!", flush=True)


if __name__ == "__main__":
    main()
