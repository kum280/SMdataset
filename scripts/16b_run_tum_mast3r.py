#!/usr/bin/env python3
"""16b_run_tum_mast3r.py
Run MASt3R-SLAM (monocular 3D ViT) on the prepared TUM RGB-D submaps + full sequences
in /home/jiji/Desktop/external_gt_bench/, loading models ONCE for maximum speed.
Run with: /home/jiji/miniconda3/envs/mast3r-slam/bin/python scripts/16b_run_tum_mast3r.py
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.multiprocessing as mp

MAST3R_ROOT = Path("/home/jiji/MASt3R-SLAM")
BENCH_ROOT = Path("/home/jiji/Desktop/external_gt_bench")
os.chdir(MAST3R_ROOT)
sys.path.insert(0, str(MAST3R_ROOT))

import lietorch
from mast3r_slam.config import load_config, config
from mast3r_slam.dataloader import Intrinsics, load_dataset
from mast3r_slam.frame import Mode, SharedKeyframes, SharedStates, create_frame
from mast3r_slam.geometry import constrain_points_to_ray
from mast3r_slam.global_opt import FactorGraph
from mast3r_slam.lietorch_utils import as_SE3
from mast3r_slam.mast3r_utils import load_mast3r, load_retriever, mast3r_inference_mono
from mast3r_slam.tracker import FrameTracker

CONF_THRESH = 1.5


def pack_rgb(rgb_u8: np.ndarray) -> np.ndarray:
    packed = (
        (rgb_u8[:, 0].astype(np.uint32) << 16)
        | (rgb_u8[:, 1].astype(np.uint32) << 8)
        | rgb_u8[:, 2].astype(np.uint32)
    )
    return packed.view(np.float32)


def write_binary_pcd(path: Path, xyz: np.ndarray, rgb_u8: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(xyz)
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\nFIELDS x y z rgb\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\n"
        f"WIDTH {n}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA binary\n"
    ).encode("ascii")
    arr = np.empty(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<f4")])
    if n > 0:
        arr["x"], arr["y"], arr["z"] = xyz[:, 0].astype("<f4"), xyz[:, 1].astype("<f4"), xyz[:, 2].astype("<f4")
        arr["rgb"] = pack_rgb(rgb_u8)
    with path.open("wb") as f:
        f.write(header)
        if n > 0:
            arr.tofile(f)


def reset_retriever(retriever):
    retriever.ivf_builder = retriever.asmk.create_ivf_builder()
    retriever.kf_counter = 0
    retriever.kf_ids = []


def do_relocalization(frame, keyframes, factor_graph, retriever):
    retrieval_inds = retriever.update(
        frame, add_after_query=False, k=config["retrieval"]["k"], min_thresh=config["retrieval"]["min_thresh"],
    )
    kf_idx = list(retrieval_inds) if retrieval_inds else []
    if not kf_idx:
        return False
    keyframes.append(frame)
    n_kf = len(keyframes)
    frame_idx = [n_kf - 1] * len(kf_idx)
    if factor_graph.add_factors(frame_idx, kf_idx, config["reloc"]["min_match_frac"], is_reloc=config["reloc"]["strict"]):
        retriever.update(frame, add_after_query=True, k=config["retrieval"]["k"], min_thresh=config["retrieval"]["min_thresh"])
        keyframes.T_WC[n_kf - 1] = keyframes.T_WC[kf_idx[0]].clone()
        factor_graph.solve_GN_calib()
        return True
    keyframes.pop_last()
    return False


def do_backend_step(idx, keyframes, factor_graph, retriever):
    kf_idx = [idx - 1] if idx > 0 else []
    frame = keyframes[idx]
    retrieval_inds = retriever.update(
        frame, add_after_query=True, k=config["retrieval"]["k"], min_thresh=config["retrieval"]["min_thresh"],
    )
    kf_idx = list(set(kf_idx + (list(retrieval_inds) if retrieval_inds else [])) - {idx})
    if kf_idx:
        factor_graph.add_factors(kf_idx, [idx] * len(kf_idx), config["local_opt"]["min_match_frac"])
    factor_graph.solve_GN_calib()


def run_segment(model, retriever, manager, plan: dict, seg: dict, out_dir: Path, device: str, export_pcd: bool = True):
    out_dir.mkdir(parents=True, exist_ok=True)
    traj_p = out_dir / "traj_epoch.txt"
    pcd_p = out_dir / "raw_filtered.pcd"
    if traj_p.exists() and traj_p.stat().st_size > 100 and ((not export_pcd) or (pcd_p.exists() and pcd_p.stat().st_size > 5000)):
        print(f"  [SKIP] mast3r/{out_dir.name} already done", flush=True)
        return

    t_start = time.time()
    dataset = load_dataset(seg["img_dir"])
    h, w = dataset.get_img_shape()[0]
    config["use_calib"] = True
    dataset.use_calibration = True
    dataset.camera_intrinsics = Intrinsics.from_calib(
        dataset.img_size, plan["width"], plan["height"], plan["calib"],
    )
    K = torch.from_numpy(dataset.camera_intrinsics.K_frame).to(device, dtype=torch.float32)

    keyframes = SharedKeyframes(manager, h, w, buffer=512, device=device)
    keyframes.set_intrinsics(K)
    states = SharedStates(manager, h, w, device=device)
    reset_retriever(retriever)
    factor_graph = FactorGraph(model, keyframes, K, device)
    tracker = FrameTracker(model, keyframes, device)

    sub_epochs = np.asarray(seg["epochs"], dtype=np.float64)
    mode = Mode.INIT
    last_T_WC = lietorch.Sim3.Identity(1, device=device)

    for i in range(len(dataset)):
        _, img = dataset[i]
        T_WC = lietorch.Sim3.Identity(1, device=device) if i == 0 else last_T_WC
        frame = create_frame(i, img, T_WC, img_size=dataset.img_size, device=device)
        if mode == Mode.INIT:
            X_init, C_init = mast3r_inference_mono(model, frame)
            frame.update_pointmap(X_init, C_init)
            keyframes.append(frame)
            do_backend_step(len(keyframes) - 1, keyframes, factor_graph, retriever)
            mode = Mode.TRACKING
            last_T_WC = frame.T_WC
        elif mode == Mode.TRACKING:
            add_new_kf, _, try_reloc = tracker.track(frame)
            if try_reloc:
                mode = Mode.RELOC
            last_T_WC = frame.T_WC
            if add_new_kf and len(keyframes) < 500:
                keyframes.append(frame)
                do_backend_step(len(keyframes) - 1, keyframes, factor_graph, retriever)
                last_T_WC = keyframes[len(keyframes) - 1].T_WC
        elif mode == Mode.RELOC:
            X, C = mast3r_inference_mono(model, frame)
            frame.update_pointmap(X, C)
            if do_relocalization(frame, keyframes, factor_graph, retriever):
                mode = Mode.TRACKING
                last_T_WC = keyframes[len(keyframes) - 1].T_WC
            else:
                last_T_WC = frame.T_WC

    kf_rows, pts_list, rgb_list = [], [], []
    for k in range(len(keyframes)):
        kf = keyframes[k]
        ep = sub_epochs[kf.frame_id]
        T_se3 = as_SE3(kf.T_WC).data.cpu().numpy().reshape(-1)
        kf_rows.append(np.concatenate([[ep], T_se3]))
        if export_pcd:
            X_c = constrain_points_to_ray(kf.img_shape.flatten()[:2], kf.X_canon[None], kf.K).squeeze(0)
            pW = kf.T_WC.act(X_c).cpu().numpy().reshape(-1, 3)
            col = (kf.uimg.cpu().numpy() * 255).clip(0, 255).astype(np.uint8).reshape(-1, 3)
            valid = kf.get_average_conf().cpu().numpy().astype(np.float32).reshape(-1) > CONF_THRESH
            if valid.any():
                pts_list.append(pW[valid])
                rgb_list.append(col[valid])

    np.savetxt(traj_p, np.array(kf_rows, dtype=np.float64), fmt="%.9f")
    if export_pcd:
        pts_all = np.concatenate(pts_list, axis=0) if pts_list else np.zeros((0, 3), dtype=np.float32)
        rgb_all = np.concatenate(rgb_list, axis=0) if rgb_list else np.zeros((0, 3), dtype=np.uint8)
        write_binary_pcd(pcd_p, pts_all, rgb_all)

    print(f"  [DONE] mast3r/{out_dir.name}: kfs={len(kf_rows)}, time={time.time()-t_start:.1f}s", flush=True)
    del factor_graph, tracker, keyframes, states
    torch.cuda.empty_cache()


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_grad_enabled(False)
    device = "cuda:0"
    load_config("config/eval_calib.yaml")
    config["dataset"]["subsample"] = 1

    print("Loading MASt3R + Retriever once...", flush=True)
    model = load_mast3r(device=device)
    retriever = load_retriever(model, device=device)

    with mp.Manager() as manager:
        for seq_name in [
            "tum_fr1_room", "tum_fr3_long_office", "tum_fr2_large_no_loop",
            "tum_fr1_plant", "tum_fr1_floor", "tum_fr2_desk",
        ]:
            plan_p = BENCH_ROOT / seq_name / "plan.json"
            if not plan_p.exists():
                print(f"[SKIP] Missing plan: {plan_p}")
                continue
            plan = json.loads(plan_p.read_text(encoding="utf-8"))
            slam_root = BENCH_ROOT / seq_name / "mast3r_mono"
            print(f"\n=== Running {seq_name} / mast3r_mono ===", flush=True)
            for sm in plan["submaps"]:
                run_segment(model, retriever, manager, plan, sm, slam_root / sm["id"], device, export_pcd=True)
            full_dir = slam_root / "_full_run"
            run_segment(model, retriever, manager, plan, plan["full"], full_dir, device, export_pcd=False)
            shutil.copy2(full_dir / "traj_epoch.txt", slam_root / "full_traj.txt")


if __name__ == "__main__":
    main()
