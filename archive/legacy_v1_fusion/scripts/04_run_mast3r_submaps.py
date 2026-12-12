#!/usr/bin/env python3
"""Single-process batch runner for MASt3R-SLAM across all planned submaps.
Loads the MASt3R + retrieval models ONCE, then processes every submap synchronously.
"""
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.multiprocessing as mp
import yaml

MAST3R_ROOT = Path("/home/jiji/MASt3R-SLAM")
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

WORK_ROOT = Path("/home/jiji/Desktop/SMdataset/data_2611/map_test_work")
CALIB_YAML = Path("/home/jiji/.gemini/antigravity/brain/8b8e7548-bcfd-4009-af34-30c5e0d7e6f6/scratch/smhandheld_mast3r_calib.yaml")
CONF_THRESH = 1.5


def pack_rgb(rgb_u8: np.ndarray) -> np.ndarray:
    c = rgb_u8.astype(np.uint32)
    return ((c[:, 0] << 16) | (c[:, 1] << 8) | c[:, 2]).view(np.float32)


def write_binary_pcd(path: Path, xyz: np.ndarray, rgb_u8: np.ndarray):
    n = len(xyz)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\n"
        "FIELDS x y z rgb\n"
        "SIZE 4 4 4 4\n"
        "TYPE F F F F\n"
        "COUNT 1 1 1 1\n"
        f"WIDTH {n}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {n}\n"
        "DATA binary\n"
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
        frame,
        add_after_query=False,
        k=config["retrieval"]["k"],
        min_thresh=config["retrieval"]["min_thresh"],
    )
    kf_idx = list(retrieval_inds) if retrieval_inds else []
    if not kf_idx:
        return False
    keyframes.append(frame)
    n_kf = len(keyframes)
    frame_idx = [n_kf - 1] * len(kf_idx)
    if factor_graph.add_factors(
        frame_idx, kf_idx, config["reloc"]["min_match_frac"], is_reloc=config["reloc"]["strict"]
    ):
        retriever.update(
            frame,
            add_after_query=True,
            k=config["retrieval"]["k"],
            min_thresh=config["retrieval"]["min_thresh"],
        )
        keyframes.T_WC[n_kf - 1] = keyframes.T_WC[kf_idx[0]].clone()
        if config["use_calib"]:
            factor_graph.solve_GN_calib()
        else:
            factor_graph.solve_GN_rays()
        return True
    else:
        keyframes.pop_last()
        return False


def do_backend_step(idx, keyframes, factor_graph, retriever):
    kf_idx = []
    if idx > 0:
        kf_idx.append(idx - 1)
    frame = keyframes[idx]
    retrieval_inds = retriever.update(
        frame,
        add_after_query=True,
        k=config["retrieval"]["k"],
        min_thresh=config["retrieval"]["min_thresh"],
    )
    kf_idx += list(retrieval_inds)
    kf_idx = list(set(kf_idx) - {idx})
    if kf_idx:
        frame_idx = [idx] * len(kf_idx)
        factor_graph.add_factors(kf_idx, frame_idx, config["local_opt"]["min_match_frac"])
    if config["use_calib"]:
        factor_graph.solve_GN_calib()
    else:
        factor_graph.solve_GN_rays()


def run_submap(model, retriever, manager, intrinsics_dict, img_dir: str, ts_file: Path, out_dir: Path, device: str):
    t_start = time.time()
    dataset = load_dataset(img_dir)
    subsample = config["dataset"]["subsample"]
    dataset.subsample(subsample)
    h, w = dataset.get_img_shape()[0]

    config["use_calib"] = True
    dataset.use_calibration = True
    dataset.camera_intrinsics = Intrinsics.from_calib(
        dataset.img_size,
        intrinsics_dict["width"],
        intrinsics_dict["height"],
        intrinsics_dict["calibration"],
    )
    K = torch.from_numpy(dataset.camera_intrinsics.K_frame).to(device, dtype=torch.float32)

    keyframes = SharedKeyframes(manager, h, w, buffer=512, device=device)
    keyframes.set_intrinsics(K)
    states = SharedStates(manager, h, w, device=device)

    reset_retriever(retriever)
    factor_graph = FactorGraph(model, keyframes, K, device)
    tracker = FrameTracker(model, keyframes, device)

    # Load exact epoch timestamps for every local frame index
    ts_tbl = np.loadtxt(ts_file, comments="#")
    if ts_tbl.ndim == 1:
        ts_tbl = ts_tbl.reshape(1, -1)
    sub_epochs = ts_tbl[::subsample, 2]
    assert len(sub_epochs) == len(dataset), f"ts mismatch {len(sub_epochs)} vs {len(dataset)}"

    all_rows = []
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
            add_new_kf, match_info, try_reloc = tracker.track(frame)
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

        p = as_SE3(last_T_WC).data.cpu().numpy().reshape(-1)
        all_rows.append(np.concatenate([[sub_epochs[i]], p]))

        if (i + 1) % 50 == 0 or i + 1 == len(dataset):
            fps = (i + 1) / max(1e-6, time.time() - t_start)
            print(f"    frame {i+1}/{len(dataset)}, kfs={len(keyframes)}, fps={fps:.1f}", flush=True)

    # Export keyframe trajectory (globally optimized by FactorGraph!) + PCD
    out_dir.mkdir(parents=True, exist_ok=True)
    kf_rows = []
    pts_list = []
    rgb_list = []
    for k in range(len(keyframes)):
        kf = keyframes[k]
        ep = sub_epochs[kf.frame_id]
        T_se3 = as_SE3(kf.T_WC).data.cpu().numpy().reshape(-1)
        kf_rows.append(np.concatenate([[ep], T_se3]))

        X_c = constrain_points_to_ray(kf.img_shape.flatten()[:2], kf.X_canon[None], kf.K).squeeze(0)
        pW = kf.T_WC.act(X_c).cpu().numpy().reshape(-1, 3)
        col = (kf.uimg.cpu().numpy() * 255).clip(0, 255).astype(np.uint8).reshape(-1, 3)
        valid = kf.get_average_conf().cpu().numpy().astype(np.float32).reshape(-1) > CONF_THRESH
        if valid.any():
            pts_list.append(pW[valid])
            rgb_list.append(col[valid])

    kf_arr = np.array(kf_rows, dtype=np.float64)
    all_arr = np.array(all_rows, dtype=np.float64)
    np.savetxt(out_dir / "traj_epoch.txt", kf_arr, fmt="%.9f")
    np.savetxt(out_dir / "traj_all_epoch.txt", all_arr, fmt="%.9f")

    if pts_list:
        pts_all = np.concatenate(pts_list, axis=0)
        rgb_all = np.concatenate(rgb_list, axis=0)
    else:
        pts_all = np.zeros((0, 3), dtype=np.float32)
        rgb_all = np.zeros((0, 3), dtype=np.uint8)
    write_binary_pcd(out_dir / "raw_filtered.pcd", pts_all, rgb_all)

    elapsed = time.time() - t_start
    print(f"  [SAVED] kfs={len(kf_arr)}, pts={len(pts_all)}, time={elapsed:.1f}s -> {out_dir}", flush=True)

    del factor_graph, tracker, keyframes, states
    torch.cuda.empty_cache()


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_grad_enabled(False)
    device = "cuda:0"

    load_config("config/eval_calib.yaml")
    intrinsics_dict = yaml.safe_load(CALIB_YAML.read_text())

    print("Loading MASt3R + Retriever models once...", flush=True)
    t_load = time.time()
    model = load_mast3r(device=device)
    retriever = load_retriever(model, device=device)
    print(f"Models loaded in {time.time() - t_load:.1f}s", flush=True)

    manager = mp.Manager()
    master = json.loads((WORK_ROOT / "master_plan.json").read_text())
    target_maps = sys.argv[1:] if len(sys.argv) > 1 else list(master.keys())

    for name in target_maps:
        plan = master[name]
        tag = plan["tag"]
        print(f"\n================ MASt3R-SLAM: {name} ({tag}) ================", flush=True)
        for sm in plan["submaps"]:
            sid = sm["id"]
            out_dir = WORK_ROOT / tag / "mast3r" / sid
            pcd = out_dir / "raw_filtered.pcd"
            traj = out_dir / "traj_epoch.txt"
            if pcd.exists() and pcd.stat().st_size > 10000 and traj.exists() and traj.stat().st_size > 100:
                print(f"[SKIP] MASt3R {tag}/{sid} already complete", flush=True)
                continue
            print(f"  Running MASt3R {tag}/{sid} ({sm['num_frames']} raw frames, subsample=2)...", flush=True)
            run_submap(
                model, retriever, manager, intrinsics_dict,
                sm["work_image_dir"], Path(sm["work_timestamps_file"]), out_dir, device
            )


if __name__ == "__main__":
    main()
