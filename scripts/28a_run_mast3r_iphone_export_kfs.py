#!/usr/bin/env python3
"""28a_run_mast3r_iphone_export_kfs.py
Runs MASt3R-SLAM (uncalibrated mode) on IMG_6682.MOV extracted frames without spawn deadlock,
and saves the full per-keyframe 3D dump (origins, pW, uimg, conf) for Method A & Method C!
"""
import os
import sys
import time
from pathlib import Path

MAST3R_ROOT = Path("/home/jiji/MASt3R-SLAM")
WORK_DIR = Path("/home/jiji/.gemini/antigravity/brain/8b8e7548-bcfd-4009-af34-30c5e0d7e6f6/scratch/iphone_test")
DUMP_NPZ = WORK_DIR / "mast3r_keyframes_dump.npz"

os.chdir(str(MAST3R_ROOT))
sys.path.insert(0, str(MAST3R_ROOT))

import lietorch
import numpy as np
import torch
import torch.multiprocessing as mp

import main as ms_main  # Proper importable module for spawn target `ms_main.run_backend`!
from mast3r_slam.config import config, load_config
from mast3r_slam.dataloader import load_dataset
import mast3r_slam.evaluate as ms_eval
from mast3r_slam.frame import Mode, SharedKeyframes, SharedStates, create_frame
from mast3r_slam.lietorch_utils import as_SE3
from mast3r_slam.mast3r_utils import load_mast3r, mast3r_inference_mono
from mast3r_slam.multiprocess_utils import new_queue, try_get_msg
from mast3r_slam.tracker import FrameTracker
from mast3r_slam.visualization import WindowMsg


def run_iphone_mast3r():
    mp.set_start_method("spawn", force=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_grad_enabled(False)
    device = "cuda:0"

    load_config("config/eval_no_calib.yaml")
    dataset = load_dataset(str(WORK_DIR / "frames_10fps"))
    dataset.subsample(config["dataset"]["subsample"])  # 568 -> 284 frames (5 fps)
    dataset.save_results = True
    h, w = dataset.get_img_shape()[0]
    print(f"[MASt3R] Loaded {len(dataset)} frames ({w}x{h}) from IMG_6682.MOV", flush=True)

    manager = mp.Manager()
    viz2main = new_queue(manager, True)
    keyframes = SharedKeyframes(manager, h, w)
    states = SharedStates(manager, h, w)

    model = load_mast3r(device=device)
    model.share_memory()
    tracker = FrameTracker(model, keyframes, device)
    last_msg = WindowMsg()

    backend = mp.Process(target=ms_main.run_backend, args=(config, model, states, keyframes, None))
    backend.start()

    t0 = time.time()
    i = 0
    while True:
        mode = states.get_mode()
        if i == len(dataset):
            states.set_mode(Mode.TERMINATED)
            break

        timestamp, img = dataset[i]
        T_WC = lietorch.Sim3.Identity(1, device=device) if i == 0 else states.get_frame().T_WC
        frame = create_frame(i, img, T_WC, img_size=dataset.img_size, device=device)

        if mode == Mode.INIT:
            X_init, C_init = mast3r_inference_mono(model, frame)
            frame.update_pointmap(X_init, C_init)
            keyframes.append(frame)
            states.queue_global_optimization(len(keyframes) - 1)
            states.set_mode(Mode.TRACKING)
            states.set_frame(frame)
            i += 1
            continue

        if mode == Mode.TRACKING:
            add_new_kf, match_info, try_reloc = tracker.track(frame)
            if try_reloc:
                states.set_mode(Mode.RELOC)
            states.set_frame(frame)
        elif mode == Mode.RELOC:
            X, C = mast3r_inference_mono(model, frame)
            frame.update_pointmap(X, C)
            states.set_frame(frame)
            states.queue_reloc()
            while config["single_thread"]:
                with states.lock:
                    if states.reloc_sem.value == 0:
                        break
                time.sleep(0.01)
            add_new_kf = False
        else:
            break

        if add_new_kf:
            keyframes.append(frame)
            states.queue_global_optimization(len(keyframes) - 1)
            while config["single_thread"]:
                with states.lock:
                    if len(states.global_optimizer_tasks) == 0:
                        break
                time.sleep(0.01)

        if i % 30 == 0 and i > 0:
            print(f"  [MASt3R] frame {i}/{len(dataset)} | keyframes={len(keyframes)} | {i/(time.time()-t0):.2f} fps", flush=True)
        i += 1

    # Dump full per-keyframe 3D world pointmaps, camera origins, RGB images, and confidences!
    n_kf = len(keyframes)
    origins, pws, uimgs, confs, frame_ids = [], [], [], [], []
    for k in range(n_kf):
        kf = keyframes[k]
        T_WC_se3 = as_SE3(kf.T_WC).data.cpu().numpy().reshape(-1)
        origins.append(T_WC_se3[:3].astype(np.float32))
        uimg = (kf.uimg.cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        Hk, Wk, _ = uimg.shape
        pW = kf.T_WC.act(kf.X_canon).cpu().numpy().astype(np.float32).reshape(Hk, Wk, 3)
        cf = kf.get_average_conf().cpu().numpy().astype(np.float32).reshape(Hk, Wk)
        pws.append(pW); uimgs.append(uimg); confs.append(cf); frame_ids.append(int(kf.frame_id))

    DUMP_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        DUMP_NPZ,
        origins=np.stack(origins, axis=0),
        pW=np.stack(pws, axis=0),
        uimg=np.stack(uimgs, axis=0),
        conf=np.stack(confs, axis=0),
        frame_ids=np.array(frame_ids, dtype=np.int32),
        c_conf_threshold=np.float32(last_msg.C_conf_threshold),
    )
    print(f"[DUMP] Saved {n_kf} keyframes ({Wk}x{Hk}) -> {DUMP_NPZ} ({DUMP_NPZ.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s!", flush=True)

    # Also save standard trajectory
    save_dir = WORK_DIR / "mast3r_out"
    ms_eval.save_traj(save_dir, "iphone_img6682.txt", dataset.timestamps, keyframes)
    backend.join(timeout=15)
    if backend.is_alive():
        backend.terminate()
    print("[MASt3R] ALL DONE!", flush=True)


if __name__ == "__main__":
    run_iphone_mast3r()
