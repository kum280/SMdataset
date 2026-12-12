#!/usr/bin/env python3
"""16a_run_tum_droid.py
Prepare overlapping submap splits + run DROID-SLAM in BOTH modes:
  - droid_rgbd (metric RGB-D depth-aided DBA, is_metric=True)
  - droid_mono (pure monocular optical-flow DBA, is_metric=False)
across public TUM RGB-D MoCap True-GT sequences in /home/jiji/Desktop/external_gt_bench/.
Saves standard layout ready for scripts/15_phase2_external_gt_eval.py --auto-root!
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F

SM_ROOT = Path("/home/jiji/Desktop/SMdataset")
DROID_REPO = SM_ROOT / "third_party/DROID-SLAM"
FILTER_PCD = SM_ROOT / "scripts/make_droid_filtered_pcd.py"
BENCH_ROOT = Path("/home/jiji/Desktop/external_gt_bench")

sys.path.insert(0, str(DROID_REPO / "droid_slam"))
from droid import Droid
from lietorch import SE3

# Official TUM RGB-D camera intrinsics (640x480) — using WeylTopo V2 3-overlap protocol (S <= W/3)!
TUM_SEQUENCES = {
    "tum_fr1_room": {
        "raw_dir": "rgbd_dataset_freiburg1_room",
        "calib": [517.3, 516.5, 318.6, 255.3, 0.2624, -0.9531, -0.0054, 0.0026, 1.1633],
        "win_sec": 24.0,
        "stride_sec": 8.0,
        "stride": 2,
    },
    "tum_fr3_long_office": {
        "raw_dir": "rgbd_dataset_freiburg3_long_office_household",
        "calib": [535.4, 539.2, 320.1, 247.6],
        "win_sec": 30.0,
        "stride_sec": 10.0,
        "stride": 3,
    },
    "tum_fr2_large_no_loop": {
        "raw_dir": "rgbd_dataset_freiburg2_large_no_loop",
        "calib": [520.9, 521.0, 325.1, 249.7, 0.2312, -0.7849, -0.0033, -0.0001, 0.9172],
        "win_sec": 36.0,
        "stride_sec": 12.0,
        "stride": 3,
    },
    "tum_fr1_plant": {
        "raw_dir": "rgbd_dataset_freiburg1_plant",
        "calib": [517.3, 516.5, 318.6, 255.3, 0.2624, -0.9531, -0.0054, 0.0026, 1.1633],
        "win_sec": 21.0,
        "stride_sec": 7.0,
        "stride": 2,
    },
    "tum_fr1_floor": {
        "raw_dir": "rgbd_dataset_freiburg1_floor",
        "calib": [517.3, 516.5, 318.6, 255.3, 0.2624, -0.9531, -0.0054, 0.0026, 1.1633],
        "win_sec": 24.0,
        "stride_sec": 8.0,
        "stride": 2,
    },
    "tum_fr2_desk": {
        "raw_dir": "rgbd_dataset_freiburg2_desk",
        "calib": [520.9, 521.0, 325.1, 249.7, 0.2312, -0.7849, -0.0033, -0.0001, 0.9172],
        "win_sec": 33.0,
        "stride_sec": 11.0,
        "stride": 3,
    },
}


def parse_tum_list(txt_path: Path):
    items = []
    for line in txt_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            items.append((float(parts[0]), parts[1]))
    return items


def associate_rgb_depth(raw_dir: Path, stride: int = 3, max_dt: float = 0.05):
    rgb_list = parse_tum_list(raw_dir / "rgb.txt")
    dep_list = parse_tum_list(raw_dir / "depth.txt")
    dep_ts = np.array([x[0] for x in dep_list], dtype=np.float64)

    pairs = []
    for idx in range(0, len(rgb_list), stride):
        t_r, f_r = rgb_list[idx]
        j = int(np.argmin(np.abs(dep_ts - t_r)))
        if abs(dep_ts[j] - t_r) <= max_dt:
            pairs.append((t_r, raw_dir / f_r, raw_dir / dep_list[j][1]))
    return pairs


def plan_3overlap_time_windows(pairs: list, win_sec: float, stride_sec: float):
    """WeylTopo V2 Official 3-Overlap Sliding-Window Protocol (S <= W/3):
    Every consecutive triplet (sub_k, sub_{k+1}, sub_{k+2}) shares >= W - 2*S seconds
    of triple temporal overlap -> F = N - 2 filled 2-simplex triangles with NO bridge needed!
    """
    ts = np.array([x[0] for x in pairs], dtype=np.float64)
    t_start, t_end = float(ts[0]), float(ts[-1])
    wins = []
    cur = t_start
    while True:
        w_hi = min(cur + win_sec, t_end)
        idx = np.flatnonzero((ts >= cur - 1e-6) & (ts <= w_hi + 1e-6))
        if len(idx) >= 30:
            wins.append((int(idx[0]), int(idx[-1]) + 1))
        if w_hi >= t_end - 1.0:
            break
        cur += stride_sec
        if t_end - cur < 0.65 * win_sec and len(wins) >= 3:
            # Extend final window slightly to cover the tail cleanly while preserving triple overlap
            idx_last = np.flatnonzero((ts >= max(t_start, t_end - win_sec) - 1e-6) & (ts <= t_end + 1e-6))
            if len(idx_last) >= 30 and int(idx_last[0]) > wins[-1][0]:
                wins.append((int(idx_last[0]), int(idx_last[-1]) + 1))
            break
    return wins


def prepare_sequence_plan(seq_name: str, cfg: dict):
    raw_dir = BENCH_ROOT / cfg["raw_dir"]
    if not raw_dir.exists():
        print(f"[SKIP] Missing raw directory: {raw_dir}")
        return None
    seq_dir = BENCH_ROOT / seq_name
    seq_dir.mkdir(parents=True, exist_ok=True)
    # Copy MoCap GT to gt.txt so 15_phase2_external_gt_eval.py --auto-root finds it automatically!
    gt_dst = seq_dir / "gt.txt"
    if not gt_dst.exists():
        shutil.copy2(raw_dir / "groundtruth.txt", gt_dst)

    pairs = associate_rgb_depth(raw_dir, stride=cfg["stride"])
    wins = plan_3overlap_time_windows(pairs, cfg["win_sec"], cfg["stride_sec"])
    # Create clean symlinked image folders for MASt3R & DROID reuse
    plan = {
        "seq_name": seq_name,
        "raw_dir": str(raw_dir),
        "calib": cfg["calib"],
        "width": 640,
        "height": 480,
        "total_frames": len(pairs),
        "submaps": [],
        "full": None,
    }

    def materialize(name, sub_pairs):
        idir = seq_dir / "_frames" / name
        if idir.exists():
            shutil.rmtree(idir)
        idir.mkdir(parents=True, exist_ok=True)
        ts_file = seq_dir / "_frames" / f"{name}_timestamps.txt"
        rows = []
        for idx, (t_ep, r_p, d_p) in enumerate(sub_pairs):
            dst_img = idir / f"{idx:06d}.png"
            os.symlink(r_p, dst_img)
            rows.append((idx, idx, t_ep, str(r_p), str(d_p)))
        with ts_file.open("w", encoding="utf-8") as f:
            f.write("# idx raw_idx epoch_sec\n")
            for idx, _, t_ep, _, _ in rows:
                f.write(f"{idx} {idx} {t_ep:.9f}\n")
        return {
            "id": name,
            "img_dir": str(idir),
            "ts_file": str(ts_file),
            "rgb_paths": [x[3] for x in rows],
            "depth_paths": [x[4] for x in rows],
            "epochs": [x[2] for x in rows],
        }

    for k, (a, b) in enumerate(wins):
        plan["submaps"].append(materialize(f"sub0{k}", pairs[a:b]))
    plan["full"] = materialize("full", pairs)
    (seq_dir / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(f"[PLAN] {seq_name}: {len(pairs)} frames -> {len(wins)} submaps ({[(a, b) for a, b in wins]})", flush=True)
    return plan


def run_droid_segment(seg: dict, calib: list, out_dir: Path, use_depth: bool, export_pcd: bool = True):
    out_dir.mkdir(parents=True, exist_ok=True)
    recon = out_dir / "reconstruction.pth"
    pcd = out_dir / "raw_filtered.pcd"
    traj = out_dir / "traj_epoch.txt"
    if traj.exists() and traj.stat().st_size > 100 and ((not export_pcd) or (pcd.exists() and pcd.stat().st_size > 5000)):
        print(f"  [SKIP] {out_dir.parent.name}/{out_dir.name} already done", flush=True)
        return

    t0 = time.time()
    fx, fy, cx, cy = calib[:4]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    dist = np.array(calib[4:], dtype=np.float64) if len(calib) > 4 else None

    args = argparse.Namespace(
        weights=str(DROID_REPO / "droid.pth"),
        buffer=512,
        image_size=[240, 320],
        disable_vis=True,
        beta=0.3,
        filter_thresh=2.0,
        warmup=8,
        keyframe_thresh=3.5,
        frontend_thresh=16.0,
        frontend_window=25,
        frontend_radius=2,
        frontend_nms=1,
        backend_thresh=22.0,
        backend_radius=2,
        backend_nms=3,
        upsample=True,
        stereo=False,
        asynchronous=False,
        frontend_device="cuda",
        backend_device="cuda",
    )

    droid = None
    rgb_paths = seg["rgb_paths"]
    dep_paths = seg["depth_paths"]
    epochs = np.asarray(seg["epochs"], dtype=np.float64)

    for idx, (rp, dp) in enumerate(zip(rgb_paths, dep_paths)):
        img = cv2.imread(rp)
        if dist is not None:
            img = cv2.undistort(img, K, dist)
        h0, w0, _ = img.shape
        h1 = int(h0 * np.sqrt((384 * 512) / (h0 * w0)))
        w1 = int(w0 * np.sqrt((384 * 512) / (h0 * w0)))
        img = cv2.resize(img, (w1, h1))
        img = img[:h1 - h1 % 8, :w1 - w1 % 8]
        img_t = torch.as_tensor(img).permute(2, 0, 1)[None]

        intr = torch.as_tensor([fx, fy, cx, cy], dtype=torch.float32)
        intr[0::2] *= (w1 / w0)
        intr[1::2] *= (h1 / h0)

        dep_t = None
        if use_depth:
            dep = cv2.imread(dp, cv2.IMREAD_ANYDEPTH).astype(np.float32) / 5000.0
            if dist is not None:
                dep = cv2.undistort(dep, K, dist)
            dep_t = torch.as_tensor(dep)
            dep_t = F.interpolate(dep_t[None, None], (h1, w1), mode="nearest").squeeze()
            dep_t = dep_t[:h1 - h1 % 8, :w1 - w1 % 8]

        if droid is None:
            args.image_size = [img_t.shape[2], img_t.shape[3]]
            droid = Droid(args)
        droid.track(idx, img_t, depth=dep_t, intrinsics=intr)

    # Final global bundle adjustment (no extra dense stream needed for keyframes!)
    droid.backend(7)
    droid.backend(12)

    video = droid.video
    t_cnt = video.counter.value
    save_data = {
        "tstamps": video.tstamp[:t_cnt].cpu(),
        "images": video.images[:t_cnt].cpu(),
        "disps": video.disps_up[:t_cnt].cpu(),
        "poses": video.poses[:t_cnt].cpu(),
        "intrinsics": video.intrinsics[:t_cnt].cpu(),
    }
    torch.save(save_data, recon)

    # Export keyframe trajectory in TUM format (t x y z qx qy qz qw)
    twc = SE3(save_data["poses"].float()).inv().data.numpy()
    st = save_data["tstamps"].numpy().astype(int)
    st = np.clip(st, 0, len(epochs) - 1)
    out_arr = np.column_stack([epochs[st], twc])
    np.savetxt(traj, out_arr, fmt="%.9f")

    del droid
    torch.cuda.empty_cache()

    if export_pcd:
        subprocess.run([
            sys.executable, str(FILTER_PCD),
            str(recon), str(pcd),
            "--filter-count", "2",
            "--filter-threshold", "0.025",
        ], check=True)
    # Remove large reconstruction.pth to keep disk lean
    if recon.exists() and (not export_pcd or pcd.exists()):
        recon.unlink()

    print(f"  [DONE] {out_dir.parent.name}/{out_dir.name} ({'RGBD' if use_depth else 'MONO'}): "
          f"kfs={len(out_arr)}, time={time.time()-t0:.1f}s", flush=True)


def main():
    os.chdir(DROID_REPO)
    for seq_name, cfg in TUM_SEQUENCES.items():
        plan = prepare_sequence_plan(seq_name, cfg)
        if plan is None:
            continue
        seq_dir = BENCH_ROOT / seq_name
        for slam_name, use_depth in [("droid_rgbd", True), ("droid_mono", False)]:
            print(f"\n=== Running {seq_name} / {slam_name} ===", flush=True)
            slam_root = seq_dir / slam_name
            for sm in plan["submaps"]:
                run_droid_segment(sm, cfg["calib"], slam_root / sm["id"], use_depth=use_depth, export_pcd=True)
            # Full run (serves as GT ATE target + Card A bridge!)
            full_dir = slam_root / "_full_run"
            run_droid_segment(plan["full"], cfg["calib"], full_dir, use_depth=use_depth, export_pcd=False)
            shutil.copy2(full_dir / "traj_epoch.txt", slam_root / "full_traj.txt")


if __name__ == "__main__":
    main()
