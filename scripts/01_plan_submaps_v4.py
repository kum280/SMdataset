#!/usr/bin/env python3
"""V4 Generalized Adaptive Submap Planner:
Automatically splits ANY indoor/outdoor sequence using:
  1) Depth-normalized travel distance (ds / d_bar >= tau_travel)
  2) Frame / VRAM budget cap (frames <= max_frames)
  3) Automatic sharp-turn avoidance (|dYaw| >= 90 deg within 5s)
  4) Calm-start snap (lowest speed within +/-2s)
If the sequence is short enough not to trigger any split, keeps it as a single submap (N=1)!
"""
import argparse
import json
import os
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def plan_adaptive_v4(
    name: str,
    tag: str,
    img_dir: Path,
    fast_traj_path: Path,
    fast_pcd_path: Path,
    calib_droid: Path,
    work_dir: Path,
    out_dir: Path,
    tau_travel: float = 8.0,
    max_frames: int = 420,
    overlap_ratio: float = 0.33,
    turn_deg_thresh: float = 90.0,
):
    imgs = sorted(img_dir.glob("*.png"), key=lambda p: int(p.stem.split("_")[0]))
    ts_csv = img_dir / "timestamps.csv"
    if ts_csv.exists():
        arr = np.loadtxt(ts_csv, delimiter=",", skiprows=1)
        img_ts = arr[:, 2] / 1e9 if arr.shape[1] >= 3 else arr[:, 1] / 1e9
    else:
        img_ts = np.array([int(p.stem.split("_")[1]) / 1e9 for p in imgs], dtype=np.float64)

    fast = np.loadtxt(fast_traj_path)
    ft = fast[:, 0]
    fpos = fast[:, 1:4]
    frot = Rotation.from_quat(fast[:, 4:8]).as_matrix()
    ds = np.linalg.norm(np.diff(fpos, axis=0), axis=1)
    fcum = np.concatenate([[0.0], np.cumsum(ds)])
    total_dist = float(fcum[-1])
    img_dist = np.interp(img_ts, ft, fcum)
    t0 = float(img_ts[0])

    # 1) Measure effective scene depth d_bar from LiDAR cloud (p75 of point-to-traj distances)
    with fast_pcd_path.open("rb") as f:
        while True:
            l = f.readline()
            if l.startswith(b"POINTS"):
                n_pts = int(l.decode().split()[1])
            if l.startswith(b"DATA"):
                break
        # Sample evenly for speed on 1GB+ PCDs
        raw = np.fromfile(f, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<f4")], count=n_pts)
    step = max(1, len(raw) // 40000)
    xyz_s = np.column_stack([raw["x"][::step], raw["y"][::step], raw["z"][::step]]).astype(np.float64)
    xyz_s = xyz_s[np.isfinite(xyz_s).all(axis=1)]
    d_to_traj, _ = cKDTree(fpos).query(xyz_s)
    d_bar = float(np.percentile(d_to_traj, 75))  # robust effective scene scale (wide hall > corridor > stairs)

    # Adaptive window length L_dist based on depth-normalized travel (clamped sensibly to [12m, 60m])
    L_depth = float(np.clip(tau_travel * d_bar, 12.0, 60.0))

    # Also enforce VRAM frame budget (max_frames)
    avg_m_per_frame = total_dist / max(len(imgs), 1)
    L_vram = max_frames * avg_m_per_frame
    L_target = min(L_depth, L_vram)

    # 2) Detect sharp turns (|dYaw| >= turn_deg_thresh within 5s)
    yaw_u = np.degrees(np.unwrap(np.radians(Rotation.from_matrix(frot).as_euler("xyz")[:, 2])))
    t_rel_f = ft - ft[0]
    turn_windows = []
    for i in range(len(t_rel_f)):
        j = np.searchsorted(t_rel_f, t_rel_f[i] + 5.0)
        if j < len(t_rel_f) and abs(yaw_u[j] - yaw_u[i]) >= turn_deg_thresh:
            if not turn_windows or t_rel_f[i] > turn_windows[-1][1]:
                turn_windows.append([float(t_rel_f[i]), float(t_rel_f[j])])
            else:
                turn_windows[-1][1] = max(turn_windows[-1][1], float(t_rel_f[j]))

    # 3) Compute number of submaps: if total_dist <= 1.15 * L_target and no sharp turns -> N = 1 (no unnecessary split!)
    if total_dist <= 1.15 * L_target and len(imgs) <= max_frames and not turn_windows:
        num_submaps = 1
        L = total_dist
        S = total_dist
    else:
        denom = L_target * (1.0 - overlap_ratio)
        num_submaps = max(2, int(np.ceil((total_dist - L_target) / max(denom, 1.0))) + 1)
        L = total_dist / ((num_submaps - 1) * (1.0 - overlap_ratio) + 1.0)
        S = L * (1.0 - overlap_ratio)

    # Speed profile for calm-start snap (+/- 1.5s)
    dt_f = np.maximum(np.diff(ft), 1e-3)
    speed_f = ds / dt_f
    img_speed = np.interp(img_ts, ft[:-1], speed_f)

    submaps = []
    for k in range(num_submaps):
        d_start = 0.0 if k == 0 else k * S
        d_end = total_dist if k == num_submaps - 1 else min(total_dist, d_start + L)
        i_start = 0 if k == 0 else int(np.searchsorted(img_dist, d_start, side="left"))
        if k > 0:
            # Calm-start snap within +/- 1.5s (approx +/- 8 frames)
            lo = max(0, i_start - 8)
            hi = min(len(imgs) - 20, i_start + 8)
            if hi > lo:
                i_start = int(lo + np.argmin(img_speed[lo:hi]))
        i_end = len(imgs) - 1 if k == num_submaps - 1 else min(len(imgs) - 1, max(i_start + 20, int(np.searchsorted(img_dist, d_end, side="right")) - 1))

        sm_dir = work_dir / "images" / f"sub{k:02d}"
        sm_dir.mkdir(parents=True, exist_ok=True)
        for old in sm_dir.iterdir():
            if old.is_symlink() or old.is_file():
                old.unlink()
        sel = imgs[i_start : i_end + 1]
        sel_ts = img_ts[i_start : i_end + 1]
        for j, src in enumerate(sel):
            os.symlink(src.resolve(), sm_dir / f"{j:06d}.png")
        ts_file = work_dir / "images" / f"sub{k:02d}_timestamps.txt"
        np.savetxt(
            ts_file,
            np.column_stack([np.arange(len(sel)), np.arange(i_start, i_end + 1), sel_ts]),
            fmt=["%d", "%d", "%.9f"],
            header="local_idx source_idx timestamp_sec",
        )

        info = {
            "id": f"sub{k:02d}",
            "index": k,
            "start_frame": i_start,
            "end_frame": i_end,
            "num_frames": i_end - i_start + 1,
            "start_ts": float(img_ts[i_start]),
            "end_ts": float(img_ts[i_end]),
            "start_rel_sec": float(img_ts[i_start] - t0),
            "end_rel_sec": float(img_ts[i_end] - t0),
            "duration_sec": float(img_ts[i_end] - img_ts[i_start]),
            "start_dist_m": float(img_dist[i_start]),
            "end_dist_m": float(img_dist[i_end]),
            "length_m": float(img_dist[i_end] - img_dist[i_start]),
            "work_image_dir": str(sm_dir),
            "work_timestamps_file": str(ts_file),
        }
        if k > 0:
            prev = submaps[-1]
            ov_s, ov_e = max(prev["start_frame"], i_start), min(prev["end_frame"], i_end)
            info["overlap_with_prev"] = {
                "prev_id": prev["id"],
                "num_frames": max(0, ov_e - ov_s + 1),
                "duration_sec": float(max(0.0, img_ts[ov_e] - img_ts[ov_s])) if ov_e >= ov_s else 0.0,
                "dist_m": float(max(0.0, img_dist[ov_e] - img_dist[ov_s])) if ov_e >= ov_s else 0.0,
            }
        submaps.append(info)

    plan = {
        "name": name,
        "tag": tag,
        "v4_adaptive_params": {
            "effective_scene_depth_dbar_m": d_bar,
            "tau_travel": tau_travel,
            "L_depth_m": L_depth,
            "L_vram_m": L_vram,
            "L_final_m": L,
            "stride_m": S,
            "overlap_ratio": overlap_ratio,
            "detected_sharp_turns": turn_windows,
        },
        "total_frames": len(imgs),
        "total_duration_sec": float(img_ts[-1] - img_ts[0]),
        "total_dist_m": total_dist,
        "t0_epoch": t0,
        "image_dir": str(img_dir),
        "calib_droid": str(calib_droid),
        "fast_ref_traj": str(fast_traj_path),
        "fast_ref_pcd": str(fast_pcd_path),
        "submaps": submaps,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "submaps_info.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n")
    (work_dir / "v4_plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n")

    print(f"=== V4 ADAPTIVE PLAN: {name} ({tag}) ===")
    print(f"  total={total_dist:.1f}m, {plan['total_duration_sec']:.1f}s, {len(imgs)}f | d_bar(p75)={d_bar:.2f}m -> L_depth={L_depth:.1f}m, L_vram={L_vram:.1f}m -> N={num_submaps} submaps (L={L:.1f}m, S={S:.1f}m)")
    print(f"  detected_sharp_turns={turn_windows}")
    for sm in submaps:
        ov = sm.get("overlap_with_prev")
        ov_s = f" | ov_prev={ov['dist_m']:.1f}m ({ov['num_frames']}f)" if ov else ""
        print(f"  {sm['id']}: frames[{sm['start_frame']:4d}..{sm['end_frame']:4d}] ({sm['num_frames']:3d}f) t=[{sm['start_rel_sec']:5.1f}..{sm['end_rel_sec']:5.1f}s] d=[{sm['start_dist_m']:5.1f}..{sm['end_dist_m']:5.1f}m] ({sm['length_m']:4.1f}m){ov_s}")


if __name__ == "__main__":
    plan_adaptive_v4(
        name="르상1",
        tag="Renaissance1",
        img_dir=Path("/home/jiji/Desktop/SMdataset/data_2611/droid/renaissance_1/images"),
        fast_traj_path=Path("/home/jiji/Desktop/renaissance1/Renaissance1_FASTLIVO2_lidar_poses.txt"),
        fast_pcd_path=Path("/home/jiji/Desktop/renaissance1/Renaissance1_camera_lidar_full_raw.pcd"),
        calib_droid=Path("/home/jiji/Desktop/SMdataset/data_2611/droid/renaissance_1_calib.txt"),
        work_dir=Path("/home/jiji/Desktop/SMdataset/data_2611/map_test_work/Renaissance1"),
        out_dir=Path("/home/jiji/Desktop/MAP TEST/르상1"),
        tau_travel=12.0,
        max_frames=380,
        overlap_ratio=0.33,
    )
