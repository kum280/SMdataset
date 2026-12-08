#!/usr/bin/env python3
"""Plan distance-based overlapping submaps for 1116, 계단, 루프 and prepare image symlinks."""
import json
import os
from pathlib import Path
import numpy as np

OUT_ROOT = Path("/home/jiji/Desktop/MAP TEST")
WORK_ROOT = Path("/home/jiji/Desktop/SMdataset/data_2611/map_test_work")
SM_ROOT = Path("/home/jiji/Desktop/SMdataset/data_2611")
LANG_ROOT = Path("/home/jiji/Desktop/language_1116")

DATASETS = [
    {
        "name": "1116",
        "tag": "Eohakdang1116",
        "bag": SM_ROOT / "mapping/Eohakdang1116.bag",
        "image_dir": SM_ROOT / "droid/Eohakdang1116_full/images",
        "timestamps_csv": SM_ROOT / "droid/Eohakdang1116_full/images/timestamps.csv",
        "calib_droid": SM_ROOT / "droid/Eohakdang_stairs_calib.txt",
        "fast_ref_traj": LANG_ROOT / "1116/Language1116_FASTLIVO2_filter005/pcd/lidar_poses.txt",
        "fast_config": "/workspace/SMdataset/config/smhandheld.yaml",
        "num_submaps": 4,
        "overlap_ratio": 0.35,
    },
    {
        "name": "계단",
        "tag": "Eohakdang_stairs",
        "bag": SM_ROOT / "mapping/Eohakdang_stairs.bag",
        "image_dir": SM_ROOT / "droid/Eohakdang_stairs_full/images",
        "timestamps_csv": None,
        "calib_droid": SM_ROOT / "droid/Eohakdang_stairs_calib.txt",
        "fast_ref_traj": LANG_ROOT / "계단/Language_stairs_FASTLIVO2_filter005_voxel015/pcd/lidar_poses.txt",
        "fast_config": "/workspace/SMdataset/config/smhandheld.yaml",
        "num_submaps": 3,
        "overlap_ratio": 0.40,
    },
    {
        "name": "루프",
        "tag": "Eohakdang_roof",
        "bag": SM_ROOT / "mapping/Eohakdang_roof.bag",
        "image_dir": SM_ROOT / "droid/Eohakdang_roof_full/images",
        "timestamps_csv": None,
        "calib_droid": SM_ROOT / "droid/Eohakdang_roof_calib.txt",
        "fast_ref_traj": LANG_ROOT / "루프/Language_roof_FASTLIVO2_original_lidar_poses.txt",
        "fast_config": "/workspace/SMdataset/config/smhandheld.yaml",
        "num_submaps": 6,
        "overlap_ratio": 0.33,
    },
]


def load_images_and_timestamps(cfg):
    img_dir = cfg["image_dir"]
    imgs = sorted(img_dir.glob("*.png"), key=lambda p: int(p.stem.split("_")[0]))
    if cfg["timestamps_csv"] is not None:
        arr = np.loadtxt(cfg["timestamps_csv"], delimiter=",", skiprows=1)
        # col 0 = index, col 1 = bag_timestamp_ns, col 2 = header_stamp_ns
        ts = arr[:, 2] / 1e9
        assert len(ts) == len(imgs), f"{len(ts)} != {len(imgs)}"
    else:
        ts = np.array([int(p.stem.split("_")[1]) / 1e9 for p in imgs], dtype=np.float64)
    return imgs, ts


def plan_distance_submaps(imgs, img_ts, fast_traj_path, num_submaps, overlap_ratio):
    fast = np.loadtxt(fast_traj_path)
    ft = fast[:, 0]
    fpos = fast[:, 1:4]
    ds = np.linalg.norm(np.diff(fpos, axis=0), axis=1)
    fcum = np.concatenate([[0.0], np.cumsum(ds)])
    total_dist = float(fcum[-1])

    # Interpolate cumulative distance at each image timestamp
    img_dist = np.interp(img_ts, ft, fcum)
    t0 = float(img_ts[0])

    # Compute window length L and stride S such that:
    # (N - 1) * S + L = total_dist, and overlap = L - S = overlap_ratio * L => S = (1 - overlap_ratio) * L
    L = total_dist / ((num_submaps - 1) * (1.0 - overlap_ratio) + 1.0)
    S = L * (1.0 - overlap_ratio)

    submaps = []
    for k in range(num_submaps):
        d_start = 0.0 if k == 0 else k * S
        d_end = total_dist if k == num_submaps - 1 else min(total_dist, d_start + L)

        # Find frame indices covering [d_start, d_end]
        if k == 0:
            i_start = 0
        else:
            i_start = int(np.searchsorted(img_dist, d_start, side="left"))
        if k == num_submaps - 1:
            i_end = len(imgs) - 1
        else:
            i_end = int(np.searchsorted(img_dist, d_end, side="right")) - 1
            i_end = min(max(i_end, i_start + 10), len(imgs) - 1)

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
        }
        if k > 0:
            prev = submaps[-1]
            ov_start = max(prev["start_frame"], i_start)
            ov_end = min(prev["end_frame"], i_end)
            info["overlap_with_prev"] = {
                "prev_id": prev["id"],
                "start_frame": ov_start,
                "end_frame": ov_end,
                "num_frames": max(0, ov_end - ov_start + 1),
                "start_ts": float(img_ts[ov_start]),
                "end_ts": float(img_ts[ov_end]),
                "duration_sec": float(max(0.0, img_ts[ov_end] - img_ts[ov_start])),
                "dist_m": float(max(0.0, img_dist[ov_end] - img_dist[ov_start])),
            }
        submaps.append(info)
    return {
        "total_frames": len(imgs),
        "total_duration_sec": float(img_ts[-1] - img_ts[0]),
        "total_dist_m": total_dist,
        "t0_epoch": t0,
        "window_dist_m": L,
        "stride_dist_m": S,
        "overlap_ratio": overlap_ratio,
        "submaps": submaps,
    }


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    master = {}

    for cfg in DATASETS:
        name = cfg["name"]
        imgs, img_ts = load_images_and_timestamps(cfg)
        plan = plan_distance_submaps(
            imgs, img_ts, cfg["fast_ref_traj"], cfg["num_submaps"], cfg["overlap_ratio"]
        )
        plan["name"] = name
        plan["tag"] = cfg["tag"]
        plan["bag"] = str(cfg["bag"])
        plan["image_dir"] = str(cfg["image_dir"])
        plan["calib_droid"] = str(cfg["calib_droid"])
        plan["fast_config"] = cfg["fast_config"]
        plan["fast_ref_traj"] = str(cfg["fast_ref_traj"])

        # Prepare output directories
        map_out = OUT_ROOT / name
        for sub in ["FASTLIVO2", "DROID", "MASt3R"]:
            (map_out / sub).mkdir(parents=True, exist_ok=True)

        # Prepare symlinked image dirs for each submap
        work_map = WORK_ROOT / cfg["tag"]
        work_map.mkdir(parents=True, exist_ok=True)
        for sm in plan["submaps"]:
            sm_img_dir = work_map / "images" / sm["id"]
            sm_img_dir.mkdir(parents=True, exist_ok=True)
            for old in sm_img_dir.iterdir():
                if old.is_symlink() or old.is_file():
                    old.unlink()
            sel = imgs[sm["start_frame"] : sm["end_frame"] + 1]
            sel_ts = img_ts[sm["start_frame"] : sm["end_frame"] + 1]
            for j, src in enumerate(sel):
                os.symlink(src.resolve(), sm_img_dir / f"{j:06d}.png")
            np.savetxt(
                work_map / "images" / f"{sm['id']}_timestamps.txt",
                np.column_stack([np.arange(len(sel)), np.arange(sm["start_frame"], sm["end_frame"] + 1), sel_ts]),
                fmt=["%d", "%d", "%.9f"],
                header="local_idx source_idx timestamp_sec",
            )
            sm["work_image_dir"] = str(sm_img_dir)
            sm["work_timestamps_file"] = str(work_map / "images" / f"{sm['id']}_timestamps.txt")

        (map_out / "submaps_info.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n")
        master[name] = plan

        print(f"\n=== {name} ({cfg['tag']}) | total={plan['total_dist_m']:.1f}m, {plan['total_duration_sec']:.1f}s, {plan['total_frames']} frames ===")
        for sm in plan["submaps"]:
            ov = sm.get("overlap_with_prev")
            ov_str = f" | ov_prev={ov['dist_m']:.1f}m ({ov['duration_sec']:.1f}s, {ov['num_frames']}f)" if ov else ""
            print(
                f"  {sm['id']}: frames[{sm['start_frame']:4d}..{sm['end_frame']:4d}] ({sm['num_frames']:3d}f) "
                f"t=[{sm['start_rel_sec']:5.1f}..{sm['end_rel_sec']:5.1f}s] ({sm['duration_sec']:4.1f}s) "
                f"d=[{sm['start_dist_m']:5.1f}..{sm['end_dist_m']:5.1f}m] ({sm['length_m']:4.1f}m){ov_str}"
            )

    (WORK_ROOT / "master_plan.json").write_text(json.dumps(master, indent=2, ensure_ascii=False) + "\n")
    print(f"\nSaved master plan to {WORK_ROOT / 'master_plan.json'}")


if __name__ == "__main__":
    main()
