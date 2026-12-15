#!/usr/bin/env python3
"""24_run_m4_smdataset_4slam.py
Run M4 (Pure Raw-Measurement Topological Anchor / Good-Cover Slicing) across ALL 4 SLAMs:
  1. FAST-LIVO2 (LiDAR-Visual-Inertial, Docker ROS1)
  2. DROID-SLAM (Monocular Dense BA)
  3. MASt3R-SLAM (3D ViT Foundation)
  4. VGGT-SLAM 2.0 (SL(4) Feed-Forward)
on SMdataset real-world recordings (direct from raw ROS2 .db3 bags!):
  - Eohakdang1116  (126s indoor corridor)
  - Eohakdang_roof (228s closed rooftop loop)
  - ch_5th         (176s 5th-floor indoor hallway)

Exports:
  - 12 Compact CloudCompare Z-up Card B RGB Colored PCDs (~4-6 MB each) to:
      /home/jiji/Desktop/MAP test/02_M4_위상앵커_컬러맵_PCD/SMdataset/
  - Complete Legacy vs M4 4-SLAM comparison report to:
      /home/jiji/SMdataset/results/phase4_m4_smdataset_4slam/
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
from typing import Dict, List, Tuple

import cv2
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
M4_SM_ROOT = Path("/home/jiji/Desktop/smdataset_m4_work")
BAG_CACHE = M4_SM_ROOT / "_ros1_bags"
OUT_DIR = Path("/home/jiji/SMdataset/results/phase4_m4_smdataset_4slam")
PCD_EXPORT_DIR = Path("/home/jiji/Desktop/MAP test/02_M4_위상앵커_컬러맵_PCD/SMdataset")

DROID_PY = "/home/jiji/Desktop/SMdataset/.venv-droid/bin/python"
ROSBAGS_CONVERT = "/home/jiji/Desktop/SMdataset/.venv-droid/bin/rosbags-convert"
MAST3R_PY = "/home/jiji/miniconda3/envs/mast3r-slam/bin/python"
VGGT_PY = "/home/jiji/miniconda3/envs/vggt-slam/bin/python"
VGGT_REPO = "/home/jiji/VGGT-SLAM"

DOCKER_COMPOSE = Path("/home/jiji/Desktop/SMdataset/docker/fast-livo2-ros1/docker-compose.yml")
DOCKER_IMAGE = "fast-livo2-ros1-fast_livo2:latest"
LIVO_CAMERA = "/workspace/SMdataset/third_party/FAST-LIVO2/config/camera_pinhole.yaml"

SM_CALIB = [760.243114, 758.222330, 627.103694, 515.409714, -0.040835587, 0.058647315, 0.000056718, -0.000119693]

SCENES = {
    "Eohakdang1116": {
        "ros2_dir": Path("/home/jiji/Desktop/SMdataset/1116/어학당1116"),
        "livo_cfg": "/workspace/SMdataset/config/smhandheld.yaml",
    },
    "Eohakdang_roof": {
        "ros2_dir": Path("/home/jiji/Desktop/SMdataset/1116/어학당 루프"),
        "livo_cfg": "/workspace/SMdataset/config/smhandheld.yaml",
    },
    "Eohakdang_stairs": {
        "ros2_dir": Path("/home/jiji/Desktop/SMdataset/1116/어학당 계단"),
        "livo_cfg": "/workspace/SMdataset/config/smhandheld.yaml",
    },
    "Room_310D": {
        "ros2_dir": Path("/home/jiji/Desktop/SMdataset/1116/310D"),
        "livo_cfg": "/workspace/SMdataset/config/smhandheld.yaml",
    },
    "ch_5th": {
        "ros2_dir": Path("/home/jiji/Desktop/livox_db3/ch_5th"),
        "livo_cfg": "/workspace/SMdataset/config/smhandheld.yaml",
    },
    "Library_basement_5Hz": {
        "ros2_dir": Path("/home/jiji/Desktop/SMdataset/data_2611/도서관지하_gain20_20000_3"),
        "livo_cfg": "/workspace/SMdataset/config/smhandheld.yaml",
    },
    "Logging_261117": {
        "ros2_dir": Path("/home/jiji/Desktop/livox_db3/Logging_261117_161750"),
        "livo_cfg": "/workspace/SMdataset/config/smhandheld.yaml",
    },
}


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def extract_images_from_ros2(scene: str) -> Tuple[List[str], np.ndarray]:
    """Extract /camera/color/image_raw directly from ROS2 .db3 bag into M4_SM_ROOT/<scene>/_raw_images."""
    from rosbags.rosbag2 import Reader
    from rosbags.typesys import Stores, get_typestore

    raw_dir = M4_SM_ROOT / scene / "_raw_images"
    meta_json = M4_SM_ROOT / scene / "_raw_images_meta.json"
    if meta_json.exists():
        meta = json.loads(meta_json.read_text(encoding="utf-8"))
        if len(meta["paths"]) > 100 and Path(meta["paths"][0]).exists():
            return meta["paths"], np.asarray(meta["epochs"], dtype=np.float64)

    raw_dir.mkdir(parents=True, exist_ok=True)
    ros2_dir = SCENES[scene]["ros2_dir"]
    print(f"  [EXTRACT] Extracting images from ROS2 {ros2_dir} ...", flush=True)
    t0 = time.time()
    ts_store = get_typestore(Stores.ROS2_HUMBLE)
    paths, epochs = [], []

    with Reader(str(ros2_dir)) as reader:
        idx = 0
        for conn, t_ns, raw in reader.messages():
            if conn.topic != "/camera/color/image_raw":
                continue
            msg = ts_store.deserialize_cdr(raw, conn.msgtype)
            buf = np.frombuffer(msg.data, dtype=np.uint8)
            enc = msg.encoding.lower()
            if enc in ("bayer_rggb8", "rggb8"):
                img = cv2.cvtColor(buf.reshape(msg.height, msg.width), cv2.COLOR_BAYER_RG2BGR)
            elif enc == "bgr8":
                img = buf.reshape(msg.height, msg.width, 3)
            elif enc == "rgb8":
                img = cv2.cvtColor(buf.reshape(msg.height, msg.width, 3), cv2.COLOR_RGB2BGR)
            elif enc in ("mono8", "8uc1"):
                img = cv2.cvtColor(buf.reshape(msg.height, msg.width), cv2.COLOR_GRAY2BGR)
            else:
                raise RuntimeError(f"Unsupported encoding: {msg.encoding}")

            ep = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
            if ep < 1e8:
                ep = float(t_ns) * 1e-9
            out_p = raw_dir / f"{idx:06d}.jpg"
            cv2.imwrite(str(out_p), img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            paths.append(str(out_p))
            epochs.append(ep)
            idx += 1

    meta_json.write_text(json.dumps({"paths": paths, "epochs": epochs}), encoding="utf-8")
    print(f"  [EXTRACT] {scene}: {len(paths)} frames ({epochs[-1]-epochs[0]:.1f}s) in {time.time()-t0:.1f}s", flush=True)
    return paths, np.asarray(epochs, dtype=np.float64)


def prepare_scene_plan(scene: str, materialize: bool = True) -> Dict:
    m23 = _load("m23", SCRIPTS_DIR / "23_run_full_m4_topo_anchor_44runs.py")
    rgb_paths, epochs = extract_images_from_ros2(scene)
    topo = m23.compute_raw_measurement_topology(rgb_paths, epochs, sample_hz=5.0)
    sl = m23.slice_m4_topo_good_cover(
        epochs, topo, min_dur_sec=18.0, max_dur_sec=60.0, min_frames=40, min_submaps=4, max_submaps=8
    )
    wins = sl["windows"]
    durs = [round(float(epochs[b - 1] - epochs[a]), 1) for a, b in wins]
    info = {
        "scene": scene,
        "total_frames": len(rgb_paths),
        "duration_sec": round(float(epochs[-1] - epochs[0]), 1),
        "n_submaps": len(wins),
        "g_total": sl["g_total"],
        "g_win": sl["g_win"],
        "mean_boundary_q": sl["mean_boundary_q"],
        "mean_seq_q": sl["mean_seq_q"],
        "durs": durs,
        "windows": wins,
    }
    if not materialize:
        return info

    seq_dir = M4_SM_ROOT / scene
    seq_dir.mkdir(parents=True, exist_ok=True)

    def mat_seg(name: str, a: int, b: int):
        idir = seq_dir / "_frames" / name
        if idir.exists():
            shutil.rmtree(idir)
        idir.mkdir(parents=True, exist_ok=True)
        ts_file = seq_dir / "_frames" / f"{name}_timestamps.txt"
        sub_rgb = rgb_paths[a:b]
        sub_ep = epochs[a:b]
        for idx, rp in enumerate(sub_rgb):
            os.symlink(rp, idir / f"{idx:06d}.png")
        with ts_file.open("w", encoding="utf-8") as f:
            f.write("# idx raw_idx epoch_sec\n")
            for idx, ep in enumerate(sub_ep):
                f.write(f"{idx} {idx} {float(ep):.9f}\n")
        return {
            "id": name,
            "img_dir": str(idir),
            "ts_file": str(ts_file),
            "rgb_paths": sub_rgb,
            "depth_paths": [None] * len(sub_rgb),
            "epochs": [float(x) for x in sub_ep],
            "t_start": float(sub_ep[0]),
            "t_end": float(sub_ep[-1]),
        }

    plan = {
        "seq_name": scene,
        "dataset": "SMdataset",
        "slicing_method": "M4_RawMeasurement_Topo_Anchor",
        "width": 1280,
        "height": 1024,
        "calib": SM_CALIB,
        "total_frames": len(rgb_paths),
        "m4_meta": info,
        "submaps": [mat_seg(f"sub0{k}" if k < 10 else f"sub{k}", a, b) for k, (a, b) in enumerate(wins)],
    }
    (seq_dir / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    return info


def ensure_ros1_bag(scene: str) -> Path:
    BAG_CACHE.mkdir(parents=True, exist_ok=True)
    bag_path = BAG_CACHE / f"{scene}.bag"
    if bag_path.exists() and bag_path.stat().st_size > 10_000_000:
        print(f"  [BAG] Reuse {bag_path} ({bag_path.stat().st_size/1e9:.2f} GB)", flush=True)
        return bag_path
    ros2_dir = SCENES[scene]["ros2_dir"]
    print(f"  [BAG] Converting ROS2 {ros2_dir} -> {bag_path} ...", flush=True)
    subprocess.run([ROSBAGS_CONVERT, "--src", str(ros2_dir), "--dst", str(bag_path)], check=True)
    print(f"  [BAG] Ready: {bag_path} ({bag_path.stat().st_size/1e9:.2f} GB)", flush=True)
    return bag_path


def run_fastlivo_scene(scene: str):
    bag_path = ensure_ros1_bag(scene)
    plan = json.loads((M4_SM_ROOT / scene / "plan.json").read_text(encoding="utf-8"))
    livo_cfg = SCENES[scene]["livo_cfg"]
    slam_root = M4_SM_ROOT / scene / "fastlivo2"

    for sm in plan["submaps"]:
        sid = sm["id"]
        out_dir = slam_root / sid
        final_pcd = out_dir / "all_raw_points.pcd"
        final_poses = out_dir / "lidar_poses.txt"
        if final_pcd.exists() and final_pcd.stat().st_size > 10000 and final_poses.exists() and final_poses.stat().st_size > 500:
            print(f"  [SKIP] FAST-LIVO2 {scene}/{sid}", flush=True)
            continue

        t0_wall = time.time()
        tmp_dir = M4_SM_ROOT / f"_tmp_livo_{scene}_{sid}"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        (tmp_dir / "bags").mkdir(parents=True, exist_ok=True)
        (tmp_dir / "pcd").mkdir(parents=True, exist_ok=True)
        (tmp_dir / "result").mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        expr = f"t.to_sec() >= {sm['t_start'] - 0.5:.6f} and t.to_sec() <= {sm['t_end'] + 0.3:.6f}"
        subprocess.run([
            "docker", "run", "--rm", "--entrypoint", "/bin/bash",
            "-v", f"{BAG_CACHE}:/input:ro",
            "-v", f"{tmp_dir / 'bags'}:/output",
            DOCKER_IMAGE, "-lc",
            f"source /opt/ros/noetic/setup.bash && rosbag filter /input/{bag_path.name} /output/{sid}.bag \"{expr}\""
        ], check=True)

        seq_tag = f"m4_{scene}_{sid}"
        env = dict(os.environ)
        env["SMDATASET_MAPPING_ROOT"] = str(tmp_dir)
        bash_cmd = (
            "export ROS_MASTER_URI=http://127.0.0.1:11322; "
            "source /opt/ros/noetic/setup.bash; "
            "source /opt/catkin_ws/devel/setup.bash; "
            f"roslaunch -p 11322 /workspace/SMdataset/launch/smhandheld_ros1.launch config:={livo_cfg} camera_config:={LIVO_CAMERA} evo/seq_name:={seq_tag} & "
            "M=$!; sleep 5; "
            f"rosbag play /opt/catkin_ws/src/FAST-LIVO2/Log/bags/{sid}.bag --clock; "
            "sleep 2; kill -INT $M 2>/dev/null || true; sleep 3; kill $M 2>/dev/null || true; wait $M 2>/dev/null || true"
        )
        subprocess.run([
            "docker", "compose", "-f", str(DOCKER_COMPOSE),
            "run", "--rm", "--entrypoint", "/bin/bash", "fast_livo2", "-lc", bash_cmd
        ], check=True, env=env)
        subprocess.run([
            "docker", "run", "--rm", "--entrypoint", "/bin/bash",
            "-v", f"{tmp_dir}:/fix",
            DOCKER_IMAGE, "-lc", "chown -R 1000:1000 /fix 2>/dev/null || true"
        ], check=True)

        for src, dst in [
            (tmp_dir / "pcd" / "all_raw_points.pcd", final_pcd),
            (tmp_dir / "pcd" / "lidar_poses.txt", final_poses),
            (tmp_dir / "result" / f"{seq_tag}.txt", out_dir / "evo_poses.txt"),
        ]:
            if src.exists():
                shutil.move(str(src), str(dst))
        shutil.rmtree(tmp_dir, ignore_errors=True)
        print(f"  [DONE] FAST-LIVO2 {scene}/{sid}: {time.time()-t0_wall:.1f}s, pcd={final_pcd.stat().st_size/1e6 if final_pcd.exists() else 0:.1f}MB", flush=True)


def run_droid_worker(scene: str):
    m16a = _load("m16a", SCRIPTS_DIR / "16a_run_tum_droid.py")
    plan = json.loads((M4_SM_ROOT / scene / "plan.json").read_text(encoding="utf-8"))
    slam_root = M4_SM_ROOT / scene / "droid_mono"
    print(f"\n=== [M4 DROID] {scene} ({len(plan['submaps'])} submaps) ===", flush=True)
    for sm in plan["submaps"]:
        out_d = slam_root / sm["id"]
        m16a.run_droid_segment(sm, plan["calib"], out_d, use_depth=False, export_pcd=True)
        pth = out_d / "reconstruction.pth"
        if pth.exists():
            pth.unlink()


def run_mast3r_worker(scene: str):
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

    plan = json.loads((M4_SM_ROOT / scene / "plan.json").read_text(encoding="utf-8"))
    slam_root = M4_SM_ROOT / scene / "mast3r_mono"
    print(f"\n=== [M4 MASt3R] {scene} ({len(plan['submaps'])} submaps) ===", flush=True)
    with mp.Manager() as manager:
        for sm in plan["submaps"]:
            tum_m3.run_segment(model, retriever, manager, plan, sm, slam_root / sm["id"], device, export_pcd=True)


def evaluate_and_export(scenes_list: List[str]):
    cardB = _load("cardB", SCRIPTS_DIR / "10_topology_of_disagreement.py")
    runner = _load("runner", SCRIPTS_DIR / "run_card_ab_linux.py")
    p2base = _load("p2base", SCRIPTS_DIR / "14_phase2_baselines_and_sensitivity.py")
    r18 = _load("r18", SCRIPTS_DIR / "18_render_lio_ablation_snapshots.py")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PCD_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []

    slam_specs = [
        ("FAST-LIVO2", "fastlivo2", True),
        ("DROID-SLAM", "droid_mono", False),
        ("MASt3R-SLAM", "mast3r_mono", False),
        ("VGGT-SLAM 2.0", "vggt_mono", False),
    ]

    for scene in scenes_list:
        seq_dir = M4_SM_ROOT / scene
        for label, sname, is_met in slam_specs:
            sdir = seq_dir / sname
            if not sdir.exists():
                continue
            prim_dirs, _ = runner.discover_submaps_in_dir(sdir)
            if len(prim_dirs) < 2:
                continue

            prim = []
            prim_for_pcd = []
            for item in prim_dirs:
                if isinstance(item, dict):
                    sid = item["id"]
                    tr = Path(item["traj"]) if item.get("traj") else None
                    pc = Path(item["pcd"]) if item.get("pcd") else None
                    sub_dir = tr.parent if tr is not None else (pc.parent if pc is not None else None)
                elif len(item) == 3:
                    sid, tr, pc = item
                    tr = Path(tr) if tr is not None else None
                    pc = Path(pc) if pc is not None else None
                    sub_dir = tr.parent if tr is not None else (pc.parent if pc is not None else None)
                else:
                    sid, sub_dir = item
                    tr = runner.find_first(sub_dir, runner.TRAJ_CANDIDATES, "*pose*.txt") or runner.find_first(sub_dir, [], "*traj*.txt")
                    pc = runner.find_first(sub_dir, runner.PCD_CANDIDATES, "*.pcd")
                if not tr or not pc:
                    continue
                t, p, R = runner.load_tum_traj(tr)
                pts = cardB.read_pcd(pc)
                if is_met and len(pts) > 250000:
                    pts = cardB.voxel_downsample(pts, 0.04)
                prim.append({"id": sid, "t": t, "p": p, "R": R, "pts": pts, "is_bridge": False})
                prim_for_pcd.append((sid, sub_dir))

            pose_conv = runner.detect_pose_convention(prim[0]["p"], prim[0]["R"], is_metric_hint=is_met, pts=prim[0]["pts"])
            wt = p2base._eval_perturbed_suite(prim, [], pose_conv=pose_conv, is_metric=is_met, unified_depth_free=True)
            row = {
                "scene": scene,
                "slam": label,
                "is_metric": is_met,
                "num_submaps": len(prim),
                **wt,
            }
            rows.append(row)
            print(
                f"  [EVAL] {scene:15s} / {label:14s}: Ghost={wt['ghost_sheet_pct']:5.2f}%, FiltAUC={wt['ghost_filtration_auc_pct']:5.2f}%, "
                f"Curl={wt['K_weyl_curl_pct']:5.2f}%, K_riem={wt['K_riem_deg']:4.2f}°, Sim3Def={wt['sim3_defect_pct']:5.2f}%, Status={wt['failure_mode']}",
                flush=True,
            )

            out_pcd = PCD_EXPORT_DIR / f"{scene}_{sname}_M4_cardB.pcd"
            try:
                xyz, rgb = r18.build_colored_merged_cloud(f"{scene}_{sname}", prim_for_pcd, is_metric=is_met, save_pcd=out_pcd)
                if len(xyz) > 350000:
                    rng = np.random.default_rng(42)
                    is_gray = (rgb[:, 0] == rgb[:, 1]) & (rgb[:, 1] == rgb[:, 2])
                    idx_col = np.flatnonzero(~is_gray)
                    idx_gry = np.flatnonzero(is_gray)
                    keep_col = idx_col if len(idx_col) <= 175000 else rng.choice(idx_col, 175000, replace=False)
                    budget_gry = max(90000, 350000 - len(keep_col))
                    keep_gry = idx_gry if len(idx_gry) <= budget_gry else rng.choice(idx_gry, budget_gry, replace=False)
                    keep = np.concatenate([keep_gry, keep_col])
                    cardB.write_rgb_pcd(out_pcd, xyz[keep], rgb[keep])
                print(f"    [PCD] Saved {out_pcd.name} ({out_pcd.stat().st_size/1e6:.1f} MB)", flush=True)
            except Exception as e:
                print(f"    [WARN PCD] {scene}/{sname}: {e}", flush=True)

    rep_json = OUT_DIR / "m4_smdataset_4slam_report.json"
    merged_map = {}
    if rep_json.exists():
        for r in json.loads(rep_json.read_text(encoding="utf-8")):
            merged_map[(r["scene"], r["slam"])] = r
    for r in rows:
        merged_map[(r["scene"], r["slam"])] = r
    scene_order = ["Eohakdang1116", "Eohakdang_roof", "Eohakdang_stairs", "Room_310D", "Library_basement_5Hz", "Logging_261117", "ch_5th"]
    slam_order = ["FAST-LIVO2", "DROID-SLAM", "MASt3R-SLAM", "VGGT-SLAM 2.0"]
    all_rows = sorted(
        merged_map.values(),
        key=lambda x: (
            scene_order.index(x["scene"]) if x["scene"] in scene_order else 99,
            slam_order.index(x["slam"]) if x["slam"] in slam_order else 99,
        ),
    )
    rep_json.write_text(json.dumps(all_rows, indent=2), encoding="utf-8")

    leg_p = Path("/home/jiji/SMdataset/results/phase3_smdataset_4slam/smdataset_4slam_report.json")
    leg_map = {}
    if leg_p.exists():
        for r in json.loads(leg_p.read_text(encoding="utf-8")):
            leg_map[(r["scene"], r["slam"])] = r

    md = [
        "# Phase 4: SMdataset Real-World 4-SLAM Evaluation under M4 (Raw-Measurement Topo Anchor)",
        "",
        "Zero-GT, Single-SLAM independent evaluation across **4 heterogeneous SLAMs** (`FAST-LIVO2`, `DROID-SLAM`, `MASt3R-SLAM`, `VGGT-SLAM 2.0`) on `Eohakdang1116` (corridor), `Eohakdang_roof` (closed loop), `Eohakdang_stairs` (3D vertical staircase), and `Room_310D` (unseen blind test) using the exact same M4 Good-Cover submap slicing rule.",
        "",
        "| Scene | SLAM | Submaps | Card B Ghost (%) *(Leg→M4)* | Filt AUC (%) | Card A Curl (%) | $K_{\\text{riem}}$ (°) | Sim3Def (%) | Status |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in all_rows:
        lg = leg_map.get((r["scene"], r["slam"]))
        gh_str = f"{lg['ghost_sheet_pct']:.2f}% → **{r['ghost_sheet_pct']:.2f}%**" if lg else f"**{r['ghost_sheet_pct']:.2f}%**"
        md.append(
            f"| `{r['scene']}` | `{r['slam']}` | {r['num_submaps']} | {gh_str} | **{r['ghost_filtration_auc_pct']:.2f}%** | "
            f"{r['K_weyl_curl_pct']:.2f}% | {r['K_riem_deg']:.2f}° | {r['sim3_defect_pct']:.2f}% | `{r['failure_mode']}` |"
        )
    (OUT_DIR / "m4_smdataset_4slam_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n=== SAVED SMdataset M4 Report -> {OUT_DIR / 'm4_smdataset_4slam_summary.md'} ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--scenes", nargs="+", default=list(SCENES.keys()))
    ap.add_argument("--droid-one", default=None)
    ap.add_argument("--mast3r-one", default=None)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    if args.droid_one:
        run_droid_worker(args.droid_one)
        return
    if args.mast3r_one:
        run_mast3r_worker(args.mast3r_one)
        return
    if args.eval_only:
        evaluate_and_export(args.scenes)
        return

    if args.dry_run:
        for sc in args.scenes:
            info = prepare_scene_plan(sc, materialize=False)
            print(
                f"[M4 PLAN] {sc:16s}: {info['total_frames']} frames ({info['duration_sec']}s) -> "
                f"{info['n_submaps']} submaps, durs={info['durs']}, q_bnd={info['mean_boundary_q']} vs q_seq={info['mean_seq_q']}",
                flush=True,
            )
        return

    t0 = time.time()
    for sc in args.scenes:
        print(f"\n================ [M4 SMdataset] {sc} ================", flush=True)
        info = prepare_scene_plan(sc, materialize=True)
        print(f"  [PLAN] {sc}: {info['n_submaps']} submaps, durs={info['durs']}", flush=True)
        run_fastlivo_scene(sc)
        subprocess.run([DROID_PY, str(Path(__file__).resolve()), "--droid-one", sc], check=True)
        subprocess.run([MAST3R_PY, str(Path(__file__).resolve()), "--mast3r-one", sc], check=True)
        subprocess.run([
            VGGT_PY, str(SCRIPTS_DIR / "19_run_vggt_slam_submaps.py"),
            "--vggt-repo", VGGT_REPO, "--vggt-python", VGGT_PY,
            "--bench-root", str(M4_SM_ROOT), "--seqs", sc, "--skip-full"
        ], check=True)
        # Clean heavy converted ROS1 bag right after FAST-LIVO2 finishes for this scene
        bag_p = BAG_CACHE / f"{sc}.bag"
        if bag_p.exists():
            bag_p.unlink()

    evaluate_and_export(args.scenes)
    print(f"\n[ALL DONE] SMdataset M4 4-SLAM finished in {(time.time()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
