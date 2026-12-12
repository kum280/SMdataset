#!/usr/bin/env python3
"""17_run_lio_only_ablation.py
Phase 2 Optional Task P2-4: Controlled Sensor Ablation — FAST-LIVO2 (LIVO, img_en=1) vs
FAST-LIVO2 (LIO-only, img_en=0) on:
  1. 1116 (10 Hz camera, healthy corridor baseline)
  2. library1 (5 Hz low-FPS camera, where LIVO degraded severely: Ghost=21.46%, Curl=30.51%)

Tests whether library1's FAST-LIVO2 failure came from 5 Hz visual updates destabilizing
the tightly-coupled IESKF or from LiDAR-IMU degeneracy itself, and evaluates both
with WeylTopo V2 (Card A + Card B) zero-GT diagnostics!
"""
import importlib.util
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np

_HERE = Path(__file__).resolve().parent
REPO_ROOT = _HERE.parent
WORK_ROOT = Path("/home/jiji/Desktop/SMdataset/data_2611/map_test_work")
MAP_ROOT = Path("/home/jiji/Desktop/SMdataset/data_2611/mapping")
COMPOSE = Path("/home/jiji/Desktop/SMdataset/docker/fast-livo2-ros1/docker-compose.yml")
IMAGE = "fast-livo2-ros1-fast_livo2:latest"
CAMERA = "/workspace/SMdataset/third_party/FAST-LIVO2/config/camera_pinhole.yaml"
LIO_CFG_HOST = Path("/home/jiji/Desktop/SMdataset/config/smhandheld_lio_only.yaml")
LIO_CFG_CONT = "/workspace/SMdataset/config/smhandheld_lio_only.yaml"
OUT_WORK = Path("/home/jiji/Desktop/SMdataset/data_2611/lio_only_ablation")
LIB1_PLAN = Path("/home/jiji/.gemini/antigravity/brain/55c9e373-3d5d-4db3-a759-6533b78b0ace/scratch/library1_truss_work/library1_plan.json")
LIB1_LIVO_DIR = Path("/home/jiji/.gemini/antigravity/brain/55c9e373-3d5d-4db3-a759-6533b78b0ace/scratch/library1_truss_work/fastlivo2_runs")
OUT_RESULTS = REPO_ROOT / "results" / "phase2_lio_ablation"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_cmd(cmd, env=None):
    print(f"[CMD] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, env=env)


def run_fastlivo_segment(bag_name: str, tag: str, sid: str, t0: float, t1: float, out_dir: Path):
    final_pcd = out_dir / "all_raw_points.pcd"
    final_poses = out_dir / "lidar_poses.txt"
    if final_pcd.exists() and final_pcd.stat().st_size > 10000 and final_poses.exists() and final_poses.stat().st_size > 500:
        print(f"  [SKIP] {tag}/{sid} already complete", flush=True)
        return

    t_start = time.time()
    tmp_dir = MAP_ROOT / f"_tmp_lio_{tag}_{sid}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    (tmp_dir / "bags").mkdir(parents=True, exist_ok=True)
    (tmp_dir / "pcd").mkdir(parents=True, exist_ok=True)
    (tmp_dir / "result").mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    expr = f"t.to_sec() >= {t0 - 0.5:.6f} and t.to_sec() <= {t1 + 0.3:.6f}"
    run_cmd([
        "docker", "run", "--rm", "--entrypoint", "/bin/bash",
        "-v", f"{MAP_ROOT}:/input:ro",
        "-v", f"{tmp_dir / 'bags'}:/output",
        IMAGE, "-lc",
        f"source /opt/ros/noetic/setup.bash && rosbag filter /input/{bag_name} /output/{sid}.bag \"{expr}\""
    ])

    seq_name = f"lio_{tag}_{sid}"
    bag_in_cont = f"/workspace/SMdataset/data_2611/mapping/_tmp_lio_{tag}_{sid}/bags/{sid}.bag"
    env = dict(os.environ)
    env["SMDATASET_MAPPING_ROOT"] = str(tmp_dir)
    bash_cmd = (
        "source /opt/ros/noetic/setup.bash; "
        "source /opt/catkin_ws/devel/setup.bash; "
        f"roslaunch /workspace/SMdataset/launch/smhandheld_ros1.launch config:={LIO_CFG_CONT} camera_config:={CAMERA} evo/seq_name:={seq_name} & "
        "M=$!; sleep 5; "
        f"rosbag play {bag_in_cont} --clock; "
        "sleep 2; "
        "kill -INT $M 2>/dev/null || true; "
        "sleep 3; "
        "kill $M 2>/dev/null || true; "
        "wait $M 2>/dev/null || true"
    )
    run_cmd([
        "docker", "compose", "-f", str(COMPOSE),
        "run", "--rm", "--entrypoint", "/bin/bash", "fast_livo2", "-lc", bash_cmd
    ], env=env)

    run_cmd([
        "docker", "run", "--rm", "--entrypoint", "/bin/bash",
        "-v", f"{tmp_dir}:/fix",
        IMAGE, "-lc", "chown -R 1000:1000 /fix 2>/dev/null || true"
    ])

    for src, dst in [
        (tmp_dir / "pcd" / "all_raw_points.pcd", final_pcd),
        (tmp_dir / "pcd" / "lidar_poses.txt", final_poses),
        (tmp_dir / "result" / f"{seq_name}.txt", out_dir / "evo_poses.txt"),
    ]:
        if src.exists():
            shutil.move(str(src), str(dst))
    shutil.rmtree(tmp_dir, ignore_errors=True)
    mb = final_pcd.stat().st_size / 1e6 if final_pcd.exists() else 0.0
    n_p = len(final_poses.read_text().splitlines()) if final_poses.exists() else 0
    print(f"  [DONE] LIO-only {tag}/{sid}: {time.time() - t_start:.1f}s, pcd={mb:.1f}MB, poses={n_p}", flush=True)


def evaluate_suite_weyltopo(label: str, prim_dirs: list, bridge_dirs: list):
    cardB = _load("cardB", _HERE / "10_topology_of_disagreement.py")
    runner = _load("runner", _HERE / "run_card_ab_linux.py")
    p2base = _load("p2base", _HERE / "14_phase2_baselines_and_sensitivity.py")

    prim, bridges = [], []
    for sid, d in prim_dirs:
        tr = runner.find_first(d, runner.TRAJ_CANDIDATES, "*pose*.txt")
        pc = runner.find_first(d, runner.PCD_CANDIDATES, "*.pcd")
        if not tr or not pc:
            continue
        t, p, R = runner.load_tum_traj(tr)
        pts = cardB.read_pcd(pc)
        if len(pts) > 250000:
            pts = cardB.voxel_downsample(pts, 0.04)
        prim.append({"id": sid, "t": t, "p": p, "R": R, "pts": pts, "is_bridge": False})
    for sid, d in bridge_dirs:
        tr = runner.find_first(d, runner.TRAJ_CANDIDATES, "*pose*.txt")
        if tr:
            t, p, R = runner.load_tum_traj(tr)
            bridges.append({"id": sid, "t": t, "p": p, "R": R, "pts": None, "is_bridge": True})

    pose_conv = runner.detect_pose_convention(prim[0]["p"], prim[0]["R"], is_metric_hint=True, pts=prim[0]["pts"])
    res = p2base._eval_perturbed_suite(prim, bridges, pose_conv=pose_conv, is_metric=True, unified_depth_free=False)
    res["label"] = label
    res["pose_convention"] = pose_conv
    res["num_submaps"] = len(prim)
    res["num_bridges"] = len(bridges)
    return res


def main():
    # Ensure LIO-only config is mounted in Docker workspace
    shutil.copy2(REPO_ROOT / "configs" / "smhandheld_lio_only.yaml", LIO_CFG_HOST)

    # 1. Run LIO-only on 1116 (sub00..sub03 + full)
    master = json.loads((WORK_ROOT / "master_plan.json").read_text(encoding="utf-8"))
    plan_1116 = master["1116"]
    print("\n================ LIO-ONLY ABLATION: 1116 (10 Hz) ================", flush=True)
    for sm in plan_1116["submaps"]:
        run_fastlivo_segment(
            "Eohakdang1116.bag", "1116", sm["id"],
            sm["start_ts"], sm["end_ts"],
            OUT_WORK / "1116_lio" / sm["id"],
        )
    # Full bridge for 1116 triangles
    run_fastlivo_segment(
        "Eohakdang1116.bag", "1116", "full_bridge",
        plan_1116["submaps"][0]["start_ts"], plan_1116["submaps"][-1]["end_ts"],
        OUT_WORK / "1116_lio" / "full_bridge",
    )

    # 2. Run LIO-only on library1 (p0..p4 + truss_left/core/right)
    lib1 = json.loads(LIB1_PLAN.read_text(encoding="utf-8"))
    print("\n================ LIO-ONLY ABLATION: library1 (5 Hz) ================", flush=True)
    for item in lib1["items"]:
        if item["kind"] in ("patch", "truss"):
            run_fastlivo_segment(
                "liv_sooji.bag", "library1", item["id"],
                item["start_ts"], item["end_ts"],
                OUT_WORK / "library1_lio" / item["id"],
            )

    # 3. Head-to-head WeylTopo V2 comparison: LIVO (img_en=1) vs LIO-only (img_en=0)
    print("\n================ EVALUATING LIVO vs LIO-ONLY WITH WEYLTOPO V2 ================", flush=True)
    livo_1116_prim = [(sm["id"], WORK_ROOT / "Eohakdang1116" / "fastlivo2" / sm["id"]) for sm in plan_1116["submaps"]]
    livo_1116_br = [("full_bridge", WORK_ROOT / "Eohakdang1116" / "fastlivo2" / "full")] if (WORK_ROOT / "Eohakdang1116" / "fastlivo2" / "full").exists() else []
    lio_1116_prim = [(sm["id"], OUT_WORK / "1116_lio" / sm["id"]) for sm in plan_1116["submaps"]]
    lio_1116_br = [("full_bridge", OUT_WORK / "1116_lio" / "full_bridge")]

    lib_patches = [it["id"] for it in lib1["items"] if it["kind"] == "patch"]
    lib_trusses = [it["id"] for it in lib1["items"] if it["kind"] == "truss"]
    livo_lib_prim = [(pid, LIB1_LIVO_DIR / pid) for pid in lib_patches]
    livo_lib_br = [(tid, LIB1_LIVO_DIR / tid) for tid in lib_trusses if (LIB1_LIVO_DIR / tid).exists()]
    lio_lib_prim = [(pid, OUT_WORK / "library1_lio" / pid) for pid in lib_patches]
    lio_lib_br = [(tid, OUT_WORK / "library1_lio" / tid) for tid in lib_trusses]

    rows = [
        evaluate_suite_weyltopo("1116_FAST-LIVO2 (LIVO: LiDAR+IMU+Cam10Hz)", livo_1116_prim, livo_1116_br),
        evaluate_suite_weyltopo("1116_FAST-LIO2  (LIO-only: img_en=0)", lio_1116_prim, lio_1116_br),
        evaluate_suite_weyltopo("library1_FAST-LIVO2 (LIVO: LiDAR+IMU+Cam5Hz)", livo_lib_prim, livo_lib_br),
        evaluate_suite_weyltopo("library1_FAST-LIO2  (LIO-only: img_en=0)", lio_lib_prim, lio_lib_br),
    ]

    OUT_RESULTS.mkdir(parents=True, exist_ok=True)
    (OUT_RESULTS / "lio_ablation_report.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Phase 2 P2-4: Sensor Modality Ablation — FAST-LIVO2 (`img_en=1`) vs Pure LiDAR-Inertial (`img_en=0`)",
        "",
        "| Run | Card B Ghost (%) | Filt AUC (%) | Raw Dis (%) | Card A Curl (%) | $K_{\\text{riem}}$ (deg) | Sim3 Defect (%) | Diagnosis |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in rows:
        lines.append(
            f"| `{r['label']}` | **{r['ghost_sheet_pct']:.2f}%** | **{r['ghost_filtration_auc_pct']:.2f}%** | "
            f"{r['raw_disagree_pct']:.1f}% | {r['K_weyl_curl_pct']:.2f}% | {r['K_riem_deg']:.2f}° | "
            f"{r['sim3_defect_pct']:.2f}% | `{r['failure_mode']}` |"
        )
    md_path = OUT_RESULTS / "lio_ablation_summary.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\n[P2-4 DONE] Saved -> {md_path}")


if __name__ == "__main__":
    main()
