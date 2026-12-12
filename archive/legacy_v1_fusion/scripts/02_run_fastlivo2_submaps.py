#!/usr/bin/env python3
"""Run FAST-LIVO2 in Docker across all planned overlapping submaps."""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

WORK_ROOT = Path("/home/jiji/Desktop/SMdataset/data_2611/map_test_work")
MAP_ROOT = Path("/home/jiji/Desktop/SMdataset/data_2611/mapping")
COMPOSE = Path("/home/jiji/Desktop/SMdataset/docker/fast-livo2-ros1/docker-compose.yml")
IMAGE = "fast-livo2-ros1-fast_livo2:latest"
CAMERA = "/workspace/SMdataset/third_party/FAST-LIVO2/config/camera_pinhole.yaml"


def run(cmd, env=None):
    print(f"[CMD] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, env=env)


def main():
    master = json.loads((WORK_ROOT / "master_plan.json").read_text())
    target_maps = sys.argv[1:] if len(sys.argv) > 1 else list(master.keys())

    for name in target_maps:
        plan = master[name]
        tag = plan["tag"]
        bag_name = Path(plan["bag"]).name
        fast_cfg = plan["fast_config"]

        print(f"\n================ FAST-LIVO2: {name} ({tag}) ================", flush=True)
        for sm in plan["submaps"]:
            sid = sm["id"]
            out_dir = WORK_ROOT / tag / "fastlivo2" / sid
            final_pcd = out_dir / "all_raw_points.pcd"
            final_poses = out_dir / "lidar_poses.txt"
            if final_pcd.exists() and final_pcd.stat().st_size > 10000 and final_poses.exists() and final_poses.stat().st_size > 1000:
                print(f"[SKIP] {tag}/{sid} already complete", flush=True)
                continue

            t_start_run = time.time()
            tmp_dir = MAP_ROOT / f"_tmp_maptest_{tag}_{sid}"
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            (tmp_dir / "bags").mkdir(parents=True, exist_ok=True)
            (tmp_dir / "pcd").mkdir(parents=True, exist_ok=True)
            (tmp_dir / "result").mkdir(parents=True, exist_ok=True)
            out_dir.mkdir(parents=True, exist_ok=True)

            # Pad 0.5s before start (clamped by bag start naturally) and 0.3s after end for clean IMU init
            t0 = sm["start_ts"] - 0.5
            t1 = sm["end_ts"] + 0.3
            expr = f"t.to_sec() >= {t0:.6f} and t.to_sec() <= {t1:.6f}"

            # 1. Filter bag
            run([
                "docker", "run", "--rm", "--entrypoint", "/bin/bash",
                "-v", f"{MAP_ROOT}:/input:ro",
                "-v", f"{tmp_dir / 'bags'}:/output",
                IMAGE, "-lc",
                f"source /opt/ros/noetic/setup.bash && rosbag filter /input/{bag_name} /output/{sid}.bag \"{expr}\""
            ])

            # 2. Run FAST-LIVO2
            seq_name = f"{tag}_{sid}"
            bag_in_container = f"/workspace/SMdataset/data_2611/mapping/_tmp_maptest_{tag}_{sid}/bags/{sid}.bag"
            env = dict(**__import__("os").environ)
            env["SMDATASET_MAPPING_ROOT"] = str(tmp_dir)
            bash_cmd = (
                "source /opt/ros/noetic/setup.bash; "
                "source /opt/catkin_ws/devel/setup.bash; "
                f"roslaunch /workspace/SMdataset/launch/smhandheld_ros1.launch config:={fast_cfg} camera_config:={CAMERA} evo/seq_name:={seq_name} & "
                "M=$!; sleep 6; "
                f"rosbag play {bag_in_container} --clock; "
                "sleep 2; "
                "kill -INT $M 2>/dev/null || true; "
                "sleep 3; "
                "kill $M 2>/dev/null || true; "
                "wait $M 2>/dev/null || true"
            )
            run([
                "docker", "compose", "-f", str(COMPOSE),
                "run", "--rm", "--entrypoint", "/bin/bash", "fast_livo2", "-lc", bash_cmd
            ], env=env)

            # Fix ownership inside container so we can copy/clean without sudo
            run([
                "docker", "run", "--rm", "--entrypoint", "/bin/bash",
                "-v", f"{tmp_dir}:/fix",
                IMAGE, "-lc", "chown -R 1000:1000 /fix 2>/dev/null || true"
            ])

            src_pcd = tmp_dir / "pcd" / "all_raw_points.pcd"
            src_poses = tmp_dir / "pcd" / "lidar_poses.txt"
            src_evo = tmp_dir / "result" / f"{seq_name}.txt"

            if src_pcd.exists():
                shutil.move(str(src_pcd), str(final_pcd))
            if src_poses.exists():
                shutil.move(str(src_poses), str(final_poses))
            if src_evo.exists():
                shutil.move(str(src_evo), str(out_dir / "evo_poses.txt"))

            # Clean temp bag immediately to preserve disk space
            shutil.rmtree(tmp_dir, ignore_errors=True)

            elapsed = time.time() - t_start_run
            pcd_mb = final_pcd.stat().st_size / 1e6 if final_pcd.exists() else 0
            n_poses = len(final_poses.read_text().splitlines()) if final_poses.exists() else 0
            print(f"[DONE] FAST-LIVO2 {tag}/{sid}: {elapsed:.1f}s, pcd={pcd_mb:.1f}MB, poses={n_poses}", flush=True)


if __name__ == "__main__":
    main()
