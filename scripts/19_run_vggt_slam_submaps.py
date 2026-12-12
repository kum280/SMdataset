#!/usr/bin/env python3
"""19_run_vggt_slam_submaps.py
Phase 3 Task C: VGGT-SLAM (MIT-SPARK, feed-forward 3D foundation SLAM on SL(4))
submap runner & format adapter for WeylTopo V2.2!

Matches ScaleMaster (ICRA 2026)'s exact 3-monocular-SLAM lineup:
  DROID-SLAM + MASt3R-SLAM + VGGT-SLAM (+ FAST-LIVO2 / FAST-LIO2 on LiDAR scenes).

Runs VGGT-SLAM independently on every submap listed in plan.json (TUM RGB-D,
EuRoC MAV, or SMdataset), converts exported poses & point clouds (.ply/.npy/.pcd)
into WeylTopo's standard layout:
  <seq_dir>/vggt_mono/sub0k/{traj_epoch.txt, raw_filtered.pcd}
  <seq_dir>/vggt_mono/full_traj.txt
so scripts/15_phase2_external_gt_eval.py evaluates it with ZERO extra changes!

Usage:
  python3 scripts/19_run_vggt_slam_submaps.py --self-test
  python3 scripts/19_run_vggt_slam_submaps.py --vggt-repo /home/jiji/VGGT-SLAM \
      --seqs euroc_MH_01_easy euroc_MH_03_medium euroc_V1_02_medium euroc_V2_02_medium \
             tum_fr1_room tum_fr2_desk tum_fr3_long_office
"""
import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

BENCH_ROOT = Path("/home/jiji/Desktop/external_gt_bench")
DEFAULT_VGGT_CANDIDATES = [
    Path("/home/jiji/VGGT-SLAM"),
    Path("/home/jiji/Desktop/SMdataset/third_party/VGGT-SLAM"),
    Path("/home/jiji/VGGT-SLAM-2"),
]


def pack_rgb(rgb_u8: np.ndarray) -> np.ndarray:
    packed = (
        (rgb_u8[:, 0].astype(np.uint32) << 16)
        | (rgb_u8[:, 1].astype(np.uint32) << 8)
        | rgb_u8[:, 2].astype(np.uint32)
    )
    return packed.view(np.float32)


def write_binary_pcd(path: Path, xyz: np.ndarray, rgb_u8: np.ndarray = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    xyz = np.asarray(xyz, dtype=np.float32)
    ok = np.isfinite(xyz).all(axis=1)
    xyz = xyz[ok]
    n = len(xyz)
    if rgb_u8 is None:
        rgb_u8 = np.full((n, 3), 180, dtype=np.uint8)
    else:
        rgb_u8 = np.asarray(rgb_u8, dtype=np.uint8)[ok]
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\nFIELDS x y z rgb\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\n"
        f"WIDTH {n}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA binary\n"
    ).encode("ascii")
    arr = np.empty(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<f4")])
    if n > 0:
        arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        arr["rgb"] = pack_rgb(rgb_u8)
    with path.open("wb") as f:
        f.write(header)
        if n > 0:
            arr.tofile(f)


def read_ply_xyz_rgb(ply_path: Path):
    """Lightweight PLY reader (ASCII or binary_little_endian) requiring zero external deps."""
    with ply_path.open("rb") as f:
        fmt = "ascii"
        n_verts = 0
        props = []
        in_vertex = False
        while True:
            line = f.readline().decode("ascii", errors="ignore").strip()
            if line.startswith("format "):
                fmt = line.split()[1]
            elif line.startswith("element vertex "):
                n_verts = int(line.split()[2])
                in_vertex = True
            elif line.startswith("element "):
                in_vertex = False
            elif line.startswith("property ") and in_vertex:
                parts = line.split()
                if parts[1] != "list":
                    props.append((parts[1], parts[2]))
            elif line == "end_header":
                break
        data_offset = f.tell()

    prop_names = [p[1] for p in props]
    ix = prop_names.index("x")
    iy = prop_names.index("y")
    iz = prop_names.index("z")
    has_rgb = all(c in prop_names for c in ("red", "green", "blue"))
    if has_rgb:
        ir, ig, ib = prop_names.index("red"), prop_names.index("green"), prop_names.index("blue")

    if fmt == "ascii":
        vals = np.loadtxt(ply_path, skiprows=len(props) + 6, max_rows=n_verts)
        if vals.ndim == 1:
            vals = vals[None, :]
        xyz = vals[:, [ix, iy, iz]].astype(np.float32)
        rgb = vals[:, [ir, ig, ib]].clip(0, 255).astype(np.uint8) if has_rgb else None
        return xyz, rgb
    else:
        type_map = {
            "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
            "uchar": "u1", "uint8": "u1", "char": "i1", "int8": "i1",
            "short": "<i2", "int16": "<i2", "ushort": "<u2", "uint16": "<u2",
            "int": "<i4", "int32": "<i4", "uint": "<u4", "uint32": "<u4",
        }
        dt = np.dtype([(name, type_map[tp]) for tp, name in props])
        with ply_path.open("rb") as f:
            f.seek(data_offset)
            rec = np.fromfile(f, dtype=dt, count=n_verts)
        xyz = np.column_stack([rec["x"], rec["y"], rec["z"]]).astype(np.float32)
        rgb = np.column_stack([rec["red"], rec["green"], rec["blue"]]).astype(np.uint8) if has_rgb else None
        return xyz, rgb


def remap_traj_timestamps_to_epochs(raw_traj_path: Path, epochs: list, out_traj_path: Path):
    """Map VGGT-SLAM TUM trajectory rows (which may use integer frame indices or relative
    timestamps) cleanly onto the exact Unix epoch seconds of seg['epochs']!
    """
    rows = []
    for line in raw_traj_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 8:
            rows.append([float(x) for x in parts[:8]])
    if not rows:
        raise RuntimeError(f"Empty trajectory file: {raw_traj_path}")
    arr = np.asarray(rows, dtype=np.float64)
    ep = np.asarray(epochs, dtype=np.float64)

    # Case 1: Timestamps are already Unix epoch seconds matching ep
    if abs(arr[0, 0] - ep[0]) < 10.0 and abs(arr[-1, 0] - ep[-1]) < 10.0:
        out = arr
    # Case 2: Exact 1-to-1 frame count match
    elif len(arr) == len(ep):
        out = arr.copy()
        out[:, 0] = ep
    # Case 3: Integer frame indices (e.g. keyframes [0, 2, 5, ...])
    elif np.all(np.abs(arr[:, 0] - np.round(arr[:, 0])) < 1e-3) and arr[:, 0].min() >= 0 and arr[:, 0].max() < len(ep):
        idx = np.round(arr[:, 0]).astype(int)
        out = arr.copy()
        out[:, 0] = ep[idx]
    # Case 4: Uniform keyframe sampling across sequence duration
    else:
        idx = np.linspace(0, len(ep) - 1, len(arr)).round().astype(int)
        out = arr.copy()
        out[:, 0] = ep[idx]

    out_traj_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(out_traj_path, out, fmt="%.9f")
    return len(out)


def find_vggt_repo(explicit: str = None) -> Path:
    if explicit and Path(explicit).exists():
        return Path(explicit)
    for cand in DEFAULT_VGGT_CANDIDATES:
        if cand.exists():
            return cand
    raise SystemExit(
        "[ERROR] VGGT-SLAM repository not found!\n"
        "Install it once on Linux:\n"
        "  git clone --recursive https://github.com/MIT-SPARK/VGGT-SLAM.git /home/jiji/VGGT-SLAM\n"
        "  (follow MIT-SPARK/VGGT-SLAM README conda setup) and pass --vggt-repo /home/jiji/VGGT-SLAM"
    )


def run_vggt_segment(vggt_repo: Path, vggt_python: str, seg: dict, out_dir: Path,
                     submap_size: int = 16, max_loops: int = 1, export_pcd: bool = True,
                     extra_args: list = None):
    """Run VGGT-SLAM CLI on a single submap image folder and normalize outputs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    traj_p = out_dir / "traj_epoch.txt"
    pcd_p = out_dir / "raw_filtered.pcd"
    if traj_p.exists() and traj_p.stat().st_size > 100 and ((not export_pcd) or (pcd_p.exists() and pcd_p.stat().st_size > 5000)):
        print(f"  [SKIP] vggt_mono/{out_dir.name} already done", flush=True)
        return

    t0 = time.time()
    raw_log = out_dir / "_vggt_raw_poses.txt"
    raw_pcd_dir = out_dir / "_vggt_raw_out"
    raw_pcd_dir.mkdir(parents=True, exist_ok=True)

    # Detect main entrypoint (VGGT-SLAM uses main.py)
    main_py = vggt_repo / "main.py"
    if not main_py.exists():
        raise FileNotFoundError(f"Missing {main_py}; check --vggt-repo")

    # Inspect main.py --help once to pass only supported CLI flags cleanly
    help_txt = subprocess.run([vggt_python, str(main_py), "--help"], capture_output=True, text=True, cwd=str(vggt_repo)).stdout
    cmd = [vggt_python, str(main_py), "--image_folder", str(seg["img_dir"])]
    if "--log_results" in help_txt:
        cmd.append("--log_results")
    if "--log_path" in help_txt:
        cmd += ["--log_path", str(raw_log)]
    if "--submap_size" in help_txt:
        cmd += ["--submap_size", str(submap_size)]
    if "--max_loops" in help_txt:
        cmd += ["--max_loops", str(max_loops)]
    if "--vis_map" in help_txt:
        pass  # keep headless!
    if "--skip_dense_log" in help_txt and (not export_pcd):
        cmd.append("--skip_dense_log")
    if "--save_pcd" in help_txt and export_pcd:
        cmd += ["--save_pcd", str(raw_pcd_dir / "map.ply")]
    elif "--output_dir" in help_txt:
        cmd += ["--output_dir", str(raw_pcd_dir)]
    if extra_args:
        cmd += extra_args

    print(f"  [CMD] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, cwd=str(vggt_repo))

    # Locate exported trajectory
    traj_src = raw_log if raw_log.exists() else next(
        (p for p in [raw_pcd_dir / "poses.txt", vggt_repo / "poses.txt", *raw_pcd_dir.glob("*pose*.txt"), *raw_pcd_dir.glob("*traj*.txt")] if p.exists()),
        None,
    )
    if traj_src is None:
        raise RuntimeError(f"VGGT-SLAM finished without writing poses file (checked {raw_log} and {raw_pcd_dir})")
    n_kfs = remap_traj_timestamps_to_epochs(traj_src, seg["epochs"], traj_p)

    # Locate & convert exported point cloud (.pcd / .ply / .npy)
    if export_pcd:
        vggt2_pcd = Path(str(raw_log).replace(".txt", "_points.pcd"))
        pcd_src = vggt2_pcd if vggt2_pcd.exists() else next(iter(raw_pcd_dir.glob("*.pcd")), None)
        ply_src = next(iter(raw_pcd_dir.glob("*.ply")), None) or next(iter(out_dir.glob("*.ply")), None)
        npy_src = next(iter(raw_pcd_dir.glob("*point*.npy")), None)
        if pcd_src is not None:
            # Compact ultra-dense VGGT point clouds (often 5M–15M pts, 100–250 MB) via scale-adaptive voxel grid
            # (~0.5% of bounding-box diagonal, preserving full geometry while keeping disk lean at ~5–15 MB!)
            try:
                import open3d as o3d
                pc = o3d.io.read_point_cloud(str(pcd_src))
                n_raw = len(pc.points)
                if n_raw > 600000:
                    pts_np = np.asarray(pc.points)
                    ok = np.isfinite(pts_np).all(axis=1)
                    if ok.sum() > 1000:
                        span = float(np.linalg.norm(np.percentile(pts_np[ok], 98, axis=0) - np.percentile(pts_np[ok], 2, axis=0)))
                        vox = max(span * 0.0025, 1e-4)
                        pc = pc.voxel_down_sample(vox)
                xyz = np.asarray(pc.points, dtype=np.float32)
                rgb = (np.asarray(pc.colors) * 255.0).clip(0, 255).astype(np.uint8) if pc.has_colors() else None
                write_binary_pcd(pcd_p, xyz, rgb)
                pcd_src.unlink(missing_ok=True)
            except Exception:
                shutil.move(str(pcd_src), str(pcd_p))
        elif ply_src is not None:
            xyz, rgb = read_ply_xyz_rgb(ply_src)
            write_binary_pcd(pcd_p, xyz, rgb)
        elif npy_src is not None:
            xyz = np.load(npy_src).reshape(-1, 3)
            write_binary_pcd(pcd_p, xyz)
        else:
            print(f"  [WARN] No .ply/.pcd/.npy point cloud found in {out_dir}; verify VGGT-SLAM export flag!", flush=True)

    # Cleanup temp raw files to keep disk lean
    raw_log.unlink(missing_ok=True)
    shutil.rmtree(raw_pcd_dir, ignore_errors=True)

    print(f"  [DONE] vggt_mono/{out_dir.name}: kfs={n_kfs}, time={time.time() - t0:.1f}s", flush=True)


def run_self_test():
    """Verify binary PLY -> PCD conversion and integer/relative pose timestamp remapping on Mac."""
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        tp = Path(tmp)
        # 1) Create synthetic binary PLY (500 points) and convert to binary PCD
        ply_p = tp / "test.ply"
        pcd_p = tp / "test.pcd"
        rng = np.random.default_rng(7)
        pts = rng.normal(0, 1, (500, 3)).astype(np.float32)
        cols = rng.integers(0, 255, (500, 3), dtype=np.uint8)
        hdr = (
            "ply\nformat binary_little_endian 1.0\nelement vertex 500\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        ).encode("ascii")
        dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
        rec = np.empty(500, dtype=dt)
        rec["x"], rec["y"], rec["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
        rec["red"], rec["green"], rec["blue"] = cols[:, 0], cols[:, 1], cols[:, 2]
        with ply_p.open("wb") as f:
            f.write(hdr)
            rec.tofile(f)
        xyz, rgb = read_ply_xyz_rgb(ply_p)
        assert xyz.shape == (500, 3) and np.allclose(xyz, pts) and np.array_equal(rgb, cols)
        write_binary_pcd(pcd_p, xyz, rgb)
        assert pcd_p.exists() and pcd_p.stat().st_size > 8000

        # 2) Verify frame-index trajectory -> Unix epoch TUM remapping
        raw_tr = tp / "raw.txt"
        out_tr = tp / "traj_epoch.txt"
        epochs = [1700000000.0 + 0.1 * i for i in range(50)]
        with raw_tr.open("w") as f:
            for k in range(0, 50, 2):
                f.write(f"{k} {k*0.1:.4f} 0.0 1.2 0.0 0.0 0.0 1.0\n")
        n_rows = remap_traj_timestamps_to_epochs(raw_tr, epochs, out_tr)
        arr = np.loadtxt(out_tr)
        assert n_rows == 25 and abs(arr[0, 0] - epochs[0]) < 1e-6 and abs(arr[-1, 0] - epochs[48]) < 1e-6
        print("[PASS] 19 VGGT-SLAM adapter self-test PASSED (binary PLY->PCD + epoch timestamp remap)!")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vggt-repo", default=None, help="Path to cloned MIT-SPARK/VGGT-SLAM repo")
    ap.add_argument("--vggt-python", default=sys.executable, help="Python executable inside VGGT-SLAM conda env")
    ap.add_argument("--bench-root", default=str(BENCH_ROOT))
    ap.add_argument("--seqs", nargs="+", default=[
        "euroc_MH_01_easy", "euroc_MH_03_medium", "euroc_V1_02_medium", "euroc_V2_02_medium",
        "tum_fr1_room", "tum_fr2_desk", "tum_fr3_long_office",
    ])
    ap.add_argument("--submap-size", type=int, default=16)
    ap.add_argument("--max-loops", type=int, default=1)
    ap.add_argument("--skip-full", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args, extra = ap.parse_known_args()

    if args.self_test:
        run_self_test()
        return

    vggt_repo = find_vggt_repo(args.vggt_repo)
    bench_root = Path(args.bench_root)
    for seq_name in args.seqs:
        plan_p = bench_root / seq_name / "plan.json"
        if not plan_p.exists():
            print(f"[SKIP] Missing plan: {plan_p}")
            continue
        plan = json.loads(plan_p.read_text(encoding="utf-8"))
        slam_root = bench_root / seq_name / "vggt_mono"
        print(f"\n=== Running {seq_name} / vggt_mono ({len(plan['submaps'])} submaps) ===", flush=True)
        for sm in plan["submaps"]:
            run_vggt_segment(vggt_repo, args.vggt_python, sm, slam_root / sm["id"],
                             submap_size=args.submap_size, max_loops=args.max_loops,
                             export_pcd=True, extra_args=extra)
        if not args.skip_full and plan.get("full"):
            full_dir = slam_root / "_full_run"
            try:
                run_vggt_segment(vggt_repo, args.vggt_python, plan["full"], full_dir,
                                 submap_size=args.submap_size, max_loops=args.max_loops,
                                 export_pcd=False, extra_args=extra)
                shutil.copy2(full_dir / "traj_epoch.txt", slam_root / "full_traj.txt")
            except Exception as e:
                print(f"  [WARN] {seq_name} full_run failed ({e}); 15_phase2_external_gt_eval.py will chain submaps!", flush=True)


if __name__ == "__main__":
    main()
