#!/usr/bin/env python3
"""18a_run_euroc_droid.py
Phase 3 Task A: Prepare EuRoC MAV True-GT (Leica / Vicon mm-level GT) 3-overlap submap
benchmark + run DROID-SLAM in BOTH modes:
  - droid_stereo (metric stereo DBA, is_metric=True)
  - droid_mono   (monocular DBA, is_metric=False)
Saves standard layout under /home/jiji/Desktop/external_gt_bench/euroc_<SEQ>/ ready for:
  - scripts/18b_run_euroc_mast3r.py
  - scripts/19_run_vggt_slam_submaps.py
  - scripts/15_phase2_external_gt_eval.py --auto-root /home/jiji/Desktop/external_gt_bench

Usage:
  python3 scripts/18a_run_euroc_droid.py --self-test
  python3 scripts/18a_run_euroc_droid.py --download --prepare-only
  python3 scripts/18a_run_euroc_droid.py --seqs euroc_MH_01_easy euroc_MH_03_medium euroc_MH_05_difficult euroc_V1_02_medium euroc_V2_02_medium
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
import numpy as np

SM_ROOT = Path("/home/jiji/Desktop/SMdataset")
DROID_REPO = SM_ROOT / "third_party/DROID-SLAM"
FILTER_PCD = SM_ROOT / "scripts/make_droid_filtered_pcd.py"
BENCH_ROOT = Path("/home/jiji/Desktop/external_gt_bench")

# Official ETH Zurich Research Collection (DOI: 10.3929/ethz-b-000690084) HTTPS Bitstreams
# Supports HTTP Range streaming so only each individual sequence .zip (~0.7–1.5 GB) is fetched!
ETH_RC_BUNDLES = {
    "machine_hall": "https://www.research-collection.ethz.ch/server/api/core/bitstreams/7b2419c1-62b5-4714-b7f8-485e5fe3e5fe/content",
    "vicon_room1":  "https://www.research-collection.ethz.ch/server/api/core/bitstreams/02ecda9a-298f-498b-970c-b7c44334d880/content",
    "vicon_room2":  "https://www.research-collection.ethz.ch/server/api/core/bitstreams/ea12bc01-3677-4b4c-853d-87c7870b8c44/content",
}

# Official ETH Zurich ASL EuRoC MAV sequences (Machine Hall Leica GT + Vicon Room 6-DoF GT)
EUROC_SEQUENCES = {
    "euroc_MH_01_easy": {
        "raw_dir": "euroc_raw/MH_01_easy",
        "url": "http://robotics.ethz.ch/~asl-datasets/ijrr_euroc_mav_dataset/machine_hall/MH_01_easy/MH_01_easy.zip",
        "eth_rc_bundle": "machine_hall",
        "eth_rc_member": "machine_hall/MH_01_easy/MH_01_easy.zip",
        "win_sec": 30.0,
        "stride_sec": 10.0,
        "frame_stride": 2,  # 20Hz -> 10Hz
    },
    "euroc_MH_03_medium": {
        "raw_dir": "euroc_raw/MH_03_medium",
        "url": "http://robotics.ethz.ch/~asl-datasets/ijrr_euroc_mav_dataset/machine_hall/MH_03_medium/MH_03_medium.zip",
        "eth_rc_bundle": "machine_hall",
        "eth_rc_member": "machine_hall/MH_03_medium/MH_03_medium.zip",
        "win_sec": 30.0,
        "stride_sec": 10.0,
        "frame_stride": 2,
    },
    "euroc_MH_05_difficult": {
        "raw_dir": "euroc_raw/MH_05_difficult",
        "url": "http://robotics.ethz.ch/~asl-datasets/ijrr_euroc_mav_dataset/machine_hall/MH_05_difficult/MH_05_difficult.zip",
        "eth_rc_bundle": "machine_hall",
        "eth_rc_member": "machine_hall/MH_05_difficult/MH_05_difficult.zip",
        "win_sec": 30.0,
        "stride_sec": 10.0,
        "frame_stride": 2,
    },
    "euroc_V1_02_medium": {
        "raw_dir": "euroc_raw/V1_02_medium",
        "url": "http://robotics.ethz.ch/~asl-datasets/ijrr_euroc_mav_dataset/vicon_room1/V1_02_medium/V1_02_medium.zip",
        "eth_rc_bundle": "vicon_room1",
        "eth_rc_member": "vicon_room1/V1_02_medium/V1_02_medium.zip",
        "win_sec": 24.0,
        "stride_sec": 8.0,
        "frame_stride": 2,
    },
    "euroc_V2_02_medium": {
        "raw_dir": "euroc_raw/V2_02_medium",
        "url": "http://robotics.ethz.ch/~asl-datasets/ijrr_euroc_mav_dataset/vicon_room2/V2_02_medium/V2_02_medium.zip",
        "eth_rc_bundle": "vicon_room2",
        "eth_rc_member": "vicon_room2/V2_02_medium/V2_02_medium.zip",
        "win_sec": 24.0,
        "stride_sec": 8.0,
        "frame_stride": 2,
    },
}

# Exact official EuRoC MAV cam0 / cam1 calibration (752x480)
EUROC_W, EUROC_H = 752, 480
K0_RAW = np.array([[458.654, 0.0, 367.215], [0.0, 457.296, 248.375], [0.0, 0.0, 1.0]], dtype=np.float64)
D0_RAW = np.array([-0.28340811, 0.07395907, 0.00019359, 1.76187114e-05], dtype=np.float64)
K1_RAW = np.array([[457.587, 0.0, 379.999], [0.0, 456.134, 255.238], [0.0, 0.0, 1.0]], dtype=np.float64)
D1_RAW = np.array([-0.28368365, 0.07451284, -0.00010473, -3.55590700e-05], dtype=np.float64)

T_BS0 = np.array([
    [0.0148655429818, -0.999880929698, 0.00414029679422, -0.0216401454975],
    [0.999557249008,   0.0149672133247, 0.025715529948,  -0.064676986768],
    [-0.0257744366974, 0.00375618835797, 0.999660727178,  0.00981073058949],
    [0.0, 0.0, 0.0, 1.0],
], dtype=np.float64)
T_BS1 = np.array([
    [0.0125552670891, -0.999755099723, 0.0182237714554, -0.0198435579556],
    [0.999598781151,   0.0130119051815, 0.0251588363115,  0.0453689425024],
    [-0.0253898008918, 0.0179005838253, 0.999517347078,   0.00786212447038],
    [0.0, 0.0, 0.0, 1.0],
], dtype=np.float64)


def convert_euroc_gt_csv_to_tum(csv_path: Path, out_tum: Path):
    """Parse EuRoC state_groundtruth_estimate0/data.csv -> TUM format (t_sec x y z qx qy qz qw).
    Returns (t_sec_arr, xyz_arr) for active-flight window detection.
    """
    rows = []
    with csv_path.open("r", encoding="utf-8", errors="ignore") as f:
        for row in csv.reader(f):
            if not row or row[0].strip().startswith("#"):
                continue
            try:
                v = [float(x.strip()) for x in row[:8]]
            except ValueError:
                continue
            t_sec = v[0] * 1e-9 if v[0] > 1e15 else v[0]
            # EuRoC (qw, qx, qy, qz) -> TUM (qx, qy, qz, qw)
            rows.append((t_sec, v[1], v[2], v[3], v[5], v[6], v[7], v[4]))
    rows.sort(key=lambda r: r[0])
    out_tum.parent.mkdir(parents=True, exist_ok=True)
    with out_tum.open("w", encoding="utf-8") as f:
        f.write("# timestamp tx ty tz qx qy qz qw\n")
        for r in rows:
            f.write(f"{r[0]:.9f} {r[1]:.6f} {r[2]:.6f} {r[3]:.6f} {r[4]:.6f} {r[5]:.6f} {r[6]:.6f} {r[7]:.6f}\n")
    arr = np.asarray(rows, dtype=np.float64)
    return arr[:, 0], arr[:, 1:4]


def detect_active_flight_interval(gt_t: np.ndarray, gt_p: np.ndarray,
                                  speed_thr: float = 0.08, pad_sec: float = 1.0):
    """Trim stationary pre-takeoff and post-landing ground warmup tails so sub00/last submap
    are not degenerate zero-motion clouds!
    """
    if len(gt_t) < 20:
        return float(gt_t[0]), float(gt_t[-1])
    dt = np.maximum(np.diff(gt_t), 1e-6)
    spd = np.linalg.norm(np.diff(gt_p, axis=0), axis=1) / dt
    # Smooth speed over ~1s window
    win = max(3, int(round(1.0 / max(float(np.median(dt)), 1e-3))))
    kernel = np.ones(win, dtype=np.float64) / win
    spd_s = np.convolve(spd, kernel, mode="same")
    moving = np.flatnonzero(spd_s >= speed_thr)
    if len(moving) < 10:
        return float(gt_t[0]), float(gt_t[-1])
    t0 = max(float(gt_t[0]), float(gt_t[moving[0]]) - pad_sec)
    t1 = min(float(gt_t[-1]), float(gt_t[moving[-1]]) + pad_sec)
    return t0, t1


def plan_3overlap_time_windows(ts: np.ndarray, win_sec: float, stride_sec: float, min_frames: int = 40):
    """WeylTopo V2 Official 3-Overlap Sliding-Window Protocol (S <= W/3)."""
    t_start, t_end = float(ts[0]), float(ts[-1])
    wins = []
    cur = t_start
    while True:
        w_hi = min(cur + win_sec, t_end)
        idx = np.flatnonzero((ts >= cur - 1e-6) & (ts <= w_hi + 1e-6))
        if len(idx) >= min_frames:
            wins.append((int(idx[0]), int(idx[-1]) + 1))
        if w_hi >= t_end - 1.0:
            break
        cur += stride_sec
        if t_end - cur < 0.65 * win_sec and len(wins) >= 3:
            idx_last = np.flatnonzero((ts >= max(t_start, t_end - win_sec) - 1e-6) & (ts <= t_end + 1e-6))
            if len(idx_last) >= min_frames and int(idx_last[0]) > wins[-1][0]:
                wins.append((int(idx_last[0]), int(idx_last[-1]) + 1))
            break
    return wins


def _extract_member_via_http_range(bundle_url: str, member_name: str, out_path: Path):
    """Stream-extract one inner .zip member from an official ETH Research Collection bundle
    using HTTP Range requests + buffered 8 MiB reads (skips huge unnecessary .bag files!).
    """
    import io

    class _BufferedHTTPFile(io.IOBase):
        def __init__(self, url: str, chunk_sz: int = 8 * 1024 * 1024):
            self.url = url
            self.chunk_sz = chunk_sz
            req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                cr = r.headers.get("Content-Range", "")
                self.size = int(cr.split("/")[-1])
            self.pos = 0
            self._buf = b""
            self._buf_start = 0

        def readable(self):
            return True

        def seekable(self):
            return True

        def seek(self, offset, whence=io.SEEK_SET):
            if whence == io.SEEK_SET:
                self.pos = offset
            elif whence == io.SEEK_CUR:
                self.pos += offset
            elif whence == io.SEEK_END:
                self.pos = self.size + offset
            return self.pos

        def tell(self):
            return self.pos

        def read(self, n=-1):
            if n == 0 or self.pos >= self.size:
                return b""
            if n < 0:
                n = self.size - self.pos
            # Serve from buffer if inside cached window
            if self._buf and self._buf_start <= self.pos < self._buf_start + len(self._buf):
                off = self.pos - self._buf_start
                avail = len(self._buf) - off
                if avail >= n:
                    self.pos += n
                    return self._buf[off:off + n]
            # Fetch a chunk of at least max(n, chunk_sz) for high throughput
            fetch_n = min(max(n, self.chunk_sz), self.size - self.pos)
            end = self.pos + fetch_n - 1
            for attempt in range(4):
                try:
                    req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
                    with urllib.request.urlopen(req, timeout=60) as r:
                        data = r.read()
                    break
                except Exception:
                    if attempt == 3:
                        raise
                    time.sleep(2 * (attempt + 1))
            self._buf = data
            self._buf_start = self.pos
            take = min(n, len(data))
            self.pos += take
            return data[:take]

    tmp_path = out_path.with_suffix(".zip.part")
    print(f"  [ETH-RC RANGE STREAM] {member_name} -> {out_path}", flush=True)
    hf = _BufferedHTTPFile(bundle_url)
    with zipfile.ZipFile(hf, "r") as zf:
        info = zf.getinfo(member_name)
        total = info.file_size
        done = 0
        t0 = time.time()
        with zf.open(info, "r") as src, tmp_path.open("wb") as dst:
            while True:
                blk = src.read(4 * 1024 * 1024)
                if not blk:
                    break
                dst.write(blk)
                done += len(blk)
                if done == total or (done // (128 * 1024 * 1024)) != ((done - len(blk)) // (128 * 1024 * 1024)):
                    mb_s = done / 1e6 / max(time.time() - t0, 0.1)
                    print(f"    ... {done / 1e6:6.1f} / {total / 1e6:6.1f} MB ({done / max(total, 1) * 100:4.1f}%, {mb_s:.1f} MB/s)", flush=True)
    tmp_path.rename(out_path)


def download_euroc_sequence(seq_name: str, cfg: dict):
    seq_dir = BENCH_ROOT / seq_name
    if (seq_dir / "plan.json").exists() and (seq_dir / "gt.txt").exists():
        print(f"  [OK] {seq_name} already prepared at {seq_dir}")
        return BENCH_ROOT / cfg["raw_dir"]
    raw_dir = BENCH_ROOT / cfg["raw_dir"]
    if (raw_dir / "mav0" / "cam0" / "data.csv").exists():
        print(f"  [OK] {seq_name} already extracted at {raw_dir}")
        return raw_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir.parent / f"{seq_name}.zip"
    if not zip_path.exists():
        if cfg.get("eth_rc_bundle") and cfg.get("eth_rc_member"):
            _extract_member_via_http_range(ETH_RC_BUNDLES[cfg["eth_rc_bundle"]], cfg["eth_rc_member"], zip_path)
        else:
            print(f"  [DOWNLOAD] {cfg['url']} -> {zip_path}", flush=True)
            if shutil.which("curl"):
                subprocess.run(["curl", "-L", "-C", "-", "-o", str(zip_path), cfg["url"]], check=True)
            else:
                urllib.request.urlretrieve(cfg["url"], str(zip_path))
    print(f"  [UNZIP] {zip_path} -> {raw_dir}", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(raw_dir)
    # Remove zip immediately after clean extraction to preserve disk space
    if (raw_dir / "mav0" / "cam0" / "data.csv").exists():
        zip_path.unlink(missing_ok=True)
    return raw_dir


def _parse_cam_csv(csv_path: Path, data_dir: Path):
    items = []
    with csv_path.open("r", encoding="utf-8", errors="ignore") as f:
        for row in csv.reader(f):
            if not row or row[0].strip().startswith("#"):
                continue
            t_ns = int(row[0].strip())
            fname = row[1].strip()
            p = data_dir / fname
            if p.exists():
                items.append((t_ns * 1e-9, p))
    items.sort(key=lambda x: x[0])
    return items


def prepare_euroc_sequence(seq_name: str, cfg: dict):
    """Extract undistorted + stereo-rectified 3-channel PNGs and build plan.json
    (shared by DROID stereo/mono, MASt3R-SLAM, and VGGT-SLAM!).
    """
    import cv2

    seq_dir = BENCH_ROOT / seq_name
    if (seq_dir / "plan.json").exists() and (seq_dir / "gt.txt").exists():
        print(f"  [OK] {seq_name} plan.json already exists; skipping rectify", flush=True)
        return json.loads((seq_dir / "plan.json").read_text(encoding="utf-8"))

    raw_dir = BENCH_ROOT / cfg["raw_dir"]
    mav0 = raw_dir / "mav0"
    if not (mav0 / "cam0" / "data.csv").exists():
        print(f"[SKIP] Missing EuRoC mav0 directory: {mav0} (pass --download to fetch)")
        return None

    seq_dir.mkdir(parents=True, exist_ok=True)

    # 1) Convert GT CSV -> gt.txt and detect active flight window (trims static floor warmup!)
    gt_csv = mav0 / "state_groundtruth_estimate0" / "data.csv"
    gt_t, gt_p = convert_euroc_gt_csv_to_tum(gt_csv, seq_dir / "gt.txt")
    t_active_lo, t_active_hi = detect_active_flight_interval(gt_t, gt_p)
    print(f"[GT] {seq_name}: active flight [{t_active_lo - gt_t[0]:.1f}s .. {t_active_hi - gt_t[0]:.1f}s] "
          f"(dur={t_active_hi - t_active_lo:.1f}s)", flush=True)

    # 2) Associate cam0 & cam1 timestamps within active flight window
    c0_list = _parse_cam_csv(mav0 / "cam0" / "data.csv", mav0 / "cam0" / "data")
    c1_list = _parse_cam_csv(mav0 / "cam1" / "data.csv", mav0 / "cam1" / "data")
    c1_ts = np.array([x[0] for x in c1_list], dtype=np.float64)

    pairs = []
    for idx in range(0, len(c0_list), cfg["frame_stride"]):
        t0, p0 = c0_list[idx]
        if t0 < t_active_lo or t0 > t_active_hi:
            continue
        j = int(np.argmin(np.abs(c1_ts - t0)))
        if abs(c1_ts[j] - t0) <= 0.015:
            pairs.append((t0, p0, c1_list[j][1]))

    # 3) Compute stereo rectification maps (gives undistorted RGB cam0 + rectified stereo pair!)
    T_10 = np.linalg.inv(T_BS1) @ T_BS0  # maps cam0 -> cam1
    R_rel = np.ascontiguousarray(T_10[:3, :3], dtype=np.float64)
    t_rel = np.ascontiguousarray(T_10[:3, 3].reshape(3, 1), dtype=np.float64)
    R0, R1, P0, P1, Q, _, _ = cv2.stereoRectify(
        K0_RAW, D0_RAW, K1_RAW, D1_RAW, (EUROC_W, EUROC_H), R_rel, t_rel,
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=0.0,
    )
    map0x, map0y = cv2.initUndistortRectifyMap(K0_RAW, D0_RAW, R0, P0, (EUROC_W, EUROC_H), cv2.CV_32FC1)
    map1x, map1y = cv2.initUndistortRectifyMap(K1_RAW, D1_RAW, R1, P1, (EUROC_W, EUROC_H), cv2.CV_32FC1)
    # Rectified pinhole intrinsics (zero distortion!) + baseline (m)
    rect_calib = [float(P0[0, 0]), float(P0[1, 1]), float(P0[0, 2]), float(P0[1, 2])]
    baseline_m = float(abs(P1[0, 3]) / max(abs(P1[0, 0]), 1e-6))

    # Materialize rectified 3-channel PNGs once under _rectified/
    rect0_dir = seq_dir / "_rectified" / "cam0"
    rect1_dir = seq_dir / "_rectified" / "cam1"
    rect0_dir.mkdir(parents=True, exist_ok=True)
    rect1_dir.mkdir(parents=True, exist_ok=True)
    rect_pairs = []
    for idx, (t_ep, p0, p1) in enumerate(pairs):
        out0 = rect0_dir / f"{idx:06d}.png"
        out1 = rect1_dir / f"{idx:06d}.png"
        if not out0.exists():
            im0 = cv2.imread(str(p0), cv2.IMREAD_COLOR)
            cv2.imwrite(str(out0), cv2.remap(im0, map0x, map0y, cv2.INTER_LINEAR))
        if not out1.exists():
            im1 = cv2.imread(str(p1), cv2.IMREAD_COLOR)
            cv2.imwrite(str(out1), cv2.remap(im1, map1x, map1y, cv2.INTER_LINEAR))
        rect_pairs.append((t_ep, out0, out1))

    ts_arr = np.array([x[0] for x in rect_pairs], dtype=np.float64)
    wins = plan_3overlap_time_windows(ts_arr, cfg["win_sec"], cfg["stride_sec"])

    plan = {
        "seq_name": seq_name,
        "dataset": "EuRoC_MAV",
        "raw_dir": str(raw_dir),
        "calib": rect_calib,  # rectified pinhole [fx, fy, cx, cy], zero distortion!
        "baseline_m": round(baseline_m, 6),
        "width": EUROC_W,
        "height": EUROC_H,
        "total_frames": len(rect_pairs),
        "submaps": [],
        "full": None,
    }

    def materialize(name, sub_pairs):
        idir = seq_dir / "_frames" / name
        if idir.exists():
            shutil.rmtree(idir)
        idir.mkdir(parents=True, exist_ok=True)
        ts_file = seq_dir / "_frames" / f"{name}_timestamps.txt"
        for idx, (t_ep, p0, _) in enumerate(sub_pairs):
            os.symlink(p0, idir / f"{idx:06d}.png")
        with ts_file.open("w", encoding="utf-8") as f:
            f.write("# idx raw_idx epoch_sec\n")
            for idx, (t_ep, _, _) in enumerate(sub_pairs):
                f.write(f"{idx} {idx} {t_ep:.9f}\n")
        return {
            "id": name,
            "img_dir": str(idir),
            "ts_file": str(ts_file),
            "rgb_paths": [str(x[1]) for x in sub_pairs],
            "right_paths": [str(x[2]) for x in sub_pairs],
            "epochs": [float(x[0]) for x in sub_pairs],
        }

    for k, (a, b) in enumerate(wins):
        plan["submaps"].append(materialize(f"sub0{k}" if k < 10 else f"sub{k}", rect_pairs[a:b]))
    plan["full"] = materialize("full", rect_pairs)
    (seq_dir / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    # Remove raw uncompressed mav0 after rectified PNGs & gt.txt are materialized to keep disk lean
    shutil.rmtree(raw_dir, ignore_errors=True)
    print(f"[PLAN] {seq_name}: {len(rect_pairs)} frames, baseline={baseline_m:.4f}m -> {len(wins)} submaps ({wins})", flush=True)
    return plan


def run_droid_euroc_segment(seg: dict, calib: list, out_dir: Path, use_stereo: bool, export_pcd: bool = True):
    import cv2
    import torch
    sys.path.insert(0, str(DROID_REPO / "droid_slam"))
    from droid import Droid
    from lietorch import SE3

    out_dir.mkdir(parents=True, exist_ok=True)
    recon = out_dir / "reconstruction.pth"
    pcd = out_dir / "raw_filtered.pcd"
    traj = out_dir / "traj_epoch.txt"
    if traj.exists() and traj.stat().st_size > 100 and ((not export_pcd) or (pcd.exists() and pcd.stat().st_size > 5000)):
        print(f"  [SKIP] {out_dir.parent.name}/{out_dir.name} already done", flush=True)
        return

    t0 = time.time()
    fx, fy, cx, cy = calib[:4]
    args = argparse.Namespace(
        weights=str(DROID_REPO / "droid.pth"),
        buffer=512,
        image_size=[320, 512],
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
        stereo=bool(use_stereo),
        asynchronous=False,
        frontend_device="cuda",
        backend_device="cuda",
    )

    droid = None
    epochs = np.asarray(seg["epochs"], dtype=np.float64)
    for idx, (lp, rp) in enumerate(zip(seg["rgb_paths"], seg["right_paths"])):
        im_l = cv2.imread(lp, cv2.IMREAD_COLOR)
        h0, w0, _ = im_l.shape
        h1 = int(h0 * np.sqrt((384 * 512) / (h0 * w0)))
        w1 = int(w0 * np.sqrt((384 * 512) / (h0 * w0)))
        im_l = cv2.resize(im_l, (w1, h1))[:h1 - h1 % 8, :w1 - w1 % 8]

        intr = torch.as_tensor([fx, fy, cx, cy], dtype=torch.float32)
        intr[0::2] *= (w1 / w0)
        intr[1::2] *= (h1 / h0)

        if use_stereo:
            im_r = cv2.imread(rp, cv2.IMREAD_COLOR)
            im_r = cv2.resize(im_r, (w1, h1))[:h1 - h1 % 8, :w1 - w1 % 8]
            img_t = torch.stack([
                torch.as_tensor(im_l).permute(2, 0, 1),
                torch.as_tensor(im_r).permute(2, 0, 1),
            ], dim=0)  # (2, 3, H, W) — official DROID-SLAM stereo format!
        else:
            img_t = torch.as_tensor(im_l).permute(2, 0, 1)[None]

        if droid is None:
            args.image_size = [img_t.shape[2], img_t.shape[3]]
            droid = Droid(args)
        droid.track(idx, img_t, intrinsics=intr)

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

    twc = SE3(save_data["poses"].float()).inv().data.numpy()
    st = np.clip(save_data["tstamps"].numpy().astype(int), 0, len(epochs) - 1)
    np.savetxt(traj, np.column_stack([epochs[st], twc]), fmt="%.9f")

    del droid
    torch.cuda.empty_cache()

    if export_pcd:
        subprocess.run([
            sys.executable, str(FILTER_PCD),
            str(recon), str(pcd),
            "--filter-count", "2",
            "--filter-threshold", "0.025",
        ], check=True)
    if recon.exists() and (not export_pcd or pcd.exists()):
        recon.unlink()
    print(f"  [DONE] {out_dir.parent.name}/{out_dir.name} ({'STEREO' if use_stereo else 'MONO'}): "
          f"kfs={len(st)}, time={time.time() - t0:.1f}s", flush=True)


def run_self_test():
    """Verify EuRoC GT CSV parsing, active-flight warmup trimming, and 3-overlap window planning."""
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        tp = Path(tmp)
        csv_p = tp / "data.csv"
        tum_p = tp / "gt.txt"
        # Simulate 10s stationary warmup + 100s active flight + 10s stationary landing
        t0_ns = 1403636579763555584
        with csv_p.open("w", encoding="utf-8") as f:
            f.write("#timestamp [ns],p_RS_R_x [m],p_RS_R_y [m],p_RS_R_z [m],q_RS_w [],q_RS_x [],q_RS_y [],q_RS_z []\n")
            for k in range(1200):  # 10 Hz for 120s
                t_s = k * 0.1
                x = 0.0 if t_s < 10.0 else (10.0 if t_s > 110.0 else (t_s - 10.0) * 0.1)
                f.write(f"{t0_ns + int(k * 1e8)},{x:.4f},0.0,1.2,1.0,0.0,0.0,0.0\n")
        gt_t, gt_p = convert_euroc_gt_csv_to_tum(csv_p, tum_p)
        lo, hi = detect_active_flight_interval(gt_t, gt_p)
        assert 8.0 <= (lo - gt_t[0]) <= 12.0, f"Bad takeoff trim: {lo - gt_t[0]}"
        assert 108.0 <= (hi - gt_t[0]) <= 112.0, f"Bad landing trim: {hi - gt_t[0]}"
        ts = np.linspace(lo, hi, 1000)
        wins = plan_3overlap_time_windows(ts, 30.0, 10.0)
        assert len(wins) >= 7, f"Expected >=7 3-overlap windows, got {len(wins)}"
        print(f"[PASS] 18a EuRoC self-test PASSED: active=[{lo-gt_t[0]:.1f}s..{hi-gt_t[0]:.1f}s], {len(wins)} 3-overlap windows!")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", default=list(EUROC_SEQUENCES.keys()))
    ap.add_argument("--download", action="store_true", help="Download missing EuRoC ASL zip sequences")
    ap.add_argument("--prepare-only", action="store_true", help="Only download/rectify/plan (skip DROID)")
    ap.add_argument("--modes", nargs="+", choices=["droid_stereo", "droid_mono"], default=["droid_stereo", "droid_mono"])
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    for seq_name in args.seqs:
        if seq_name not in EUROC_SEQUENCES:
            print(f"[WARN] Unknown sequence: {seq_name}")
            continue
        cfg = EUROC_SEQUENCES[seq_name]
        if args.download:
            download_euroc_sequence(seq_name, cfg)
        plan = prepare_euroc_sequence(seq_name, cfg)
        if plan is None or args.prepare_only:
            continue

        os.chdir(DROID_REPO)
        seq_dir = BENCH_ROOT / seq_name
        for slam_name in args.modes:
            use_stereo = (slam_name == "droid_stereo")
            print(f"\n=== Running {seq_name} / {slam_name} ===", flush=True)
            slam_root = seq_dir / slam_name
            for sm in plan["submaps"]:
                run_droid_euroc_segment(sm, plan["calib"], slam_root / sm["id"], use_stereo=use_stereo, export_pcd=True)
            full_dir = slam_root / "_full_run"
            run_droid_euroc_segment(plan["full"], plan["calib"], full_dir, use_stereo=use_stereo, export_pcd=False)
            shutil.copy2(full_dir / "traj_epoch.txt", slam_root / "full_traj.txt")


if __name__ == "__main__":
    main()
