#!/usr/bin/env python3
"""v2: 6-DoF Orientation + Position Sim(3) Alignment + 3D Cloud-to-LiDAR ICP Polish
    + Complete Before (Full Single-Run) vs After (Overlapping Submap) Comparison & CloudCompare PCD Export.
"""
import json
import math
import sys
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/jiji/Desktop/SMdataset/third_party/DROID-SLAM/droid_slam")
from lietorch import SE3

WORK_ROOT = Path("/home/jiji/Desktop/SMdataset/data_2611/map_test_work")
OUT_ROOT = Path("/home/jiji/Desktop/MAP TEST")
LANG_ROOT = Path("/home/jiji/Desktop/language_1116")
SM_ROOT = Path("/home/jiji/Desktop/SMdataset/data_2611")

# Extrinsics from smhandheld.yaml
EXTRINSIC_T_IL = np.array([0.04165, 0.02326, -0.0284], dtype=np.float64)
R_CL = np.array([
    [0.001270339841, -0.999877656496, 0.015590326356],
    [-0.018821158620, -0.015611483738, -0.999700978075],
    [0.999822059281, 0.000976531976, -0.018838687863],
], dtype=np.float64)
P_CL = np.array([-0.004163170479, 0.059047552837, 0.008175010005], dtype=np.float64)
CAM_IN_IMU = EXTRINSIC_T_IL - R_CL.T @ P_CL

FULL_BASELINES = {
    "1116": {
        "fast_pcd": LANG_ROOT / "1116/Language1116_FASTLIVO2_filter005/pcd/all_raw_points.pcd",
        "fast_traj": LANG_ROOT / "1116/Language1116_FASTLIVO2_filter005/pcd/lidar_poses.txt",
        "droid_recon": SM_ROOT / "droid/Eohakdang1116_droid/reconstruction.pth",
        "droid_pcd": LANG_ROOT / "1116/Language1116_DROID.pcd",
        "mast3r_dir": WORK_ROOT / "Eohakdang1116/mast3r_full",
    },
    "계단": {
        "fast_pcd": LANG_ROOT / "계단/Language_stairs_FASTLIVO2_filter005_voxel015/pcd/all_raw_points.pcd",
        "fast_traj": LANG_ROOT / "계단/Language_stairs_FASTLIVO2_filter005_voxel015/pcd/lidar_poses.txt",
        "droid_recon": SM_ROOT / "droid/Eohakdang_stairs_droid/reconstruction.pth",
        "droid_pcd": LANG_ROOT / "계단/Language_stairs_DROID.pcd",
        "mast3r_dir": WORK_ROOT / "Eohakdang_stairs/mast3r_full",
    },
    "루프": {
        "fast_pcd": LANG_ROOT / "루프/Language_roof_FASTLIVO2_all_raw_points.pcd",
        "fast_traj": LANG_ROOT / "루프/Language_roof_FASTLIVO2_original_lidar_poses.txt",
        "droid_recon": SM_ROOT / "droid/Eohakdang_roof_droid/reconstruction.pth",
        "droid_pcd": LANG_ROOT / "루프/Language_roof_DROID.pcd",
        "mast3r_dir": WORK_ROOT / "Eohakdang_roof/mast3r_full",
    },
}


# ---------------- PCD I/O & Fast Voxel Grid ----------------
def read_binary_pcd(path: Path):
    with path.open("rb") as f:
        lines = []
        while True:
            line = f.readline()
            if not line:
                raise RuntimeError(f"Invalid PCD header: {path}")
            lines.append(line)
            if line.startswith(b"DATA"):
                break
        offset = f.tell()
    fields = next(x for x in lines if x.startswith(b"FIELDS")).decode().split()[1:]
    sizes = list(map(int, next(x for x in lines if x.startswith(b"SIZE")).decode().split()[1:]))
    types = next(x for x in lines if x.startswith(b"TYPE")).decode().split()[1:]
    counts = list(map(int, next(x for x in lines if x.startswith(b"COUNT")).decode().split()[1:]))
    points = int(next(x for x in lines if x.startswith(b"POINTS")).decode().split()[1])
    dtype = []
    for name, size, typ, count in zip(fields, sizes, types, counts):
        if count != 1:
            raise RuntimeError(f"COUNT>1 unsupported in {path}")
        if typ == "F" and size == 4:
            dt = "<f4"
        elif typ == "U" and size == 4:
            dt = "<u4"
        elif typ == "U" and size == 1:
            dt = "u1"
        else:
            raise RuntimeError(f"Unsupported field {name} {typ}{size}")
        dtype.append((name, dt))
    with path.open("rb") as f:
        f.seek(offset)
        arr = np.fromfile(f, dtype=np.dtype(dtype), count=points)
    xyz = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float64)
    finite = np.isfinite(xyz).all(axis=1)
    xyz = xyz[finite]
    if "rgb" in arr.dtype.names:
        rgb_f = arr["rgb"][finite].astype("<f4")
    else:
        rgb_f = np.full(len(xyz), np.uint32(0xC8C8C8).view(np.float32), dtype="<f4")
    return xyz, rgb_f


def write_binary_pcd(path: Path, xyz: np.ndarray, rgb_f: np.ndarray):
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
    out = np.empty(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<f4")])
    if n > 0:
        out["x"] = xyz[:, 0].astype("<f4")
        out["y"] = xyz[:, 1].astype("<f4")
        out["z"] = xyz[:, 2].astype("<f4")
        out["rgb"] = rgb_f.astype("<f4")
    with path.open("wb") as f:
        f.write(header)
        if n > 0:
            out.tofile(f)


def voxel_downsample(xyz: np.ndarray, rgb_f: np.ndarray, voxel_size: float = 0.03):
    if len(xyz) == 0 or voxel_size <= 0:
        return xyz, rgb_f
    med = np.median(xyz, axis=0)
    keep = np.linalg.norm(xyz - med, axis=1) < 80.0
    xyz, rgb_f = xyz[keep], rgb_f[keep]
    if len(xyz) == 0:
        return xyz, rgb_f
    keys = np.floor(xyz / voxel_size).astype(np.int64)
    mins = keys.min(axis=0)
    shifted = keys - mins
    dims = shifted.max(axis=0) + 1
    if dims[0] * dims[1] * dims[2] < 2**62:
        flat = (shifted[:, 0] * dims[1] + shifted[:, 1]) * dims[2] + shifted[:, 2]
        _, first_idx = np.unique(flat, return_index=True)
    else:
        _, first_idx = np.unique(keys, axis=0, return_index=True)
    first_idx.sort()
    return xyz[first_idx], rgb_f[first_idx]


# ---------------- Geometry & 6-DoF Sim(3) Alignment ----------------
def weighted_umeyama(src: np.ndarray, dst: np.ndarray, weights: np.ndarray, allow_scale: bool):
    w = weights / np.maximum(weights.sum(), 1e-12)
    mu_s = (w[:, None] * src).sum(axis=0)
    mu_d = (w[:, None] * dst).sum(axis=0)
    X = src - mu_s
    Y = dst - mu_d
    cov = (Y * w[:, None]).T @ X
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        D[-1, -1] = -1.0
    R = U @ D @ Vt
    if allow_scale:
        var_s = np.sum(w * np.sum(X * X, axis=1))
        scale = float(np.sum(S * np.diag(D)) / max(var_s, 1e-12))
    else:
        scale = 1.0
    t = mu_d - scale * (R @ mu_s)
    return scale, R, t


def robust_umeyama(src: np.ndarray, dst: np.ndarray, allow_scale: bool, huber_delta: float = 0.25, iters: int = 8):
    w = np.ones(len(src), dtype=np.float64)
    s, R, t = 1.0, np.eye(3), np.zeros(3)
    for _ in range(iters):
        s, R, t = weighted_umeyama(src, dst, w, allow_scale)
        err = np.linalg.norm((s * (R @ src.T).T + t) - dst, axis=1)
        w = np.where(err <= huber_delta, 1.0, huber_delta / np.maximum(err, 1e-9))
    err = np.linalg.norm((s * (R @ src.T).T + t) - dst, axis=1)
    return s, R, t, float(np.sqrt(np.mean(err**2))), float(np.median(err))


def align_sim3_6dof(p_vis: np.ndarray, R_vis: np.ndarray, p_fast: np.ndarray, R_fast: np.ndarray,
                    rot_weight: float = 2.5):
    """6-DoF Sim(3) alignment using BOTH camera orientations and positions.
    Eliminates the 1D straight-corridor Roll degeneracy completely!
    """
    n = len(p_vis)
    # 1) Robust Wahba SVD on camera orientations: R_global @ R_vis[i] ~= R_fast[i]
    w = np.ones(n, dtype=np.float64)
    R0 = np.eye(3)
    for _ in range(6):
        M = np.einsum("n,nij,nkj->ik", w, R_fast, R_vis)
        U, _, Vt = np.linalg.svd(M)
        D = np.eye(3)
        if np.linalg.det(U @ Vt) < 0:
            D[-1, -1] = -1.0
        R0 = U @ D @ Vt
        ang_err = np.array([
            np.linalg.norm(Rotation.from_matrix((R0 @ R_vis[i]).T @ R_fast[i]).as_rotvec())
            for i in range(n)
        ])
        w = np.where(ang_err <= 0.08, 1.0, 0.08 / np.maximum(ang_err, 1e-6))

    # 2) Closed-form robust scale & translation given R0
    pv_rot = (R0 @ p_vis.T).T
    w_p = np.ones(n, dtype=np.float64)
    s0, t0 = 1.0, np.zeros(3)
    for _ in range(6):
        wn = w_p / np.maximum(w_p.sum(), 1e-12)
        mu_s = (wn[:, None] * pv_rot).sum(axis=0)
        mu_d = (wn[:, None] * p_fast).sum(axis=0)
        X = pv_rot - mu_s
        Y = p_fast - mu_d
        denom = np.sum(wn * np.sum(X * X, axis=1))
        s0 = float(np.sum(wn * np.sum(X * Y, axis=1)) / max(denom, 1e-12))
        s0 = max(s0, 0.05)
        t0 = mu_d - s0 * mu_s
        err = np.linalg.norm(s0 * pv_rot + t0 - p_fast, axis=1)
        w_p = np.where(err <= 0.25, 1.0, 0.25 / np.maximum(err, 1e-6))

    # 3) Joint nonlinear refinement of (log_s, rotvec, t) over BOTH position & orientation
    x0 = np.concatenate([[math.log(max(s0, 1e-4))], Rotation.from_matrix(R0).as_rotvec(), t0])

    def res_fn(x):
        s = math.exp(x[0])
        R = Rotation.from_rotvec(x[1:4]).as_matrix()
        t = x[4:7]
        pos_r = ((s * (R @ p_vis.T).T + t) - p_fast).reshape(-1)
        # Fast vectorized orientation residual via skew-symmetric part of R_err - I (accurate for small angles)
        R_pred = np.einsum("ij,njk->nik", R, R_vis)
        R_err = np.einsum("nji,njk->nik", R_pred, R_fast)
        rot_vec = 0.5 * np.column_stack([
            R_err[:, 2, 1] - R_err[:, 1, 2],
            R_err[:, 0, 2] - R_err[:, 2, 0],
            R_err[:, 1, 0] - R_err[:, 0, 1],
        ])
        rot_r = (rot_weight * rot_vec).reshape(-1)
        return np.concatenate([pos_r, rot_r])

    sol = least_squares(res_fn, x0, loss="huber", f_scale=0.15, max_nfev=200)
    s = math.exp(sol.x[0])
    R = Rotation.from_rotvec(sol.x[1:4]).as_matrix()
    t = sol.x[4:7]
    pos_err = np.linalg.norm((s * (R @ p_vis.T).T + t) - p_fast, axis=1)
    ori_err_deg = np.array([
        np.degrees(np.linalg.norm(Rotation.from_matrix((R @ R_vis[i]).T @ R_fast[i]).as_rotvec()))
        for i in range(n)
    ])
    return s, R, t, float(np.sqrt(np.mean(pos_err**2))), float(np.median(pos_err)), float(np.median(ori_err_deg))


def icp_se3(src_pts: np.ndarray, dst_pts: np.ndarray, init_R: np.ndarray, init_t: np.ndarray,
            schedule=(2.5, 1.5, 0.8, 0.4, 0.25), iters_per_stage: int = 8):
    tree = cKDTree(dst_pts)
    R = init_R.copy()
    t = init_t.copy()
    if len(src_pts) > 30000:
        rng = np.random.default_rng(42)
        src = src_pts[rng.choice(len(src_pts), 30000, replace=False)]
    else:
        src = src_pts
    inlier_ratio, rmse = 0.0, 999.0
    for thresh in schedule:
        for it in range(iters_per_stage):
            cur = (R @ src.T).T + t
            d, idx = tree.query(cur, workers=-1)
            mask = d < thresh
            inlier_ratio = float(mask.mean())
            if mask.sum() < 200:
                break
            s_in = src[mask]
            d_in = dst_pts[idx[mask]]
            huber = max(0.10, thresh * 0.35)
            w = np.where(d[mask] < huber, 1.0, huber / np.maximum(d[mask], 1e-6))
            _, R_new, t_new = weighted_umeyama(s_in, d_in, w, allow_scale=False)
            delta_t = np.linalg.norm(t_new - t)
            R, t = R_new, t_new
            cur_in = (R @ s_in.T).T + t
            rmse = float(np.sqrt(np.mean(np.sum((cur_in - d_in) ** 2, axis=1))))
            if delta_t < 1e-4 and it >= 2:
                break
    return R, t, rmse, inlier_ratio


def icp_sim3_polish(src_pts: np.ndarray, dst_tree: cKDTree, dst_pts: np.ndarray,
                    init_s: float, init_R: np.ndarray, init_t: np.ndarray,
                    schedule=(0.35, 0.22, 0.14), iters_per_stage: int = 6):
    """Guarded 3D Sim(3) Cloud-to-LiDAR ICP polish to snap visual walls dead onto LiDAR walls."""
    if len(src_pts) > 25000:
        rng = np.random.default_rng(42)
        src = src_pts[rng.choice(len(src_pts), 25000, replace=False)]
    else:
        src = src_pts

    # Baseline 3D cloud error before ICP
    cur0 = (init_s * (init_R @ src.T).T) + init_t
    d0, _ = dst_tree.query(cur0, workers=-1)
    med0 = float(np.median(d0))

    s, R, t = float(init_s), init_R.copy(), init_t.copy()
    for thresh in schedule:
        for it in range(iters_per_stage):
            cur = (s * (R @ src.T).T) + t
            d, idx = dst_tree.query(cur, workers=-1)
            mask = d < thresh
            if mask.sum() < 500:
                break
            s_in = src[mask]
            d_in = dst_pts[idx[mask]]
            huber = max(0.06, thresh * 0.4)
            w = np.where(d[mask] < huber, 1.0, huber / np.maximum(d[mask], 1e-6))
            s_new, R_new, t_new = weighted_umeyama(s_in, d_in, w, allow_scale=True)
            # Safety guards against corridor longitudinal sliding or distortion
            rot_diff = np.degrees(np.linalg.norm(Rotation.from_matrix(init_R.T @ R_new).as_rotvec()))
            scale_ratio = s_new / max(init_s, 1e-6)
            trans_diff = np.linalg.norm(t_new - init_t)
            if rot_diff > 6.0 or scale_ratio < 0.92 or scale_ratio > 1.08 or trans_diff > 0.35:
                break
            s, R, t = s_new, R_new, t_new

    cur1 = (s * (R @ src.T).T) + t
    d1, _ = dst_tree.query(cur1, workers=-1)
    med1 = float(np.median(d1))
    if med1 < med0:
        return s, R, t, med0, med1, True
    return init_s, init_R, init_t, med0, med0, False


def eval_cloud_to_ref(pts: np.ndarray, ref_tree: cKDTree):
    if len(pts) == 0:
        return {"median_m": 999.0, "p90_m": 999.0, "frac_10cm": 0.0, "frac_15cm": 0.0, "frac_30cm": 0.0}
    sub = pts[::max(1, len(pts) // 30000)]
    d, _ = ref_tree.query(sub, workers=-1)
    return {
        "median_m": float(np.median(d)),
        "p90_m": float(np.percentile(d, 90)),
        "frac_10cm": float((d < 0.10).mean()),
        "frac_15cm": float((d < 0.15).mean()),
        "frac_30cm": float((d < 0.30).mean()),
    }


def fast_traj_to_cam(path: Path):
    arr = np.loadtxt(path)
    t = arr[:, 0]
    pos_imu = arr[:, 1:4]
    quat = arr[:, 4:8]
    rots_imu = Rotation.from_quat(quat).as_matrix()
    pos_cam = pos_imu + np.einsum("nij,j->ni", rots_imu, CAM_IN_IMU)
    rots_cam = np.einsum("nij,kj->nik", rots_imu, R_CL)  # R_w_imu @ R_CL.T
    return t, pos_imu, pos_cam, rots_imu, rots_cam


def match_poses_nearest(t_q: np.ndarray, t_ref: np.ndarray, p_ref: np.ndarray, R_ref: np.ndarray, max_gap: float = 0.25):
    idx = np.searchsorted(t_ref, t_q).clip(1, len(t_ref) - 1)
    left = idx - 1
    choose_left = np.abs(t_ref[left] - t_q) <= np.abs(t_ref[idx] - t_q)
    best = np.where(choose_left, left, idx)
    dt = np.abs(t_ref[best] - t_q)
    valid = dt <= max_gap
    tq = t_q[valid]
    pq = np.column_stack([np.interp(tq, t_ref, p_ref[:, k]) for k in range(3)])
    Rq = R_ref[best[valid]]
    return valid, tq, pq, Rq


def load_full_image_timestamps(plan: dict):
    img_dir = Path(plan["image_dir"])
    ts_csv = img_dir / "timestamps.csv"
    if ts_csv.exists():
        arr = np.loadtxt(ts_csv, delimiter=",", skiprows=1)
        return arr[:, 2] / 1e9
    imgs = sorted(img_dir.glob("*.png"), key=lambda p: int(p.stem.split("_")[0]))
    return np.array([int(p.stem.split("_")[1]) / 1e9 for p in imgs], dtype=np.float64)


def load_droid_full_traj(recon_path: Path, full_img_ts: np.ndarray):
    b = torch.load(recon_path, map_location="cpu", weights_only=False)
    twc = SE3(b["poses"].float()).inv().data.numpy()
    st = b["tstamps"].numpy().astype(int)
    st = np.clip(st, 0, len(full_img_ts) - 1)
    epochs = full_img_ts[st]
    pos = twc[:, :3]
    rots = Rotation.from_quat(twc[:, 3:7]).as_matrix()
    return epochs, pos, rots


# ---------------- SE(3) Submap Pose Graph ----------------
def se3_to_vec(R, t):
    return np.concatenate([Rotation.from_matrix(R).as_rotvec(), t])


def vec_to_se3(v):
    return Rotation.from_rotvec(v[:3]).as_matrix(), v[3:6]


def solve_se3_submap_pgo(num_submaps: int, init_poses: list, edges: list):
    if num_submaps <= 1:
        return init_poses
    x0 = np.concatenate([se3_to_vec(R, t) for (R, t) in init_poses[1:]])

    def unpack(x):
        poses = [(np.eye(3), np.zeros(3))]
        for k in range(num_submaps - 1):
            poses.append(vec_to_se3(x[6 * k : 6 * (k + 1)]))
        return poses

    def residuals(x):
        poses = unpack(x)
        res = []
        for (i, j, R_ij, t_ij, w_rot, w_trans) in edges:
            Ri, ti = poses[i]
            Rj, tj = poses[j]
            R_pred = Ri.T @ Rj
            t_pred = Ri.T @ (tj - ti)
            R_err = R_ij.T @ R_pred
            res.append(w_rot * Rotation.from_matrix(R_err).as_rotvec())
            res.append(w_trans * (t_pred - t_ij))
        return np.concatenate(res)

    sol = least_squares(residuals, x0, loss="huber", f_scale=0.5, max_nfev=400)
    return unpack(sol.x)


# ---------------- Process Map ----------------
def process_map(name: str, plan: dict):
    tag = plan["tag"]
    submaps = plan["submaps"]
    M = len(submaps)
    map_out = OUT_ROOT / name
    for d in ["00_FULL_BEFORE", "FASTLIVO2", "DROID", "MASt3R"]:
        (map_out / d).mkdir(parents=True, exist_ok=True)

    print(f"\n==================== V2 6-DoF + BEFORE/AFTER: {name} ({tag}) ====================")
    base_cfg = FULL_BASELINES[name]
    full_img_ts = load_full_image_timestamps(plan)

    # ---------- 1. FAST-LIVO2 Submap PGO (same proven SE(3) + strict ICP loop closure) ----------
    fast_data = []
    for sm in submaps:
        sid = sm["id"]
        d = WORK_ROOT / tag / "fastlivo2" / sid
        t, p_imu, p_cam, r_imu, r_cam = fast_traj_to_cam(d / "lidar_poses.txt")
        xyz_raw, rgb_raw = read_binary_pcd(d / "all_raw_points.pcd")
        xyz_icp, _ = voxel_downsample(xyz_raw, rgb_raw, voxel_size=0.10)
        fast_data.append({
            "id": sid, "t": t, "p_imu": p_imu, "p_cam": p_cam, "r_imu": r_imu, "r_cam": r_cam,
            "xyz_raw": xyz_raw, "rgb_raw": rgb_raw, "xyz_icp": xyz_icp
        })

    init_fast_poses = [(np.eye(3), np.zeros(3))]
    pgo_edges = []
    for k in range(M - 1):
        fa, fb = fast_data[k], fast_data[k + 1]
        valid, _, pa_q, _ = match_poses_nearest(fb["t"], fa["t"], fa["p_imu"], fa["r_imu"], max_gap=0.15)
        pb_q = fb["p_imu"][valid]
        _, R_ab, t_ab, rmse, _ = robust_umeyama(pb_q, pa_q, allow_scale=False, huber_delta=0.15)
        R_icp, t_icp, icp_rmse, icp_inlier = icp_se3(
            fb["xyz_icp"], fa["xyz_icp"], R_ab, t_ab, schedule=(0.8, 0.45, 0.25), iters_per_stage=8
        )
        R_use, t_use = (R_icp, t_icp) if (icp_inlier > 0.30 and icp_rmse < 0.14) else (R_ab, t_ab)
        w_edge = float(np.clip(0.05 / max(rmse, 0.025), 0.35, 2.0))
        pgo_edges.append((k, k + 1, R_use, t_use, w_edge, w_edge))
        Rp, tp = init_fast_poses[-1]
        init_fast_poses.append((Rp @ R_use, Rp @ t_use + tp))

    loop_closures = []
    for i in range(M):
        Ri0, ti0 = init_fast_poses[i]
        pi_g = (Ri0 @ fast_data[i]["p_imu"].T).T + ti0
        for j in range(i + 2, M):
            Rj0, tj0 = init_fast_poses[j]
            pj_g = (Rj0 @ fast_data[j]["p_imu"].T).T + tj0
            dists, _ = cKDTree(pi_g).query(pj_g)
            min_d = float(dists.min())
            close_frac = float((dists < 6.0).mean())
            if min_d < 8.0 and close_frac > 0.05:
                R_init = Ri0.T @ Rj0
                t_init = Ri0.T @ (tj0 - ti0)
                R_lc, t_lc, lc_rmse, lc_inlier = icp_se3(
                    fast_data[j]["xyz_icp"], fast_data[i]["xyz_icp"],
                    R_init, t_init, schedule=(6.0, 3.0, 1.5, 0.7, 0.30), iters_per_stage=10
                )
                rot_d = float(np.degrees(np.linalg.norm(Rotation.from_matrix(R_init.T @ R_lc).as_rotvec())))
                if lc_inlier > 0.45 and lc_rmse < 0.095 and rot_d < 20.0:
                    w_lc = 3.5 * lc_inlier
                    pgo_edges.append((i, j, R_lc, t_lc, w_lc, w_lc))
                    loop_closures.append({"pair": f"{fast_data[i]['id']}<->{fast_data[j]['id']}", "icp_rmse_m": lc_rmse, "inlier": lc_inlier})

    opt_fast_poses = solve_se3_submap_pgo(M, init_fast_poses, pgo_edges)

    fast_merged_xyz, fast_merged_rgb = [], []
    fast_sub_cam = []
    fast_sub_trees = []
    fast_all_t, fast_all_pcam, fast_all_rcam = [], [], []

    for k in range(M):
        fd = fast_data[k]
        R, t = opt_fast_poses[k]
        xyz_g = (R @ fd["xyz_raw"].T).T + t
        xyz_v, rgb_v = voxel_downsample(xyz_g, fd["rgb_raw"], voxel_size=0.03)
        write_binary_pcd(map_out / "FASTLIVO2" / f"{name}_FASTLIVO2_{fd['id']}.pcd", xyz_v, rgb_v)
        fast_merged_xyz.append(xyz_v)
        fast_merged_rgb.append(rgb_v)
        fast_sub_trees.append((cKDTree(xyz_v), xyz_v))

        p_cam_g = (R @ fd["p_cam"].T).T + t
        r_cam_g = np.einsum("ij,njk->nik", R, fd["r_cam"])
        fast_sub_cam.append((fd["t"], p_cam_g, r_cam_g))
        fast_all_t.append(fd["t"])
        fast_all_pcam.append(p_cam_g)
        fast_all_rcam.append(r_cam_g)

    fast_m_xyz, fast_m_rgb = voxel_downsample(
        np.concatenate(fast_merged_xyz, axis=0), np.concatenate(fast_merged_rgb, axis=0), voxel_size=0.03
    )
    write_binary_pcd(map_out / "FASTLIVO2" / f"{name}_FASTLIVO2_merged.pcd", fast_m_xyz, fast_m_rgb)
    fast_merged_tree = cKDTree(fast_m_xyz)

    # Sort combined global FAST-LIVO2 camera trajectory (for evaluating Full single-run DROID/MASt3R on same ref!)
    cat_t = np.concatenate(fast_all_t)
    cat_p = np.concatenate(fast_all_pcam, axis=0)
    cat_r = np.concatenate(fast_all_rcam, axis=0)
    order = np.argsort(cat_t)
    # Deduplicate close timestamps
    keep_u = np.concatenate([[True], np.diff(cat_t[order]) > 0.02])
    ref_t = cat_t[order][keep_u]
    ref_p = cat_p[order][keep_u]
    ref_r = cat_r[order][keep_u]

    # ---------- 2. Export FAST-LIVO2 FULL (Before) in same sub00 world frame ----------
    ff_t, ff_pimu, ff_pcam, ff_rimu, ff_rcam = fast_traj_to_cam(base_cfg["fast_traj"])
    ff_xyz, ff_rgb = read_binary_pcd(base_cfg["fast_pcd"])
    ff_xyz_v, ff_rgb_v = voxel_downsample(ff_xyz, ff_rgb, voxel_size=0.03)
    write_binary_pcd(map_out / "00_FULL_BEFORE" / f"{name}_FASTLIVO2_FULL_before.pcd", ff_xyz_v, ff_rgb_v)

    # Metrics for FAST-LIVO2 Before vs After
    p0_a = (opt_fast_poses[0][0] @ fast_data[0]["p_imu"][0]) + opt_fast_poses[0][1]
    pN_a = (opt_fast_poses[-1][0] @ fast_data[-1]["p_imu"][-1]) + opt_fast_poses[-1][1]
    z_after = np.concatenate([((opt_fast_poses[k][0] @ fast_data[k]["p_imu"].T).T + opt_fast_poses[k][1])[:, 2] for k in range(M)])
    report = {
        "map_name": name,
        "fastlivo2": {
            "FULL_before": {
                "start_end_gap_m": float(np.linalg.norm(ff_pimu[-1] - ff_pimu[0])),
                "z_span_m": float(ff_pimu[:, 2].max() - ff_pimu[:, 2].min()),
                "points": int(len(ff_xyz_v)),
            },
            "SUBMAP_after": {
                "start_end_gap_m": float(np.linalg.norm(pN_a - p0_a)),
                "z_span_m": float(z_after.max() - z_after.min()),
                "points": int(len(fast_m_xyz)),
                "loop_closures": loop_closures,
            },
        },
        "droid": {"FULL_before": {}, "SUBMAP_after": {"submaps": []}},
        "mast3r": {"FULL_before": {}, "SUBMAP_after": {"submaps": []}},
    }

    # ---------- 3. Process DROID & MASt3R: Full (Before) vs 6-DoF+ICP Submaps (After) ----------
    vis_sub_trajs = {}
    vis_full_trajs = {}

    for slam_key, folder_name, work_sub in [("droid", "DROID", "droid"), ("mast3r", "MASt3R", "mast3r")]:
        # (A) FULL SINGLE-RUN (Before) aligned with ONE single global 6-DoF Sim(3)
        if slam_key == "droid":
            ft_v, fp_v, fr_v = load_droid_full_traj(base_cfg["droid_recon"], full_img_ts)
            full_pcd_src = base_cfg["droid_pcd"]
        else:
            m_full_arr = np.loadtxt(base_cfg["mast3r_dir"] / "traj_epoch.txt")
            ft_v, fp_v = m_full_arr[:, 0], m_full_arr[:, 1:4]
            fr_v = Rotation.from_quat(m_full_arr[:, 4:8]).as_matrix()
            full_pcd_src = base_cfg["mast3r_dir"] / "raw_filtered.pcd"

        valid_f, _, pf_ref, rf_ref = match_poses_nearest(ft_v, ref_t, ref_p, ref_r, max_gap=0.35)
        sf, Rf, tf_v, ate_full_rmse, ate_full_med, ori_full_deg = align_sim3_6dof(
            fp_v[valid_f], fr_v[valid_f], pf_ref, rf_ref, rot_weight=2.5
        )
        full_xyz_raw, full_rgb_raw = read_binary_pcd(full_pcd_src)
        full_xyz_g = (sf * (Rf @ full_xyz_raw.T).T) + tf_v
        full_xyz_v, full_rgb_v = voxel_downsample(full_xyz_g, full_rgb_raw, voxel_size=0.03)
        write_binary_pcd(map_out / "00_FULL_BEFORE" / f"{name}_{folder_name}_FULL_before.pcd", full_xyz_v, full_rgb_v)
        full_cloud_stats = eval_cloud_to_ref(full_xyz_v, fast_merged_tree)
        vis_full_trajs[slam_key] = (sf * (Rf @ fp_v.T).T) + tf_v
        report[slam_key]["FULL_before"] = {
            "global_scale": float(sf),
            "ate_rmse_m": ate_full_rmse,
            "ate_median_m": ate_full_med,
            "ori_median_deg": ori_full_deg,
            "cloud_to_lidar": full_cloud_stats,
            "points": int(len(full_xyz_v)),
        }
        print(
            f"  [{folder_name:6s} FULL BEFORE] ATE={ate_full_rmse:.3f}m, ori={ori_full_deg:.2f}deg | "
            f"3D_med={full_cloud_stats['median_m']:.3f}m, p90={full_cloud_stats['p90_m']:.3f}m, <15cm={full_cloud_stats['frac_15cm']*100:.1f}%"
        )

        # (B) SUBMAP-OPTIMIZED (After): 6-DoF Orientation+Position Sim(3) + Guarded 3D Cloud-to-LiDAR Sim(3) ICP!
        merged_xyz, merged_rgb = [], []
        sub_trajs = []
        sub_ates = []
        sub_scales = []
        for k, sm in enumerate(submaps):
            sid = sm["id"]
            d = WORK_ROOT / tag / work_sub / sid
            arr = np.loadtxt(d / "traj_epoch.txt")
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            tv, pv = arr[:, 0], arr[:, 1:4]
            rv = Rotation.from_quat(arr[:, 4:8]).as_matrix()

            tf_s, pf_s, rf_s = fast_sub_cam[k]
            valid_s, _, pf_q, rf_q = match_poses_nearest(tv, tf_s, pf_s, rf_s, max_gap=0.30)
            s_k, R_k, t_k, ate_rmse, ate_med, ori_deg = align_sim3_6dof(
                pv[valid_s], rv[valid_s], pf_q, rf_q, rot_weight=2.5
            )

            xyz_raw, rgb_raw = read_binary_pcd(d / "raw_filtered.pcd")
            # 3D Cloud-to-LiDAR Sim(3) ICP polish against this submap's LiDAR walls!
            sub_tree, sub_lidar_pts = fast_sub_trees[k]
            s_icp, R_icp, t_icp, med_pre, med_post, icp_used = icp_sim3_polish(
                xyz_raw, sub_tree, sub_lidar_pts, s_k, R_k, t_k
            )
            xyz_g = (s_icp * (R_icp @ xyz_raw.T).T) + t_icp
            xyz_v, rgb_v = voxel_downsample(xyz_g, rgb_raw, voxel_size=0.03)
            out_pcd = map_out / folder_name / f"{name}_{folder_name}_{sid}.pcd"
            write_binary_pcd(out_pcd, xyz_v, rgb_v)
            merged_xyz.append(xyz_v)
            merged_rgb.append(rgb_v)

            pv_g = (s_icp * (R_icp @ pv.T).T) + t_icp
            sub_trajs.append(pv_g)
            # Re-measure ATE after ICP
            err_post = np.linalg.norm(pv_g[valid_s] - pf_q, axis=1)
            ate_post = float(np.sqrt(np.mean(err_post**2)))
            sub_ates.append(ate_post)
            sub_scales.append(float(s_icp))
            cstats = eval_cloud_to_ref(xyz_v, sub_tree)
            report[slam_key]["SUBMAP_after"]["submaps"].append({
                "id": sid,
                "scale": float(s_icp),
                "ate_rmse_m": ate_post,
                "ori_median_deg": ori_deg,
                "icp_polished": icp_used,
                "cloud_to_lidar": cstats,
                "points": int(len(xyz_v)),
            })
            print(
                f"  [{folder_name:6s} {sid} AFTER ] scale={s_icp:.3f}, ATE={ate_post:.3f}m, ori={ori_deg:.2f}deg | "
                f"3D_med={cstats['median_m']:.3f}m (pre={med_pre:.3f}m), <15cm={cstats['frac_15cm']*100:.1f}%"
            )

        m_xyz, m_rgb = voxel_downsample(
            np.concatenate(merged_xyz, axis=0), np.concatenate(merged_rgb, axis=0), voxel_size=0.03
        )
        write_binary_pcd(map_out / folder_name / f"{name}_{folder_name}_merged.pcd", m_xyz, m_rgb)
        merged_cloud_stats = eval_cloud_to_ref(m_xyz, fast_merged_tree)
        report[slam_key]["SUBMAP_after"]["merged_cloud_to_lidar"] = merged_cloud_stats
        report[slam_key]["SUBMAP_after"]["mean_ate_rmse_m"] = float(np.mean(sub_ates))
        report[slam_key]["SUBMAP_after"]["scale_min_max"] = [float(min(sub_scales)), float(max(sub_scales))]
        report[slam_key]["SUBMAP_after"]["points"] = int(len(m_xyz))
        vis_sub_trajs[slam_key] = sub_trajs
        print(
            f"  ==> [{folder_name:6s} SUBMAP MERGED] mean_ATE={np.mean(sub_ates):.3f}m | "
            f"3D_med={merged_cloud_stats['median_m']:.3f}m, p90={merged_cloud_stats['p90_m']:.3f}m, <15cm={merged_cloud_stats['frac_15cm']*100:.1f}%"
        )

    # ---------- 4. Save JSON report + Before vs After Visualization ----------
    (map_out / "before_vs_after_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    disp_name = {"1116": "1116 (Corridor)", "계단": "Stairs", "루프": "Loop (Out & Back)"}.get(name, name)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    # Panel 1: Top-down XY Full (Before) vs Submap (After)
    ax = axes[0]
    ax.plot(ff_pcam[:, 0], ff_pcam[:, 1], "--", color="gray", lw=1.8, alpha=0.6, label="FAST Full (Before)")
    ax.plot(vis_full_trajs["droid"][:, 0], vis_full_trajs["droid"][:, 1], "--", color="tab:blue", lw=1.4, alpha=0.6, label="DROID Full (Before)")
    ax.plot(vis_full_trajs["mast3r"][:, 0], vis_full_trajs["mast3r"][:, 1], "--", color="tab:orange", lw=1.4, alpha=0.6, label="MASt3R Full (Before)")
    for k in range(M):
        ax.plot(fast_sub_cam[k][1][:, 0], fast_sub_cam[k][1][:, 1], "-", color="black", lw=2.0, label="FAST Submap (After)" if k == 0 else None)
        ax.plot(vis_sub_trajs["droid"][k][:, 0], vis_sub_trajs["droid"][k][:, 1], "-", color="tab:blue", lw=1.6, label="DROID Submap (After)" if k == 0 else None)
        ax.plot(vis_sub_trajs["mast3r"][k][:, 0], vis_sub_trajs["mast3r"][k][:, 1], "-", color="tab:orange", lw=1.4, label="MASt3R Submap (After)" if k == 0 else None)
    ax.set_title(f"{disp_name}: Top-Down XY (Dashed=Full, Solid=Submap)")
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.axis("equal"); ax.grid(True, alpha=0.3); ax.legend(fontsize=7)

    # Panel 2: Side-view X-Z Full vs Submap
    ax = axes[1]
    ax.plot(ff_pcam[:, 0], ff_pcam[:, 2], "--", color="gray", lw=1.8, alpha=0.6, label="FAST Full (Before)")
    ax.plot(vis_full_trajs["droid"][:, 0], vis_full_trajs["droid"][:, 2], "--", color="tab:blue", lw=1.4, alpha=0.6, label="DROID Full (Before)")
    ax.plot(vis_full_trajs["mast3r"][:, 0], vis_full_trajs["mast3r"][:, 2], "--", color="tab:orange", lw=1.4, alpha=0.6, label="MASt3R Full (Before)")
    for k in range(M):
        ax.plot(fast_sub_cam[k][1][:, 0], fast_sub_cam[k][1][:, 2], "-", color="black", lw=2.0, label="FAST Submap (After)" if k == 0 else None)
        ax.plot(vis_sub_trajs["droid"][k][:, 0], vis_sub_trajs["droid"][k][:, 2], "-", color="tab:blue", lw=1.6, label="DROID Submap (After)" if k == 0 else None)
        ax.plot(vis_sub_trajs["mast3r"][k][:, 0], vis_sub_trajs["mast3r"][k][:, 2], "-", color="tab:orange", lw=1.4, label="MASt3R Submap (After)" if k == 0 else None)
    ax.set_title(f"{disp_name}: Side View X-Z (Elevation Drift)")
    ax.set_xlabel("X (m)"); ax.set_ylabel("Z (m)"); ax.grid(True, alpha=0.3); ax.legend(fontsize=7)

    # Panel 3: Bar chart of Before (Full) vs After (Submap) 3D Cloud Error & ATE
    ax = axes[2]
    labels = ["DROID\nATE", "DROID\n3D Med", "DROID\n3D P90", "MASt3R\nATE", "MASt3R\n3D Med", "MASt3R\n3D P90"]
    before_vals = [
        report["droid"]["FULL_before"]["ate_rmse_m"],
        report["droid"]["FULL_before"]["cloud_to_lidar"]["median_m"],
        report["droid"]["FULL_before"]["cloud_to_lidar"]["p90_m"],
        report["mast3r"]["FULL_before"]["ate_rmse_m"],
        report["mast3r"]["FULL_before"]["cloud_to_lidar"]["median_m"],
        report["mast3r"]["FULL_before"]["cloud_to_lidar"]["p90_m"],
    ]
    after_vals = [
        report["droid"]["SUBMAP_after"]["mean_ate_rmse_m"],
        report["droid"]["SUBMAP_after"]["merged_cloud_to_lidar"]["median_m"],
        report["droid"]["SUBMAP_after"]["merged_cloud_to_lidar"]["p90_m"],
        report["mast3r"]["SUBMAP_after"]["mean_ate_rmse_m"],
        report["mast3r"]["SUBMAP_after"]["merged_cloud_to_lidar"]["median_m"],
        report["mast3r"]["SUBMAP_after"]["merged_cloud_to_lidar"]["p90_m"],
    ]
    x = np.arange(len(labels))
    ax.bar(x - 0.18, before_vals, width=0.35, color="lightcoral", label="Full Single-Run (Before)")
    ax.bar(x + 0.18, after_vals, width=0.35, color="seagreen", label="Submap + 6DoF ICP (After)")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Error (m) - Lower is Better")
    ax.set_title(f"{disp_name}: Before (Full) vs After (Submap)")
    ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(map_out / "before_vs_after_comparison.png", dpi=150)
    plt.close(fig)
    print(f"  [SAVED] {map_out / 'before_vs_after_report.json'} & before_vs_after_comparison.png")


def main():
    master = json.loads((WORK_ROOT / "master_plan.json").read_text())
    for name, plan in master.items():
        process_map(name, plan)
    print("\nALL V2 6-DoF + BEFORE/AFTER EXPORTS COMPLETE!")


if __name__ == "__main__":
    main()
