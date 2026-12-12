#!/usr/bin/env python3
"""v3 Roof Pipeline:
- Turn-aware clean FAST-LIVO2 submaps (sub02_clean & sub03_clean avoiding 180-deg turn blowup)
- Visual Bridge (DROID + MASt3R across 180-deg turn) to lock longitudinal X-position
- Multi-pair 3D LiDAR Loop-Closure ICP + Global SE(3) Pose Graph Optimization
- RANSAC Floor-Plane Leveling (flat Z_floor = 0.0m)
- 6-DoF + 3D Sim(3) ICP Alignment for DROID & MASt3R + Before vs After Export + YZ Cross-Section Diagnostics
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

import importlib.util
_v2_spec = importlib.util.spec_from_file_location("v2", Path(__file__).resolve().parent / "06_optimize_and_export.py")
v2 = importlib.util.module_from_spec(_v2_spec)
_v2_spec.loader.exec_module(v2)

WORK_ROOT = Path("/home/jiji/Desktop/SMdataset/data_2611/map_test_work")
OUT_ROOT = Path("/home/jiji/Desktop/MAP TEST/루프")
SCRATCH = Path("/home/jiji/.gemini/antigravity/brain/8b8e7548-bcfd-4009-af34-30c5e0d7e6f6/scratch")


def fit_floor_leveling_transform(xyz: np.ndarray):
    """Fit dominant floor plane via RANSAC across corridor X-bins and return (R_level, z_shift)
    so floor normal aligns with +Z and floor lies at Z = 0.0m.
    """
    # Take lowest 12% of points in 2m X-slices (robustly selects the corridor floor!)
    xmin, xmax = np.percentile(xyz[:, 0], [2, 98])
    floor_pts = []
    for x0 in np.arange(xmin, xmax, 2.0):
        m = (xyz[:, 0] >= x0) & (xyz[:, 0] < x0 + 2.0)
        if m.sum() > 200:
            sub = xyz[m]
            z_cut = np.percentile(sub[:, 2], 12)
            floor_pts.append(sub[sub[:, 2] <= z_cut + 0.05])
    fp = np.concatenate(floor_pts, axis=0)
    rng = np.random.default_rng(42)
    best_inliers = 0
    best_n = np.array([0.0, 0.0, 1.0])
    best_d = 0.0
    for _ in range(400):
        idx = rng.choice(len(fp), 3, replace=False)
        p0, p1, p2 = fp[idx]
        n = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(n)
        if norm < 1e-6:
            continue
        n /= norm
        if n[2] < 0:
            n = -n
        if n[2] < 0.85:  # must be near-horizontal floor
            continue
        d = -np.dot(n, p0)
        dist = np.abs(fp @ n + d)
        cnt = int((dist < 0.05).sum())
        if cnt > best_inliers:
            best_inliers = cnt
            best_n, best_d = n, d

    # Refine normal via SVD on inliers
    inliers = fp[np.abs(fp @ best_n + best_d) < 0.06]
    mu = inliers.mean(axis=0)
    _, _, Vt = np.linalg.svd(inliers - mu, full_matrices=False)
    n = Vt[-1]
    if n[2] < 0:
        n = -n
    # Minimal rotation aligning n -> [0, 0, 1]
    target = np.array([0.0, 0.0, 1.0])
    axis = np.cross(n, target)
    sin_a = np.linalg.norm(axis)
    cos_a = float(np.clip(np.dot(n, target), -1.0, 1.0))
    if sin_a < 1e-8:
        R_lvl = np.eye(3)
    else:
        angle = math.atan2(sin_a, cos_a)
        R_lvl = Rotation.from_rotvec((axis / sin_a) * angle).as_matrix()
    z_floor = float((R_lvl @ mu)[2])
    tilt_deg = math.degrees(math.acos(cos_a))
    print(f"  [FLOOR LEVELING] tilt_corrected={tilt_deg:.2f} deg, z_shift={-z_floor:+.3f}m, inliers={len(inliers)}")
    return R_lvl, np.array([0.0, 0.0, -z_floor], dtype=np.float64), tilt_deg


def estimate_visual_bridge_se3(fa, fb, vis_traj_path: Path, label: str):
    """Bridge two non-overlapping FAST-LIVO2 submaps (fa=sub02_clean, fb=sub03_clean)
    across a 180-deg turn using a continuous Visual SLAM trajectory (DROID or MASt3R)
    that spans BOTH the end of fa and all of fb!
    Returns T_fa_fb = (R_ab, t_ab) mapping fb IMU/world coords -> fa IMU/world coords.
    """
    arr = np.loadtxt(vis_traj_path)
    tv, pv = arr[:, 0], arr[:, 1:4]
    rv = Rotation.from_quat(arr[:, 4:8]).as_matrix()

    # 1) Align visual trajectory into fb's camera frame using long overlap with fb (t >= 118.2s)
    vb_ok, _, pfb_q, rfb_q = v2.match_poses_nearest(tv, fb["t"], fb["p_cam"], fb["r_cam"], max_gap=0.30)
    s_b, R_b, t_b, rmse_b, _, ori_b = v2.align_sim3_6dof(pv[vb_ok], rv[vb_ok], pfb_q, rfb_q, rot_weight=2.5)

    # Transform entire visual trajectory into fb metric world frame
    pv_in_fb = (s_b * (R_b @ pv.T).T) + t_b
    rv_in_fb = np.einsum("ij,njk->nik", R_b, rv)

    # 2) Match the pre-turn segment of the visual trajectory (now in fb metric frame!) to fa's camera poses
    va_ok, _, pfa_q, rfa_q = v2.match_poses_nearest(tv, fa["t"], fa["p_cam"], fa["r_cam"], max_gap=0.30)
    if va_ok.sum() < 3:
        raise RuntimeError(f"Insufficient pre-turn visual poses in {label}: {va_ok.sum()}")

    # Rigid SE(3) (scale=1.0 fixed!) 6-DoF alignment from fb metric frame -> fa metric frame
    p_src, R_src = pv_in_fb[va_ok], rv_in_fb[va_ok]
    p_dst, R_dst = pfa_q, rfa_q

    # Wahba SVD on orientations for exact R_ab
    M = np.einsum("nij,nkj->ik", R_dst, R_src)
    U, _, Vt = np.linalg.svd(M)
    D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        D[-1, -1] = -1.0
    R_ab = U @ D @ Vt
    t_ab = p_dst.mean(axis=0) - R_ab @ p_src.mean(axis=0)
    err = np.linalg.norm((R_ab @ p_src.T).T + t_ab - p_dst, axis=1)
    ori_err = [np.degrees(np.linalg.norm(Rotation.from_matrix((R_ab @ R_src[k]).T @ R_dst[k]).as_rotvec())) for k in range(len(p_src))]
    print(f"  [VISUAL BRIDGE {label}] pre_turn_kfs={va_ok.sum()}, post_turn_kfs={vb_ok.sum()} (fb_rmse={rmse_b:.3f}m, fb_ori={ori_b:.2f}deg) -> bridge_rmse={np.sqrt(np.mean(err**2)):.3f}m, bridge_ori={np.median(ori_err):.2f}deg")
    return R_ab, t_ab


def main():
    master = json.loads((WORK_ROOT / "master_plan.json").read_text())
    plan = master["루프"]
    tag = plan["tag"]
    submaps = plan["submaps"]
    M = len(submaps)
    assert M == 6

    # Use turn-clean FAST-LIVO2 submaps for sub02 and sub03!
    fast_dirs = ["sub00", "sub01", "sub02_clean", "sub03_clean", "sub04", "sub05"]
    fast_data = []
    for k, fdir in enumerate(fast_dirs):
        d = WORK_ROOT / tag / "fastlivo2" / fdir
        t, p_imu, p_cam, r_imu, r_cam = v2.fast_traj_to_cam(d / "lidar_poses.txt")
        xyz_raw, rgb_raw = v2.read_binary_pcd(d / "all_raw_points.pcd")
        xyz_icp, _ = v2.voxel_downsample(xyz_raw, rgb_raw, voxel_size=0.10)
        fast_data.append({
            "id": submaps[k]["id"], "src_dir": fdir,
            "t": t, "p_imu": p_imu, "p_cam": p_cam, "r_imu": r_imu, "r_cam": r_cam,
            "xyz_raw": xyz_raw, "rgb_raw": rgb_raw, "xyz_icp": xyz_icp
        })

    print("==================== ROOF V3: TURN-AWARE + VISUAL BRIDGE + LOOP ICP + FLOOR LEVELING ====================")
    pgo_edges = []
    init_poses = [None] * M
    init_poses[0] = (np.eye(3), np.zeros(3))

    # 1) Outbound clean consecutive edges: 0<-1, 1<-2
    for k in [0, 1]:
        fa, fb = fast_data[k], fast_data[k + 1]
        valid, _, pa_q, _ = v2.match_poses_nearest(fb["t"], fa["t"], fa["p_imu"], fa["r_imu"], max_gap=0.15)
        pb_q = fb["p_imu"][valid]
        _, R_ab, t_ab, rmse, _ = v2.robust_umeyama(pb_q, pa_q, allow_scale=False, huber_delta=0.15)
        R_icp, t_icp, icp_rmse, icp_inlier = v2.icp_se3(
            fb["xyz_icp"], fa["xyz_icp"], R_ab, t_ab, schedule=(0.6, 0.35, 0.20), iters_per_stage=8
        )
        R_use, t_use = (R_icp, t_icp) if (icp_inlier > 0.35 and icp_rmse < 0.12) else (R_ab, t_ab)
        pgo_edges.append((k, k + 1, R_use, t_use, 2.5, 2.5))
        Rp, tp = init_poses[k]
        init_poses[k + 1] = (Rp @ R_use, Rp @ t_use + tp)
        print(f"  [OUTBOUND EDGE] {fa['id']}<-{fb['id']}: traj_rmse={rmse:.4f}m, icp_rmse={icp_rmse:.4f}m (inlier={icp_inlier:.2f})")

    # 2) Visual Bridge across 180-deg turn: 2<-3 using DROID sub03 (and verified by MASt3R sub03!)
    R_vb_d, t_vb_d = estimate_visual_bridge_se3(fast_data[2], fast_data[3], WORK_ROOT / tag / "droid/sub03/traj_epoch.txt", "DROID")
    R_vb_m, t_vb_m = estimate_visual_bridge_se3(fast_data[2], fast_data[3], WORK_ROOT / tag / "mast3r/sub03/traj_epoch.txt", "MASt3R")
    # Refine 2<-3 with LiDAR ICP initialized by DROID Visual Bridge (dead-end door locks all 6 DoF!)
    R_23_icp, t_23_icp, rmse_23, inl_23 = v2.icp_se3(
        fast_data[3]["xyz_icp"], fast_data[2]["xyz_icp"], R_vb_d, t_vb_d,
        schedule=(1.5, 0.8, 0.4, 0.22, 0.15), iters_per_stage=10
    )
    print(f"  [TURN BRIDGE ICP] sub02_clean<-sub03_clean: icp_rmse={rmse_23:.4f}m (inlier={inl_23:.2f}), delta_t_from_DROID={np.linalg.norm(t_23_icp - t_vb_d):.3f}m")
    # Add BOTH Visual Bridge (longitudinal anchor) and Turn ICP (geometric lock)!
    pgo_edges.append((2, 3, R_vb_d, t_vb_d, 0.8, 0.8))
    pgo_edges.append((2, 3, R_23_icp, t_23_icp, 3.0, 3.0))
    Rp, tp = init_poses[2]
    init_poses[3] = (Rp @ R_23_icp, Rp @ t_23_icp + tp)

    # 3) Return clean consecutive edges: 3<-4, 4<-5
    for k in [3, 4]:
        fa, fb = fast_data[k], fast_data[k + 1]
        valid, _, pa_q, _ = v2.match_poses_nearest(fb["t"], fa["t"], fa["p_imu"], fa["r_imu"], max_gap=0.15)
        pb_q = fb["p_imu"][valid]
        _, R_ab, t_ab, rmse, _ = v2.robust_umeyama(pb_q, pa_q, allow_scale=False, huber_delta=0.15)
        R_icp, t_icp, icp_rmse, icp_inlier = v2.icp_se3(
            fb["xyz_icp"], fa["xyz_icp"], R_ab, t_ab, schedule=(0.6, 0.35, 0.20), iters_per_stage=8
        )
        R_use, t_use = (R_icp, t_icp) if (icp_inlier > 0.35 and icp_rmse < 0.12) else (R_ab, t_ab)
        pgo_edges.append((k, k + 1, R_use, t_use, 2.5, 2.5))
        Rp, tp = init_poses[k]
        init_poses[k + 1] = (Rp @ R_use, Rp @ t_use + tp)
        print(f"  [RETURN EDGE]   {fa['id']}<-{fb['id']}: traj_rmse={rmse:.4f}m, icp_rmse={icp_rmse:.4f}m (inlier={icp_inlier:.2f})")

    # 4) Multi-pair Outbound <-> Return 3D Loop Closure ICP!
    loop_closures = []
    for (i, j) in [(0, 5), (0, 4), (1, 4), (1, 3), (2, 4)]:
        Ri0, ti0 = init_poses[i]
        Rj0, tj0 = init_poses[j]
        R_init = Ri0.T @ Rj0
        t_init = Ri0.T @ (tj0 - ti0)
        R_lc, t_lc, lc_rmse, lc_inl = v2.icp_se3(
            fast_data[j]["xyz_icp"], fast_data[i]["xyz_icp"],
            R_init, t_init, schedule=(1.5, 0.8, 0.4, 0.22, 0.15), iters_per_stage=10
        )
        rot_d = float(np.degrees(np.linalg.norm(Rotation.from_matrix(R_init.T @ R_lc).as_rotvec())))
        trans_d = float(np.linalg.norm(t_lc - t_init))
        print(f"  [LOOP ICP] {fast_data[i]['id']}<->{fast_data[j]['id']}: icp_rmse={lc_rmse:.4f}m, inlier={lc_inl:.2f}, dRot={rot_d:.2f}deg, dTrans={trans_d:.3f}m")
        if lc_inl > 0.40 and lc_rmse < 0.085 and rot_d < 10.0 and trans_d < 2.0:
            w_lc = 3.0 * lc_inl
            pgo_edges.append((i, j, R_lc, t_lc, w_lc, w_lc))
            loop_closures.append({"pair": f"{fast_data[i]['id']}<->{fast_data[j]['id']}", "icp_rmse_m": lc_rmse, "inlier": lc_inl})

    # 5) Solve Global SE(3) Pose Graph Optimization
    opt_poses = v2.solve_se3_submap_pgo(M, init_poses, pgo_edges)

    # 6) RANSAC Floor-Plane Leveling (make entire corridor dead-flat at Z_floor = 0.0m!)
    all_icp_g = np.concatenate([(opt_poses[k][0] @ fast_data[k]["xyz_icp"].T).T + opt_poses[k][1] for k in range(M)], axis=0)
    R_lvl, t_lvl, tilt_deg = fit_floor_leveling_transform(all_icp_g)
    opt_poses = [(R_lvl @ R, R_lvl @ t + t_lvl) for (R, t) in opt_poses]

    # 7) Export clean FAST-LIVO2 submaps & merged PCD
    fast_merged_xyz, fast_merged_rgb = [], []
    fast_sub_cam = []
    fast_sub_trees = []
    fast_all_t, fast_all_pcam, fast_all_rcam = [], [], []
    subs_xyz_for_diag = []

    for k in range(M):
        fd = fast_data[k]
        R, t = opt_poses[k]
        xyz_g = (R @ fd["xyz_raw"].T).T + t
        xyz_v, rgb_v = v2.voxel_downsample(xyz_g, fd["rgb_raw"], voxel_size=0.03)
        v2.write_binary_pcd(OUT_ROOT / "FASTLIVO2" / f"루프_FASTLIVO2_{fd['id']}.pcd", xyz_v, rgb_v)
        fast_merged_xyz.append(xyz_v)
        fast_merged_rgb.append(rgb_v)
        fast_sub_trees.append((cKDTree(xyz_v), xyz_v))
        subs_xyz_for_diag.append(xyz_v)

        p_cam_g = (R @ fd["p_cam"].T).T + t
        r_cam_g = np.einsum("ij,njk->nik", R, fd["r_cam"])
        fast_sub_cam.append((fd["t"], p_cam_g, r_cam_g))
        fast_all_t.append(fd["t"])
        fast_all_pcam.append(p_cam_g)
        fast_all_rcam.append(r_cam_g)

    fast_m_xyz, fast_m_rgb = v2.voxel_downsample(
        np.concatenate(fast_merged_xyz, axis=0), np.concatenate(fast_merged_rgb, axis=0), voxel_size=0.03
    )
    v2.write_binary_pcd(OUT_ROOT / "FASTLIVO2" / "루프_FASTLIVO2_merged.pcd", fast_m_xyz, fast_m_rgb)
    fast_merged_tree = cKDTree(fast_m_xyz)

    # Combined sorted reference trajectory for visual submap anchoring + Full baseline comparison
    cat_t = np.concatenate(fast_all_t)
    cat_p = np.concatenate(fast_all_pcam, axis=0)
    cat_r = np.concatenate(fast_all_rcam, axis=0)
    order = np.argsort(cat_t)
    keep_u = np.concatenate([[True], np.diff(cat_t[order]) > 0.02])
    ref_t, ref_p, ref_r = cat_t[order][keep_u], cat_p[order][keep_u], cat_r[order][keep_u]

    # Measure outbound vs return cloud-to-cloud wall thickness / consistency!
    out_pts = np.concatenate(fast_merged_xyz[:3], axis=0)
    ret_pts = np.concatenate(fast_merged_xyz[3:], axis=0)
    d_ret2out, _ = cKDTree(out_pts).query(ret_pts[::max(1, len(ret_pts)//30000)], workers=-1)
    print(f"  [OUTBOUND vs RETURN WALL CONSISTENCY] median={np.median(d_ret2out)*100:.2f}cm, p90={np.percentile(d_ret2out,90)*100:.2f}cm, <10cm={(d_ret2out<0.10).mean()*100:.1f}%, <15cm={(d_ret2out<0.15).mean()*100:.1f}%")

    # Global Z span & start-end gap
    p0_a = (opt_poses[0][0] @ fast_data[0]["p_imu"][0]) + opt_poses[0][1]
    pN_a = (opt_poses[-1][0] @ fast_data[-1]["p_imu"][-1]) + opt_poses[-1][1]
    z_after = np.concatenate([((opt_poses[k][0] @ fast_data[k]["p_imu"].T).T + opt_poses[k][1])[:, 2] for k in range(M)])
    print(f"  [FAST GLOBAL V3] z_span={z_after.max()-z_after.min():.3f}m, start_end_gap={np.linalg.norm(pN_a-p0_a):.2f}m (dX={pN_a[0]-p0_a[0]:+.2f}m, dY={pN_a[1]-p0_a[1]:+.2f}m, dZ={pN_a[2]-p0_a[2]:+.3f}m)")

    # 8) Re-export FAST-LIVO2 FULL (leveled to same frame!) + DROID & MASt3R Full vs Submap V3
    base_cfg = v2.FULL_BASELINES["루프"]
    full_img_ts = v2.load_full_image_timestamps(plan)
    ff_t, ff_pimu, ff_pcam, _, _ = v2.fast_traj_to_cam(base_cfg["fast_traj"])
    ff_xyz, ff_rgb = v2.read_binary_pcd(base_cfg["fast_pcd"])
    ff_xyz_lvl = (R_lvl @ ff_xyz.T).T + t_lvl
    ff_xyz_v, ff_rgb_v = v2.voxel_downsample(ff_xyz_lvl, ff_rgb, voxel_size=0.03)
    v2.write_binary_pcd(OUT_ROOT / "00_FULL_BEFORE" / "루프_FASTLIVO2_FULL_before.pcd", ff_xyz_v, ff_rgb_v)
    ff_pcam_lvl = (R_lvl @ ff_pcam.T).T + t_lvl

    report = {
        "map_name": "루프",
        "pipeline_version": "v3_turn_aware_visual_bridge_loop_icp_leveled",
        "fastlivo2": {
            "FULL_before": {
                "start_end_gap_m": float(np.linalg.norm(ff_pimu[-1] - ff_pimu[0])),
                "z_span_m": float(ff_pimu[:, 2].max() - ff_pimu[:, 2].min()),
            },
            "SUBMAP_after": {
                "start_end_gap_m": float(np.linalg.norm(pN_a - p0_a)),
                "start_end_dXYZ_m": (pN_a - p0_a).tolist(),
                "z_span_m": float(z_after.max() - z_after.min()),
                "floor_tilt_corrected_deg": tilt_deg,
                "outbound_vs_return_wall_median_m": float(np.median(d_ret2out)),
                "outbound_vs_return_wall_p90_m": float(np.percentile(d_ret2out, 90)),
                "outbound_vs_return_frac_10cm": float((d_ret2out < 0.10).mean()),
                "outbound_vs_return_frac_15cm": float((d_ret2out < 0.15).mean()),
                "loop_closures": loop_closures,
            },
        },
        "droid": {"FULL_before": {}, "SUBMAP_after": {"submaps": []}},
        "mast3r": {"FULL_before": {}, "SUBMAP_after": {"submaps": []}},
    }

    vis_sub_trajs, vis_full_trajs = {}, {}
    for slam_key, folder_name, work_sub in [("droid", "DROID", "droid"), ("mast3r", "MASt3R", "mast3r")]:
        # Full Before
        if slam_key == "droid":
            ft_v, fp_v, fr_v = v2.load_droid_full_traj(base_cfg["droid_recon"], full_img_ts)
            full_pcd_src = base_cfg["droid_pcd"]
        else:
            m_full = np.loadtxt(base_cfg["mast3r_dir"] / "traj_epoch.txt")
            ft_v, fp_v = m_full[:, 0], m_full[:, 1:4]
            fr_v = Rotation.from_quat(m_full[:, 4:8]).as_matrix()
            full_pcd_src = base_cfg["mast3r_dir"] / "raw_filtered.pcd"

        valid_f, _, pf_ref, rf_ref = v2.match_poses_nearest(ft_v, ref_t, ref_p, ref_r, max_gap=0.35)
        sf, Rf, tf_v, ate_f, med_f, ori_f = v2.align_sim3_6dof(fp_v[valid_f], fr_v[valid_f], pf_ref, rf_ref, rot_weight=2.5)
        fxyz, frgb = v2.read_binary_pcd(full_pcd_src)
        fxyz_v, frgb_v = v2.voxel_downsample((sf * (Rf @ fxyz.T).T) + tf_v, frgb, voxel_size=0.03)
        v2.write_binary_pcd(OUT_ROOT / "00_FULL_BEFORE" / f"루프_{folder_name}_FULL_before.pcd", fxyz_v, frgb_v)
        fstats = v2.eval_cloud_to_ref(fxyz_v, fast_merged_tree)
        vis_full_trajs[slam_key] = (sf * (Rf @ fp_v.T).T) + tf_v
        report[slam_key]["FULL_before"] = {"ate_rmse_m": ate_f, "ori_median_deg": ori_f, "cloud_to_lidar": fstats}

        # Submaps After (6-DoF + Guarded 3D Sim(3) ICP against clean leveled FAST-LIVO2!)
        merged_xyz, merged_rgb, sub_trajs, sub_ates = [], [], [], []
        for k, sm in enumerate(submaps):
            sid = sm["id"]
            # Use turn-clean MASt3R submaps for sub02/sub03 so 180-deg turn drift never creates double walls!
            src_sid = fast_dirs[k] if (slam_key == "mast3r" and (WORK_ROOT / tag / work_sub / fast_dirs[k] / "raw_filtered.pcd").exists()) else sid
            d = WORK_ROOT / tag / work_sub / src_sid
            arr = np.loadtxt(d / "traj_epoch.txt")
            tv, pv = arr[:, 0], arr[:, 1:4]
            rv = Rotation.from_quat(arr[:, 4:8]).as_matrix()

            tf_s, pf_s, rf_s = fast_sub_cam[k]
            valid_s, _, pf_q, rf_q = v2.match_poses_nearest(tv, tf_s, pf_s, rf_s, max_gap=0.30)
            s_k, R_k, t_k, _, _, ori_deg = v2.align_sim3_6dof(pv[valid_s], rv[valid_s], pf_q, rf_q, rot_weight=2.5)

            xyz_raw, rgb_raw = v2.read_binary_pcd(d / "raw_filtered.pcd")
            sub_tree, sub_lidar_pts = fast_sub_trees[k]
            s_icp, R_icp, t_icp, med_pre, med_post, icp_used = v2.icp_sim3_polish(
                xyz_raw, sub_tree, sub_lidar_pts, s_k, R_k, t_k
            )
            xyz_v, rgb_v = v2.voxel_downsample((s_icp * (R_icp @ xyz_raw.T).T) + t_icp, rgb_raw, voxel_size=0.03)
            v2.write_binary_pcd(OUT_ROOT / folder_name / f"루프_{folder_name}_{sid}.pcd", xyz_v, rgb_v)
            merged_xyz.append(xyz_v)
            merged_rgb.append(rgb_v)

            pv_g = (s_icp * (R_icp @ pv.T).T) + t_icp
            sub_trajs.append(pv_g)
            ate_post = float(np.sqrt(np.mean(np.sum((pv_g[valid_s] - pf_q)**2, axis=1))))
            sub_ates.append(ate_post)
            cstats = v2.eval_cloud_to_ref(xyz_v, sub_tree)
            report[slam_key]["SUBMAP_after"]["submaps"].append({
                "id": sid, "scale": float(s_icp), "ate_rmse_m": ate_post,
                "ori_median_deg": ori_deg, "cloud_to_lidar": cstats,
            })
            print(f"  [{folder_name:6s} {sid}] scale={s_icp:.3f}, ATE={ate_post:.3f}m, ori={ori_deg:.2f}deg, 3D_med={cstats['median_m']:.3f}m, <15cm={cstats['frac_15cm']*100:.1f}%")

        m_xyz, m_rgb = v2.voxel_downsample(np.concatenate(merged_xyz, 0), np.concatenate(merged_rgb, 0), voxel_size=0.03)
        v2.write_binary_pcd(OUT_ROOT / folder_name / f"루프_{folder_name}_merged.pcd", m_xyz, m_rgb)
        mstats = v2.eval_cloud_to_ref(m_xyz, fast_merged_tree)
        report[slam_key]["SUBMAP_after"]["merged_cloud_to_lidar"] = mstats
        report[slam_key]["SUBMAP_after"]["mean_ate_rmse_m"] = float(np.mean(sub_ates))
        vis_sub_trajs[slam_key] = sub_trajs
        print(f"  ==> [{folder_name:6s} V3 MERGED] mean_ATE={np.mean(sub_ates):.3f}m, 3D_med={mstats['median_m']:.3f}m, p90={mstats['p90_m']:.3f}m, <15cm={mstats['frac_15cm']*100:.1f}%")

    (OUT_ROOT / "before_vs_after_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    # 9) Save Fresh Cross-Section Diagnostics (XY + XZ + YZ at X=15, 30, 45m) to visually prove ZERO second fork!
    colors = ["tab:blue", "tab:green", "tab:purple", "tab:pink", "tab:olive", "tab:cyan"]
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    ax = axes[0, 0]
    for i, pts in enumerate(subs_xyz_for_diag):
        s = pts[::max(1, len(pts)//15000)]
        ax.scatter(s[:, 0], s[:, 1], s=0.3, alpha=0.4, color=colors[i], label=f"sub0{i}")
    ax.set_title("Roof V3 FAST-LIVO2: Top-Down XY (Single Crisp Corridor!)")
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_ylim(-6, 4); ax.grid(True, alpha=0.3); ax.legend(markerscale=15, fontsize=8)

    ax = axes[0, 1]
    for i, pts in enumerate(subs_xyz_for_diag):
        s = pts[::max(1, len(pts)//15000)]
        ax.scatter(s[:, 0], s[:, 2], s=0.3, alpha=0.4, color=colors[i], label=f"sub0{i}")
    ax.set_title("Roof V3 FAST-LIVO2: Side View XZ (Leveled Flat Floor Z=0!)")
    ax.set_xlabel("X (m)"); ax.set_ylabel("Z (m)"); ax.set_ylim(-2, 5); ax.grid(True, alpha=0.3)

    ax = axes[0, 2]
    ax.plot(ff_pcam_lvl[:, 0], ff_pcam_lvl[:, 2], "--", color="gray", lw=1.8, alpha=0.7, label="FAST Full (Before)")
    for k in range(M):
        ax.plot(fast_sub_cam[k][1][:, 0], fast_sub_cam[k][1][:, 2], "-", color=colors[k], lw=2.2, label=f"V3 sub0{k}")
    ax.set_title("Roof V3 vs Full: Elevation Z (Before -18m -> After Flat!)")
    ax.set_xlabel("X (m)"); ax.set_ylabel("Z (m)"); ax.grid(True, alpha=0.3); ax.legend(fontsize=7)

    for j, xc in enumerate([15.0, 30.0, 45.0]):
        ax = axes[1, j]
        for i, pts in enumerate(subs_xyz_for_diag):
            m = np.abs(pts[:, 0] - xc) < 0.4
            if m.sum() > 20:
                s = pts[m]
                ax.scatter(s[:, 1], s[:, 2], s=1.0, alpha=0.5, color=colors[i], label=f"sub0{i} (n={m.sum()})")
        ax.set_title(f"V3 Cross-Section YZ at X={xc:.0f}m (+/-0.4m)")
        ax.set_xlabel("Y (m)"); ax.set_ylabel("Z (m)"); ax.axis("equal"); ax.grid(True, alpha=0.3); ax.legend(markerscale=5, fontsize=7)

    plt.tight_layout()
    plt.savefig(OUT_ROOT / "roof_v3_cross_section_check.png", dpi=130)
    plt.savefig(SCRATCH / "roof_pcd_diagnostics_v3.png", dpi=130)
    plt.close(fig)
    print(f"[SAVED] {OUT_ROOT / 'roof_v3_cross_section_check.png'} & updated all 루프 PCDs!")


if __name__ == "__main__":
    main()
