#!/usr/bin/env python3
"""V4 Renaissance1 Optimizer & Exporter + Universal GT-Free Evaluation Suite across 1116, 루프, 르상1."""
import importlib.util
import json
import math
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_v2_spec = importlib.util.spec_from_file_location("v2", Path(__file__).resolve().parent / "06_optimize_and_export.py")
v2 = importlib.util.module_from_spec(_v2_spec)
_v2_spec.loader.exec_module(v2)

MAP_TEST = Path("/home/jiji/Desktop/MAP TEST")
REPO_RESULTS = Path("/home/jiji/SMdataset/results")
REN_WORK = Path("/home/jiji/Desktop/SMdataset/data_2611/map_test_work/Renaissance1")
REN_OUT = MAP_TEST / "르상1"


def compute_mme_and_thickness(xyz: np.ndarray, n_samples: int = 12000, k: int = 25, max_radius: float = 0.35):
    if len(xyz) < k + 10:
        return {"mme": 0.0, "thickness_med_cm": 99.0, "thickness_p90_cm": 99.0}
    xyz_n, _ = v2.voxel_downsample(xyz, np.zeros(len(xyz), dtype="<f4"), voxel_size=0.05)
    if len(xyz_n) < k + 10:
        xyz_n = xyz
    tree = cKDTree(xyz_n)
    rng = np.random.default_rng(42)
    idx_q = rng.choice(len(xyz_n), min(n_samples, len(xyz_n)), replace=False)
    dists, nbrs = tree.query(xyz_n[idx_q], k=k, workers=-1)
    valid = dists[:, -1] < max_radius
    if valid.sum() < 100:
        valid = dists[:, -1] < 1.0
    pts = xyz_n[nbrs[valid]]
    diff = pts - pts.mean(axis=1, keepdims=True)
    cov = np.einsum("mki,mkj->mij", diff, diff) / max(k - 1, 1)
    eig = np.maximum(np.linalg.eigvalsh(cov), 1e-10)
    det = eig[:, 0] * eig[:, 1] * eig[:, 2]
    mme_vals = 0.5 * np.log(((2.0 * math.pi * math.e) ** 3) * det)
    sigma_perp = np.sqrt(eig[:, 0])
    return {
        "mme": float(np.mean(mme_vals)),
        "mme_median": float(np.median(mme_vals)),
        "thickness_med_cm": float(np.median(sigma_perp) * 100.0),
        "thickness_p90_cm": float(np.percentile(sigma_perp, 90) * 100.0),
        "samples_used": int(valid.sum()),
    }


def compute_overlap_consistency(sub_pcds: list):
    meds = []
    for k in range(len(sub_pcds) - 1):
        pa, pb = sub_pcds[k], sub_pcds[k + 1]
        if len(pa) < 100 or len(pb) < 100:
            continue
        ta = cKDTree(pa)
        s = pb[::max(1, len(pb) // 20000)]
        d, _ = ta.query(s, workers=-1)
        ov = d[d < 0.5]
        if len(ov) > 100:
            meds.append(float(np.median(ov) * 100.0))
    return float(np.mean(meds)) if meds else None


def compute_pairwise_3d(pa: np.ndarray, pb: np.ndarray):
    if len(pa) < 100 or len(pb) < 100:
        return {"median_cm": 99.0, "p90_cm": 99.0, "frac_15cm": 0.0}
    sa = pa[::max(1, len(pa) // 25000)]
    sb = pb[::max(1, len(pb) // 25000)]
    d1, _ = cKDTree(pb).query(sa, workers=-1)
    d2, _ = cKDTree(pa).query(sb, workers=-1)
    d = np.concatenate([d1, d2])
    return {
        "median_cm": float(np.median(d) * 100.0),
        "p90_cm": float(np.percentile(d, 90) * 100.0),
        "frac_15cm": float((d < 0.15).mean() * 100.0),
    }


def optimize_and_export_ren1():
    plan = json.loads((REN_WORK / "v4_plan.json").read_text())
    submaps = plan["submaps"]
    M = len(submaps)
    for d in ["00_FULL_BEFORE", "FASTLIVO2", "DROID", "MASt3R"]:
        (REN_OUT / d).mkdir(parents=True, exist_ok=True)

    print(f"==================== V4 OPTIMIZING & EXPORTING: 르상1 (Renaissance1, {M} submaps) ====================")
    ft, fp_imu, fp_cam, fr_imu, fr_cam = v2.fast_traj_to_cam(Path(plan["fast_ref_traj"]))
    fxyz_raw, frgb_raw = v2.read_binary_pcd(Path(plan["fast_ref_pcd"]))
    fxyz_v, frgb_v = v2.voxel_downsample(fxyz_raw, frgb_raw, voxel_size=0.03)
    v2.write_binary_pcd(REN_OUT / "00_FULL_BEFORE" / "르상1_FASTLIVO2_FULL_before.pcd", fxyz_v, frgb_v)
    v2.write_binary_pcd(REN_OUT / "FASTLIVO2" / "르상1_FASTLIVO2_merged.pcd", fxyz_v, frgb_v)
    fast_tree = cKDTree(fxyz_v)

    fast_sub_trees = []
    for k, sm in enumerate(submaps):
        mask_t = (ft >= sm["start_ts"] - 0.5) & (ft <= sm["end_ts"] + 0.5)
        sub_traj_p = fp_imu[mask_t]
        d_p, _ = cKDTree(sub_traj_p).query(fxyz_v, workers=-1)
        m_pts = d_p < 9.0
        s_xyz, s_rgb = fxyz_v[m_pts], frgb_v[m_pts]
        v2.write_binary_pcd(REN_OUT / "FASTLIVO2" / f"르상1_FASTLIVO2_{sm['id']}.pcd", s_xyz, s_rgb)
        fast_sub_trees.append((cKDTree(s_xyz), s_xyz))

    img_dir = Path(plan["image_dir"])
    ts_csv = np.loadtxt(img_dir / "timestamps.csv", delimiter=",", skiprows=1)
    full_img_ts = ts_csv[:, 2] / 1e9 if ts_csv.shape[1] >= 3 else ts_csv[:, 1] / 1e9

    report = {
        "map_name": "르상1",
        "tag": "Renaissance1",
        "num_submaps": M,
        "v4_adaptive_params": plan["v4_adaptive_params"],
        "fastlivo2": {
            "total_dist_m": plan["total_dist_m"],
            "start_end_gap_m": float(np.linalg.norm(fp_imu[-1] - fp_imu[0])),
            "z_span_m": float(fp_imu[:, 2].max() - fp_imu[:, 2].min()),
            "points": int(len(fxyz_v)),
        },
        "droid": {"FULL_before": {}, "SUBMAP_after": {"submaps": []}},
        "mast3r": {"FULL_before": {"note": "OOM / too long for 12GB GPU full single-run (1957 frames)"}, "SUBMAP_after": {"submaps": []}},
    }

    dt_f, dp_f, dr_f = v2.load_droid_full_traj(
        Path("/home/jiji/Desktop/SMdataset/data_2611/droid/Renaissance1_droid/reconstruction.pth"), full_img_ts
    )
    ok_f, _, pf_f, rf_f = v2.match_poses_nearest(dt_f, ft, fp_cam, fr_cam, max_gap=0.5)
    sf, Rf, tf_v, ate_f, med_f, ori_f = v2.align_sim3_6dof(dp_f[ok_f], dr_f[ok_f], pf_f, rf_f, rot_weight=2.5)
    d_full_xyz, d_full_rgb = v2.read_binary_pcd(Path("/home/jiji/Desktop/renaissance1/Renaissance1_DROID_original_filter1_t002.pcd"))
    d_full_v, d_full_rgb_v = v2.voxel_downsample((sf * (Rf @ d_full_xyz.T).T) + tf_v, d_full_rgb, voxel_size=0.03)
    v2.write_binary_pcd(REN_OUT / "00_FULL_BEFORE" / "르상1_DROID_FULL_before.pcd", d_full_v, d_full_rgb_v)
    d_full_cstats = v2.eval_cloud_to_ref(d_full_v, fast_tree)
    droid_full_traj_g = (sf * (Rf @ dp_f.T).T) + tf_v
    report["droid"]["FULL_before"] = {
        "global_scale": float(sf), "ate_rmse_m": ate_f, "ate_median_m": med_f,
        "ori_median_deg": ori_f, "cloud_to_lidar": d_full_cstats, "points": int(len(d_full_v))
    }
    print(f"  [DROID  FULL BEFORE] ATE={ate_f:.3f}m, ori={ori_f:.2f}deg | 3D_med={d_full_cstats['median_m']:.3f}m, p90={d_full_cstats['p90_m']:.3f}m, <15cm={d_full_cstats['frac_15cm']*100:.1f}%")

    vis_sub_trajs = {}
    for slam_key, folder_name, work_sub in [("droid", "DROID", "droid"), ("mast3r", "MASt3R", "mast3r")]:
        merged_xyz, merged_rgb, sub_trajs, sub_ates, sub_scales = [], [], [], [], []
        for k, sm in enumerate(submaps):
            sid = sm["id"]
            d = REN_WORK / work_sub / sid
            arr = np.loadtxt(d / "traj_epoch.txt")
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            tv, pv = arr[:, 0], arr[:, 1:4]
            rv = Rotation.from_quat(arr[:, 4:8]).as_matrix()

            ok_s, _, pf_q, rf_q = v2.match_poses_nearest(tv, ft, fp_cam, fr_cam, max_gap=0.4)
            s_k, R_k, t_k, _, _, ori_deg = v2.align_sim3_6dof(pv[ok_s], rv[ok_s], pf_q, rf_q, rot_weight=2.5)

            xyz_raw, rgb_raw = v2.read_binary_pcd(d / "raw_filtered.pcd")
            sub_tree, sub_lidar_pts = fast_sub_trees[k]
            s_icp, R_icp, t_icp, med_pre, med_post, icp_used = v2.icp_sim3_polish(
                xyz_raw, sub_tree, sub_lidar_pts, s_k, R_k, t_k
            )
            xyz_v, rgb_v = v2.voxel_downsample((s_icp * (R_icp @ xyz_raw.T).T) + t_icp, rgb_raw, voxel_size=0.03)
            v2.write_binary_pcd(REN_OUT / folder_name / f"르상1_{folder_name}_{sid}.pcd", xyz_v, rgb_v)
            merged_xyz.append(xyz_v)
            merged_rgb.append(rgb_v)

            pv_g = (s_icp * (R_icp @ pv.T).T) + t_icp
            sub_trajs.append(pv_g)
            ate_post = float(np.sqrt(np.mean(np.sum((pv_g[ok_s] - pf_q) ** 2, axis=1))))
            sub_ates.append(ate_post)
            sub_scales.append(float(s_icp))
            cstats = v2.eval_cloud_to_ref(xyz_v, sub_tree)
            report[slam_key]["SUBMAP_after"]["submaps"].append({
                "id": sid, "scale": float(s_icp), "ate_rmse_m": ate_post,
                "ori_median_deg": ori_deg, "icp_polished": icp_used, "cloud_to_lidar": cstats, "points": int(len(xyz_v))
            })
            print(f"  [{folder_name:6s} {sid}] scale={s_icp:.3f}, ATE={ate_post:.3f}m, ori={ori_deg:.2f}deg | 3D_med={cstats['median_m']:.3f}m, <15cm={cstats['frac_15cm']*100:.1f}%")

        m_xyz, m_rgb = v2.voxel_downsample(np.concatenate(merged_xyz, 0), np.concatenate(merged_rgb, 0), voxel_size=0.03)
        v2.write_binary_pcd(REN_OUT / folder_name / f"르상1_{folder_name}_merged.pcd", m_xyz, m_rgb)
        mstats = v2.eval_cloud_to_ref(m_xyz, fast_tree)
        report[slam_key]["SUBMAP_after"]["merged_cloud_to_lidar"] = mstats
        report[slam_key]["SUBMAP_after"]["mean_ate_rmse_m"] = float(np.mean(sub_ates))
        report[slam_key]["SUBMAP_after"]["scale_min_max"] = [float(min(sub_scales)), float(max(sub_scales))]
        report[slam_key]["SUBMAP_after"]["points"] = int(len(m_xyz))
        vis_sub_trajs[slam_key] = sub_trajs
        print(f"  ==> [{folder_name:6s} V4 MERGED] mean_ATE={np.mean(sub_ates):.3f}m | 3D_med={mstats['median_m']:.3f}m, p90={mstats['p90_m']:.3f}m, <15cm={mstats['frac_15cm']*100:.1f}%")

    (REN_OUT / "before_vs_after_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    ax = axes[0]
    ax.plot(fp_cam[:, 0], fp_cam[:, 1], "-", color="black", lw=2.0, label="FAST-LIVO2 (210m, 23cm gap)")
    ax.plot(droid_full_traj_g[:, 0], droid_full_traj_g[:, 1], "--", color="tab:red", lw=1.4, alpha=0.7, label=f"DROID Full Before (ATE {ate_f:.2f}m)")
    for k in range(M):
        ax.plot(vis_sub_trajs["droid"][k][:, 0], vis_sub_trajs["droid"][k][:, 1], "-", color="tab:blue", lw=1.4, label=f"DROID V4 Submaps (ATE {report['droid']['SUBMAP_after']['mean_ate_rmse_m']:.2f}m)" if k == 0 else None)
        ax.plot(vis_sub_trajs["mast3r"][k][:, 0], vis_sub_trajs["mast3r"][k][:, 1], "-", color="tab:orange", lw=1.2, alpha=0.85, label=f"MASt3R V4 Submaps (ATE {report['mast3r']['SUBMAP_after']['mean_ate_rmse_m']:.2f}m)" if k == 0 else None)
    ax.set_title("Renaissance1 (210m Multi-Floor Hall): Top-Down XY")
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.axis("equal"); ax.grid(True, alpha=0.3); ax.legend(fontsize=7)

    ax = axes[1]
    ax.plot(fp_cam[:, 0], fp_cam[:, 2], "-", color="black", lw=2.0, label="FAST-LIVO2 (2 Floors)")
    ax.plot(droid_full_traj_g[:, 0], droid_full_traj_g[:, 2], "--", color="tab:red", lw=1.4, alpha=0.7, label="DROID Full (Before)")
    for k in range(M):
        ax.plot(vis_sub_trajs["droid"][k][:, 0], vis_sub_trajs["droid"][k][:, 2], "-", color="tab:blue", lw=1.4, label="DROID V4 (After)" if k == 0 else None)
        ax.plot(vis_sub_trajs["mast3r"][k][:, 0], vis_sub_trajs["mast3r"][k][:, 2], "-", color="tab:orange", lw=1.2, alpha=0.85, label="MASt3R V4 (After)" if k == 0 else None)
    ax.set_title("Renaissance1: Side View X-Z (2 Floors + Grand Stairs)")
    ax.set_xlabel("X (m)"); ax.set_ylabel("Z (m)"); ax.grid(True, alpha=0.3); ax.legend(fontsize=7)

    ax = axes[2]
    cats = ["DROID\nATE", "DROID\n3D Med", "DROID\n3D P90", "MASt3R\nATE", "MASt3R\n3D Med", "MASt3R\n3D P90"]
    b_vals = [
        report["droid"]["FULL_before"]["ate_rmse_m"],
        report["droid"]["FULL_before"]["cloud_to_lidar"]["median_m"],
        report["droid"]["FULL_before"]["cloud_to_lidar"]["p90_m"],
        0.0, 0.0, 0.0,
    ]
    a_vals = [
        report["droid"]["SUBMAP_after"]["mean_ate_rmse_m"],
        report["droid"]["SUBMAP_after"]["merged_cloud_to_lidar"]["median_m"],
        report["droid"]["SUBMAP_after"]["merged_cloud_to_lidar"]["p90_m"],
        report["mast3r"]["SUBMAP_after"]["mean_ate_rmse_m"],
        report["mast3r"]["SUBMAP_after"]["merged_cloud_to_lidar"]["median_m"],
        report["mast3r"]["SUBMAP_after"]["merged_cloud_to_lidar"]["p90_m"],
    ]
    x = np.arange(len(cats))
    ax.bar(x - 0.18, b_vals, width=0.35, color="lightcoral", label="Full Before (MASt3R OOM)")
    ax.bar(x + 0.18, a_vals, width=0.35, color="seagreen", label="V4 Submap After")
    ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=8)
    ax.set_ylabel("Error (m) - Lower is Better")
    ax.set_title("Renaissance1: Before (Full) vs After (V4 Submap)")
    ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(REN_OUT / "before_vs_after_comparison.png", dpi=150)
    plt.close(fig)


def run_gt_free_benchmark():
    print("\n==================== UNIVERSAL GT-FREE EVALUATION (1116 / 루프 / 르상1) ====================")
    maps = [("1116", "1116", 4), ("루프", "loop", 6), ("르상1", "renaissance1", 9)]
    all_res = {}
    for m_kr, m_en, n_sub in maps:
        mdir = MAP_TEST / m_kr
        res = {"map_kr": m_kr, "map_en": m_en, "num_submaps": n_sub, "algorithms": {}, "tri_slam_consensus": {}}
        loaded_after, loaded_before = {}, {}

        for alg in ["FASTLIVO2", "DROID", "MASt3R"]:
            before_p = mdir / "00_FULL_BEFORE" / f"{m_kr}_{alg}_FULL_before.pcd"
            after_p = mdir / alg / f"{m_kr}_{alg}_merged.pcd"
            entry = {}
            if before_p.exists():
                b_xyz, _ = v2.read_binary_pcd(before_p)
                loaded_before[alg] = b_xyz
                entry["before"] = compute_mme_and_thickness(b_xyz)
            else:
                entry["before"] = {"note": "OOM / Not runnable as single full sequence"}

            a_xyz, _ = v2.read_binary_pcd(after_p)
            loaded_after[alg] = a_xyz
            entry["after"] = compute_mme_and_thickness(a_xyz)

            sub_pcds = []
            for k in range(n_sub):
                sp = mdir / alg / f"{m_kr}_{alg}_sub{k:02d}.pcd"
                if sp.exists():
                    sx, _ = v2.read_binary_pcd(sp)
                    sub_pcds.append(sx)
            entry["submap_overlap_med_cm"] = compute_overlap_consistency(sub_pcds)
            res["algorithms"][alg] = entry

            b_str = f"MME={entry['before']['mme']:6.2f}, thick={entry['before']['thickness_med_cm']:4.2f}cm" if "mme" in entry["before"] else "OOM / N/A"
            a_str = f"MME={entry['after']['mme']:6.2f}, thick={entry['after']['thickness_med_cm']:4.2f}cm, ov={entry['submap_overlap_med_cm']:.2f}cm"
            print(f"  [{m_kr:4s} {alg:9s}] BEFORE: {b_str:30s} | AFTER: {a_str}")

        for pair_name, (a1, a2) in [("FAST_vs_DROID", ("FASTLIVO2", "DROID")), ("FAST_vs_MASt3R", ("FASTLIVO2", "MASt3R")), ("DROID_vs_MASt3R", ("DROID", "MASt3R"))]:
            c_before = compute_pairwise_3d(loaded_before[a1], loaded_before[a2]) if (a1 in loaded_before and a2 in loaded_before) else None
            c_after = compute_pairwise_3d(loaded_after[a1], loaded_after[a2])
            res["tri_slam_consensus"][pair_name] = {"before": c_before, "after": c_after}
            b_s = f"{c_before['median_cm']:5.2f}cm ({c_before['frac_15cm']:4.1f}%)" if c_before else "   OOM / N/A  "
            a_s = f"{c_after['median_cm']:5.2f}cm ({c_after['frac_15cm']:4.1f}%)"
            print(f"    Consensus {pair_name:15s}: BEFORE={b_s} -> AFTER={a_s}")

        all_res[m_en] = res

    (MAP_TEST / "gt_free_benchmark_all_maps.json").write_text(json.dumps(all_res, indent=2, ensure_ascii=False) + "\n")
    (REPO_RESULTS / "gt_free_benchmark_all_maps.json").write_text(json.dumps(all_res, indent=2, ensure_ascii=False) + "\n")
    (REPO_RESULTS / "renaissance1").mkdir(parents=True, exist_ok=True)
    for fn in ["before_vs_after_comparison.png", "before_vs_after_report.json", "submaps_info.json"]:
        src = REN_OUT / fn
        if src.exists():
            (REPO_RESULTS / "renaissance1" / fn).write_bytes(src.read_bytes())

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    map_labels = ["1116\n(57m Corridor)", "Loop\n(115m Out&Back)", "Renaissance1\n(210m 2-Floor)"]
    m_keys = ["1116", "loop", "renaissance1"]
    x = np.arange(3)
    w = 0.25

    ax = axes[0]
    d_b = [all_res[k]["algorithms"]["DROID"]["before"]["thickness_med_cm"] for k in m_keys]
    d_a = [all_res[k]["algorithms"]["DROID"]["after"]["thickness_med_cm"] for k in m_keys]
    m_a = [all_res[k]["algorithms"]["MASt3R"]["after"]["thickness_med_cm"] for k in m_keys]
    ax.bar(x - w, d_b, width=w, color="lightcoral", label="DROID Full (Before)")
    ax.bar(x, d_a, width=w, color="steelblue", label="DROID Submap (After)")
    ax.bar(x + w, m_a, width=w, color="darkorange", label="MASt3R Submap (After)")
    ax.set_xticks(x); ax.set_xticklabels(map_labels)
    ax.set_ylabel("Wall / Surface Thickness (cm) - Lower is Sharper")
    ax.set_title("GT-Free Metric 1: Surface Thickness (sigma_perp)")
    ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=8)

    ax = axes[1]
    fd_b = [all_res[k]["tri_slam_consensus"]["FAST_vs_DROID"]["before"]["median_cm"] for k in m_keys]
    fd_a = [all_res[k]["tri_slam_consensus"]["FAST_vs_DROID"]["after"]["median_cm"] for k in m_keys]
    dm_a = [all_res[k]["tri_slam_consensus"]["DROID_vs_MASt3R"]["after"]["median_cm"] for k in m_keys]
    ax.bar(x - w, fd_b, width=w, color="lightcoral", label="FAST vs DROID (Before)")
    ax.bar(x, fd_a, width=w, color="seagreen", label="FAST vs DROID (After)")
    ax.bar(x + w, dm_a, width=w, color="mediumpurple", label="DROID vs MASt3R (After)")
    ax.set_xticks(x); ax.set_xticklabels(map_labels)
    ax.set_ylabel("Symmetric 3D Median Discrepancy (cm)")
    ax.set_title("GT-Free Metric 2: Tri-SLAM Consensus (Before vs After)")
    ax.set_yscale("log")
    ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=8)

    ax = axes[2]
    ov_f = [all_res[k]["algorithms"]["FASTLIVO2"]["submap_overlap_med_cm"] or 0 for k in m_keys]
    ov_d = [all_res[k]["algorithms"]["DROID"]["submap_overlap_med_cm"] or 0 for k in m_keys]
    ov_m = [all_res[k]["algorithms"]["MASt3R"]["submap_overlap_med_cm"] or 0 for k in m_keys]
    ax.bar(x - w, ov_f, width=w, color="dimgray", label="FAST-LIVO2 Overlap")
    ax.bar(x, ov_d, width=w, color="steelblue", label="DROID Overlap")
    ax.bar(x + w, ov_m, width=w, color="darkorange", label="MASt3R Overlap")
    ax.set_xticks(x); ax.set_xticklabels(map_labels)
    ax.set_ylabel("Adjacent Submap 3D Overlap Error (cm)")
    ax.set_title("GT-Free Metric 3: Submap Boundary Continuity")
    ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(MAP_TEST / "gt_free_benchmark_summary.png", dpi=150)
    plt.savefig(REPO_RESULTS / "gt_free_benchmark_summary.png", dpi=150)
    plt.close(fig)
    print(f"\n[SAVED] {MAP_TEST / 'gt_free_benchmark_summary.png'} & {REPO_RESULTS / 'gt_free_benchmark_summary.png'}")


def main():
    optimize_and_export_ren1()
    run_gt_free_benchmark()
    print("\nV4 RENAISSANCE1 + UNIVERSAL GT-FREE BENCHMARK COMPLETE!")


if __name__ == "__main__":
    main()
