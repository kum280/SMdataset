#!/usr/bin/env python3
"""13_run_next_experiment_plan.py
Executes Tasks 1, 2, 3, and 4 from NEXT_EXPERIMENT_PLAN.md (100% single-SLAM Zero-Fusion, Zero-GT):
  - Task 1: seoul_1 (339m Seoul Station) 4-way Card B + Card A Wheel
            [fastlivo2_raw (-9.8m tilt), fastlivo2_leveled, droid, mast3r] + 3-View PNGs
  - Task 2: library1 (5Hz low-FPS rank-inversion) Card A (with 3 truss bridges) + Card B + 3-View PNGs
            [fastlivo2, droid, mast3r]
  - Task 3: Full 3-Component Weyl-Riemann Hodge (Exact / Curl / Harmonic + K_riem)
            across 1116, library1 (open-loop: beta_1=0) and 루프, seoul_1 (closed-loop: beta_1>=1)
"""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import numpy as np
try:
    from scipy.spatial import cKDTree
except ImportError:
    cKDTree = None

_HERE = Path(__file__).resolve().parent
SCRATCH_TOPO = Path("/home/jiji/.gemini/antigravity/brain/55c9e373-3d5d-4db3-a759-6533b78b0ace/scratch")
WORK_ROOT = Path("/home/jiji/Desktop/SMdataset/data_2611/map_test_work")
REPO_RESULTS = Path("/home/jiji/SMdataset/results")
DESKTOP_OUT = Path("/home/jiji/Desktop/MAP test")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cardA = _load("cardA", _HERE / "09_weyl_hodge_scale_eval.py")
cardB = _load("cardB", _HERE / "10_topology_of_disagreement.py")
if cKDTree is None:
    cKDTree = cardB.cKDTree
runner = _load("runner", _HERE / "run_card_ab_linux.py")
merger = _load("merger", _HERE / "11_build_full_cardb_merged_pcds.py")
try:
    renderer = _load("renderer", _HERE / "12_render_cardb_pcd_snapshots.py")
except Exception:
    renderer = None
try:
    opt06 = _load("opt06", _HERE / "06_optimize_and_export.py")
except Exception:
    opt06 = None


def rotation_align_vec(v_src: np.ndarray, v_dst: np.ndarray) -> np.ndarray:
    a = np.asarray(v_src, dtype=np.float64)
    b = np.asarray(v_dst, dtype=np.float64)
    a /= max(np.linalg.norm(a), 1e-12)
    b /= max(np.linalg.norm(b), 1e-12)
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if c > 0.999999:
        return np.eye(3, dtype=np.float64)
    if c < -0.999999:
        return np.diag([1.0, -1.0, -1.0])
    axis = np.cross(a, b)
    s = float(np.linalg.norm(axis))
    axis /= s
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]], dtype=np.float64)
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def load_submap_entries(entries_spec: list, voxel_pre: float = 0.0):
    """entries_spec: list of dicts {id, dir, is_bridge}."""
    loaded = []
    for sp in entries_spec:
        d = Path(sp["dir"])
        tr = runner.find_first(d, runner.TRAJ_CANDIDATES, "*pose*.txt")
        if tr is None:
            tr = runner.find_first(d, [], "*traj*.txt")
        pc = runner.find_first(d, runner.PCD_CANDIDATES, "*.pcd")
        t, p, R = runner.load_tum_traj(tr) if tr else (None, None, None)
        pts = cardB.read_pcd(pc) if pc else None
        if pts is not None and voxel_pre > 0:
            pts = cardB.voxel_downsample(pts, voxel_pre)
        loaded.append({
            "id": sp["id"], "t": t, "p": p, "R": R, "pts": pts,
            "is_bridge": bool(sp.get("is_bridge", False)),
            "dir": str(d),
        })
    return loaded


def level_loaded_submaps(loaded: list, pose_conv: str):
    """Independently level each submap to horizontal Z-up using its own RANSAC floor plane.
    Used to verify 3D tilt-invariance (e.g. seoul_1 FAST-LIVO2 raw -9.8m tilt vs leveled).
    """
    leveled = []
    tilts = []
    for x in loaded:
        item = {k: v for k, v in x.items()}
        if x["pts"] is not None and x["p"] is not None:
            st = runner.estimate_submap_floor_stats(x["pts"], x["p"], x["R"], pose_convention=pose_conv)
            if st is not None:
                n = np.array(st["floor_normal"], dtype=np.float64)
                tilt_deg = math.degrees(math.acos(float(np.clip(np.dot(n, [0.0, 0.0, 1.0]), -1.0, 1.0))))
                tilts.append(tilt_deg)
                R_lvl = rotation_align_vec(n, np.array([0.0, 0.0, 1.0]))
                item["pts"] = (R_lvl @ x["pts"].T).T
                item["p"] = (R_lvl @ x["p"].T).T
                item["R"] = np.einsum("ij,njk->nik", R_lvl, x["R"])
        leveled.append(item)
    return leveled, tilts


def evaluate_and_render_target(label: str, loaded: list, is_metric: bool,
                               pcd_out_dir: Path, png_out_path: Path,
                               tau_disagree: float = 0.14):
    """Run Card A (Hodge + Wheel) + Card B (Disagreement) + Full Merged Colored PCD + 3-View PNG."""
    prim = [x for x in loaded if not x["is_bridge"]]
    bridges = [x for x in loaded if x["is_bridge"]]
    pose_conv = "ros_body" if is_metric else "pinhole"
    for x in loaded:
        if x["p"] is not None and x["R"] is not None and len(x["p"]) >= 3:
            pose_conv = runner.detect_pose_convention(x["p"], x["R"], is_metric_hint=is_metric)
            break

    print(f"\n--- Evaluating [{label}] ({len(prim)} primary, {len(bridges)} bridges, {pose_conv}) ---", flush=True)
    out = {
        "label": label,
        "pose_convention": pose_conv,
        "num_primary_submaps": len(prim),
        "num_bridges": len(bridges),
        "card_a_weyl_hodge": None,
        "card_a_adaptive_wheel": None,
        "card_b_disagreement": None,
    }

    # ---------- CARD A: Weyl-Riemann Hodge + Adaptive Wheel ----------
    traj_nodes = [x for x in loaded if x["t"] is not None]
    N = len(traj_nodes)
    edges, omega_list, w_list, R_list = [], [], [], []
    edge_info = {}
    for i in range(N):
        for j in range(i + 1, N):
            res = cardA.extract_symmetric_weyl_edge(
                traj_nodes[i]["t"], traj_nodes[i]["p"], traj_nodes[i]["R"],
                traj_nodes[j]["t"], traj_nodes[j]["p"], traj_nodes[j]["R"],
            )
            if res is not None:
                edges.append((i, j))
                omega_list.append(res["omega_ij"])
                w_list.append(res["weight"])
                R_list.append(res["R_ij"])
                edge_info[(i, j)] = res

    triangles = []
    edge_set = set(edges)
    for i in range(N):
        ti = traj_nodes[i]["t"]
        for j in range(i + 1, N):
            if (i, j) not in edge_set:
                continue
            tj = traj_nodes[j]["t"]
            for k in range(j + 1, N):
                if (i, k) not in edge_set or (j, k) not in edge_set:
                    continue
                tk = traj_nodes[k]["t"]
                t_ov = min(float(ti[-1]), float(tj[-1]), float(tk[-1])) - max(float(ti[0]), float(tj[0]), float(tk[0]))
                if t_ov >= 4.0:
                    triangles.append((i, j, k))

    if edges:
        hodge = cardA.hodge_decompose_weyl(
            N, edges, triangles, np.array(omega_list), np.array(w_list), R_edges=R_list
        )
        out["card_a_weyl_hodge"] = hodge
        print(
            f"  [CARD A Hodge] V={hodge['topology']['V']}, E={hodge['topology']['E']}, F={hodge['topology']['F_triangles']}, "
            f"beta1={hodge['topology']['beta_1_loops']} | K_weyl={hodge['K_weyl_curl_pct']:.2f}%, "
            f"H_weyl={hodge['H_weyl_harm_pct']:.2f}%, K_riem={hodge['K_riem_curl_rms_deg']:.2f}deg (orth={hodge['orthogonality_check_max']:.1e})",
            flush=True,
        )

    prim_indices = [idx for idx, x in enumerate(traj_nodes) if not x["is_bridge"]]
    prim_floor_stats = {}
    if len(prim_indices) >= 2 and all(traj_nodes[idx]["pts"] is not None for idx in prim_indices):
        fl_stats = []
        for idx in prim_indices:
            x = traj_nodes[idx]
            st = runner.estimate_submap_floor_stats(x["pts"], x["p"], x["R"], pose_convention=pose_conv)
            fl_stats.append(st)
            prim_floor_stats[x["id"]] = st
        consec_om, consec_R = [], []
        for k in range(len(prim_indices) - 1):
            i0, i1 = prim_indices[k], prim_indices[k + 1]
            if (i0, i1) in edge_info:
                consec_om.append(edge_info[(i0, i1)]["omega_ij"])
                consec_R.append(edge_info[(i0, i1)]["R_ij"])
            else:
                consec_om.append(None)
                consec_R.append(None)
        if any(om is not None for om in consec_om):
            wheel = cardA.adaptive_ground_wheel_beta(
                consec_om,
                [s["floor_height"] if s else None for s in fl_stats],
                [s["floor_normal"] if s else None for s in fl_stats],
                [s["floor_inlier"] if s else None for s in fl_stats],
                R_edges_consec=consec_R,
            )
            wheel["floor_heights"] = [round(s["floor_height"], 3) if s else None for s in fl_stats]
            out["card_a_adaptive_wheel"] = wheel
            print(
                f"  [CARD A Wheel] active={wheel['active_edges']}/{wheel['total_edges']}, "
                f"beta_hat={wheel['beta_hat_pct_per_submap']:+.2f}%/sub, rms={wheel['wheel_rms_pct']:.2f}%",
                flush=True,
            )

    # ---------- CARD B + Per-Pair Colored Export + Full Merged 3-View Render ----------
    prim_both = [x for x in prim if x["pts"] is not None and x["t"] is not None]
    pair_vis_dir = pcd_out_dir / "pairs" / label
    pair_reports = []
    step_transforms = []  # (s_ba, R_ba, t_ba) mapping b -> a
    for k in range(len(prim_both) - 1):
        a, b = prim_both[k], prim_both[k + 1]
        t0 = max(float(a["t"][0]), float(b["t"][0])) + 1.5
        t1 = min(float(a["t"][-1]), float(b["t"][-1])) - 1.5
        if t1 - t0 < 2.5:
            step_transforms.append(None)
            continue
        tq = np.linspace(t0, t1, max(20, int((t1 - t0) * 5)))
        pa_q, Ra_q = cardA.interpolate_traj(a["t"], a["p"], a["R"], tq)
        pb_q, Rb_q = cardA.interpolate_traj(b["t"], b["p"], b["R"], tq)
        s_ba, R_ba, t_ba, _ = cardA.fit_sim3_6dof_closed(pb_q, Rb_q, pa_q, Ra_q)
        if is_metric:
            s_ba = 1.0
            t_ba = pa_q.mean(axis=0) - R_ba @ pb_q.mean(axis=0)
        step_transforms.append((s_ba, R_ba, t_ba))

        pts_b_in_a = (s_ba * (R_ba @ b["pts"].T).T) + t_ba
        pb_in_a = (s_ba * (R_ba @ b["p"].T).T) + t_ba
        Rb_in_a = np.einsum("ij,njk->nik", R_ba, b["R"])

        s_norm = 1.0
        if not is_metric:
            st_a = prim_floor_stats.get(a["id"])
            if st_a is None:
                st_a = runner.estimate_submap_floor_stats(a["pts"], a["p"], a["R"], pose_convention=pose_conv)
            if st_a is not None and st_a["floor_height"] > 0.05:
                s_norm = 1.35 / st_a["floor_height"]

        pcd_prefix = pair_vis_dir / f"pair{k}_{a['id']}_{b['id']}"
        rep = cardB.evaluate_topology_of_disagreement(
            a["pts"] * s_norm, a["p"] * s_norm, a["R"],
            pts_b_in_a * s_norm, pb_in_a * s_norm, Rb_in_a,
            tau_disagree=tau_disagree,
            pose_convention=pose_conv,
            export_pcd_prefix=pcd_prefix,
        )
        rep["pair"] = f"{a['id']}<->{b['id']}"
        rep["metric_scale_norm"] = round(float(s_norm), 3)
        pair_reports.append(rep)

    valid_p = [r for r in pair_reports if r.get("valid")]
    if valid_p:
        summary_b = {
            "num_pairs": len(valid_p),
            "total_ghost_sheets": int(sum(r["ghost_sheet_count"] for r in valid_p)),
            "total_ghost_area_m2": round(float(sum(r["ghost_sheet_area_m2"] for r in valid_p)), 2),
            "mean_ghost_sheet_ratio_pct": round(float(np.mean([r["ghost_sheet_ratio_pct"] for r in valid_p])), 2),
            "total_dynamic_blobs": int(sum(r["dynamic_blob_count"] for r in valid_p)),
            "mean_dynamic_blob_ratio_pct": round(float(np.mean([r["dynamic_blob_ratio_pct"] for r in valid_p])), 2),
            "mean_raw_disagree_pct": round(float(np.mean([r["raw_disagree_rate_pct"] for r in valid_p])), 2),
            "pairs": valid_p,
        }
        out["card_b_disagreement"] = summary_b
        print(
            f"  [CARD B Disag] pairs={summary_b['num_pairs']} | "
            f"GHOST_SHEETS={summary_b['total_ghost_sheets']} (area={summary_b['total_ghost_area_m2']:.1f}m^2, ratio={summary_b['mean_ghost_sheet_ratio_pct']:.2f}%) | "
            f"DYNAMIC_BLOBS={summary_b['total_dynamic_blobs']} (ratio={summary_b['mean_dynamic_blob_ratio_pct']:.2f}%)",
            flush=True,
        )

    # ---------- Stitch FULL Merged Colored PCD + Render 3-View PNG ----------
    if len(prim_both) >= 2:
        globals_T = [(1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))]
        for stp in step_transforms:
            if stp is None:
                stp = (1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))
            globals_T.append(merger.compose(*globals_T[-1], *stp))

        pair_meta = {r["pair"]: r.get("metric_scale_norm", 1.0) for r in valid_p}
        s0_norm = pair_meta.get(f"{prim_both[0]['id']}<->{prim_both[1]['id']}", 1.0)
        R_zup0 = cardB._rotation_to_zup(prim_both[0]["R"], pose_conv)

        bg_chunks = []
        for k, e in enumerate(prim_both):
            S_k, R_k, t_k = globals_T[k]
            vox_loc = 0.08 / max(S_k * s0_norm, 1e-4)
            pts_k = cardB.voxel_downsample(e["pts"], vox_loc)
            pts_in0 = (S_k * (R_k @ pts_k.T).T) + t_k
            bg_chunks.append((R_zup0 @ (s0_norm * pts_in0).T).T)
        bg_all = cardB.voxel_downsample(np.concatenate(bg_chunks, axis=0), 0.08)

        dis_xyz_list, dis_rgb_list = [], []
        for k in range(len(prim_both) - 1):
            a_id, b_id = prim_both[k]["id"], prim_both[k + 1]["id"]
            p_dis = pair_vis_dir / f"pair{k}_{a_id}_{b_id}_DISAGREE_ONLY.pcd"
            if not p_dis.exists():
                continue
            q_xyz, q_rgb = merger.read_rgb_pcd(p_dis)
            if len(q_xyz) == 0:
                continue
            s_norm_k = pair_meta.get(f"{a_id}<->{b_id}", 1.0)
            R_zup_k = cardB._rotation_to_zup(prim_both[k]["R"], pose_conv)
            S_k, R_k, t_k = globals_T[k]
            p_raw = (R_zup_k.T @ q_xyz.T).T / max(s_norm_k, 1e-6)
            p_in0 = (S_k * (R_k @ p_raw.T).T) + t_k
            dis_xyz_list.append((R_zup0 @ (s0_norm * p_in0).T).T)
            dis_rgb_list.append(q_rgb)

        if dis_xyz_list:
            dis_xyz, dis_rgb = merger.voxel_dedup_priority(
                np.concatenate(dis_xyz_list, axis=0), np.concatenate(dis_rgb_list, axis=0), voxel_size=0.08
            )
            d_bg, _ = cKDTree(dis_xyz).query(bg_all, workers=-1)
            bg_clean = bg_all[d_bg > 0.06]
            bg_rgb = np.repeat(np.array([[160, 160, 160]], dtype=np.uint8), len(bg_clean), axis=0)
            full_xyz = np.concatenate([bg_clean, dis_xyz], axis=0)
            full_rgb = np.concatenate([bg_rgb, dis_rgb], axis=0)
        else:
            full_xyz = bg_all
            full_rgb = np.repeat(np.array([[160, 160, 160]], dtype=np.uint8), len(bg_all), axis=0)

        full_pcd_path = pcd_out_dir / f"{label}_FULL_cardB_colored.pcd"
        cardB.write_rgb_pcd(full_pcd_path, full_xyz, full_rgb)
        renderer.render_single_pcd(full_pcd_path, png_out_path, label, out)
        print(f"  [EXPORTED] {full_pcd_path.name} + {png_out_path.name}", flush=True)

    return out


# =============================================================================
# TASK 1: seoul_1 (4-way: FL2 raw tilted, FL2 leveled, DROID, MASt3R)
# =============================================================================
def run_task1_seoul1():
    print("\n" + "=" * 78)
    print("TASK 1: seoul_1 (339m Seoul Station) 4-Way Card B + Tilt-Invariance Verification")
    print("=" * 78, flush=True)
    W = SCRATCH_TOPO / "seoul1_work"
    res_dir = REPO_RESULTS / "card_ab_seoul1"
    pcd_dir = DESKTOP_OUT / "card_ab_seoul1_pcd"
    res_dir.mkdir(parents=True, exist_ok=True)
    pcd_dir.mkdir(parents=True, exist_ok=True)

    fl2_specs = [{"id": f"sub0{k}", "dir": W / "fastlivo2_submaps" / f"sub0{k}", "is_bridge": False} for k in range(10)]
    fl2_raw = load_submap_entries(fl2_specs, voxel_pre=0.06)
    fl2_lvl, tilts = level_loaded_submaps(fl2_raw, pose_conv="ros_body")
    print(f"  [seoul_1 FL2 tilt check] per-submap floor tilts (deg) = {[round(t, 2) for t in tilts]}", flush=True)

    results = []
    results.append(evaluate_and_render_target(
        "seoul_1_fastlivo2_raw", fl2_raw, is_metric=True,
        pcd_out_dir=pcd_dir, png_out_path=res_dir / "seoul_1_fastlivo2_raw_cardB_3view.png",
    ))
    results.append(evaluate_and_render_target(
        "seoul_1_fastlivo2_leveled", fl2_lvl, is_metric=True,
        pcd_out_dir=pcd_dir, png_out_path=res_dir / "seoul_1_fastlivo2_leveled_cardB_3view.png",
    ))
    del fl2_raw, fl2_lvl

    droid_specs = [{"id": f"sub0{k}", "dir": W / "droid_runs" / f"sub0{k}", "is_bridge": False} for k in range(10)]
    droid_loaded = load_submap_entries(droid_specs, voxel_pre=0.0)
    results.append(evaluate_and_render_target(
        "seoul_1_droid", droid_loaded, is_metric=False,
        pcd_out_dir=pcd_dir, png_out_path=res_dir / "seoul_1_droid_cardB_3view.png",
    ))
    del droid_loaded

    mast3r_specs = [{"id": f"sub0{k}", "dir": W / "mast3r_runs" / f"sub0{k}", "is_bridge": False} for k in range(10)]
    mast3r_loaded = load_submap_entries(mast3r_specs, voxel_pre=0.0)
    results.append(evaluate_and_render_target(
        "seoul_1_mast3r", mast3r_loaded, is_metric=False,
        pcd_out_dir=pcd_dir, png_out_path=res_dir / "seoul_1_mast3r_cardB_3view.png",
    ))
    del mast3r_loaded

    (res_dir / "card_ab_report.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    runner.write_combined_markdown(results, res_dir / "card_ab_summary.md")
    print(f"\n[TASK 1 DONE] Saved -> {res_dir / 'card_ab_summary.md'}", flush=True)


# =============================================================================
# TASK 2: library1 (5Hz Low-FPS Rank-Inversion: MASt3R < FL2 < DROID)
# =============================================================================
def run_task2_library1():
    print("\n" + "=" * 78)
    print("TASK 2: library1 (5Hz Low-FPS) Card A (3 Truss Bridges) + Card B Rank-Inversion")
    print("=" * 78, flush=True)
    W = SCRATCH_TOPO / "library1_truss_work"
    res_dir = REPO_RESULTS / "card_ab_library1"
    pcd_dir = DESKTOP_OUT / "card_ab_library1_pcd"
    res_dir.mkdir(parents=True, exist_ok=True)
    pcd_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for lbl, subroot, is_met, png_name in [
        ("library1_fastlivo2", W / "fastlivo2_runs", True, "library1_fastlivo2_cardB_3view.png"),
        ("library1_droid", W / "droid_runs", False, "library1_droid_cardB_3view.png"),
        ("library1_mast3r", W / "runs", False, "library1_mast3r_cardB_3view.png"),
    ]:
        specs = [{"id": f"p{k}", "dir": subroot / f"p{k}", "is_bridge": False} for k in range(5)]
        for bid in ["truss_left", "truss_core", "truss_right"]:
            if (subroot / bid).exists():
                specs.append({"id": bid, "dir": subroot / bid, "is_bridge": True})
        loaded = load_submap_entries(specs, voxel_pre=0.04 if is_met else 0.0)
        results.append(evaluate_and_render_target(
            lbl, loaded, is_metric=is_met,
            pcd_out_dir=pcd_dir, png_out_path=res_dir / png_name,
        ))
        del loaded

    (res_dir / "card_ab_report.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    runner.write_combined_markdown(results, res_dir / "card_ab_summary.md")
    print(f"\n[TASK 2 DONE] Saved -> {res_dir / 'card_ab_summary.md'}", flush=True)


# =============================================================================
# TASK 3: Full 3-Component Weyl-Riemann Hodge (Exact / Curl / Harmonic + K_riem)
# =============================================================================
def _umeyama_sim3(src: np.ndarray, dst: np.ndarray, allow_scale: bool = True):
    ms = src.mean(axis=0)
    md = dst.mean(axis=0)
    X, Y = src - ms, dst - md
    cov = (Y.T @ X) / max(len(src), 1)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        S[-1, -1] = -1.0
    R = U @ S @ Vt
    if allow_scale:
        var_x = float(np.sum(X * X) / max(len(src), 1))
        s = max(float(np.sum(D * np.diag(S)) / max(var_x, 1e-12)), 1e-4)
    else:
        s = 1.0
    t = md - s * (R @ ms)
    return s, R, t


def bidirectional_sim3_icp_revisit(pts_i: np.ndarray, pts_j: np.ndarray,
                                   s_init: float, R_init: np.ndarray, t_init: np.ndarray,
                                   allow_scale: bool = True,
                                   p_traj_i: np.ndarray = None, p_traj_j: np.ndarray = None):
    """Bidirectional reciprocal-overlap Sim(3) ICP for physical spatial revisit edge (i <-> j):
      p_j ≈ s_fwd * R_fwd @ p_i + t_fwd   and   p_i ≈ s_bwd * R_bwd @ p_j + t_bwd
    Fixes partial-overlap scale-shrinkage bias on unequal-length corridors by:
      1) Cropping both clouds to their mutual spatial intersection (bounding box + margin)
         under the initial transform (s_init, R_init, t_init).
      2) Requiring reciprocal nearest neighbors (mutual NN) + Huber-trimmed distance threshold
         inside every ICP iteration so non-overlapping corridor tails cannot pull scale down.
      3) Returning quality diagnostics (icp_asymmetry = |log(s_f * s_b)|, inl_min, overlap_pts)
         and downweighting low-confidence revisit edges automatically.
    """
    # 1) Mutual spatial intersection cropping in j's frame under initial guess
    pts_i_init_in_j = (s_init * (R_init @ pts_i.T).T) + t_init
    span_j_full = max(float(np.linalg.norm(np.percentile(pts_j, 95, axis=0) - np.percentile(pts_j, 5, axis=0))), 1.0)
    margin = max(0.08 * span_j_full, 1.0)

    lo_i, hi_i = np.percentile(pts_i_init_in_j, 2, axis=0), np.percentile(pts_i_init_in_j, 98, axis=0)
    lo_j, hi_j = np.percentile(pts_j, 2, axis=0), np.percentile(pts_j, 98, axis=0)
    ov_lo = np.maximum(lo_i, lo_j) - margin
    ov_hi = np.minimum(hi_i, hi_j) + margin

    if np.all(ov_hi > ov_lo):
        mi = np.all((pts_i_init_in_j >= ov_lo) & (pts_i_init_in_j <= ov_hi), axis=1)
        mj = np.all((pts_j >= ov_lo) & (pts_j <= ov_hi), axis=1)
        # Optionally refine around closest trajectory revisit anchor if trajectories provided
        if p_traj_i is not None and p_traj_j is not None and len(p_traj_i) > 0 and len(p_traj_j) > 0:
            pti_in_j = (s_init * (R_init @ p_traj_i.T).T) + t_init
            d_tr = np.linalg.norm(pti_in_j[:, None, :] - p_traj_j[None, :, :], axis=2)
            idx_min = np.unravel_index(int(np.argmin(d_tr)), d_tr.shape)
            anchor = 0.5 * (pti_in_j[idx_min[0]] + p_traj_j[idx_min[1]])
            r_anchor = max(0.45 * span_j_full, float(d_tr[idx_min]) + 4.0)
            mi_a = mi & (np.linalg.norm(pts_i_init_in_j - anchor, axis=1) <= r_anchor)
            mj_a = mj & (np.linalg.norm(pts_j - anchor, axis=1) <= r_anchor)
            if mi_a.sum() >= 600 and mj_a.sum() >= 600:
                mi, mj = mi_a, mj_a
        pi_crop = pts_i[mi] if mi.sum() >= 500 else pts_i
        pj_crop = pts_j[mj] if mj.sum() >= 500 else pts_j
    else:
        pi_crop, pj_crop = pts_i, pts_j

    span_i = max(float(np.linalg.norm(np.percentile(pi_crop, 95, axis=0) - np.percentile(pi_crop, 5, axis=0))), 1.0)
    span_j = max(float(np.linalg.norm(np.percentile(pj_crop, 95, axis=0) - np.percentile(pj_crop, 5, axis=0))), 1.0)
    pi = cardB.voxel_downsample(pi_crop, max(0.015, span_i / 180.0))
    pj = cardB.voxel_downsample(pj_crop, max(0.015, span_j / 180.0))
    rng = np.random.default_rng(42)
    if len(pi) > 12000:
        pi = pi[rng.choice(len(pi), 12000, replace=False)]
    if len(pj) > 12000:
        pj = pj[rng.choice(len(pj), 12000, replace=False)]

    def run_icp(src, dst, s0, R0, t0, dst_span):
        s, R, t = float(s0), R0.copy(), t0.copy()
        tree_dst = cKDTree(dst)
        for frac in [0.15, 0.08, 0.045, 0.025]:
            thr = frac * dst_span
            for _ in range(5):
                q = (s * (R @ src.T).T) + t
                d_sd, idx_sd = tree_dst.query(q, workers=-1)
                # Reciprocal nearest-neighbor check to prevent partial-overlap tail shrinkage!
                tree_q = cKDTree(q)
                d_ds, idx_ds = tree_q.query(dst, workers=-1)
                mutual = (idx_ds[idx_sd] == np.arange(len(src))) & (d_sd < thr)
                if mutual.sum() >= 120:
                    m = mutual
                else:
                    m = d_sd < thr
                    if m.sum() < 80:
                        m = d_sd <= np.percentile(d_sd, 35)
                s_new, R_new, t_new = _umeyama_sim3(src[m], dst[idx_sd[m]], allow_scale=allow_scale)
                # Guard against unphysical single-step scale collapse/explosion
                if allow_scale:
                    s_ratio = s_new / max(s0, 1e-6)
                    if s_ratio < 0.35 or s_ratio > 2.85:
                        s_new, R_new, t_new = _umeyama_sim3(src[m], dst[idx_sd[m]], allow_scale=False)
                        s_new = s
                s, R, t = s_new, R_new, t_new
        q = (s * (R @ src.T).T) + t
        d_sd, idx_sd = tree_dst.query(q, workers=-1)
        tree_q = cKDTree(q)
        _, idx_ds = tree_q.query(dst, workers=-1)
        recip = (idx_ds[idx_sd] == np.arange(len(src)))
        d_eval = d_sd[recip] if recip.sum() >= 80 else d_sd
        med = float(np.median(d_eval)) / max(dst_span, 1e-6)
        inl = float((d_eval < 0.035 * dst_span).mean())
        return s, R, t, med, inl, int(recip.sum())

    # Forward: i -> j
    s_f, R_f, t_f, med_f, inl_f, rec_f = run_icp(pi, pj, s_init, R_init, t_init, span_j)
    # Backward: j -> i
    s_inv, R_inv, t_inv = merger.invert_sim3(s_f, R_f, t_f)
    s_b, R_b, t_b, med_b, inl_b, rec_b = run_icp(pj, pi, s_inv, R_inv, t_inv, span_i)

    s_sym = math.sqrt(s_f / max(s_b, 1e-9))
    icp_asym = abs(math.log(max(s_f * s_b, 1e-9)))
    omega_ij = math.log(max(s_sym, 1e-9))
    R_mid = R_f @ cardA.Rotation.from_rotvec(0.5 * cardA.Rotation.from_matrix(R_f.T @ R_b.T).as_rotvec()).as_matrix()
    R_ji = R_mid.T
    inl_min = min(inl_f, inl_b)
    # Downweight cleanly if reciprocal inliers are low or fwd/bwd scale closure disagrees
    asym_penalty = math.exp(-3.0 * max(0.0, icp_asym - 0.08))
    quality = "good" if (inl_min >= 0.45 and icp_asym <= 0.25 and min(rec_f, rec_b) >= 120) else "low_confidence"
    w = float(np.clip(inl_min * 2.5 * asym_penalty, 0.15 if quality == "good" else 0.05, 2.5))
    return {
        "omega_ij": omega_ij,
        "s_sym": s_sym,
        "s_fwd": round(float(s_f), 4),
        "s_bwd": round(float(s_b), 4),
        "icp_asymmetry": round(float(icp_asym), 4),
        "R_ij": R_ji,
        "weight": w,
        "med_norm": round(0.5 * (med_f + med_b), 4),
        "inl_min_pct": round(inl_min * 100.0, 1),
        "reciprocal_pts": min(rec_f, rec_b),
        "quality": quality,
    }


def load_full_traj_for_1116_or_roof(map_name: str, slam: str):
    """Load FULL trajectory (t, p, R) for 1116 or 루프 using existing FULL_BASELINES."""
    plan = json.loads((WORK_ROOT / "master_plan.json").read_text())[map_name]
    base = opt06.FULL_BASELINES[map_name]
    if slam == "fastlivo2":
        t, p, _, R, _ = opt06.fast_traj_to_cam(base["fast_traj"])
        o = np.argsort(t)
        return t[o], p[o], R[o]
    elif slam == "droid":
        full_ts = opt06.load_full_image_timestamps(plan)
        t, p, R = opt06.load_droid_full_traj(base["droid_recon"], full_ts)
        o = np.argsort(t)
        return t[o], p[o], R[o]
    else:
        tr = runner.find_first(base["mast3r_dir"], runner.TRAJ_CANDIDATES, "*traj*.txt")
        return runner.load_tum_traj(tr)


def eval_hodge_3comp_case(label: str, prim_nodes: list, bridge_nodes: list,
                          revisit_pairs: list, is_metric: bool):
    """Run exact 3-component Weyl-Riemann Hodge decomposition:
      - Temporal overlap edges among all primary + bridge nodes
      - Genuine triple temporal overlaps (t_ov >= 4.0s) -> filled 2-simplices (Curl K_weyl + K_riem)
      - Physical spatial revisit edges (unfilled! t_ov < 0) -> beta_1 >= 1 Harmonic H_weyl!
    """
    all_nodes = prim_nodes + bridge_nodes
    N = len(all_nodes)
    n_prim = len(prim_nodes)
    edges, omega_list, w_list, R_list = [], [], [], []
    edge_info = {}
    for i in range(N):
        for j in range(i + 1, N):
            res = cardA.extract_symmetric_weyl_edge(
                all_nodes[i]["t"], all_nodes[i]["p"], all_nodes[i]["R"],
                all_nodes[j]["t"], all_nodes[j]["p"], all_nodes[j]["R"],
            )
            if res is not None:
                # Filter severely ill-conditioned non-consecutive overlaps (R^2_sim3 < 0.75)
                # consistent with V2.1/V2.2 so degenerate turnaround bridges don't inject spurious K_riem!
                is_consec = (j == i + 1 and j < n_prim)
                if res.get("r2_sim3", 1.0) >= 0.75 or is_consec:
                    edges.append((i, j))
                    omega_list.append(res["omega_ij"])
                    w_list.append(res["weight"])
                    R_list.append(res["R_ij"])
                    edge_info[(i, j)] = res

    # Fill ONLY genuine triple temporal overlaps as 2-simplices!
    triangles = []
    edge_set = set(edges)
    for i in range(N):
        ti = all_nodes[i]["t"]
        for j in range(i + 1, N):
            if (i, j) not in edge_set:
                continue
            tj = all_nodes[j]["t"]
            for k in range(j + 1, N):
                if (i, k) not in edge_set or (j, k) not in edge_set:
                    continue
                tk = all_nodes[k]["t"]
                t_ov = min(float(ti[-1]), float(tj[-1]), float(tk[-1])) - max(float(ti[0]), float(tj[0]), float(tk[0]))
                if t_ov >= 4.0:
                    triangles.append((i, j, k))

    # Optional unfilled spatial revisit loop edges (strictly NOT added to triangles -> beta_1 >= 1!)
    revisit_meta = []
    if revisit_pairs:
        # Build chain transforms mapping submap k -> submap 0 to initialize ICP cleanly
        M = len(prim_nodes)
        chain_T = [(1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))]
        for k in range(M - 1):
            # Fit k+1 -> k (directly, or via bridge 0 if turnaround gap exists!)
            stp = merger.fit_pair_transform(
                prim_nodes[k + 1]["t"], prim_nodes[k + 1]["p"], prim_nodes[k + 1]["R"],
                prim_nodes[k]["t"], prim_nodes[k]["p"], prim_nodes[k]["R"],
                is_metric=is_metric, trim=1.0,
            )
            if stp is None and len(bridge_nodes) > 0:
                b0 = bridge_nodes[0]
                t_kb = merger.fit_pair_transform(prim_nodes[k]["t"], prim_nodes[k]["p"], prim_nodes[k]["R"], b0["t"], b0["p"], b0["R"], is_metric=is_metric, trim=0.5)
                t_k1b = merger.fit_pair_transform(prim_nodes[k + 1]["t"], prim_nodes[k + 1]["p"], prim_nodes[k + 1]["R"], b0["t"], b0["p"], b0["R"], is_metric=is_metric, trim=0.5)
                if t_kb and t_k1b:
                    stp = merger.compose(*merger.invert_sim3(*t_kb), *t_k1b)
            if stp is None:
                stp = (1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))
            chain_T.append(merger.compose(*chain_T[-1], *stp))

        for (u, v) in revisit_pairs:
            u, v = min(u, v), max(u, v)
            if (u, v) in edge_set:
                continue
            # Initial guess mapping u -> v: inv(T_v) o T_u
            s0, R0, t0 = merger.compose(*merger.invert_sim3(*chain_T[v]), *chain_T[u])
            rev = bidirectional_sim3_icp_revisit(
                prim_nodes[u]["pts"], prim_nodes[v]["pts"],
                s0, R0, t0, allow_scale=True,
                p_traj_i=prim_nodes[u].get("p"), p_traj_j=prim_nodes[v].get("p"),
            )
            edges.append((u, v))
            omega_list.append(rev["omega_ij"])
            w_list.append(rev["weight"])
            R_list.append(rev["R_ij"])
            edge_set.add((u, v))
            revisit_meta.append({
                "pair": f"{prim_nodes[u]['id']}<->{prim_nodes[v]['id']}",
                "omega_ij": round(float(rev["omega_ij"]), 5),
                "s_sym": round(float(rev["s_sym"]), 4),
                "s_fwd": rev["s_fwd"],
                "s_bwd": rev["s_bwd"],
                "icp_asymmetry": rev["icp_asymmetry"],
                "weight": round(float(rev["weight"]), 3),
                "med_norm": rev["med_norm"],
                "inl_min_pct": rev["inl_min_pct"],
                "reciprocal_pts": rev["reciprocal_pts"],
                "quality": rev["quality"],
            })

    # Sort edges canonically by (i, j)
    order = sorted(range(len(edges)), key=lambda idx: edges[idx])
    edges = [edges[i] for i in order]
    omega_arr = np.array([omega_list[i] for i in order], dtype=np.float64)
    w_arr = np.array([w_list[i] for i in order], dtype=np.float64)
    R_arr = [R_list[i] for i in order]

    hodge = cardA.hodge_decompose_weyl(N, edges, triangles, omega_arr, w_arr, R_edges=R_arr)
    print(
        f"  [{label:24s}] V={hodge['topology']['V']:2d}, E={hodge['topology']['E']:2d}, F={hodge['topology']['F_triangles']:2d}, "
        f"beta1={hodge['topology']['beta_1_loops']} | Exact={hodge['exact_gauge_pct']:5.2f}%, "
        f"K_weyl(Curl)={hodge['K_weyl_curl_pct']:5.2f}%, H_weyl(Harm)={hodge['H_weyl_harm_pct']:5.2f}%, "
        f"K_riem(wRMS/RMS)={hodge.get('K_riem_curl_wrms_deg', hodge['K_riem_curl_rms_deg']):5.2f}/{hodge['K_riem_curl_rms_deg']:5.2f}deg | orth={hodge['orthogonality_check_max']:.1e}",
        flush=True,
    )
    return {
        "label": label,
        "loop_type": "closed" if revisit_pairs else "open",
        "hodge": hodge,
        "revisit_edges": revisit_meta,
    }


def run_task3_hodge_3comp():
    print("\n" + "=" * 78)
    print("TASK 3: 3-Component Weyl-Riemann Hodge (Exact / Curl / Harmonic + K_riem)")
    print("=" * 78, flush=True)
    res_dir = REPO_RESULTS / "card_a_hodge_3comp"
    res_dir.mkdir(parents=True, exist_ok=True)
    all_res = []

    # 1) 1116 (Open-loop: sub00..03 + FULL bridge -> F=3, beta_1=0)
    print("\n--- [1/4] 1116 (Open-Loop, 4 submaps + FULL bridge) ---", flush=True)
    for slam in ["fastlivo2", "droid", "mast3r"]:
        sd = WORK_ROOT / "Eohakdang1116" / slam
        prim_d, _ = runner.discover_submaps_in_dir(sd)
        prim = [{"id": e["id"], "t": runner.load_tum_traj(e["traj"])[0],
                 "p": runner.load_tum_traj(e["traj"])[1], "R": runner.load_tum_traj(e["traj"])[2]} for e in prim_d]
        ft, fp, fR = load_full_traj_for_1116_or_roof("1116", slam)
        bridges = [{"id": "FULL", "t": ft, "p": fp, "R": fR}]
        all_res.append(eval_hodge_3comp_case(f"1116_{slam}", prim, bridges, [], is_metric=(slam == "fastlivo2")))

    # 2) library1 (Open-loop 5Hz: p0..p4 + 3 truss bridges -> F>=4, beta_1=0)
    print("\n--- [2/4] library1 5Hz (Open-Loop, 5 submaps + 3 truss bridges) ---", flush=True)
    W_lib = SCRATCH_TOPO / "library1_truss_work"
    for slam, subroot in [("fastlivo2", W_lib / "fastlivo2_runs"), ("droid", W_lib / "droid_runs"), ("mast3r", W_lib / "runs")]:
        prim = []
        for k in range(5):
            tr = runner.find_first(subroot / f"p{k}", runner.TRAJ_CANDIDATES, "*pose*.txt")
            t, p, R = runner.load_tum_traj(tr)
            prim.append({"id": f"p{k}", "t": t, "p": p, "R": R})
        bridges = []
        for bid in ["truss_left", "truss_core", "truss_right"]:
            tr = runner.find_first(subroot / bid, runner.TRAJ_CANDIDATES, "*pose*.txt")
            t, p, R = runner.load_tum_traj(tr)
            bridges.append({"id": bid, "t": t, "p": p, "R": R})
        all_res.append(eval_hodge_3comp_case(f"library1_{slam}", prim, bridges, [], is_metric=(slam == "fastlivo2")))

    # 3) 루프 (Closed-loop: sub00..05 + FULL bridge + unfilled revisit sub00<->sub05 -> beta_1=1!)
    # Use raw sub00..sub05 (all temporally overlapping!) so the sequential chain is 100% connected
    # and the ONLY unfilled topological cycle (beta_1=1) is the genuine physical revisit 0<->5!
    print("\n--- [3/4] Eohakdang_roof / 루프 (Closed-Loop, 6 submaps + FULL bridge + revisit 0<->5) ---", flush=True)
    for slam in ["fastlivo2", "droid", "mast3r"]:
        sd = WORK_ROOT / "Eohakdang_roof" / slam
        prim = []
        for k in range(6):
            d = sd / f"sub0{k}"
            tr = runner.find_first(d, runner.TRAJ_CANDIDATES, "*pose*.txt")
            pc = runner.find_first(d, runner.PCD_CANDIDATES, "*.pcd")
            t, p, R = runner.load_tum_traj(tr)
            pts = cardB.read_pcd(pc) if k in (0, 5) else None
            prim.append({"id": f"sub0{k}", "t": t, "p": p, "R": R, "pts": pts})
        ft, fp, fR = load_full_traj_for_1116_or_roof("루프", slam)
        bridges = [{"id": "FULL", "t": ft, "p": fp, "R": fR}]
        all_res.append(eval_hodge_3comp_case(
            f"roof_{slam}", prim, bridges, [(0, 5)], is_metric=(slam == "fastlivo2"),
        ))

    # 4) seoul_1 (Closed-loop: sub00..09 + full_raw bridge + unfilled revisit sub00<->sub09 -> beta_1=1!)
    print("\n--- [4/4] seoul_1 (Closed-Loop, 10 submaps + full_raw bridge + revisit 0<->9) ---", flush=True)
    W_s = SCRATCH_TOPO / "seoul1_work"
    for slam, base_d, full_tr in [
        ("fastlivo2", W_s / "fastlivo2_submaps", W_s / "fastlivo2_raw/lidar_poses.txt"),
        ("droid", W_s / "droid_runs", W_s / "droid_runs/full_raw/traj_epoch.txt"),
        ("mast3r", W_s / "mast3r_runs", W_s / "mast3r_runs/full_raw/traj_epoch.txt"),
    ]:
        prim = []
        for k in range(10):
            d = base_d / f"sub0{k}"
            tr = runner.find_first(d, runner.TRAJ_CANDIDATES, "*pose*.txt")
            pc = runner.find_first(d, runner.PCD_CANDIDATES, "*.pcd")
            t, p, R = runner.load_tum_traj(tr)
            pts = cardB.read_pcd(pc) if k in (0, 9) else None
            prim.append({"id": f"sub0{k}", "t": t, "p": p, "R": R, "pts": pts})
        ft, fp, fR = runner.load_tum_traj(full_tr)
        bridges = [{"id": "FULL", "t": ft, "p": fp, "R": fR}]
        all_res.append(eval_hodge_3comp_case(
            f"seoul_1_{slam}", prim, bridges, [(0, 9)], is_metric=(slam == "fastlivo2"),
        ))

    # Export JSON & crisp Markdown table
    (res_dir / "hodge_3comp_report.json").write_text(json.dumps(all_res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = [
        "# Card A: 3-Component Discrete Weyl-Riemann Hodge Summary (Bridges + Spatial Revisit Loops)",
        "",
        "| Target | Loop Type | V / E / F | $\\beta_1$ | Exact Gauge (%) | **$K_{\\text{weyl}}$ Curl (%)** | **$H_{\\text{weyl}}$ Harm (%)** | **$K_{\\text{riem}}$ wRMS / RMS (deg)** | Orthogonality Max | Revisit ICP $s_{\\text{sym}}$ (inl%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in all_res:
        h = r["hodge"]
        tp = h["topology"]
        rev_str = "-"
        if r["revisit_edges"]:
            rv = r["revisit_edges"][0]
            rev_str = f"{rv['s_sym']:.3f} ({rv['inl_min_pct']:.0f}%)"
        kr_w = h.get("K_riem_curl_wrms_deg", h["K_riem_curl_rms_deg"])
        lines.append(
            f"| `{r['label']}` | {r['loop_type']} | {tp['V']} / {tp['E']} / {tp['F_triangles']} | {tp['beta_1_loops']} | "
            f"{h['exact_gauge_pct']:.2f}% | **{h['K_weyl_curl_pct']:.2f}%** | **{h['H_weyl_harm_pct']:.2f}%** | "
            f"**{kr_w:.2f}°** / {h['K_riem_curl_rms_deg']:.2f}° | `{h['orthogonality_check_max']:.1e}` | {rev_str} |"
        )
    (res_dir / "hodge_3comp_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[TASK 3 DONE] Saved -> {res_dir / 'hodge_3comp_summary.md'}", flush=True)


def _run_revisit_icp_self_test():
    """Verify unequal-length corridor revisit does NOT suffer partial-overlap scale shrinkage."""
    rng = np.random.default_rng(7)
    def make_corridor(x0, x1, n=3000):
        xs = rng.uniform(x0, x1, n)
        face = rng.integers(0, 4, n)
        ys = np.where(face == 0, -1.5, np.where(face == 1, 1.5, rng.uniform(-1.5, 1.5, n)))
        zs = np.where(face == 2, 0.0, np.where(face == 3, 2.8, rng.uniform(0.0, 2.8, n)))
        # Add wall pillars at fixed X to make longitudinal alignment identifiable
        px = np.repeat(np.array([5.0, 10.0, 15.0]), 120) + rng.normal(0, 0.02, 360)
        py = rng.choice([-1.2, 1.2], 360) + rng.normal(0, 0.02, 360)
        pz = rng.uniform(0.0, 2.8, 360)
        pts = np.vstack([np.column_stack([xs, ys, zs]), np.column_stack([px, py, pz])])
        return pts

    # sub00 spans X=[0, 28m], sub05 spans X=[4, 18m] (unequal lengths, true scale = 1.000!)
    pts_a = make_corridor(0.0, 28.0, 3500)
    pts_b = make_corridor(4.0, 18.0, 2500)
    p_tr_a = np.column_stack([np.linspace(1.0, 27.0, 40), np.zeros(40), np.full(40, 1.3)])
    p_tr_b = np.column_stack([np.linspace(5.0, 17.0, 30), np.zeros(30), np.full(30, 1.3)])

    # Case 1: True scale = 1.000, slight initial pose perturbation
    R_init = cardA.Rotation.from_rotvec(np.array([0.0, 0.0, math.radians(2.0)])).as_matrix()
    t_init = np.array([0.25, -0.15, 0.08])
    res1 = bidirectional_sim3_icp_revisit(pts_a, pts_b, 1.0, R_init, t_init, allow_scale=True, p_traj_i=p_tr_a, p_traj_j=p_tr_b)
    print(f"[SELF-TEST 1: True s=1.000 unequal corridor] s_sym={res1['s_sym']:.4f}, asym={res1['icp_asymmetry']:.4f}, inl={res1['inl_min_pct']}%, qual={res1['quality']}")
    assert abs(res1["s_sym"] - 1.0) < 0.03, f"Expected s_sym ~ 1.00, got {res1['s_sym']}"

    # Case 2: True scale = 1.150 (15% loop scale holonomy!)
    pts_b_scaled = 1.15 * pts_b
    p_tr_b_scaled = 1.15 * p_tr_b
    res2 = bidirectional_sim3_icp_revisit(pts_a, pts_b_scaled, 1.10, np.eye(3), np.zeros(3), allow_scale=True, p_traj_i=p_tr_a, p_traj_j=p_tr_b_scaled)
    print(f"[SELF-TEST 2: True s=1.150 unequal corridor] s_sym={res2['s_sym']:.4f}, asym={res2['icp_asymmetry']:.4f}, inl={res2['inl_min_pct']}%, qual={res2['quality']}")
    assert abs(res2["s_sym"] - 1.15) < 0.03, f"Expected s_sym ~ 1.15, got {res2['s_sym']}"
    print("[PASS] Reciprocal-overlap Revisit ICP self-test PASSED!")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["1", "2", "3", "all"], default="all")
    ap.add_argument("--self-test-revisit", action="store_true")
    args = ap.parse_args()
    if args.self_test_revisit:
        _run_revisit_icp_self_test()
        return
    if args.task in ("1", "all"):
        run_task1_seoul1()
    if args.task in ("2", "all"):
        run_task2_library1()
    if args.task in ("3", "all"):
        run_task3_hodge_3comp()


if __name__ == "__main__":
    main()
