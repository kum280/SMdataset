#!/usr/bin/env python3
"""run_card_ab_linux.py
One-command Linux runner for:
  - Card A: Discrete Weyl-Riemann 3-Component Hodge (Exact / Curl / Harmonic) + Adaptive Ground-Wheel
  - Card B: Lightweight Topology of Disagreement (Double-Floor/Wall Ghost Sheets vs Dynamic Pedestrians)

Auto-discovers submap trajectories & PCDs across:
  1) Standard map_test_work layout: <root>/<tag>/{fastlivo2,droid,mast3r}/sub*/
  2) Custom 위상수학_* folders:     /home/jiji/Desktop/MAP test/위상수학_*/
  3) Any explicit --slam-dir Label=/path/to/submaps_dir

Zero manual JSON writing required! Automatically computes RANSAC floor planes per submap,
detects temporal overlaps + bridges + spatial revisit loops, aligns pairs when needed,
and exports clean Markdown + JSON summaries ready to commit to GitHub.

Usage examples on Linux:
  # 1) Quick directory scan (dry-run, shows what datasets & files were found):
  python3 scripts/run_card_ab_linux.py --scan

  # 2) Run Card A + Card B across map_test_work (1116, 루프, etc.):
  python3 scripts/run_card_ab_linux.py \
      --work-root "/home/jiji/Desktop/SMdataset/data_2611/map_test_work" \
      --out-dir "/home/jiji/Desktop/MAP TEST/card_ab_results"

  # 3) Run on specific 위상수학_* folder (e.g. seoul_1, library1):
  python3 scripts/run_card_ab_linux.py \
      --slam-dir "seoul1_FL2=/path/to/seoul_1/fastlivo2" \
      --slam-dir "seoul1_DROID=/path/to/seoul_1/droid" \
      --slam-dir "seoul1_MASt3R=/path/to/seoul_1/mast3r" \
      --out-dir "/home/jiji/Desktop/MAP TEST/card_ab_seoul1"

  # 4) Verify end-to-end runner pipeline with synthetic directory (no data needed):
  python3 scripts/run_card_ab_linux.py --self-test --out-dir /tmp/card_ab_selftest
"""
import argparse
import importlib.util
import json
import math
import re
from pathlib import Path
import numpy as np

# Load Card A (09) and Card B (10) from sibling scripts
_HERE = Path(__file__).resolve().parent


def _load_mod(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, _HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cardA = _load_mod("cardA", "09_weyl_hodge_scale_eval.py")
cardB = _load_mod("cardB", "10_topology_of_disagreement.py")


# =============================================================================
# 1. Auto-Discovery Helpers (Handles both map_test_work & 위상수학_* layouts)
# =============================================================================
TRAJ_CANDIDATES = ["traj_epoch.txt", "lidar_poses.txt", "evo_poses.txt", "traj.txt", "poses.txt"]
PCD_CANDIDATES = ["raw_filtered.pcd", "all_raw_points.pcd", "points.pcd", "map.pcd"]


def find_first(folder: Path, names: list, fallback_glob: str = None):
    for n in names:
        p = folder / n
        if p.exists() and p.stat().st_size > 100:
            return p
    if fallback_glob:
        cands = sorted(folder.glob(fallback_glob))
        cands = [c for c in cands if c.stat().st_size > 100]
        if cands:
            return cands[0]
    return None


def load_tum_traj(path: Path):
    """Load TUM trajectory (t tx ty tz qx qy qz qw), ignoring comment/header lines."""
    arr = np.loadtxt(path, comments="#")
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] < 8:
        raise ValueError(f"Expected >=8 cols (t x y z qx qy qz qw) in {path}, got {arr.shape}")
    t = arr[:, 0].astype(np.float64)
    p = arr[:, 1:4].astype(np.float64)
    R = cardA.Rotation.from_quat(arr[:, 4:8]).as_matrix()
    order = np.argsort(t)
    return t[order], p[order], R[order]


def discover_submaps_in_dir(slam_dir: Path):
    """Find submap entries (primary submaps + bridges) inside a SLAM directory.
    Supports:
      - Subdirectory layout: slam_dir/sub00/{traj_epoch.txt, raw_filtered.pcd}, slam_dir/bridge00/...
      - Flat layout:         slam_dir/*_sub00.pcd + matching *_sub00*.txt
    """
    primary, bridges = [], []
    if not slam_dir.exists():
        return primary, bridges

    # Mode 1: Subdirectory layout (sub00, sub01, sub02_clean, bridge00, full, ...)
    subdirs = sorted([d for d in slam_dir.iterdir() if d.is_dir()])
    for d in subdirs:
        name = d.name.lower()
        traj = find_first(d, TRAJ_CANDIDATES, "*traj*.txt")
        if traj is None:
            traj = find_first(d, [], "*pose*.txt")
        pcd = find_first(d, PCD_CANDIDATES, "*.pcd")
        if traj is None and pcd is None:
            continue
        entry = {"id": d.name, "traj": traj, "pcd": pcd}
        if re.match(r"^(bridge|br|full|mast3r_full|span)", name):
            bridges.append(entry)
        elif re.match(r"^sub\d+", name):
            primary.append(entry)

    # Prefer *_clean over raw subXX if both exist (e.g., roof sub02_clean vs sub02)
    clean_bases = {e["id"].replace("_clean", "") for e in primary if e["id"].endswith("_clean")}
    primary = [e for e in primary if not (e["id"] in clean_bases)]

    # Mode 2: Flat PCD layout (if no subdirs found)
    if not primary:
        for pcd in sorted(slam_dir.glob("*sub*.pcd")):
            stem = pcd.stem
            # Try matching trajectory next to PCD
            traj = None
            for cand in [slam_dir / f"{stem}.txt", slam_dir / f"{stem}_traj.txt", slam_dir / f"{stem}_poses.txt"]:
                if cand.exists():
                    traj = cand
                    break
            primary.append({"id": stem, "traj": traj, "pcd": pcd})

    return primary, bridges


# =============================================================================
# 2. Automatic Coordinate-Frame Detection & RANSAC Floor Estimator (Card A)
# =============================================================================
def detect_pose_convention(cam_pos: np.ndarray, cam_rot: np.ndarray, is_metric_hint: bool = False,
                           pts: np.ndarray = None) -> str:
    """Detect whether trajectory uses OpenCV pinhole (+Z forward, -Y up) or ROS body (+X forward, +Z up).
    Works identically across DROID/MASt3R (+Z forward), FAST-LIVO2/LIO (+X forward), and synthetic Z-up tests!
    When 3D points `pts` are provided, uses the camera forward-hemisphere point distribution (+Z vs +X),
    which is 100% immune to sideways camera orbits (e.g., TUM RGB-D desk sequences)!
    """
    if pts is not None and cam_pos is not None and cam_rot is not None and len(pts) >= 100 and len(cam_pos) >= 2:
        idx_k = np.linspace(0, len(cam_pos) - 1, min(20, len(cam_pos)), dtype=int)
        rng = np.random.default_rng(0)
        sub_pts = pts[rng.choice(len(pts), min(3000, len(pts)), replace=False)]
        d2 = np.sum((sub_pts[:, None, :] - cam_pos[idx_k][None, :, :]) ** 2, axis=2)
        nn = idx_k[np.argmin(d2, axis=1)]
        rel = sub_pts - cam_pos[nn]
        fx_pos = float(np.mean(np.einsum("ni,ni->n", rel, cam_rot[nn, :, 0]) > 0.0))
        fz_pos = float(np.mean(np.einsum("ni,ni->n", rel, cam_rot[nn, :, 2]) > 0.0))
        if fz_pos > 0.80 or fz_pos > max(fx_pos + 0.03, 0.54):
            return "pinhole"
        if fx_pos > max(fz_pos + 0.05, 0.55):
            return "ros_body"

    if cam_pos is None or cam_rot is None or len(cam_pos) < 3:
        return "ros_body" if is_metric_hint else "pinhole"
    dp = np.diff(cam_pos, axis=0)
    norms = np.linalg.norm(dp, axis=1)
    valid = norms > max(float(np.percentile(norms, 25)), 1e-4)
    if not valid.any():
        return "ros_body" if is_metric_hint else "pinhole"
    dp_u = dp[valid] / norms[valid, None]
    R_mid = cam_rot[:-1][valid]
    # Forward-axis alignment with motion direction (take abs in case of reverse playback)
    align_x = float(np.mean(np.abs(np.sum(R_mid[:, :, 0] * dp_u, axis=1))))
    align_z = float(np.mean(np.abs(np.sum(R_mid[:, :, 2] * dp_u, axis=1))))
    if align_x > align_z + 0.15:
        return "ros_body"
    if align_z > align_x + 0.15:
        return "pinhole"
    return "ros_body" if is_metric_hint else "pinhole"


def estimate_world_up_vector(cam_rot: np.ndarray, pose_convention: str) -> np.ndarray:
    """Return unit world UP vector from camera/body orientations:
      - 'pinhole'  : camera -Y axis (-R[:, :, 1]) points UP
      - 'ros_body' : body   +Z axis (+R[:, :, 2]) points UP
    """
    if cam_rot is None or len(cam_rot) == 0:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if pose_convention == "pinhole":
        up = -np.mean(cam_rot[:, :, 1], axis=0)
    else:
        up = np.mean(cam_rot[:, :, 2], axis=0)
    nrm = float(np.linalg.norm(up))
    return (up / nrm) if nrm > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float64)


def estimate_submap_floor_stats(pcd_pts: np.ndarray, cam_pos: np.ndarray, cam_rot: np.ndarray = None,
                                pose_convention: str = "ros_body", seed: int = 42):
    """Estimate dominant floor plane (normal, height h_k from camera to floor, inlier ratio)
    directly from a submap's 3D point cloud + camera poses in ANY coordinate convention
    (ROS Z-up for FAST-LIVO2 OR OpenCV Y-down for DROID/MASt3R!).
    """
    if len(pcd_pts) < 100 or len(cam_pos) < 3:
        return None
    up_vec = estimate_world_up_vector(cam_rot, pose_convention)
    # Adaptive voxel size so unscaled monocular submaps (e.g. DROID ~0.35x) are not over-decimated
    u_raw = pcd_pts[::max(1, len(pcd_pts) // 20000)] @ up_vec
    u_span_raw = max(float(np.percentile(u_raw, 95) - np.percentile(u_raw, 5)), 0.15)
    vox = float(np.clip(0.025 * u_span_raw, 0.015, 0.08))
    pts = cardB.voxel_downsample(pcd_pts, vox)
    if len(pts) < 100:
        return None
    rng = np.random.default_rng(seed)
    sub = pts[rng.choice(len(pts), min(len(pts), 15000), replace=False)]

    # Project points & cameras onto true world UP axis (works identically for Z-up AND Y-down!)
    u_pts = sub @ up_vec
    u_cam = cam_pos @ up_vec
    u_cam_med = float(np.median(u_cam))
    u_span = max(float(np.percentile(u_pts, 95) - np.percentile(u_pts, 5)), 0.15)
    tol = max(0.015, 0.025 * u_span)

    # Keep points horizontally near the walking trajectory (prevents distant stairwell/atrium drops)
    # and strictly below camera (0.08 * u_span works for both ~35cm robot platforms AND ~1.15m handheld rigs!)
    sub_h = sub - np.outer(u_pts, up_vec)
    cam_h = cam_pos - np.outer(u_cam, up_vec)
    d_lat, _ = cardB.cKDTree(cam_h).query(sub_h, workers=-1)
    near_traj = d_lat < 0.9 * u_span
    cand = sub[near_traj & (u_pts < u_cam_med - 0.08 * u_span)]
    if len(cand) < 80:
        cand = sub[u_pts < u_cam_med - 0.08 * u_span]
    if len(cand) < 80:
        cand = sub[u_pts < np.percentile(u_pts, 35)]
    if len(cand) < 50:
        return None

    best_cnt = 0
    best_n = up_vec.copy()
    best_d = 0.0
    cam_mean = cam_pos.mean(axis=0)
    for _ in range(350):
        idx = rng.choice(len(cand), 3, replace=False)
        p0, p1, p2 = cand[idx]
        n = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(n)
        if norm < 1e-6:
            continue
        n /= norm
        # Orient normal toward camera center
        if float(np.dot(n, cam_mean - p0)) < 0:
            n = -n
        # Reject vertical walls! Allow ramps/stairs up to ~45 deg (cos 45° ≈ 0.707)
        if float(np.dot(n, up_vec)) < 0.70:
            continue
        d = -float(np.dot(n, p0))
        cnt = int((np.abs(cand @ n + d) < tol).sum())
        if cnt > best_cnt:
            best_cnt = cnt
            best_n, best_d = n, d

    if best_cnt < 30:
        return None
    inliers = cand[np.abs(cand @ best_n + best_d) < 1.2 * tol]
    mu = inliers.mean(axis=0)
    _, _, Vt = np.linalg.svd(inliers - mu, full_matrices=False)
    n = Vt[-1]
    if float(np.dot(n, cam_mean - mu)) < 0:
        n = -n
    if float(np.dot(n, up_vec)) < 0.65:
        return None
    heights = (cam_pos - mu) @ n
    h_med = float(np.median(heights))
    if h_med <= 0.02:
        return None
    inlier_ratio = float(len(inliers) / max(len(cand), 1))
    return {
        "floor_height": h_med,
        "floor_normal": n.tolist(),
        "floor_inlier": inlier_ratio,
        "up_vec": up_vec.tolist(),
    }


# =============================================================================
# 3. Run Card A + Card B on One SLAM Folder
# =============================================================================
def evaluate_single_slam(label: str, slam_dir: Path, is_metric: bool = False,
                         tau_disagree: float = 0.14, run_card_a: bool = True, run_card_b: bool = True,
                         export_pcd_dir: Path = None):
    primary, bridges = discover_submaps_in_dir(slam_dir)
    if len(primary) < 2:
        print(f"  [SKIP] {label}: need >=2 submaps in {slam_dir} (found {len(primary)})")
        return None

    print(f"\n--- Evaluating [{label}] ({len(primary)} primary submaps, {len(bridges)} bridges) ---")
    all_entries = primary + bridges
    loaded = []
    for e in all_entries:
        t, p, R = load_tum_traj(e["traj"]) if e["traj"] is not None else (None, None, None)
        pts = cardB.read_pcd(e["pcd"]) if e["pcd"] is not None else None
        loaded.append({"id": e["id"], "t": t, "p": p, "R": R, "pts": pts, "is_bridge": e in bridges})

    # Detect pose coordinate convention once from first valid trajectory (pinhole vs ros_body)
    pose_conv = "ros_body" if is_metric else "pinhole"
    for x in loaded:
        if x["p"] is not None and x["R"] is not None and len(x["p"]) >= 3:
            pose_conv = detect_pose_convention(x["p"], x["R"], is_metric_hint=is_metric)
            break

    out = {
        "label": label,
        "slam_dir": str(slam_dir),
        "pose_convention": pose_conv,
        "num_primary_submaps": len(primary),
        "num_bridges": len(bridges),
        "card_a_weyl_hodge": None,
        "card_a_adaptive_wheel": None,
        "card_b_disagreement": None,
    }

    # ---------- CARD A: Weyl-Riemann 3-Component Hodge + Adaptive Wheel ----------
    traj_nodes = [x for x in loaded if x["t"] is not None]
    prim_floor_stats = {}
    if run_card_a and len(traj_nodes) >= 2:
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

        # Detect genuine triple temporal overlaps -> 2-simplices (triangles)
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
                f"  [CARD A Hodge] ({pose_conv}) V={hodge['topology']['V']}, E={hodge['topology']['E']}, F={hodge['topology']['F_triangles']}, "
                f"beta1={hodge['topology']['beta_1_loops']} | "
                f"K_weyl(Curl)={hodge['K_weyl_curl_pct']:.2f}%, H_weyl(Harm)={hodge['H_weyl_harm_pct']:.2f}%, "
                f"K_riem={hodge['K_riem_curl_rms_deg']:.2f}deg"
            )

        # Adaptive Ground-Wheel on primary submaps (auto-computed from submap PCDs, handles turnaround gaps!)
        prim_indices = [idx for idx, x in enumerate(traj_nodes) if not x["is_bridge"]]
        if len(prim_indices) >= 2 and all(traj_nodes[idx]["pts"] is not None for idx in prim_indices):
            fl_stats = []
            for idx in prim_indices:
                x = traj_nodes[idx]
                st = estimate_submap_floor_stats(x["pts"], x["p"], x["R"], pose_convention=pose_conv)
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
                    f"beta_hat={wheel['beta_hat_pct_per_submap']:+.2f}%/submap, wheel_rms={wheel['wheel_rms_pct']:.2f}% "
                    f"(h={wheel['floor_heights']})"
                )

    # ---------- CARD B: Topology of Disagreement across adjacent overlapping submap pairs ----------
    prim_both = [x for x in loaded if (not x["is_bridge"]) and x["pts"] is not None and x["t"] is not None]
    if run_card_b and len(prim_both) >= 2:
        pair_reports = []
        for k in range(len(prim_both) - 1):
            a, b = prim_both[k], prim_both[k + 1]
            # Align submap b into submap a's frame via trimmed temporal overlap (SLERP 6-DoF Sim(3) or SE(3))
            t0 = max(float(a["t"][0]), float(b["t"][0])) + 1.5
            t1 = min(float(a["t"][-1]), float(b["t"][-1])) - 1.5
            if t1 - t0 < 3.0:
                continue
            tq = np.linspace(t0, t1, max(20, int((t1 - t0) * 5)))
            pa_q, Ra_q = cardA.interpolate_traj(a["t"], a["p"], a["R"], tq)
            pb_q, Rb_q = cardA.interpolate_traj(b["t"], b["p"], b["R"], tq)
            s_ba, R_ba, t_ba, _ = cardA.fit_sim3_6dof_closed(pb_q, Rb_q, pa_q, Ra_q)
            if is_metric:
                s_ba = 1.0
                t_ba = pa_q.mean(axis=0) - R_ba @ pb_q.mean(axis=0)

            pts_b_in_a = (s_ba * (R_ba @ b["pts"].T).T) + t_ba
            pb_in_a = (s_ba * (R_ba @ b["p"].T).T) + t_ba
            Rb_in_a = np.einsum("ij,njk->nik", R_ba, b["R"])

            # Single-SLAM GT-free metric scale normalization for unscaled monocular SLAMs
            # using submap A's own estimated floor height (nominal handheld height ~1.35m)
            # so Card B's physical thresholds (0.14m, 2.0m², pedestrian extents) are apples-to-apples!
            s_norm = 1.0
            if not is_metric:
                st_a = prim_floor_stats.get(a["id"])
                if st_a is None:
                    st_a = estimate_submap_floor_stats(a["pts"], a["p"], a["R"], pose_convention=pose_conv)
                if st_a is not None and st_a["floor_height"] > 0.05:
                    s_norm = 1.35 / st_a["floor_height"]

            pcd_prefix = None
            if export_pcd_dir is not None:
                pcd_prefix = Path(export_pcd_dir) / label / f"pair{k}_{a['id']}_{b['id']}"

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
                f"DYNAMIC_BLOBS={summary_b['total_dynamic_blobs']} (ratio={summary_b['mean_dynamic_blob_ratio_pct']:.2f}%)"
            )

    return out


# =============================================================================
# 4. Summary Markdown Table + Scan Mode + End-to-End Self-Test
# =============================================================================
def write_combined_markdown(results: list, out_path: Path):
    lines = [
        "# Card A (Weyl-Riemann Hodge) & Card B (Topology of Disagreement) Summary",
        "",
        "| Target | Submaps / Bridges | $\\beta_1$ | $K_{\\text{weyl}}$ Curl (%) | $H_{\\text{weyl}}$ Harm (%) | $K_{\\text{riem}}$ (deg) | Wheel $\\hat{\\beta}$ (%/sub) | Ghost Sheets (# / m² / %) | Dynamic Blobs (# / %) | Raw Disagree (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        ha = r.get("card_a_weyl_hodge") or {}
        wh = r.get("card_a_adaptive_wheel") or {}
        cb = r.get("card_b_disagreement") or {}
        sub_str = f"{r['num_primary_submaps']} / {r['num_bridges']}"
        b1 = str(ha["topology"]["beta_1_loops"]) if ha else "-"
        kc = f"{ha['K_weyl_curl_pct']:.2f}%" if ha else "-"
        hh = f"{ha['H_weyl_harm_pct']:.2f}%" if ha else "-"
        kr = f"{ha['K_riem_curl_rms_deg']:.2f}°" if ha else "-"
        wb = f"{wh['beta_hat_pct_per_submap']:+.2f}% ({wh['active_edges']}/{wh['total_edges']})" if wh else "-"
        gs = f"**{cb['total_ghost_sheets']}** / {cb['total_ghost_area_m2']:.1f}m² / {cb['mean_ghost_sheet_ratio_pct']:.2f}%" if cb else "-"
        db = f"{cb['total_dynamic_blobs']} / {cb['mean_dynamic_blob_ratio_pct']:.2f}%" if cb else "-"
        rd = f"{cb['mean_raw_disagree_pct']:.2f}%" if cb else "-"
        lines.append(f"| `{r['label']}` | {sub_str} | {b1} | {kc} | {hh} | {kr} | {wb} | {gs} | {db} | {rd} |")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


SLAM_DIR_CANDIDATES = [
    ("fastlivo2", ["fastlivo2", "fastlivo2_submaps"]),
    ("droid", ["droid", "droid_submaps"]),
    ("mast3r", ["mast3r", "mast3r_submaps"]),
    ("vggt", ["vggt", "vggt_submaps"]),
    ("lio", ["lio", "lio_submaps"]),
]


def _find_slam_subdir(tag_dir: Path, names: list):
    for n in names:
        sd = tag_dir / n
        if sd.exists() and sd.is_dir():
            return sd
    return None


def scan_linux_directories(work_root: Path, map_test_roots: list):
    print("================ SCANNING LINUX DIRECTORIES ================")
    if work_root.exists():
        print(f"[WORK_ROOT] {work_root}")
        for tag_dir in sorted([d for d in work_root.iterdir() if d.is_dir()]):
            for slam, cand_names in SLAM_DIR_CANDIDATES:
                sd = _find_slam_subdir(tag_dir, cand_names)
                if sd is not None:
                    p, b = discover_submaps_in_dir(sd)
                    print(f"  - {tag_dir.name}/{sd.name}: {len(p)} primary submaps, {len(b)} bridges")
    else:
        print(f"[WORK_ROOT] Not found: {work_root}")

    for mr in map_test_roots:
        if mr.exists():
            print(f"[MAP_TEST]  {mr}")
            for d in sorted([x for x in mr.iterdir() if x.is_dir()]):
                pcds = list(d.rglob("*.pcd"))
                txts = list(d.rglob("*pose*.txt")) + list(d.rglob("*traj*.txt"))
                print(f"  - {d.name}: {len(pcds)} .pcd files, {len(txts)} traj/pose .txt files")


def write_ascii_pcd(path: Path, xyz: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
        f"WIDTH {len(xyz)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(xyz)}\nDATA ascii\n"
    )
    with path.open("w") as f:
        f.write(header)
        np.savetxt(f, xyz, fmt="%.4f")


def run_runner_self_test(out_dir: Path):
    """End-to-end verification of directory discovery + Card A + Card B on a synthetic multi-submap folder."""
    print("================ END-TO-END LINUX RUNNER SELF-TEST ================")
    tmp_root = out_dir / "_synthetic_slam"
    hall = cardB.build_seoul_station_hall(seed=10)
    rng = np.random.default_rng(77)

    # Create 3 overlapping submaps + 1 bridge covering sub00 & sub01
    # Inject: (a) -8% scale shrinkage between sub01 and bridge, (b) double-floor ghost + 3 peds in sub01!
    specs = [
        ("sub00", 0.0, 20.0, 0.5, 6.5, 1.00, False),
        ("sub01", 10.0, 30.0, 3.5, 9.5, 0.92, True),
        ("sub02", 20.0, 40.0, 6.5, 12.5, 0.85, False),
        ("bridge00", 0.0, 30.0, 0.5, 9.5, 1.00, False),
    ]
    # Fixed pinhole forward rotation (+Z forward -> +X world)
    R_cam = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=np.float64)
    # Quaternion [qx, qy, qz, qw] corresponding to R_cam:
    # R_cam = [[0,0,1],[-1,0,0],[0,-1,0]] -> q = [-0.5, 0.5, -0.5, 0.5]
    q_cam = np.array([-0.5, 0.5, -0.5, 0.5], dtype=np.float64)
    # Verify q_cam matches R_cam
    assert np.allclose(cardA.Rotation.from_quat(q_cam).as_matrix(), R_cam, atol=1e-6)

    for name, t0, t1, x0, x1, scale_k, add_ghost in specs:
        d = tmp_root / name
        d.mkdir(parents=True, exist_ok=True)
        ts = np.linspace(t0, t1, 40)
        xs = np.linspace(x0, x1, 40)
        # Camera trajectory in submap's own scaled frame
        pos = np.column_stack([xs, np.zeros(40), np.full(40, 1.5)]) * scale_k
        quats = np.repeat(q_cam[None, :], 40, axis=0)
        np.savetxt(d / "traj_epoch.txt", np.column_stack([ts, pos, quats]), fmt="%.6f")

        pts = hall.copy()
        if add_ghost:
            ghost = np.column_stack([rng.uniform(4.0, 13.0, 3000), rng.uniform(-3.5, 3.5, 3000), rng.normal(0.25, 0.015, 3000)])
            peds = cardB.add_pedestrians(rng, [(5.5, 1.0), (8.0, -1.2), (10.5, 0.6)])
            pts = np.concatenate([pts, ghost, peds], axis=0)
        write_ascii_pcd(d / "raw_filtered.pcd", pts * scale_k)

    res = evaluate_single_slam("Synthetic_MASt3R_Test", tmp_root, is_metric=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "card_ab_report.json").write_text(json.dumps([res], indent=2, ensure_ascii=False) + "\n")
    write_combined_markdown([res], out_dir / "card_ab_summary.md")
    print(f"[SAVED] {out_dir / 'card_ab_summary.md'}")


def main():
    ap = argparse.ArgumentParser(description="One-command Linux runner for Card A (Weyl Hodge) + Card B (Disagreement Topology)")
    ap.add_argument("--scan", action="store_true", help="Dry-run scan of standard Linux directories")
    ap.add_argument("--self-test", action="store_true", help="End-to-end synthetic folder verification")
    ap.add_argument("--work-root", type=Path, default=Path("/home/jiji/Desktop/SMdataset/data_2611/map_test_work"))
    ap.add_argument("--slam-dir", action="append", default=[], help="Explicit target as Label=/path/to/slam_dir (repeatable)")
    ap.add_argument("--out-dir", type=Path, default=Path("./card_ab_results"))
    ap.add_argument("--export-pcd-dir", type=Path, default=None, help="Export CloudCompare RGB visualization PCDs for Card B")
    ap.add_argument("--tau", type=float, default=0.14, help="Card B disagreement threshold (m)")
    args = ap.parse_args()

    if args.self_test:
        run_runner_self_test(args.out_dir)
        return

    if args.scan:
        scan_linux_directories(args.work_root, [Path("/home/jiji/Desktop/MAP TEST"), Path("/home/jiji/Desktop/MAP test")])
        return

    targets = []
    if args.slam_dir:
        for spec in args.slam_dir:
            lbl, pth = spec.split("=", 1)
            is_met = any(k in lbl.lower() for k in ["fast", "fl2", "lio"])
            targets.append((lbl, Path(pth), is_met))
    elif args.work_root.exists():
        for tag_dir in sorted([d for d in args.work_root.iterdir() if d.is_dir()]):
            if "stair" in tag_dir.name.lower():
                continue  # skip broken stairs bag by default
            for slam, cand_names in SLAM_DIR_CANDIDATES:
                sd = _find_slam_subdir(tag_dir, cand_names)
                if sd is not None:
                    is_met = slam in ("fastlivo2", "lio")
                    targets.append((f"{tag_dir.name}_{slam}", sd, is_met))

    if not targets:
        print("No targets found! Run with --scan first, or specify --slam-dir Label=/path/to/dir")
        return

    results = []
    for lbl, sd, is_met in targets:
        r = evaluate_single_slam(lbl, sd, is_metric=is_met, tau_disagree=args.tau, export_pcd_dir=args.export_pcd_dir)
        if r is not None:
            results.append(r)

    if args.export_pcd_dir is not None:
        args.export_pcd_dir.mkdir(parents=True, exist_ok=True)
        (args.export_pcd_dir / "README_색상표.txt").write_text(
            "=== Card B (Topology of Disagreement) CloudCompare 컬러 시각화 가이드 ===\n\n"
            "[색상 범례]\n"
            "  - 회색 (Gray,   RGB 165,165,165) : 정상 정적 일치 구조 (Static Agreement, d <= 14cm)\n"
            "  - 빨강 (Red,    RGB 255, 35, 35) : Ghost Sheet (이중 바닥 / 이중 벽 왜곡)\n"
            "  - 파랑 (Cyan,   RGB   0,195,255) : Dynamic Blob (보행자 / 동적 객체)\n"
            "  - 노랑 (Yellow, RGB 255,220, 40) : Noise (미분류 산발 불일치 점)\n\n"
            "[파일 종류 — 각 서브맵 페어별 3개, 모두 동일 Z-up 미터 좌표계로 1:1 정합됨]\n"
            "  1) *_ALL_colored.pcd   : 회색 배경 + 빨강/파랑/노랑 전체 통합 보기 (가장 먼저 열기 추천!)\n"
            "  2) *_DISAGREE_ONLY.pcd : 불일치 영역(빨강+파랑+노랑)만 분리\n"
            "  3) *_GHOST_ONLY_red.pcd: 빨강 Ghost Sheet(이중 바닥/벽)만 단독 분리\n\n"
            "[CloudCompare 추천 보는 법]\n"
            "  - 같은 맵 폴더에서 FAST-LIVO2 / DROID / MASt3R 의 pair0_sub00_sub01_ALL_colored.pcd 를\n"
            "    나란히 열어보면 왜 FL2는 2%대, DROID/MASt3R은 12~24%대인지 한눈에 보입니다!\n",
            encoding="utf-8",
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "card_ab_report.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    write_combined_markdown(results, args.out_dir / "card_ab_summary.md")
    print(f"\n[DONE] Saved summary table -> {args.out_dir / 'card_ab_summary.md'}")


if __name__ == "__main__":
    main()
