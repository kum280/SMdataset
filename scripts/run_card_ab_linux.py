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
# 2. Automatic RANSAC Floor Estimator for Adaptive Ground-Wheel (Card A)
# =============================================================================
def estimate_submap_floor_stats(pcd_pts: np.ndarray, cam_pos: np.ndarray, seed: int = 42):
    """Estimate dominant floor plane (normal, height h_k from camera to floor, inlier ratio)
    directly from a submap's 3D point cloud + camera positions.
    """
    pts = cardB.voxel_downsample(pcd_pts, 0.08)
    if len(pts) < 100 or len(cam_pos) < 3:
        return None
    # Subsample for fast RANSAC
    rng = np.random.default_rng(seed)
    sub = pts[rng.choice(len(pts), min(len(pts), 15000), replace=False)]

    # Candidate floor points: lowest 25% along local Z (or below camera median Z)
    cam_z_med = float(np.median(cam_pos[:, 2]))
    z_span = max(float(np.percentile(sub[:, 2], 95) - np.percentile(sub[:, 2], 5)), 0.3)
    tol = max(0.04, 0.025 * z_span)
    cand = sub[sub[:, 2] < cam_z_med]
    if len(cand) < 80:
        cand = sub[sub[:, 2] < np.percentile(sub[:, 2], 35)]
    if len(cand) < 50:
        return None

    best_cnt = 0
    best_n = np.array([0.0, 0.0, 1.0])
    best_d = 0.0
    for _ in range(300):
        idx = rng.choice(len(cand), 3, replace=False)
        p0, p1, p2 = cand[idx]
        n = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(n)
        if norm < 1e-6:
            continue
        n /= norm
        # Orient normal toward camera center
        if float(np.dot(n, cam_pos.mean(axis=0) - p0)) < 0:
            n = -n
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
    if float(np.dot(n, cam_pos.mean(axis=0) - mu)) < 0:
        n = -n
    heights = (cam_pos - mu) @ n
    h_med = float(np.median(heights))
    if h_med <= 0.05:
        return None
    inlier_ratio = float(len(inliers) / max(len(cand), 1))
    return {
        "floor_height": h_med,
        "floor_normal": n.tolist(),
        "floor_inlier": inlier_ratio,
    }


# =============================================================================
# 3. Run Card A + Card B on One SLAM Folder
# =============================================================================
def evaluate_single_slam(label: str, slam_dir: Path, is_metric: bool = False,
                         tau_disagree: float = 0.14, run_card_a: bool = True, run_card_b: bool = True):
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

    out = {
        "label": label,
        "slam_dir": str(slam_dir),
        "num_primary_submaps": len(primary),
        "num_bridges": len(bridges),
        "card_a_weyl_hodge": None,
        "card_a_adaptive_wheel": None,
        "card_b_disagreement": None,
    }

    # ---------- CARD A: Weyl-Riemann 3-Component Hodge + Adaptive Wheel ----------
    traj_nodes = [x for x in loaded if x["t"] is not None]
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
                f"  [CARD A Hodge] V={hodge['topology']['V']}, E={hodge['topology']['E']}, F={hodge['topology']['F_triangles']}, "
                f"beta1={hodge['topology']['beta_1_loops']} | "
                f"K_weyl(Curl)={hodge['K_weyl_curl_pct']:.2f}%, H_weyl(Harm)={hodge['H_weyl_harm_pct']:.2f}%, "
                f"K_riem={hodge['K_riem_curl_rms_deg']:.2f}deg"
            )

        # Adaptive Ground-Wheel on primary submaps (auto-computed from submap PCDs!)
        prim_nodes = [x for x in traj_nodes if not x["is_bridge"]]
        if len(prim_nodes) >= 2 and all(x["pts"] is not None for x in prim_nodes):
            fl_stats = [estimate_submap_floor_stats(x["pts"], x["p"]) for x in prim_nodes]
            consec_ok = all(s is not None for s in fl_stats) and all((k, k + 1) in edge_info for k in range(len(prim_nodes) - 1))
            if consec_ok:
                consec_om = [edge_info[(k, k + 1)]["omega_ij"] for k in range(len(prim_nodes) - 1)]
                wheel = cardA.adaptive_ground_wheel_beta(
                    consec_om,
                    [s["floor_height"] for s in fl_stats],
                    [s["floor_normal"] for s in fl_stats],
                    [s["floor_inlier"] for s in fl_stats],
                )
                out["card_a_adaptive_wheel"] = wheel
                print(
                    f"  [CARD A Wheel] active={wheel['active_edges']}/{wheel['total_edges']}, "
                    f"beta_hat={wheel['beta_hat_pct_per_submap']:+.2f}%/submap, wheel_rms={wheel['wheel_rms_pct']:.2f}%"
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

            # Scale-normalize threshold if unscaled monocular (use camera height ~ 1.4m heuristic if needed)
            tau_eff = tau_disagree
            rep = cardB.evaluate_topology_of_disagreement(
                a["pts"], a["p"], a["R"],
                pts_b_in_a, pb_in_a, Rb_in_a,
                tau_disagree=tau_eff,
            )
            rep["pair"] = f"{a['id']}<->{b['id']}"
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


def scan_linux_directories(work_root: Path, map_test_roots: list):
    print("================ SCANNING LINUX DIRECTORIES ================")
    if work_root.exists():
        print(f"[WORK_ROOT] {work_root}")
        for tag_dir in sorted([d for d in work_root.iterdir() if d.is_dir()]):
            for slam in ["fastlivo2", "droid", "mast3r", "vggt", "lio"]:
                sd = tag_dir / slam
                if sd.exists():
                    p, b = discover_submaps_in_dir(sd)
                    print(f"  - {tag_dir.name}/{slam}: {len(p)} primary submaps, {len(b)} bridges")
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
            for slam in ["fastlivo2", "droid", "mast3r", "vggt", "lio"]:
                sd = tag_dir / slam
                if sd.exists():
                    is_met = slam in ("fastlivo2", "lio")
                    targets.append((f"{tag_dir.name}_{slam}", sd, is_met))

    if not targets:
        print("No targets found! Run with --scan first, or specify --slam-dir Label=/path/to/dir")
        return

    results = []
    for lbl, sd, is_met in targets:
        r = evaluate_single_slam(lbl, sd, is_metric=is_met, tau_disagree=args.tau)
        if r is not None:
            results.append(r)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "card_ab_report.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    write_combined_markdown(results, args.out_dir / "card_ab_summary.md")
    print(f"\n[DONE] Saved summary table -> {args.out_dir / 'card_ab_summary.md'}")


if __name__ == "__main__":
    main()
