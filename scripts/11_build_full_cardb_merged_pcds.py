#!/usr/bin/env python3
"""11_build_full_cardb_merged_pcds.py
Stitch all per-pair Card B colored visualization PCDs + full submap point clouds
into ONE complete Z-up metric merged PCD per SLAM run for effortless CloudCompare inspection!

Outputs in <pcd_visual_dir>/00_전체합본_FULL/:
  - <label>_FULL_cardB_colored.pcd   (Full corridor gray + Red Ghost Sheets + Cyan Blobs + Yellow Noise)
  - <label>_FULL_GHOST_ONLY_red.pcd  (Exact 1:1 aligned Red Ghost Sheets across the entire map)
"""
import importlib.util
import json
from pathlib import Path
import numpy as np
try:
    from scipy.spatial import cKDTree
except ImportError:
    cKDTree = None

_HERE = Path(__file__).resolve().parent


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, _HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cardA = _load("cardA", "09_weyl_hodge_scale_eval.py")
cardB = _load("cardB", "10_topology_of_disagreement.py")
runner = _load("runner", "run_card_ab_linux.py")


def read_rgb_pcd(path: Path):
    """Read binary XYZRGB PCD (packed float32 rgb) -> (xyz float64, rgb uint8)."""
    with path.open("rb") as f:
        lines = []
        while True:
            line = f.readline()
            if not line:
                raise RuntimeError(f"Bad PCD: {path}")
            lines.append(line)
            if line.startswith(b"DATA"):
                break
        offset = f.tell()
    points = int(next(x for x in lines if x.startswith(b"POINTS")).decode().split()[1])
    with path.open("rb") as f:
        f.seek(offset)
        rec = np.fromfile(f, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<f4")], count=points)
    xyz = np.column_stack([rec["x"], rec["y"], rec["z"]]).astype(np.float64)
    u32 = rec["rgb"].view(np.uint32)
    r = ((u32 >> 16) & 255).astype(np.uint8)
    g = ((u32 >> 8) & 255).astype(np.uint8)
    b = (u32 & 255).astype(np.uint8)
    rgb = np.column_stack([r, g, b])
    ok = np.isfinite(xyz).all(axis=1)
    return xyz[ok], rgb[ok]


def fit_pair_transform(src_t, src_p, src_R, dst_t, dst_p, dst_R, is_metric: bool, trim: float = 1.0):
    t0 = max(float(src_t[0]), float(dst_t[0])) + trim
    t1 = min(float(src_t[-1]), float(dst_t[-1])) - trim
    if t1 - t0 < 2.0:
        return None
    tq = np.linspace(t0, t1, max(20, int((t1 - t0) * 5)))
    ps, Rs = cardA.interpolate_traj(src_t, src_p, src_R, tq)
    pd, Rd = cardA.interpolate_traj(dst_t, dst_p, dst_R, tq)
    s, R, t, _ = cardA.fit_sim3_6dof_closed(ps, Rs, pd, Rd)
    if is_metric:
        s = 1.0
        t = pd.mean(axis=0) - R @ ps.mean(axis=0)
    return s, R, t


def compose(s1, R1, t1, s2, R2, t2):
    """Apply T2 then T1: s1*(R1*(s2*R2*x + t2)) + t1."""
    return s1 * s2, R1 @ R2, s1 * (R1 @ t2) + t1


def invert_sim3(s, R, t):
    si = 1.0 / s
    Ri = R.T
    ti = -si * (Ri @ t)
    return si, Ri, ti


def build_global_chain(label: str, slam_dir: Path, prim: list, is_metric: bool):
    """Compute global (S_k, R_k, t_k) mapping each primary submap k into submap 0's raw frame."""
    trajs = [runner.load_tum_traj(e["traj"]) for e in prim]

    # Special clean reference trajectory for ch_5th_fastlivo2 (which has a 3s U-turn gap between sub01 and sub02)
    ref_traj_path = Path("/home/jiji/Desktop/MAP test/ch_5th/FASTLIVO2/ch_5th_FASTLIVO2_merged_traj.txt")
    if label == "ch_5th_fastlivo2" and ref_traj_path.exists():
        rt, rp, rR = runner.load_tum_traj(ref_traj_path)
        T_ref = [fit_pair_transform(*tr, rt, rp, rR, is_metric=True, trim=0.5) for tr in trajs]
        if all(x is not None for x in T_ref):
            # Re-express into sub00's frame so everything is consistent
            inv0 = invert_sim3(*T_ref[0])
            return [compose(*inv0, *tk) for tk in T_ref], trajs

    # Default chaining with optional bridge via untrimmed sub02/sub03 (for Eohakdang_roof *_clean gap!)
    globals_T = [(1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))]
    for k in range(len(prim) - 1):
        step = fit_pair_transform(*trajs[k + 1], *trajs[k], is_metric=is_metric, trim=1.5)
        if step is None:
            # Try bridging via untrimmed sibling folders (e.g. sub02_clean -> sub02 -> sub03 -> sub03_clean)
            id_a = prim[k]["id"].replace("_clean", "")
            id_b = prim[k + 1]["id"].replace("_clean", "")
            da, db = slam_dir / id_a, slam_dir / id_b
            ta_f = runner.find_first(da, runner.TRAJ_CANDIDATES, "*pose*.txt") if da.exists() else None
            tb_f = runner.find_first(db, runner.TRAJ_CANDIDATES, "*pose*.txt") if db.exists() else None
            if ta_f and tb_f:
                tr_a_raw = runner.load_tum_traj(ta_f)
                tr_b_raw = runner.load_tum_traj(tb_f)
                # Chain: sub_{k+1}_clean -> sub_{k+1}_raw -> sub_k_raw -> sub_k_clean
                t3 = fit_pair_transform(*trajs[k + 1], *tr_b_raw, is_metric=is_metric, trim=0.5)
                t2 = fit_pair_transform(*tr_b_raw, *tr_a_raw, is_metric=is_metric, trim=0.5)
                t1 = fit_pair_transform(*tr_a_raw, *trajs[k], is_metric=is_metric, trim=0.5)
                if t1 and t2 and t3:
                    step = compose(*t1, *compose(*t2, *t3))
        if step is None:
            print(f"  [WARN] {label}: could not bridge {prim[k]['id']} -> {prim[k+1]['id']}, using identity fallback")
            step = (1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))
        globals_T.append(compose(*globals_T[-1], *step))
    return globals_T, trajs


def voxel_dedup_priority(xyz: np.ndarray, rgb: np.ndarray, voxel_size: float = 0.07):
    """Deduplicate colored points keeping highest visual priority:
    Red Ghost (3) > Cyan Blob (2) > Yellow Noise (1) > Gray Static (0).
    """
    if len(xyz) == 0:
        return xyz, rgb
    prio = np.zeros(len(xyz), dtype=np.int32)
    is_red = (rgb[:, 0] > 200) & (rgb[:, 1] < 80)
    is_cyan = (rgb[:, 2] > 200) & (rgb[:, 0] < 80)
    is_yel = (rgb[:, 0] > 200) & (rgb[:, 1] > 180) & (rgb[:, 2] < 100)
    prio[is_yel] = 1
    prio[is_cyan] = 2
    prio[is_red] = 3

    # Sort descending by priority so np.unique keeps highest-priority point per voxel!
    order = np.argsort(-prio, kind="stable")
    xyz_s = xyz[order]
    rgb_s = rgb[order]
    keys = np.floor(xyz_s / voxel_size).astype(np.int64)
    mins = keys.min(axis=0)
    sh = keys - mins
    dims = sh.max(axis=0) + 1
    if int(dims[0]) * int(dims[1]) * int(dims[2]) < 2**62:
        flat = (sh[:, 0] * dims[1] + sh[:, 1]) * dims[2] + sh[:, 2]
        _, idx = np.unique(flat, return_index=True)
    else:
        _, idx = np.unique(keys, axis=0, return_index=True)
    return xyz_s[idx], rgb_s[idx]


def main():
    report_path = Path("/home/jiji/Desktop/MAP test/card_ab_results/card_ab_report.json")
    vis_root = Path("/home/jiji/Desktop/MAP test/card_ab_results/pcd_visual")
    out_full = vis_root / "00_전체합본_FULL"
    out_full.mkdir(parents=True, exist_ok=True)

    reports = json.loads(report_path.read_text(encoding="utf-8"))
    for rep in reports:
        label = rep["label"]
        slam_dir = Path(rep["slam_dir"])
        pose_conv = rep.get("pose_convention", "pinhole")
        is_metric = any(k in label.lower() for k in ["fast", "fl2", "lio"])

        prim, _ = runner.discover_submaps_in_dir(slam_dir)
        prim = [e for e in prim if e["pcd"] is not None and e["traj"] is not None]
        if len(prim) < 2:
            continue

        print(f"=== Stitching FULL merged Card B PCD: {label} ({len(prim)} submaps) ===")
        globals_T, trajs = build_global_chain(label, slam_dir, prim, is_metric=is_metric)

        # Pair metric_scale_norm lookup from report
        pair_meta = {}
        for p_rep in (rep.get("card_b_disagreement") or {}).get("pairs", []):
            pair_meta[p_rep["pair"]] = p_rep.get("metric_scale_norm", 1.0)

        # Global metric normalization (anchor to sub00's scale_norm)
        s0_norm = pair_meta.get(f"{prim[0]['id']}<->{prim[1]['id']}", 1.0)
        R_zup0 = cardB._rotation_to_zup(trajs[0][2], pose_conv)

        # 1) Merge all full submap point clouds into global Z-up metric frame (Soft Gray background)
        bg_chunks = []
        for k, e in enumerate(prim):
            S_k, R_k, t_k = globals_T[k]
            # Adaptive pre-downsample in submap's local units (~7cm metric)
            vox_loc = 0.07 / max(S_k * s0_norm, 1e-4)
            pts_k = cardB.voxel_downsample(cardB.read_pcd(e["pcd"]), vox_loc)
            pts_in0 = (S_k * (R_k @ pts_k.T).T) + t_k
            pts_glob = (R_zup0 @ (s0_norm * pts_in0).T).T
            bg_chunks.append(pts_glob)
        bg_all = cardB.voxel_downsample(np.concatenate(bg_chunks, axis=0), 0.07)

        # 2) Transform every saved pair's DISAGREE_ONLY and GHOST_ONLY_red into exact same global frame
        dis_xyz_list, dis_rgb_list = [], []
        gh_xyz_list, gh_rgb_list = [], []
        slam_vis_dir = vis_root / label
        for k in range(len(prim) - 1):
            a_id, b_id = prim[k]["id"], prim[k + 1]["id"]
            p_dis = slam_vis_dir / f"pair{k}_{a_id}_{b_id}_DISAGREE_ONLY.pcd"
            p_gh = slam_vis_dir / f"pair{k}_{a_id}_{b_id}_GHOST_ONLY_red.pcd"
            s_norm_k = pair_meta.get(f"{a_id}<->{b_id}", 1.0)
            R_zup_k = cardB._rotation_to_zup(trajs[k][2], pose_conv)
            S_k, R_k, t_k = globals_T[k]

            def to_global(q_pts):
                # Undo pair k's local Z-up & metric norm -> raw submap k -> global sub00 -> global Z-up metric
                p_raw = (R_zup_k.T @ q_pts.T).T / max(s_norm_k, 1e-6)
                p_in0 = (S_k * (R_k @ p_raw.T).T) + t_k
                return (R_zup0 @ (s0_norm * p_in0).T).T

            if p_dis.exists():
                q_xyz, q_rgb = read_rgb_pcd(p_dis)
                if len(q_xyz) > 0:
                    dis_xyz_list.append(to_global(q_xyz))
                    dis_rgb_list.append(q_rgb)
            if p_gh.exists():
                q_xyz, q_rgb = read_rgb_pcd(p_gh)
                if len(q_xyz) > 0:
                    gh_xyz_list.append(to_global(q_xyz))
                    gh_rgb_list.append(q_rgb)

        dis_xyz = np.concatenate(dis_xyz_list, axis=0) if dis_xyz_list else np.zeros((0, 3))
        dis_rgb = np.concatenate(dis_rgb_list, axis=0) if dis_rgb_list else np.zeros((0, 3), dtype=np.uint8)
        gh_xyz = np.concatenate(gh_xyz_list, axis=0) if gh_xyz_list else np.zeros((0, 3))
        gh_rgb = np.concatenate(gh_rgb_list, axis=0) if gh_rgb_list else np.zeros((0, 3), dtype=np.uint8)

        # Deduplicate disagreement points with priority Red > Cyan > Yellow
        if len(dis_xyz) > 0:
            dis_xyz, dis_rgb = voxel_dedup_priority(dis_xyz, dis_rgb, voxel_size=0.07)
            # Clear gray background points within 6cm of colored disagreement so colors shine cleanly
            d_bg, _ = cKDTree(dis_xyz).query(bg_all, workers=-1)
            bg_clean = bg_all[d_bg > 0.06]
        else:
            bg_clean = bg_all

        bg_rgb = np.repeat(np.array([[160, 160, 160]], dtype=np.uint8), len(bg_clean), axis=0)
        full_xyz = np.concatenate([bg_clean, dis_xyz], axis=0) if len(dis_xyz) > 0 else bg_clean
        full_rgb = np.concatenate([bg_rgb, dis_rgb], axis=0) if len(dis_xyz) > 0 else bg_rgb

        out_all = out_full / f"{label}_FULL_cardB_colored.pcd"
        cardB.write_rgb_pcd(out_all, full_xyz, full_rgb)
        out_gh = out_full / f"{label}_FULL_GHOST_ONLY_red.pcd"
        if len(gh_xyz) > 0:
            gh_xyz, gh_rgb = voxel_dedup_priority(gh_xyz, gh_rgb, voxel_size=0.07)
            cardB.write_rgb_pcd(out_gh, gh_xyz, gh_rgb)
        print(f"  [SAVED] {out_all.name} ({len(full_xyz):,} pts, ghost={len(gh_xyz):,} pts)")

    (out_full / "README_전체합본_보는법.txt").write_text(
        "=== Card B 전체 합본(FULL MERGED) CloudCompare 시각화 ===\n\n"
        "각 맵의 sub00 ~ 마지막 서브맵까지 하나로 전부 이어붙인 전체 맵 위에\n"
        "Card B가 판별한 불일치 영역을 색상으로 입힌 파일입니다!\n\n"
        "[색상표]\n"
        "  - 회색 (Gray)   : 전체 합본 복도/건물 정적 구조\n"
        "  - 빨강 (Red)    : Ghost Sheet (이중 바닥 / 이중 벽 왜곡)\n"
        "  - 파랑 (Cyan)   : Dynamic Blob (동적 객체 / 보행자)\n"
        "  - 노랑 (Yellow) : Noise (산발 불일치 점)\n\n"
        "[추천 비교]\n"
        "  1) 루프 전체: Eohakdang_roof_fastlivo2_FULL_cardB_colored.pcd\n"
        "            vs Eohakdang_roof_droid_FULL_cardB_colored.pcd\n"
        "            vs Eohakdang_roof_mast3r_FULL_cardB_colored.pcd\n"
        "  2) 1116 전체: Eohakdang1116_{fastlivo2, droid, mast3r}_FULL_cardB_colored.pcd\n"
        "  3) ch_5th 전체: ch_5th_{fastlivo2, droid, mast3r}_FULL_cardB_colored.pcd\n",
        encoding="utf-8",
    )
    print(f"\n[DONE] All FULL merged Card B PCDs saved to: {out_full}")


if __name__ == "__main__":
    main()
