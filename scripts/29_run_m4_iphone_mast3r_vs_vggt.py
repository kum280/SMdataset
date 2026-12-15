#!/usr/bin/env python3
"""29_run_m4_iphone_mast3r_vs_vggt.py
Zero-GT, Zero-Calibration WeylTopo M4 Diagnosis on a Regular iPhone Video (IMG_6682.MOV, 56.7s)!

Runs:
  1. M4 Raw-Measurement Topological Anchor slicing -> 5 overlapping submaps (automatically avoids
     the blank white wall corner at 34.0s!)
  2. MASt3R-SLAM (uncalibrated mode: eval_no_calib.yaml, solve_GN_rays) on all 5 M4 submaps
  3. VGGT-SLAM 2.0 (natively uncalibrated SL(4)) on all 5 M4 submaps
  4. WeylTopo Card A (Hodge Curl, K_riem, Sim3Defect) + Card B (Ghost Sheet %, FiltAUC %) evaluation
  5. Exports 2 compact CloudCompare Z-up Card B RGB PCDs + high-res side-by-side comparison PNG!
"""
import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
SRC_FRAMES = Path("/home/jiji/.gemini/antigravity/brain/8b8e7548-bcfd-4009-af34-30c5e0d7e6f6/scratch/iphone_test/frames_10fps")
WORK_ROOT = Path("/home/jiji/.gemini/antigravity/brain/8b8e7548-bcfd-4009-af34-30c5e0d7e6f6/scratch/iphone_m4_work")
SEQ_NAME = "iphone_img6682"
OUT_PCD_DIR = Path("/home/jiji/Desktop/MAP test/02_M4_위상앵커_컬러맵_PCD/iPhone")
OUT_RES_DIR = Path("/home/jiji/SMdataset/results/phase4_iphone_sidequest")

MAST3R_PY = "/home/jiji/miniconda3/envs/mast3r-slam/bin/python"
VGGT_PY = "/home/jiji/miniconda3/envs/vggt-slam/bin/python"
VGGT_REPO = "/home/jiji/VGGT-SLAM"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def prepare_iphone_m4_plan():
    m23 = _load("m23", SCRIPTS_DIR / "23_run_full_m4_topo_anchor_44runs.py")
    rgb_paths = sorted([str(p) for p in SRC_FRAMES.glob("*.png")])
    epochs = np.arange(len(rgb_paths), dtype=np.float64) * 0.1  # 10 fps

    topo = m23.compute_raw_measurement_topology(rgb_paths, epochs, sample_hz=5.0)
    sl = m23.slice_m4_topo_good_cover(
        epochs, topo, min_dur_sec=18.0, max_dur_sec=60.0, min_frames=40, min_submaps=4, max_submaps=6
    )
    wins = sl["windows"]
    durs = [round(float(epochs[b - 1] - epochs[a]), 1) for a, b in wins]
    seq_dir = WORK_ROOT / SEQ_NAME
    seq_dir.mkdir(parents=True, exist_ok=True)

    submaps = []
    for k, (a, b) in enumerate(wins):
        name = f"sub{k:02d}"
        idir = seq_dir / "_frames" / name
        if idir.exists():
            shutil.rmtree(idir)
        idir.mkdir(parents=True, exist_ok=True)
        ts_file = seq_dir / "_frames" / f"{name}_timestamps.txt"
        sub_rgb = rgb_paths[a:b]
        sub_ep = epochs[a:b]
        for idx, rp in enumerate(sub_rgb):
            os.symlink(rp, idir / f"{idx:06d}.png")
        with ts_file.open("w", encoding="utf-8") as f:
            f.write("# idx raw_idx epoch_sec\n")
            for idx, ep in enumerate(sub_ep):
                f.write(f"{idx} {idx} {float(ep):.9f}\n")
        submaps.append({
            "id": name,
            "img_dir": str(idir),
            "ts_file": str(ts_file),
            "rgb_paths": sub_rgb,
            "depth_paths": [None] * len(sub_rgb),
            "epochs": [float(x) for x in sub_ep],
            "t_start": float(sub_ep[0]),
            "t_end": float(sub_ep[-1]),
        })

    plan = {
        "seq_name": SEQ_NAME,
        "dataset": "iPhone_Uncalibrated",
        "slicing_method": "M4_RawMeasurement_Topo_Anchor",
        "width": 720,
        "height": 1280,
        "calib": None,
        "total_frames": len(rgb_paths),
        "m4_meta": {
            "n_submaps": len(wins),
            "durs": durs,
            "g_total": sl["g_total"],
            "mean_boundary_q": sl["mean_boundary_q"],
            "mean_seq_q": sl["mean_seq_q"],
            "windows": wins,
        },
        "submaps": submaps,
    }
    (seq_dir / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(f"[PLAN] {SEQ_NAME}: {len(wins)} M4 submaps, durs={durs}", flush=True)
    return plan


def run_mast3r_uncalibrated_worker():
    """Runs MASt3R-SLAM (uncalibrated mode: solve_GN_rays) cleanly across all 5 M4 submaps."""
    import lietorch
    import torch
    import torch.multiprocessing as mp

    mast3r_root = Path("/home/jiji/MASt3R-SLAM")
    os.chdir(str(mast3r_root))
    sys.path.insert(0, str(mast3r_root))

    from mast3r_slam.config import config, load_config
    from mast3r_slam.dataloader import load_dataset
    from mast3r_slam.frame import Mode, SharedKeyframes, create_frame
    from mast3r_slam.global_opt import FactorGraph
    from mast3r_slam.lietorch_utils import as_SE3
    from mast3r_slam.mast3r_utils import load_mast3r, load_retriever, mast3r_inference_mono
    from mast3r_slam.tracker import FrameTracker

    def pack_rgb(rgb_u8: np.ndarray) -> np.ndarray:
        packed = (
            (rgb_u8[:, 0].astype(np.uint32) << 16)
            | (rgb_u8[:, 1].astype(np.uint32) << 8)
            | rgb_u8[:, 2].astype(np.uint32)
        )
        return packed.view(np.float32)

    def write_pcd(path: Path, xyz: np.ndarray, rgb_u8: np.ndarray):
        xyz = np.asarray(xyz, dtype=np.float32)
        ok = np.isfinite(xyz).all(axis=1)
        xyz, rgb_u8 = xyz[ok], np.asarray(rgb_u8, dtype=np.uint8)[ok]
        n = len(xyz)
        header = (
            "# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\n"
            "FIELDS x y z rgb\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\n"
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

    def reset_retriever(retriever):
        retriever.ivf_builder = retriever.asmk.create_ivf_builder()
        retriever.kf_counter = 0
        retriever.kf_ids = []

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_grad_enabled(False)
    device = "cuda:0"
    load_config("config/eval_no_calib.yaml")
    config["use_calib"] = False
    config["dataset"]["subsample"] = 2  # 5 fps per submap (fast & exact same as full run)

    model = load_mast3r(device=device)
    retriever = load_retriever(model, device=device)

    plan = json.loads((WORK_ROOT / SEQ_NAME / "plan.json").read_text(encoding="utf-8"))
    slam_root = WORK_ROOT / SEQ_NAME / "mast3r_mono"

    with mp.Manager() as manager:
        for sm in plan["submaps"]:
            out_dir = slam_root / sm["id"]
            out_dir.mkdir(parents=True, exist_ok=True)
            traj_p = out_dir / "traj_epoch.txt"
            pcd_p = out_dir / "raw_filtered.pcd"
            if traj_p.exists() and traj_p.stat().st_size > 100 and pcd_p.exists() and pcd_p.stat().st_size > 5000:
                print(f"  [SKIP] mast3r/{sm['id']}", flush=True)
                continue

            t0 = time.time()
            dataset = load_dataset(sm["img_dir"])
            dataset.subsample(2)
            h, w = dataset.get_img_shape()[0]
            sub_epochs = np.asarray(sm["epochs"], dtype=np.float64)[::2]

            keyframes = SharedKeyframes(manager, h, w, buffer=512, device=device)
            reset_retriever(retriever)
            factor_graph = FactorGraph(model, keyframes, None, device)
            tracker = FrameTracker(model, keyframes, device)

            mode = Mode.INIT
            last_T_WC = lietorch.Sim3.Identity(1, device=device)
            frame_poses = []

            for i in range(len(dataset)):
                _, img = dataset[i]
                T_WC = lietorch.Sim3.Identity(1, device=device) if i == 0 else last_T_WC
                frame = create_frame(i, img, T_WC, img_size=dataset.img_size, device=device)

                if mode == Mode.INIT:
                    X_init, C_init = mast3r_inference_mono(model, frame)
                    frame.update_pointmap(X_init, C_init)
                    keyframes.append(frame)
                    retriever.update(frame, add_after_query=True, k=config["retrieval"]["k"], min_thresh=config["retrieval"]["min_thresh"])
                    mode = Mode.TRACKING
                    last_T_WC = lietorch.Sim3(frame.T_WC.data.clone())
                    continue

                if mode == Mode.TRACKING:
                    add_new_kf, _, try_reloc = tracker.track(frame)
                    if try_reloc:
                        mode = Mode.RELOC
                    last_T_WC = lietorch.Sim3(frame.T_WC.data.clone())
                    if add_new_kf:
                        keyframes.append(frame)
                        idx = len(keyframes) - 1
                        kf_idx = [idx - 1] if idx > 0 else []
                        r_inds = retriever.update(frame, add_after_query=True, k=config["retrieval"]["k"], min_thresh=config["retrieval"]["min_thresh"])
                        kf_idx = list(set(kf_idx + (list(r_inds) if r_inds else [])) - {idx})
                        if kf_idx:
                            factor_graph.add_factors(kf_idx, [idx] * len(kf_idx), config["local_opt"]["min_match_frac"])
                        factor_graph.solve_GN_rays()
                        last_T_WC = lietorch.Sim3(keyframes[idx].T_WC.data.clone())
                else:
                    X, C = mast3r_inference_mono(model, frame)
                    frame.update_pointmap(X, C)
                    r_inds = retriever.update(frame, add_after_query=False, k=config["retrieval"]["k"], min_thresh=config["retrieval"]["min_thresh"])
                    kf_idx = list(r_inds) if r_inds else []
                    if kf_idx:
                        keyframes.append(frame)
                        n_kf = len(keyframes)
                        if factor_graph.add_factors([n_kf - 1] * len(kf_idx), kf_idx, config["reloc"]["min_match_frac"], is_reloc=config["reloc"]["strict"]):
                            retriever.update(frame, add_after_query=True, k=config["retrieval"]["k"], min_thresh=config["retrieval"]["min_thresh"])
                            keyframes.T_WC[n_kf - 1] = keyframes.T_WC[kf_idx[0]].clone()
                            factor_graph.solve_GN_rays()
                            mode = Mode.TRACKING
                            last_T_WC = lietorch.Sim3(keyframes[n_kf - 1].T_WC.data.clone())
                        else:
                            keyframes.pop_last()

            # Export optimized keyframe trajectory (dense enough for exact Sim(3) overlap alignment!)
            with traj_p.open("w", encoding="utf-8") as f:
                for k in range(len(keyframes)):
                    kf = keyframes[k]
                    fid = int(kf.frame_id)
                    ts = float(sub_epochs[min(fid, len(sub_epochs) - 1)])
                    x, y, z, qx, qy, qz, qw = as_SE3(kf.T_WC).data.cpu().numpy().reshape(-1)
                    f.write(f"{ts:.9f} {x:.6f} {y:.6f} {z:.6f} {qx:.6f} {qy:.6f} {qz:.6f} {qw:.6f}\n")

            # Export dense point cloud
            p_list, c_list = [], []
            for k in range(len(keyframes)):
                kf = keyframes[k]
                pW = kf.T_WC.act(kf.X_canon).cpu().numpy().reshape(-1, 3)
                col = (kf.uimg.cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8).reshape(-1, 3)
                val = kf.get_average_conf().cpu().numpy().reshape(-1) > 1.5
                p_list.append(pW[val])
                c_list.append(col[val])
            pts = np.concatenate(p_list, axis=0)
            cols = np.concatenate(c_list, axis=0)
            if len(pts) > 250000:
                rng = np.random.default_rng(42)
                idx_s = rng.choice(len(pts), 250000, replace=False)
                pts, cols = pts[idx_s], cols[idx_s]
            write_pcd(pcd_p, pts, cols)
            print(f"  [MASt3R M4] {sm['id']}: {len(keyframes)} kfs, {len(pts):,} pts in {time.time()-t0:.1f}s", flush=True)


def evaluate_and_render():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cardB = _load("cardB", SCRIPTS_DIR / "10_topology_of_disagreement.py")
    runner = _load("runner", SCRIPTS_DIR / "run_card_ab_linux.py")
    p2base = _load("p2base", SCRIPTS_DIR / "14_phase2_baselines_and_sensitivity.py")
    r18 = _load("r18", SCRIPTS_DIR / "18_render_lio_ablation_snapshots.py")

    OUT_PCD_DIR.mkdir(parents=True, exist_ok=True)
    OUT_RES_DIR.mkdir(parents=True, exist_ok=True)

    seq_dir = WORK_ROOT / SEQ_NAME
    results = []
    clouds = {}

    for label, sname in [("MASt3R-SLAM", "mast3r_mono"), ("VGGT-SLAM 2.0", "vggt_mono")]:
        sdir = seq_dir / sname
        prim_dirs, _ = runner.discover_submaps_in_dir(sdir)
        prim, prim_for_pcd = [], []
        for item in prim_dirs:
            sid = item["id"]
            tr, pc = Path(item["traj"]), Path(item["pcd"])
            t, p, R = runner.load_tum_traj(tr)
            pts = cardB.read_pcd(pc)
            prim.append({"id": sid, "t": t, "p": p, "R": R, "pts": pts, "is_bridge": False})
            prim_for_pcd.append((sid, tr.parent))

        pose_conv = runner.detect_pose_convention(prim[0]["p"], prim[0]["R"], is_metric_hint=False, pts=prim[0]["pts"])
        wt = p2base._eval_perturbed_suite(prim, [], pose_conv=pose_conv, is_metric=False, unified_depth_free=True)
        row = {"scene": SEQ_NAME, "slam": label, "num_submaps": len(prim), **wt}
        results.append(row)
        print(
            f"[WeylTopo M4 iPhone] {label:14s}: Ghost={wt['ghost_sheet_pct']:5.2f}%, FiltAUC={wt['ghost_filtration_auc_pct']:5.2f}%, "
            f"Curl={wt['K_weyl_curl_pct']:5.2f}%, K_riem={wt['K_riem_deg']:4.2f}°, Sim3Def={wt['sim3_defect_pct']:5.2f}%, Status={wt['failure_mode']}",
            flush=True,
        )

        out_pcd = OUT_PCD_DIR / f"{SEQ_NAME}_{sname}_M4_cardB.pcd"
        xyz, rgb = r18.build_colored_merged_cloud(f"{SEQ_NAME}_{sname}", prim_for_pcd, is_metric=False, save_pcd=out_pcd)
        if len(xyz) > 350000:
            rng = np.random.default_rng(42)
            is_gray = (rgb[:, 0] == rgb[:, 1]) & (rgb[:, 1] == rgb[:, 2])
            idx_col = np.flatnonzero(~is_gray)
            idx_gry = np.flatnonzero(is_gray)
            keep_col = idx_col if len(idx_col) <= 175000 else rng.choice(idx_col, 175000, replace=False)
            keep_gry = idx_gry if len(idx_gry) <= (350000 - len(keep_col)) else rng.choice(idx_gry, 350000 - len(keep_col), replace=False)
            keep = np.concatenate([keep_gry, keep_col])
            xyz, rgb = xyz[keep], rgb[keep]
            cardB.write_rgb_pcd(out_pcd, xyz, rgb)
        clouds[label] = (xyz, rgb, row)
        print(f"  [PCD] Saved {out_pcd} ({out_pcd.stat().st_size/1e6:.1f} MB)", flush=True)

    rep_path = OUT_RES_DIR / "iphone_img6682_m4_report.json"
    rep_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Render Z-buffer Side-by-Side Comparison (MASt3R-SLAM vs VGGT-SLAM 2.0)!
    BG, PBG, FG, SUB = "#0d1117", "#11161f", "#e6edf3", "#9ba3b0"
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 9.8), dpi=165, facecolor=BG)
    fig.suptitle(
        "Uncalibrated iPhone Video (IMG_6682.MOV, 56.7s) — WeylTopo M4 Diagnosis: MASt3R-SLAM vs VGGT-SLAM 2.0",
        color=FG, fontsize=13.5, fontweight="bold", y=0.975,
    )
    fig.text(
        0.5, 0.935,
        "Zero-GT · Zero-Calibration · 5 M4 Topological Anchor Submaps (blank-wall corner at 34.0s automatically avoided!)  |  Gray=Static, Red=Ghost Wall, Cyan=Dynamic, Yellow=Noise",
        color=SUB, fontsize=9.8, ha="center",
    )

    rng = np.random.default_rng(7)
    for ci, label in enumerate(["MASt3R-SLAM", "VGGT-SLAM 2.0"]):
        xyz, rgb, r = clouds[label]
        # Align each cloud cleanly via PCA on horizontal XY for readable top-down & side views
        c0 = np.median(xyz[:, :2], axis=0)
        xy_c = xyz[:, :2] - c0
        _, _, vt = np.linalg.svd(xy_c[:50000], full_matrices=False)
        R2 = vt
        if np.linalg.det(R2) < 0:
            R2[1] *= -1
        pt = xyz.copy()
        pt[:, :2] = xy_c @ R2.T
        # Clip extreme 0.5% outliers for framing
        xlo, xhi = np.percentile(pt[:, 0], [0.8, 99.2])
        ylo, yhi = np.percentile(pt[:, 1], [0.8, 99.2])
        zlo, zhi = np.percentile(pt[:, 2], [0.8, 99.2])
        m = (pt[:, 0] >= xlo) & (pt[:, 0] <= xhi) & (pt[:, 1] >= ylo) & (pt[:, 1] <= yhi) & (pt[:, 2] >= zlo) & (pt[:, 2] <= zhi)
        pt, rgb_s = pt[m], rgb[m]
        if len(pt) > 160000:
            idx = rng.choice(len(pt), 160000, replace=False)
            pt, rgb_s = pt[idx], rgb_s[idx]
        cf = rgb_s.astype(np.float32) / 255.0

        tcol = "#4ade80" if r["ghost_sheet_pct"] < 6.0 else ("#facc15" if r["ghost_sheet_pct"] < 15.0 else "#f87171")
        title = (
            f"{label}  —  {r['failure_mode']}\n"
            f"Ghost: {r['ghost_sheet_pct']:.2f}%  |  FiltAUC: {r['ghost_filtration_auc_pct']:.2f}%  |  "
            f"Curl: {r['K_weyl_curl_pct']:.2f}%  |  K_riem: {r['K_riem_deg']:.2f}°  |  Sim3Def: {r['sim3_defect_pct']:.2f}%"
        )

        for ri, (xi, yi, di, ylab) in enumerate([(0, 1, 2, "Top-Down Y"), (0, 2, 1, "Side Elevation Z")]):
            ax = axes[ri, ci]
            ax.set_facecolor(PBG)
            order = np.argsort(pt[:, di]) if ri == 0 else np.argsort(-pt[:, di])
            ax.scatter(pt[order, xi], pt[order, yi], c=cf[order], s=0.65, alpha=0.90, edgecolors="none", rasterized=True)
            if ri == 0:
                ax.set_title(title, color=tcol, fontsize=9.8, fontweight="bold", pad=8)
            ax.set_ylabel(ylab if ci == 0 else "", color=FG, fontsize=9.2, fontweight="bold")
            ax.set_aspect("equal", adjustable="datalim")
            ax.tick_params(colors=SUB, labelsize=8.0)
            for sp in ax.spines.values():
                sp.set_color("#2e3a4e")

    plt.subplots_adjust(left=0.05, right=0.985, top=0.855, bottom=0.05, hspace=0.18, wspace=0.10)
    out_png = OUT_RES_DIR / "iphone_img6682_m4_mast3r_vs_vggt.png"
    fig.savefig(out_png, dpi=165, facecolor=BG)
    plt.close(fig)
    print(f"[FIG] Saved -> {out_png}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mast3r-worker", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    if args.mast3r_worker:
        run_mast3r_uncalibrated_worker()
        return
    if args.eval_only:
        evaluate_and_render()
        return

    t0 = time.time()
    prepare_iphone_m4_plan()
    subprocess.run([MAST3R_PY, str(Path(__file__).resolve()), "--mast3r-worker"], check=True)
    subprocess.run([
        VGGT_PY, str(SCRIPTS_DIR / "19_run_vggt_slam_submaps.py"),
        "--vggt-repo", VGGT_REPO, "--vggt-python", VGGT_PY,
        "--bench-root", str(WORK_ROOT), "--seqs", SEQ_NAME, "--skip-full",
    ], check=True)
    evaluate_and_render()
    print(f"\n[ALL DONE] iPhone M4 WeylTopo Diagnosis finished in {(time.time()-t0):.1f}s!", flush=True)


if __name__ == "__main__":
    main()
