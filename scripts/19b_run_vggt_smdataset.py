#!/usr/bin/env python3
"""19b_run_vggt_smdataset.py
Phase 3 Task C4 (Bonus): Run VGGT-SLAM 2.0 on SMdataset real indoor corridors
(`Eohakdang1116` 4 submaps & `Eohakdang_roof` 6 submaps) and evaluate the full
4-SLAM comparison (`FAST-LIVO2` vs `DROID-SLAM` vs `MASt3R-SLAM` vs `VGGT-SLAM`)
under WeylTopo V2.2 (Card A + Card B)!
"""
import importlib.util
import json
import os
import shutil
from pathlib import Path
import numpy as np

_HERE = Path(__file__).resolve().parent
REPO_ROOT = _HERE.parent
WORK_ROOT = Path("/home/jiji/Desktop/SMdataset/data_2611/map_test_work")
VGGT_REPO = Path("/home/jiji/VGGT-SLAM")
VGGT_PY = "/home/jiji/miniconda3/envs/vggt-slam/bin/python"
OUT_RES = REPO_ROOT / "results" / "phase3_smdataset_4slam"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_epochs(ts_file: Path) -> list:
    eps = []
    for line in ts_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 3:
            eps.append(float(parts[2]))
    return eps


def run_vggt_on_smdataset_scenes():
    v19 = _load("v19", _HERE / "19_run_vggt_slam_submaps.py")
    mp = json.loads((WORK_ROOT / "master_plan.json").read_text(encoding="utf-8"))

    for key in ["1116", "루프"]:
        plan = mp[key]
        tag = plan["tag"]
        slam_root = WORK_ROOT / tag / "vggt_slam"
        print(f"\n=== Running VGGT-SLAM 2.0 on SMdataset {tag} ({len(plan['submaps'])} submaps) ===", flush=True)
        for sm in plan["submaps"]:
            seg = {
                "id": sm["id"],
                "img_dir": sm["work_image_dir"],
                "epochs": load_epochs(Path(sm["work_timestamps_file"])),
            }
            v19.run_vggt_segment(VGGT_REPO, VGGT_PY, seg, slam_root / sm["id"],
                                 submap_size=16, max_loops=1, export_pcd=True)

        # Build a clean full-sequence symlink folder for Card A bridge triangles (same as DROID/MASt3R!)
        full_img_dir = WORK_ROOT / tag / "images" / "_full_vggt_links"
        if not full_img_dir.exists() or len(list(full_img_dir.glob("*.png"))) < 50:
            if full_img_dir.exists():
                shutil.rmtree(full_img_dir)
            full_img_dir.mkdir(parents=True, exist_ok=True)
            seen = {}
            for sm in plan["submaps"]:
                s_dir = Path(sm["work_image_dir"])
                for line in Path(sm["work_timestamps_file"]).read_text().splitlines():
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    l_idx, src_idx, ep = int(line.split()[0]), int(line.split()[1]), float(line.split()[2])
                    if src_idx not in seen:
                        cand = next((s_dir / f"{l_idx:06d}{ext}" for ext in (".png", ".jpg") if (s_dir / f"{l_idx:06d}{ext}").exists()), None)
                        if cand is None:
                            cand = next((s_dir / f"{l_idx:05d}{ext}" for ext in (".png", ".jpg") if (s_dir / f"{l_idx:05d}{ext}").exists()), None)
                        if cand is not None:
                            seen[src_idx] = (ep, cand)
            ordered = [seen[k] for k in sorted(seen.keys())]
            full_epochs = []
            for idx, (ep, src_p) in enumerate(ordered):
                os.symlink(src_p, full_img_dir / f"{idx:06d}{src_p.suffix}")
                full_epochs.append(ep)
            (full_img_dir.parent / "_full_vggt_epochs.json").write_text(json.dumps(full_epochs))
        else:
            full_epochs = json.loads((full_img_dir.parent / "_full_vggt_epochs.json").read_text())

        full_seg = {"id": "full", "img_dir": str(full_img_dir), "epochs": full_epochs}
        try:
            v19.run_vggt_segment(VGGT_REPO, VGGT_PY, full_seg, slam_root / "full",
                                 submap_size=16, max_loops=1, export_pcd=False)
        except Exception as e:
            print(f"  [WARN] {tag} full_run failed ({e}); evaluating submaps only!", flush=True)


def evaluate_4slam_comparison():
    cardB = _load("cardB", _HERE / "10_topology_of_disagreement.py")
    runner = _load("runner", _HERE / "run_card_ab_linux.py")
    p2base = _load("p2base", _HERE / "14_phase2_baselines_and_sensitivity.py")

    rows = []
    for tag, scene_name in [("Eohakdang1116", "1116"), ("Eohakdang_roof", "Eohakdang_roof")]:
        for slam_dir_name, slam_lbl, is_met in [
            ("fastlivo2", "FAST-LIVO2", True),
            ("droid", "DROID-SLAM", False),
            ("mast3r", "MASt3R-SLAM", False),
            ("vggt_slam", "VGGT-SLAM 2.0", False),
        ]:
            sdir = WORK_ROOT / tag / slam_dir_name
            if not sdir.exists():
                continue
            prim_d, bridge_d = runner.discover_submaps_in_dir(sdir)
            prim, bridges = [], []
            for e in prim_d:
                if e["pcd"] and e["traj"]:
                    t, p, R = runner.load_tum_traj(e["traj"])
                    pts = cardB.read_pcd(e["pcd"])
                    if is_met and len(pts) > 250000:
                        pts = cardB.voxel_downsample(pts, 0.04)
                    prim.append({"id": e["id"], "t": t, "p": p, "R": R, "pts": pts, "is_bridge": False})
            for e in bridge_d:
                if e["traj"]:
                    t, p, R = runner.load_tum_traj(e["traj"])
                    bridges.append({"id": e["id"], "t": t, "p": p, "R": R, "pts": None, "is_bridge": True})
            if len(prim) < 2:
                continue
            pose_conv = runner.detect_pose_convention(prim[0]["p"], prim[0]["R"], is_metric_hint=is_met, pts=prim[0]["pts"])
            wt = p2base._eval_perturbed_suite(prim, bridges, pose_conv=pose_conv, is_metric=is_met, unified_depth_free=True)
            wt.update({"scene": scene_name, "slam": slam_lbl, "is_metric": is_met, "pose_convention": pose_conv, "num_submaps": len(prim), "num_bridges": len(bridges)})
            rows.append(wt)
            print(f"  [{scene_name:14s} | {slam_lbl:13s}] Ghost={wt['ghost_sheet_pct']:5.2f}% FiltAUC={wt['ghost_filtration_auc_pct']:5.2f}% "
                  f"Curl={wt['K_weyl_curl_pct']:4.2f}% K_riem={wt['K_riem_deg']:4.2f}° Sim3Def={wt['sim3_defect_pct']:4.2f}% -> {wt['failure_mode']}", flush=True)

    OUT_RES.mkdir(parents=True, exist_ok=True)
    (OUT_RES / "smdataset_4slam_report.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Phase 3 Bonus C4: SMdataset Real Corridor 4-SLAM Comparison (`FAST-LIVO2` vs `DROID` vs `MASt3R` vs `VGGT-SLAM 2.0`)",
        "",
        "| Scene | SLAM | Ghost (%) | Filt AUC (%) | Gap (%z) | Curl (%) | $K_{\\text{riem}}$ (°) | Sim3Def (%) | Status |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in rows:
        has_tri = r.get("num_bridges", 0) > 0 or r["K_weyl_curl_pct"] > 0 or r["K_riem_deg"] > 0
        curl_s = f"{r['K_weyl_curl_pct']:.2f}%" if has_tri else "—"
        riem_s = f"{r['K_riem_deg']:.2f}°" if has_tri else "—"
        lines.append(
            f"| `{r['scene']}` | `{r['slam']}` | **{r['ghost_sheet_pct']:.2f}%** | **{r['ghost_filtration_auc_pct']:.2f}%** | "
            f"{r['ghost_gap_rel_pct_zmed']:.1f}% | {curl_s} | {riem_s} | "
            f"{r['sim3_defect_pct']:.2f}% | `{r['failure_mode']}` |"
        )
    (OUT_RES / "smdataset_4slam_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    run_vggt_on_smdataset_scenes()
    evaluate_4slam_comparison()
