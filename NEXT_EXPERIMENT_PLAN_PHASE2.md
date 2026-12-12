# WeylTopo — Phase 2 Experiment Plan (Linux Workstation Execution Guide)

> **Purpose**: Complete the remaining paper-critical experiments required to make **WeylTopo** (*Ground-Truth-Free SLAM Failure Diagnosis via Discrete Scale-Gauge Consistency and Disagreement Topology*) bulletproof for ICRA / IROS / RA-L submission.
>
> **Strict Rule**: **100% Zero-Fusion (single-SLAM independent evaluation)** and **Zero-GT at inference time**. External Ground Truth in Task P2-3 is used **strictly for offline correlation validation** (Kendall $\tau$ / Spearman $\rho$ against true ATE & GT scale drift), never inside WeylTopo.

---

## Quick Pull & Pre-Flight Self-Tests (1 min)

```bash
cd ~/SMdataset
git pull origin main

# Verify all Phase 2 scripts pass unit self-tests cleanly
python3 scripts/13_run_next_experiment_plan.py --self-test-revisit
python3 scripts/14_phase2_baselines_and_sensitivity.py --self-test
python3 scripts/15_phase2_external_gt_eval.py --self-test
```

---

## Task P2-1: Re-run Card A 3-Component Hodge with Fixed Reciprocal-Overlap Revisit ICP (5 min)

**Why**: In Phase 1, `roof_fastlivo2` had `s_sym = 0.711 (inl 65%)` because full-cloud Sim(3) ICP suffered partial-overlap scale shrinkage when `sub00` and `sub05` had unequal corridor extents. `scripts/13_run_next_experiment_plan.py` now crops both clouds to their mutual spatial intersection + enforces reciprocal nearest neighbors (mutual NN) + asymmetry confidence guard.

```bash
python3 scripts/13_run_next_experiment_plan.py --task 3
```

**Expected Verification**:
- Check `results/card_a_hodge_3comp/hodge_3comp_summary.md`:
  - `roof_fastlivo2`: `s_sym` should move close to `~1.00` (instead of `0.711`) and `H_weyl` should drop cleanly below `roof_droid` & `roof_mast3r`.
  - `seoul_1`: `FL2 < MASt3R < DROID` preserved with `orth <= 1e-13`.

---

## Task P2-2: Head-to-Head GT-Free Baseline Comparison + Controlled Sensitivity Stress Test (10 min)

**Why**:
1. **Exp 2A (Baselines)**: Compares **WeylTopo (Card A + Card B)** head-to-head against standard GT-free point-cloud metrics (**MME**, **MPV**, **Local PCA Surface Thickness**, **MOM Surface Variation**) on **all 6 real SMdataset scenes** (`1116`, `루프`, `ch_5th`, `Renaissance1`, `library1`, `seoul_1`) with identical metric scale normalization. Proves how smooth neural SLAMs (`MASt3R`) fool local MME/Thickness while WeylTopo catches global ghost sheets & scale drift.
2. **Exp 2B (Sensitivity Stress Test)**: Injects calibrated ground-truth errors into real clean `1116_fastlivo2`:
   - Linear scale drift (`0% .. 18% / submap`)
   - Rotation / extrinsic calibration drift (`0° .. 8° / submap`)
   - Tracking jump / step tear (`0 cm .. 80 cm`)
   - Null-space (`0.70x` constant scale) & 3D tilt-invariance (`8°` global tilt)
   Establishes exact **Minimum Detectable Error (MDE)** and shows where local MME/Thickness collapse on `>30 cm` jumps while WeylTopo keeps detecting them.

```bash
python3 scripts/14_phase2_baselines_and_sensitivity.py --mode all
```

**Outputs Saved To**: `results/phase2_baselines_sensitivity/`
- `phase2_baselines_summary.md` & `phase2_baselines_report.json`
- `phase2_sensitivity_summary.md` & `phase2_sensitivity_report.json`
- `phase2_sensitivity_curves.png`

---

## Task P2-3: External True-GT Public Dataset Validation (30–60 min) — MOST CRITICAL FOR PAPER!

**Why**: Eliminates the reviewer critique *"FAST-LIVO2 is not millimeter-accurate ground truth (and itself drifts on `seoul_1` / breaks on `library1`)"*.

### Recommended Lightweight Public Sequences (EuRoC MAV — Vicon / Leica mm-level GT)
Pick **3 sequences** spanning easy → hard (each ~1.5–2.5 GB, ASL zip format):
1. **`MH_01_easy`** (Machine Hall, Leica laser tracker GT, clean loop)
2. **`MH_03_medium`** (faster motion + dynamic lighting, scale drift stress test)
3. **`V2_02_medium`** or **`V1_02_medium`** (Vicon 6-DoF room GT, fast rotations + strong visual-SLAM separation)

*(Optional alternative / addition: **TUM RGB-D** `fr3_long_office_household` + `fr2_large_no_loop`, or **ScaleMaster (ICRA 2026)** sequences if already downloaded.)*

### Required Directory Layout for `--auto-root`
Place runs under `/home/jiji/Desktop/external_gt_bench/` (or pass `--manifest`):
```text
/home/jiji/Desktop/external_gt_bench/
├── MH_01_easy/
│   ├── mav0/state_groundtruth_estimate0/data.csv   # (or gt.txt in TUM format)
│   ├── droid/
│   │   ├── sub00/ (traj + pcd)
│   │   ├── sub01/ ...
│   │   └── full_traj.txt          # optional full run (also acts as Card A bridge!)
│   ├── mast3r/
│   │   ├── sub00/ ...
│   │   └── full_traj.txt
│   └── vggt_slam/                 # optional bonus (matches ScaleMaster lineup!)
├── MH_03_medium/
│   └── ...
└── V2_02_medium/
    └── ...
```

### Submap Splitting Recipe for Each External Sequence (WeylTopo V2 — 3-Overlap Protocol!)
- See **`METRIC_DESIGN_V2.md`** for the finalized V2 metric spec (Scale-Free Median Depth $\bar{z}_{\text{med}}$ normalization — no `1.35 m` floor assumption, works natively on EuRoC aerial drones! — plus Multi-Scale Filtration AUC, Ghost Gap, and 2×2 Failure Diagnosis Matrix).
- Use the official **3-Overlap Sliding-Window Protocol** (`plan_3overlap_windows` in `scripts/09_weyl_hodge_scale_eval.py`):
  - For ~100–140 s EuRoC sequences: **`window = 24 s`, `stride = 8 s`** (every consecutive triplet shares `8 s` triple overlap → automatic Card A Curl triangles with NO separate FULL bridge needed, avoiding OOM!).
  - *(If the SLAM can also finish a full-sequence run without OOM, save `full_traj.txt` too for direct full-sequence GT ATE; otherwise `15_phase2_external_gt_eval.py` chains the submaps cleanly.)*
- Run **`DROID-SLAM`** and **`MASt3R-SLAM`** independently on every submap (plus **`VGGT-SLAM`** and/or **`ORB-SLAM3`** / stereo if available — having 3+ SLAMs per sequence gives rich pairwise ranking stats!).
- Save each submap's trajectory (TUM format `t x y z qx qy qz qw` in **Unix epoch seconds** matching the EuRoC/TUM image timestamps!) and reconstructed `.pcd` point cloud.

### Run External GT Correlation Evaluation
```bash
python3 scripts/15_phase2_external_gt_eval.py \
  --auto-root /home/jiji/Desktop/external_gt_bench \
  --out-dir results/phase2_external_gt
```

**Outputs Saved To**: `results/phase2_external_gt/`
- `phase2_external_gt_summary.md` (Per-run True GT ATE vs WeylTopo & MME/MPV/Thickness + Global Spearman $\rho$, Kendall $\tau$, and Per-Sequence Pairwise Ranking Accuracy %)
- `phase2_external_gt_report.json`
- `phase2_external_gt_correlation.png`

---

## Task P2-4 (Optional Bonus — High Paper Value): Modality & Lineup Expansion

1. **Pure LiDAR-Inertial Baseline (`FAST-LIVO2` with `img_en: 0`)**:
   - Config already ready at `configs/smhandheld_lio_only.yaml`.
   - Run on `1116` and `library1` (5Hz) to compare **Pure LiDAR-Inertial (`img_en: 0`) vs LiDAR-Visual-Inertial (`img_en: 1`) vs Monocular (`DROID`, `MASt3R`)** — tests whether `library1` 5Hz break came from visual updates (`img_en: 1`) or LiDAR-IMU!
2. **`VGGT-SLAM` (or `VGGT-SLAM 2.0`)**:
   - Running `VGGT-SLAM` on `1116` / `루프` / `EuRoC` directly matches **`ScaleMaster (ICRA 2026)`'s exact 3-SLAM evaluation lineup (`DROID + MASt3R + VGGT-SLAM`)**.

---

## Final Push Back to GitHub

After Tasks P2-1, P2-2, and P2-3 finish, commit & push the generated markdown/JSON/PNG summaries (never commit large raw `.pcd` or `.bag` files):

```bash
cd ~/SMdataset
git add results/card_a_hodge_3comp/ results/phase2_baselines_sensitivity/ results/phase2_external_gt/
git commit -m "Phase 2 results: Revisit ICP fix, GT-free baselines, sensitivity stress test, external GT validation"
git push origin main
```
