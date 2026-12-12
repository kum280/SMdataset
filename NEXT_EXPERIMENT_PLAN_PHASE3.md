# WeylTopo V2.2 — Phase 3 Execution Plan (Tasks B + A + C)

> **Goal**: Close every remaining reviewer gap identified after Phase 2 V2.1 so **WeylTopo** reaches ICRA / IROS / RA-L main-track acceptance quality:
> 1. **Task B (10 min)**: Re-run clean V2.2 reporting (`roof_fastlivo2` weighted $K_{\text{riem}}$ + degenerate turnaround edge guard, remove naive `V2_Composite`, add $K_{\text{riem}}$ & stratified benchmark tables, calibrated 3-tier severity labels).
> 2. **Task A (45–60 min)**: Add **EuRoC MAV** (5 large-scale structured indoor sequences with mm-level Leica/Vicon GT: `MH_01_easy`, `MH_03_medium`, `MH_05_difficult`, `V1_02_medium`, `V2_02_medium` × `droid_stereo`, `droid_mono`, `mast3r_mono` = **15 new runs**) alongside TUM RGB-D (18 runs).
> 3. **Task C (60–90 min)**: Add **4th SLAM — `VGGT-SLAM`** (MIT-SPARK, feed-forward 3D foundation SLAM on `SL(4)`) on EuRoC + TUM (+ optional SMdataset `1116` / `루프`) to match **`ScaleMaster (ICRA 2026)`'s exact 3-monocular-SLAM lineup (`DROID + MASt3R + VGGT-SLAM`)**.

---

## Pre-Flight Pull & Unit Self-Tests (1 min)

```bash
cd ~/SMdataset
git pull origin main

python3 scripts/09_weyl_hodge_scale_eval.py --self-test --out-dir /tmp/test_cA
python3 scripts/10_topology_of_disagreement.py --self-test --out-dir /tmp/test_cB
python3 scripts/13_run_next_experiment_plan.py --self-test-revisit
python3 scripts/15_phase2_external_gt_eval.py --self-test
python3 scripts/18a_run_euroc_droid.py --self-test
python3 scripts/19_run_vggt_slam_submaps.py --self-test
```

---

## Task B: Metric Polish & Re-Verification (10 min)

### B1. Re-run Card A 3-Component Hodge (Fixes `roof_fastlivo2` `K_riem = 7.00°` turnaround outlier!)
`scripts/09_weyl_hodge_scale_eval.py` now logs per-triangle `riem_deg` & computes edge-weight-aware `K_riem_curl_wrms_deg`, and `scripts/13_run_next_experiment_plan.py` applies the same `r2_sim3 >= 0.75` guard on non-consecutive bridge overlaps as V2.1.

```bash
python3 scripts/13_run_next_experiment_plan.py --task 3
```

**Verify** in `results/card_a_hodge_3comp/hodge_3comp_summary.md`:
- `roof_fastlivo2`: `K_riem wRMS` drops cleanly from the `7.00°` corrupted U-turn triangle outlier, while `H_weyl = 0.07%` and `s_sym = 0.998` remain intact.

### B2. Re-run External GT Summary on Existing 18 TUM Runs (Quick V2.2 Check)
Removes naive `V2_Composite` addition, adds `WeylTopo_CardA_Riem`, adds `|ΔATE| >= 2cm` pairwise accuracy column, and uses calibrated 3-tier severity (`OK / ELEVATED / SEVERE`) so `2.3 cm` TUM runs are no longer falsely labeled `Severe_Collapse`.

```bash
python3 scripts/15_phase2_external_gt_eval.py \
  --auto-root /home/jiji/Desktop/external_gt_bench \
  --out-dir results/phase2_external_gt
```

### B3. Fix Caption Honesty on P2-4 Comparison Image (Note for Paper/Notion)
- When referencing `library1_livo_vs_lio_vs_mast3r_comparison.png`, describe `MASt3R-SLAM` (`Ghost = 10.65%`) honestly as **"Least Damaged / Best among the 3 SLAMs on 5 Hz `library1`"** (NOT "clean/perfect reconstruction", since healthy corridors are `~2%`).

---

## Task A: EuRoC MAV True External-GT Benchmark (5 Sequences × 3 SLAMs = 15 Runs, ~45–60 min)

**Why**: TUM RGB-D sequences are 2m close-range desks/plants (`fr1_plant` has no walls/floors). **EuRoC MAV** (`MH_01`, `MH_03`, `MH_05`, `V1_02`, `V2_02`) provides **50–130 m structured indoor halls & rooms with mm-level Leica/Vicon GT**, directly matching WeylTopo's primary target domain!

### A1. Download, Stereo-Rectify, Trim Stationary Takeoff/Landing, Plan 3-Overlap Submaps + Run DROID (`droid_stereo` & `droid_mono`)
```bash
# Uses the DROID-SLAM conda environment (same env as 16a_run_tum_droid.py)
python3 scripts/18a_run_euroc_droid.py \
  --download \
  --seqs euroc_MH_01_easy euroc_MH_03_medium euroc_MH_05_difficult euroc_V1_02_medium euroc_V2_02_medium \
  --modes droid_stereo droid_mono
```
*(Tip: `--download` skips already extracted sequences, and every completed submap is automatically skipped on resume!)*

### A2. Run MASt3R-SLAM (`mast3r_mono`) on the Exact Same 5 EuRoC Sequences
```bash
/home/jiji/miniconda3/envs/mast3r-slam/bin/python scripts/18b_run_euroc_mast3r.py \
  --seqs euroc_MH_01_easy euroc_MH_03_medium euroc_MH_05_difficult euroc_V1_02_medium euroc_V2_02_medium
```

### A3. Evaluate Combined Stratified External True-GT (EuRoC 15 Runs + TUM 18 Runs = 33 Runs!)
```bash
python3 scripts/15_phase2_external_gt_eval.py \
  --auto-root /home/jiji/Desktop/external_gt_bench \
  --out-dir results/phase2_external_gt
```
`15_phase2_external_gt_eval.py` now **automatically generates stratified correlation tables**:
- **Table 1 (Combined All: 33+ Runs)**
- **Table 1B (`EuRoC_MAV`: Large-Scale Structured Indoor — Main Benchmark)**
- **Table 1B (`TUM_RGBD`: Close-Range / Non-Planar Stress Test)**

---

## Task C: 4th SLAM — `VGGT-SLAM` (MIT-SPARK, `SL(4)` Feed-Forward SLAM) (~60–90 min)

**Why**: Directly matches **`ScaleMaster (ICRA 2026)`'s exact 3-monocular-SLAM lineup (`DROID-SLAM + MASt3R-SLAM + VGGT-SLAM`)**!

### C1. One-Time Setup on Linux Workstation
```bash
git clone --recursive https://github.com/MIT-SPARK/VGGT-SLAM.git /home/jiji/VGGT-SLAM
cd /home/jiji/VGGT-SLAM
# Follow MIT-SPARK/VGGT-SLAM README to create its conda env (e.g. `vggt-slam`)
# Verify headless CLI works:
#   /home/jiji/miniconda3/envs/vggt-slam/bin/python main.py --help
```

### C2. Run `VGGT-SLAM` Across EuRoC + TUM Key Sequences
```bash
/home/jiji/miniconda3/envs/vggt-slam/bin/python scripts/19_run_vggt_slam_submaps.py \
  --vggt-repo /home/jiji/VGGT-SLAM \
  --vggt-python /home/jiji/miniconda3/envs/vggt-slam/bin/python \
  --seqs euroc_MH_01_easy euroc_MH_03_medium euroc_MH_05_difficult euroc_V1_02_medium euroc_V2_02_medium \
         tum_fr1_room tum_fr2_desk tum_fr3_long_office
```
*(Note: If MIT-SPARK's `main.py` uses a different flag to save the dense point cloud `.ply`, check `main.py --help` and either pass the flag or add 3 lines in `main.py` to dump `map.ply` inside `--output_dir` so `19_run_vggt_slam_submaps.py` auto-converts it to `raw_filtered.pcd`!)*

### C3. Re-Run Final External True-GT Evaluation (Now with 4 SLAMs: `droid_stereo/rgbd`, `droid_mono`, `mast3r_mono`, `vggt_mono`!)
```bash
python3 scripts/15_phase2_external_gt_eval.py \
  --auto-root /home/jiji/Desktop/external_gt_bench \
  --out-dir results/phase2_external_gt
```

### C4. (Optional Bonus) Run `VGGT-SLAM` on SMdataset `1116` & `루프`
- If `VGGT-SLAM` runs fast on GPU, run it on `Eohakdang1116` and `Eohakdang_roof` submaps too and run `scripts/run_card_ab_linux.py` to get the full 4-SLAM comparison (`FAST-LIVO2` vs `DROID` vs `MASt3R` vs `VGGT-SLAM`) on our real corridors!

---

## Final Push Back to GitHub

```bash
cd ~/SMdataset
git add results/card_a_hodge_3comp/ results/phase2_external_gt/
git commit -m "Phase 3 results: Task B V2.2 fixes, Task A EuRoC MAV True-GT (15 runs), Task C VGGT-SLAM 4th SLAM"
git push origin main
```
