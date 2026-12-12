# Phase 2C: True External Ground-Truth Validation (WeylTopo vs Standard GT-Free Baselines)

Evaluated **9 runs** across **3 sequences** with true external ground-truth trajectories.

## 1. Rank Correlation Against True External GT (Higher is Better)

| Metric (Zero-GT, Single-SLAM) | Spearman $\rho$ vs GT ATE | Kendall $\tau$ vs GT ATE | Spearman $\rho$ vs GT Scale Drift | Per-Seq Pairwise Rank Acc |
| :--- | :---: | :---: | :---: | :---: |
| **WeylTopo_V2_Composite** | **+0.567** | **+0.444** | **+0.583** | **55.6% (5/9)** |
| **WeylTopo_CardB_FiltrationAUC** | **+0.583** | **+0.500** | **+0.667** | **88.9% (8/9)** |
| **WeylTopo_CardB_Ghost** | **+0.550** | **+0.444** | **+0.700** | **77.8% (7/9)** |
| **WeylTopo_CardA_Curl** | **+0.400** | **+0.278** | **+0.300** | **66.7% (6/9)** |
| Baseline_Merged_MME | +0.267 | +0.278 | +0.417 | 77.8% (7/9) |
| Baseline_Merged_MPV | +0.117 | +0.167 | +0.267 | 77.8% (7/9) |
| Baseline_Merged_Thick | +0.183 | +0.222 | +0.283 | 88.9% (8/9) |
| Baseline_Single_MME | -0.300 | -0.167 | -0.233 | 44.4% (4/9) |
| Baseline_Single_Thick | -0.433 | -0.222 | -0.350 | 44.4% (4/9) |

## 2. Per-Run Breakdown (True GT vs WeylTopo V2 vs Baselines)

| Sequence | SLAM | **GT ATE Sim3 (m)** | **GT Scale (%)** | Ghost (%) | Filt AUC (%) | Gap (%z) | Curl (%) | Diagnosis | Single Thick (cm) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `tum_fr1_room` | `droid_mono` | **0.042** | **2.57%** | 9.05% | **8.40%** | 28.2% | 5.86% | `Severe_Collapse` | 5.25 |
| `tum_fr1_room` | `droid_rgbd` | **0.035** | **1.94%** | 7.14% | **5.99%** | 44.7% | 0.86% | `Severe_Collapse` | 6.03 |
| `tum_fr1_room` | `mast3r_mono` | **0.093** | **8.25%** | 11.00% | **9.14%** | 19.8% | 3.83% | `Severe_Collapse` | 6.27 |
| `tum_fr2_large_no_loop` | `droid_mono` | **0.073** | **8.50%** | 11.70% | **10.22%** | 54.8% | 2.63% | `Severe_Collapse` | 5.58 |
| `tum_fr2_large_no_loop` | `droid_rgbd` | **0.101** | **7.78%** | 11.69% | **10.52%** | 46.3% | 5.75% | `Severe_Collapse` | 4.52 |
| `tum_fr2_large_no_loop` | `mast3r_mono` | **0.278** | **14.77%** | 12.60% | **10.89%** | 46.3% | 1.54% | `Severe_Collapse` | 5.34 |
| `tum_fr3_long_office` | `droid_mono` | **0.045** | **5.97%** | 11.23% | **9.99%** | 54.2% | 0.74% | `Local_Structural_Tear` | 6.17 |
| `tum_fr3_long_office` | `droid_rgbd` | **0.023** | **2.01%** | 12.05% | **10.80%** | 53.4% | 0.14% | `Local_Structural_Tear` | 5.63 |
| `tum_fr3_long_office` | `mast3r_mono` | **0.207** | **15.40%** | 20.06% | **17.67%** | 35.7% | 2.64% | `Severe_Collapse` | 4.53 |
