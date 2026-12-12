# Phase 2C: True External Ground-Truth Validation (WeylTopo vs Standard GT-Free Baselines)

Evaluated **18 runs** across **6 sequences** with true external ground-truth trajectories.

## 1. Rank Correlation Against True External GT (Higher is Better)

| Metric (Zero-GT, Single-SLAM) | Spearman $\rho$ vs GT ATE ($p$) | Kendall $\tau$ vs GT ATE | Spearman $\rho$ vs GT Scale ($p$) | Per-Seq Pairwise Rank Acc |
| :--- | :---: | :---: | :---: | :---: |
| **WeylTopo_V2_Composite** | **+0.368 (0.1325)** | **+0.255** | **+0.333 (0.1765)** | **61.1% (11/18)** |
| **WeylTopo_CardB_FiltrationAUC** | **+0.515 (0.0288)** | **+0.333** | **+0.447 (0.0630)** | **61.1% (11/18)** |
| **WeylTopo_CardB_Ghost** | **+0.525 (0.0252)** | **+0.346** | **+0.434 (0.0716)** | **66.7% (12/18)** |
| **WeylTopo_CardA_Sim3Defect** | **+0.300 (0.2260)** | **+0.229** | **+0.174 (0.4888)** | **77.8% (14/18)** |
| **WeylTopo_CardA_Curl** | **+0.261 (0.2953)** | **+0.229** | **+0.358 (0.1445)** | **61.1% (11/18)** |
| Baseline_Merged_MME | -0.116 (0.6477) | -0.066 | +0.201 (0.4230) | 55.6% (10/18) |
| Baseline_Merged_MPV | -0.018 (0.9449) | -0.006 | +0.224 (0.3717) | 61.1% (11/18) |
| Baseline_Merged_Thick | -0.055 (0.8293) | -0.006 | +0.189 (0.4530) | 66.7% (12/18) |
| Baseline_Single_MME | -0.457 (0.0565) | -0.307 | -0.162 (0.5207) | 27.8% (5/18) |
| Baseline_Single_Thick | -0.393 (0.1065) | -0.242 | -0.117 (0.6449) | 33.3% (6/18) |

## 2. Per-Run Breakdown (True GT vs WeylTopo V2 vs Baselines)

| Sequence | SLAM | **GT ATE Sim3 (m)** | **GT Scale (%)** | Ghost (%) | Filt AUC (%) | Gap (%z) | Curl (%) | Diagnosis | Single Thick (cm) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `tum_fr1_floor` | `droid_mono` | **0.054** | **5.16%** | 13.27% | **11.33%** | 21.4% | 1.36% | `Local_Structural_Tear` | 3.80 |
| `tum_fr1_floor` | `droid_rgbd` | **0.057** | **4.96%** | 8.80% | **7.94%** | 26.3% | 0.40% | `Local_Structural_Tear` | 4.19 |
| `tum_fr1_floor` | `mast3r_mono` | **0.135** | **7.00%** | 13.68% | **11.18%** | 22.8% | 0.61% | `Local_Structural_Tear` | 2.96 |
| `tum_fr1_plant` | `droid_mono` | **0.047** | **4.77%** | 9.36% | **8.19%** | 16.6% | 1.50% | `Local_Structural_Tear` | 7.84 |
| `tum_fr1_plant` | `droid_rgbd` | **0.050** | **2.88%** | 6.70% | **6.05%** | 35.3% | 0.23% | `Healthy_Dynamic_Scene` | 6.48 |
| `tum_fr1_plant` | `mast3r_mono` | **0.113** | **13.56%** | 4.65% | **3.87%** | 17.8% | 0.58% | `Healthy_Dynamic_Scene` | 6.61 |
| `tum_fr1_room` | `droid_mono` | **0.042** | **2.57%** | 8.73% | **7.71%** | 23.3% | 4.41% | `Severe_Collapse` | 5.25 |
| `tum_fr1_room` | `droid_rgbd` | **0.035** | **1.94%** | 6.69% | **5.71%** | 19.7% | 0.64% | `Early_Smooth_Drift` | 6.03 |
| `tum_fr1_room` | `mast3r_mono` | **0.093** | **8.25%** | 10.90% | **8.84%** | 18.8% | 2.51% | `Severe_Collapse` | 6.27 |
| `tum_fr2_desk` | `droid_mono` | **0.053** | **2.93%** | 8.97% | **6.99%** | 14.8% | 0.86% | `Healthy_Dynamic_Scene` | 4.82 |
| `tum_fr2_desk` | `droid_rgbd` | **0.051** | **2.60%** | 5.94% | **4.79%** | 14.2% | 0.43% | `Healthy_Dynamic_Scene` | 4.92 |
| `tum_fr2_desk` | `mast3r_mono` | **0.162** | **7.45%** | 27.13% | **23.83%** | 26.3% | 2.13% | `Severe_Collapse` | 4.76 |
| `tum_fr2_large_no_loop` | `droid_mono` | **0.073** | **8.50%** | 10.35% | **8.80%** | 26.5% | 1.65% | `Local_Structural_Tear` | 5.58 |
| `tum_fr2_large_no_loop` | `droid_rgbd` | **0.101** | **7.78%** | 8.83% | **7.89%** | 44.1% | 0.54% | `Local_Structural_Tear` | 4.52 |
| `tum_fr2_large_no_loop` | `mast3r_mono` | **0.278** | **14.77%** | 10.48% | **9.31%** | 42.8% | 0.97% | `Local_Structural_Tear` | 5.34 |
| `tum_fr3_long_office` | `droid_mono` | **0.045** | **5.97%** | 7.91% | **7.06%** | 22.3% | 0.67% | `Local_Structural_Tear` | 6.17 |
| `tum_fr3_long_office` | `droid_rgbd` | **0.023** | **2.01%** | 9.59% | **8.29%** | 25.3% | 0.14% | `Local_Structural_Tear` | 5.63 |
| `tum_fr3_long_office` | `mast3r_mono` | **0.207** | **15.40%** | 12.22% | **9.88%** | 21.4% | 1.90% | `Severe_Collapse` | 4.53 |
