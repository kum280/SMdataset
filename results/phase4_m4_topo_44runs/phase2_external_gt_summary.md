# Phase 2C / 3: True External Ground-Truth Validation (WeylTopo V2.2 vs Standard GT-Free Baselines)

## 1. Overall Combined External True-GT Rank Correlation

Evaluated **44 runs** across **11 sequences**.

> **Cross-Scale Normalization Note**: Because pooled runs span 2 m desktop rooms (`TUM`) and 50–130 m aerial halls (`EuRoC`), raw metric `ATE (m)` suffers from **Simpson's paradox** across datasets. Path-normalized **`Rel-ATE (%L)`** and **stratified per-benchmark tables (§1B)** provide scale-consistent evaluation.

| Metric (Zero-GT, Single-SLAM) | Spearman $\rho$ vs Rel-ATE (%L) ($p$) | Spearman $\rho$ vs GT ATE (m) ($p$) | Kendall $\tau$ (ATE) | Spearman $\rho$ vs GT Scale ($p$) | Pairwise Acc (All / $|\Delta\text{ATE}|\ge 2\text{cm}$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **WeylTopo_CardB_Ghost** | **+0.677 (0.0000)** | **-0.232 (0.1300)** | **-0.140** | **+0.486 (0.0008)** | **73.4% (47/64) / 71.7% (33/46)** |
| **WeylTopo_CardB_FiltrationAUC** | **+0.666 (0.0000)** | **-0.273 (0.0729)** | **-0.158** | **+0.467 (0.0014)** | **75.0% (48/64) / 73.9% (34/46)** |
| **WeylTopo_CardA_Sim3Defect** | **+0.580 (0.0000)** | **+0.282 (0.0631)** | **+0.191** | **+0.443 (0.0026)** | **81.2% (52/64) / 87.0% (40/46)** |
| **WeylTopo_CardA_Riem** | **+0.590 (0.0000)** | **+0.258 (0.0904)** | **+0.193** | **+0.446 (0.0024)** | **79.7% (51/64) / 87.0% (40/46)** |
| **WeylTopo_CardA_Curl** | **+0.559 (0.0001)** | **+0.231 (0.1306)** | **+0.163** | **+0.429 (0.0037)** | **73.4% (47/64) / 76.1% (35/46)** |
| Baseline_Merged_MME | -0.288 (0.0579) | +0.406 (0.0062) | +0.267 | -0.042 (0.7880) | 64.1% (41/64) / 63.0% (29/46) |
| Baseline_Merged_MPV | -0.194 (0.2074) | +0.441 (0.0027) | +0.279 | +0.033 (0.8317) | 71.9% (46/64) / 71.7% (33/46) |
| Baseline_Merged_Thick | -0.190 (0.2163) | +0.455 (0.0019) | +0.288 | +0.039 (0.7999) | 71.9% (46/64) / 71.7% (33/46) |
| Baseline_Single_MME | -0.363 (0.0153) | +0.105 (0.4955) | +0.068 | -0.094 (0.5457) | 53.1% (34/64) / 45.7% (21/46) |
| Baseline_Single_Thick | -0.237 (0.1210) | +0.206 (0.1790) | +0.148 | +0.056 (0.7196) | 60.9% (39/64) / 58.7% (27/46) |

## 1B. Stratified Benchmark: `EuRoC_MAV`

Evaluated **20 runs** across **5 sequences**.

| Metric (Zero-GT, Single-SLAM) | Spearman $\rho$ vs Rel-ATE (%L) ($p$) | Spearman $\rho$ vs GT ATE (m) ($p$) | Kendall $\tau$ (ATE) | Spearman $\rho$ vs GT Scale ($p$) | Pairwise Acc (All / $|\Delta\text{ATE}|\ge 2\text{cm}$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **WeylTopo_CardB_Ghost** | **+0.551 (0.0117)** | **+0.503 (0.0237)** | **+0.370** | **+0.405 (0.0769)** | **85.7% (24/28) / 85.7% (18/21)** |
| **WeylTopo_CardB_FiltrationAUC** | **+0.530 (0.0161)** | **+0.497 (0.0257)** | **+0.392** | **+0.320 (0.1686)** | **89.3% (25/28) / 90.5% (19/21)** |
| **WeylTopo_CardA_Sim3Defect** | **+0.782 (0.0001)** | **+0.802 (0.0000)** | **+0.624** | **+0.660 (0.0015)** | **100.0% (28/28) / 100.0% (21/21)** |
| **WeylTopo_CardA_Riem** | **+0.746 (0.0002)** | **+0.808 (0.0000)** | **+0.656** | **+0.484 (0.0305)** | **96.4% (27/28) / 95.2% (20/21)** |
| **WeylTopo_CardA_Curl** | **+0.753 (0.0001)** | **+0.752 (0.0001)** | **+0.571** | **+0.413 (0.0699)** | **89.3% (25/28) / 85.7% (18/21)** |
| Baseline_Merged_MME | +0.327 (0.1599) | +0.251 (0.2852) | +0.191 | +0.319 (0.1707) | 78.6% (22/28) / 76.2% (16/21) |
| Baseline_Merged_MPV | +0.338 (0.1452) | +0.273 (0.2440) | +0.191 | +0.355 (0.1247) | 75.0% (21/28) / 71.4% (15/21) |
| Baseline_Merged_Thick | +0.375 (0.1036) | +0.277 (0.2372) | +0.201 | +0.362 (0.1163) | 75.0% (21/28) / 71.4% (15/21) |
| Baseline_Single_MME | -0.026 (0.9147) | -0.038 (0.8749) | +0.000 | +0.286 (0.2220) | 64.3% (18/28) / 57.1% (12/21) |
| Baseline_Single_Thick | +0.187 (0.4308) | +0.209 (0.3761) | +0.180 | +0.447 (0.0484) | 71.4% (20/28) / 66.7% (14/21) |

## 1B. Stratified Benchmark: `TUM_RGBD`

Evaluated **24 runs** across **6 sequences**.

| Metric (Zero-GT, Single-SLAM) | Spearman $\rho$ vs Rel-ATE (%L) ($p$) | Spearman $\rho$ vs GT ATE (m) ($p$) | Kendall $\tau$ (ATE) | Spearman $\rho$ vs GT Scale ($p$) | Pairwise Acc (All / $|\Delta\text{ATE}|\ge 2\text{cm}$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **WeylTopo_CardB_Ghost** | **+0.334 (0.1107)** | **+0.327 (0.1189)** | **+0.232** | **+0.222 (0.2977)** | **63.9% (23/36) / 60.0% (15/25)** |
| **WeylTopo_CardB_FiltrationAUC** | **+0.329 (0.1167)** | **+0.308 (0.1433)** | **+0.214** | **+0.240 (0.2576)** | **63.9% (23/36) / 60.0% (15/25)** |
| **WeylTopo_CardA_Sim3Defect** | **+0.282 (0.1822)** | **+0.323 (0.1242)** | **+0.246** | **+0.107 (0.6189)** | **66.7% (24/36) / 76.0% (19/25)** |
| **WeylTopo_CardA_Riem** | **+0.261 (0.2189)** | **+0.355 (0.0889)** | **+0.254** | **+0.201 (0.3466)** | **66.7% (24/36) / 80.0% (20/25)** |
| **WeylTopo_CardA_Curl** | **+0.310 (0.1398)** | **+0.350 (0.0932)** | **+0.232** | **+0.243 (0.2534)** | **61.1% (22/36) / 68.0% (17/25)** |
| Baseline_Merged_MME | -0.117 (0.5848) | -0.015 (0.9453) | -0.043 | +0.090 (0.6743) | 52.8% (19/36) / 52.0% (13/25) |
| Baseline_Merged_MPV | -0.114 (0.5946) | +0.074 (0.7314) | +0.043 | +0.119 (0.5793) | 69.4% (25/36) / 72.0% (18/25) |
| Baseline_Merged_Thick | -0.057 (0.7899) | +0.106 (0.6218) | +0.051 | +0.155 (0.4702) | 69.4% (25/36) / 72.0% (18/25) |
| Baseline_Single_MME | -0.376 (0.0704) | -0.309 (0.1422) | -0.203 | -0.162 (0.4502) | 44.4% (16/36) / 36.0% (9/25) |
| Baseline_Single_Thick | -0.250 (0.2395) | -0.133 (0.5354) | -0.080 | +0.024 (0.9101) | 52.8% (19/36) / 52.0% (13/25) |

## 2. Per-Run Breakdown (True GT vs WeylTopo V2.2 3-Axis Profile vs Baselines)

| Sequence | SLAM | **GT ATE Sim3 (m)** | **GT Scale (%)** | Ghost (%) | Filt AUC (%) | Gap (%z) | Curl (%) | $K_{\text{riem}}$ (°) | Sim3Def (%) | Status | Single Thick (cm) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `euroc_MH_01_easy` | `droid_mono` | **0.122** | **1.05%** | 2.36% | **1.93%** | 21.8% | 1.04% | 0.44° | 2.10% | `Healthy` | 6.31 |
| `euroc_MH_01_easy` | `droid_stereo` | **0.106** | **0.99%** | 2.56% | **2.23%** | 15.8% | 0.12% | 0.17° | 0.72% | `Healthy` | 4.92 |
| `euroc_MH_01_easy` | `mast3r_mono` | **0.289** | **2.69%** | 4.50% | **3.37%** | 10.0% | 0.80% | 1.26° | 10.84% | `Healthy` | 4.41 |
| `euroc_MH_01_easy` | `vggt_mono` | **0.193** | **0.52%** | 3.62% | **2.86%** | 12.2% | 2.00% | 0.79° | 5.03% | `Early_Smooth_Drift` | 7.23 |
| `euroc_MH_03_medium` | `droid_mono` | **0.138** | **1.23%** | 2.37% | **1.86%** | 11.3% | 0.16% | 0.26° | 1.38% | `Healthy` | 6.62 |
| `euroc_MH_03_medium` | `droid_stereo` | **0.138** | **1.20%** | 1.85% | **1.47%** | 7.4% | 0.10% | 0.23° | 1.16% | `Healthy` | 5.55 |
| `euroc_MH_03_medium` | `mast3r_mono` | **0.597** | **7.50%** | 3.40% | **2.51%** | 8.8% | 2.77% | 2.19° | 5.83% | `Early_Smooth_Drift` | 7.27 |
| `euroc_MH_03_medium` | `vggt_mono` | **0.201** | **1.64%** | 3.79% | **2.94%** | 13.1% | 1.45% | 0.86° | 5.42% | `Healthy` | 7.34 |
| `euroc_MH_05_difficult` | `droid_mono` | **0.128** | **1.06%** | 5.07% | **4.28%** | 13.3% | 0.36% | 0.63° | 0.95% | `Healthy` | 5.04 |
| `euroc_MH_05_difficult` | `droid_stereo` | **0.127** | **1.01%** | 4.61% | **3.93%** | 14.3% | 0.22% | 0.61° | 0.86% | `Healthy` | 4.27 |
| `euroc_MH_05_difficult` | `mast3r_mono` | **0.301** | **3.42%** | 4.78% | **4.36%** | 33.4% | 1.94% | 0.72° | 1.92% | `Healthy` | 6.78 |
| `euroc_MH_05_difficult` | `vggt_mono` | **0.448** | **5.74%** | 8.96% | **7.04%** | 14.0% | 5.20% | 6.84° | 9.77% | `Severe_Collapse` | 7.79 |
| `euroc_V1_02_medium` | `droid_mono` | **0.094** | **1.07%** | 1.18% | **0.91%** | 10.7% | 0.10% | 0.14° | 0.59% | `Healthy` | 6.54 |
| `euroc_V1_02_medium` | `droid_stereo` | **0.094** | **1.03%** | 0.83% | **0.67%** | 10.3% | 0.05% | 0.04° | 0.30% | `Healthy` | 4.73 |
| `euroc_V1_02_medium` | `mast3r_mono` | **0.376** | **3.54%** | 2.42% | **1.54%** | 7.0% | 0.23% | 0.43° | 32.62% | `Healthy` | 6.57 |
| `euroc_V1_02_medium` | `vggt_mono` | **0.110** | **2.01%** | 4.84% | **3.14%** | 7.2% | 1.02% | 0.60° | 5.25% | `Healthy` | 8.22 |
| `euroc_V2_02_medium` | `droid_mono` | **0.086** | **1.89%** | 2.40% | **1.93%** | 12.4% | 0.05% | 0.16° | 0.76% | `Healthy` | 7.28 |
| `euroc_V2_02_medium` | `droid_stereo` | **0.089** | **1.90%** | 2.46% | **2.03%** | 14.1% | 0.05% | 0.16° | 0.77% | `Healthy` | 4.77 |
| `euroc_V2_02_medium` | `mast3r_mono` | **0.259** | **3.80%** | 5.30% | **4.28%** | 17.4% | 1.20% | 0.91° | 6.66% | `Healthy` | 7.04 |
| `euroc_V2_02_medium` | `vggt_mono` | **0.096** | **1.46%** | 3.23% | **2.20%** | 7.8% | 0.90% | 0.52° | 3.56% | `Healthy` | 8.04 |
| `tum_fr1_floor` | `droid_mono` | **0.054** | **3.20%** | 10.52% | **9.60%** | 32.3% | 0.86% | 0.61° | 2.33% | `Moderate_Structural_Drift` | 3.81 |
| `tum_fr1_floor` | `droid_rgbd` | **0.057** | **3.07%** | 8.21% | **7.69%** | 25.4% | 0.34% | 0.48° | 1.14% | `Moderate_Structural_Drift` | 4.63 |
| `tum_fr1_floor` | `mast3r_mono` | **0.135** | **6.80%** | 10.53% | **9.55%** | 30.4% | 0.39% | 0.66° | 6.73% | `Moderate_Structural_Drift` | 3.12 |
| `tum_fr1_floor` | `vggt_mono` | **0.069** | **1.74%** | 16.76% | **11.40%** | 8.7% | 3.69% | 1.96° | 5.85% | `Severe_Collapse` | 3.73 |
| `tum_fr1_plant` | `droid_mono` | **0.047** | **1.75%** | 13.88% | **13.15%** | 40.1% | 1.79% | 0.58° | 32.05% | `Moderate_Structural_Drift` | 7.59 |
| `tum_fr1_plant` | `droid_rgbd` | **0.050** | **1.25%** | 6.35% | **6.00%** | 38.2% | 0.30% | 0.36° | 1.65% | `Moderate_Structural_Drift` | 6.30 |
| `tum_fr1_plant` | `mast3r_mono` | **0.113** | **6.66%** | 5.55% | **4.75%** | 19.6% | 0.96% | 0.78° | 3.51% | `Healthy` | 6.45 |
| `tum_fr1_plant` | `vggt_mono` | **0.040** | **1.50%** | 4.27% | **3.69%** | 17.1% | 0.92% | 1.21° | 2.58% | `Healthy` | 6.15 |
| `tum_fr1_room` | `droid_mono` | **0.042** | **2.60%** | 11.31% | **9.48%** | 19.4% | 7.91% | 2.05° | 7.76% | `Severe_Collapse` | 5.21 |
| `tum_fr1_room` | `droid_rgbd` | **0.035** | **0.88%** | 6.30% | **5.54%** | 19.9% | 0.56% | 2.30° | 4.79% | `Early_Smooth_Drift` | 5.89 |
| `tum_fr1_room` | `mast3r_mono` | **0.093** | **5.88%** | 8.01% | **7.52%** | 32.2% | 2.63% | 0.77° | 2.98% | `Moderate_Combined_Drift` | 6.30 |
| `tum_fr1_room` | `vggt_mono` | **0.058** | **2.76%** | 9.40% | **7.16%** | 14.3% | 4.36% | 2.54° | 7.06% | `Moderate_Combined_Drift` | 6.18 |
| `tum_fr2_desk` | `droid_mono` | **0.053** | **1.73%** | 8.70% | **7.18%** | 14.5% | 0.78% | 0.45° | 4.47% | `Moderate_Structural_Drift` | 4.58 |
| `tum_fr2_desk` | `droid_rgbd` | **0.051** | **1.65%** | 6.17% | **5.12%** | 14.5% | 0.45% | 0.71° | 3.25% | `Healthy_HighClutter` | 4.71 |
| `tum_fr2_desk` | `mast3r_mono` | **0.162** | **1.82%** | 36.24% | **32.86%** | 37.2% | 4.03% | 3.44° | 16.58% | `Severe_Collapse` | 3.77 |
| `tum_fr2_desk` | `vggt_mono` | **0.059** | **2.13%** | 11.09% | **9.86%** | 26.8% | 0.41% | 0.57° | 3.10% | `Moderate_Structural_Drift` | 6.79 |
| `tum_fr2_large_no_loop` | `droid_mono` | **0.073** | **3.41%** | 8.96% | **7.77%** | 28.1% | 1.27% | 0.57° | 2.53% | `Moderate_Structural_Drift` | 5.65 |
| `tum_fr2_large_no_loop` | `droid_rgbd` | **0.101** | **4.17%** | 10.24% | **8.87%** | 23.2% | 0.68% | 0.78° | 9.46% | `Moderate_Structural_Drift` | 4.72 |
| `tum_fr2_large_no_loop` | `mast3r_mono` | **0.278** | **20.29%** | 8.14% | **7.10%** | 23.6% | 1.18% | 1.24° | 3.37% | `Moderate_Structural_Drift` | 5.54 |
| `tum_fr2_large_no_loop` | `vggt_mono` | **0.326** | **11.22%** | 12.87% | **10.53%** | 16.8% | 2.77% | 1.50° | 4.13% | `Moderate_Combined_Drift` | 5.91 |
| `tum_fr3_long_office` | `droid_mono` | **0.045** | **4.09%** | 8.12% | **7.22%** | 17.9% | 0.52% | 0.63° | 1.18% | `Moderate_Structural_Drift` | 6.59 |
| `tum_fr3_long_office` | `droid_rgbd` | **0.023** | **1.52%** | 8.73% | **7.63%** | 19.5% | 0.13% | 0.36° | 1.11% | `Moderate_Structural_Drift` | 5.09 |
| `tum_fr3_long_office` | `mast3r_mono` | **0.207** | **11.16%** | 12.02% | **10.66%** | 23.9% | 1.37% | 2.33° | 7.09% | `Moderate_Combined_Drift` | 5.62 |
| `tum_fr3_long_office` | `vggt_mono` | **0.111** | **2.67%** | 6.62% | **5.54%** | 16.4% | 1.41% | 1.00° | 4.03% | `Healthy` | 6.34 |
