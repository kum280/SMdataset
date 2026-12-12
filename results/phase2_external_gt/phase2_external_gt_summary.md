# Phase 2C / 3: True External Ground-Truth Validation (WeylTopo V2.2 vs Standard GT-Free Baselines)

## 1. Overall Combined External True-GT Rank Correlation

Evaluated **44 runs** across **11 sequences**.

| Metric (Zero-GT, Single-SLAM) | Spearman $\rho$ vs GT ATE ($p$) | Kendall $\tau$ | Spearman $\rho$ vs GT Scale ($p$) | Pairwise Acc (All / $|\Delta\text{ATE}|\ge 2\text{cm}$) |
| :--- | :---: | :---: | :---: | :---: |
| **WeylTopo_CardB_Ghost** | **-0.061 (0.6922)** | **-0.036** | **+0.174 (0.2592)** | **79.7% (51/64) / 82.6% (38/46)** |
| **WeylTopo_CardB_FiltrationAUC** | **-0.089 (0.5634)** | **-0.057** | **+0.197 (0.2005)** | **73.4% (47/64) / 78.3% (36/46)** |
| **WeylTopo_CardA_Sim3Defect** | **+0.176 (0.2536)** | **+0.121** | **+0.037 (0.8098)** | **79.7% (51/64) / 87.0% (40/46)** |
| **WeylTopo_CardA_Riem** | **+0.364 (0.0150)** | **+0.254** | **+0.136 (0.3792)** | **75.0% (48/64) / 84.8% (39/46)** |
| **WeylTopo_CardA_Curl** | **+0.449 (0.0022)** | **+0.329** | **+0.038 (0.8063)** | **76.6% (49/64) / 80.4% (37/46)** |
| Baseline_Merged_MME | +0.298 (0.0494) | +0.198 | +0.045 (0.7737) | 54.7% (35/64) / 50.0% (23/46) |
| Baseline_Merged_MPV | +0.345 (0.0217) | +0.212 | +0.059 (0.7040) | 59.4% (38/64) / 56.5% (26/46) |
| Baseline_Merged_Thick | +0.345 (0.0216) | +0.222 | +0.043 (0.7817) | 64.1% (41/64) / 60.9% (28/46) |
| Baseline_Single_MME | -0.160 (0.3004) | -0.123 | -0.388 (0.0093) | 54.7% (35/64) / 52.2% (24/46) |
| Baseline_Single_Thick | -0.017 (0.9129) | -0.009 | -0.299 (0.0483) | 62.5% (40/64) / 63.0% (29/46) |

## 1B. Stratified Benchmark: `EuRoC_MAV`

Evaluated **20 runs** across **5 sequences**.

| Metric (Zero-GT, Single-SLAM) | Spearman $\rho$ vs GT ATE ($p$) | Kendall $\tau$ | Spearman $\rho$ vs GT Scale ($p$) | Pairwise Acc (All / $|\Delta\text{ATE}|\ge 2\text{cm}$) |
| :--- | :---: | :---: | :---: | :---: |
| **WeylTopo_CardB_Ghost** | **+0.574 (0.0081)** | **+0.434** | **-0.062 (0.7962)** | **85.7% (24/28) / 90.5% (19/21)** |
| **WeylTopo_CardB_FiltrationAUC** | **+0.570 (0.0086)** | **+0.402** | **-0.065 (0.7865)** | **78.6% (22/28) / 85.7% (18/21)** |
| **WeylTopo_CardA_Sim3Defect** | **+0.411 (0.0720)** | **+0.307** | **-0.171 (0.4699)** | **82.1% (23/28) / 90.5% (19/21)** |
| **WeylTopo_CardA_Riem** | **+0.742 (0.0002)** | **+0.540** | **-0.053 (0.8256)** | **85.7% (24/28) / 95.2% (20/21)** |
| **WeylTopo_CardA_Curl** | **+0.715 (0.0004)** | **+0.536** | **-0.189 (0.4254)** | **89.3% (25/28) / 95.2% (20/21)** |
| Baseline_Merged_MME | -0.078 (0.7430) | -0.042 | +0.083 (0.7288) | 46.4% (13/28) / 38.1% (8/21) |
| Baseline_Merged_MPV | -0.044 (0.8550) | -0.053 | -0.033 (0.8899) | 53.6% (15/28) / 47.6% (10/21) |
| Baseline_Merged_Thick | -0.017 (0.9423) | -0.011 | -0.027 (0.9098) | 57.1% (16/28) / 52.4% (11/21) |
| Baseline_Single_MME | -0.004 (0.9874) | -0.032 | -0.547 (0.0125) | 71.4% (20/28) / 71.4% (15/21) |
| Baseline_Single_Thick | +0.276 (0.2397) | +0.148 | -0.514 (0.0205) | 75.0% (21/28) / 76.2% (16/21) |

## 1B. Stratified Benchmark: `TUM_RGBD`

Evaluated **24 runs** across **6 sequences**.

| Metric (Zero-GT, Single-SLAM) | Spearman $\rho$ vs GT ATE ($p$) | Kendall $\tau$ | Spearman $\rho$ vs GT Scale ($p$) | Pairwise Acc (All / $|\Delta\text{ATE}|\ge 2\text{cm}$) |
| :--- | :---: | :---: | :---: | :---: |
| **WeylTopo_CardB_Ghost** | **+0.516 (0.0098)** | **+0.348** | **+0.408 (0.0479)** | **75.0% (27/36) / 76.0% (19/25)** |
| **WeylTopo_CardB_FiltrationAUC** | **+0.516 (0.0098)** | **+0.341** | **+0.450 (0.0275)** | **69.4% (25/36) / 72.0% (18/25)** |
| **WeylTopo_CardA_Sim3Defect** | **+0.199 (0.3509)** | **+0.152** | **+0.154 (0.4727)** | **77.8% (28/36) / 84.0% (21/25)** |
| **WeylTopo_CardA_Riem** | **+0.363 (0.0808)** | **+0.275** | **+0.231 (0.2768)** | **66.7% (24/36) / 76.0% (19/25)** |
| **WeylTopo_CardA_Curl** | **+0.290 (0.1686)** | **+0.225** | **+0.288 (0.1726)** | **66.7% (24/36) / 68.0% (17/25)** |
| Baseline_Merged_MME | -0.056 (0.7961) | -0.040 | +0.129 (0.5475) | 61.1% (22/36) / 60.0% (15/25) |
| Baseline_Merged_MPV | +0.022 (0.9197) | +0.007 | +0.166 (0.4380) | 63.9% (23/36) / 64.0% (16/25) |
| Baseline_Merged_Thick | -0.010 (0.9614) | +0.007 | +0.147 (0.4932) | 69.4% (25/36) / 68.0% (17/25) |
| Baseline_Single_MME | -0.360 (0.0840) | -0.246 | -0.216 (0.3115) | 41.7% (15/36) / 36.0% (9/25) |
| Baseline_Single_Thick | -0.227 (0.2862) | -0.138 | -0.130 (0.5435) | 52.8% (19/36) / 52.0% (13/25) |

## 2. Per-Run Breakdown (True GT vs WeylTopo V2.2 3-Axis Profile vs Baselines)

| Sequence | SLAM | **GT ATE Sim3 (m)** | **GT Scale (%)** | Ghost (%) | Filt AUC (%) | Gap (%z) | Curl (%) | $K_{\text{riem}}$ (°) | Sim3Def (%) | Status | Single Thick (cm) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `euroc_MH_01_easy` | `droid_mono` | **0.122** | **7.28%** | 2.99% | **2.33%** | 13.8% | 1.55% | 0.66° | 4.25% | `Healthy_Dynamic_Scene` | 4.88 |
| `euroc_MH_01_easy` | `droid_stereo` | **0.106** | **6.84%** | 4.04% | **3.63%** | 17.7% | 1.55% | 0.79° | 5.00% | `Healthy_Dynamic_Scene` | 4.03 |
| `euroc_MH_01_easy` | `mast3r_mono` | **0.289** | **5.35%** | 7.98% | **6.30%** | 10.4% | 3.56% | 1.90° | 11.80% | `Moderate_Combined_Drift` | 6.90 |
| `euroc_MH_01_easy` | `vggt_mono` | **0.193** | **3.20%** | 5.71% | **4.67%** | 12.4% | 2.54% | 0.88° | 8.01% | `Early_Smooth_Drift` | 5.20 |
| `euroc_MH_03_medium` | `droid_mono` | **0.138** | **7.67%** | 4.08% | **3.30%** | 20.8% | 1.35% | 0.52° | 2.79% | `Healthy_Dynamic_Scene` | 3.86 |
| `euroc_MH_03_medium` | `droid_stereo` | **0.138** | **7.67%** | 3.38% | **2.86%** | 18.5% | 1.07% | 0.48° | 2.54% | `Healthy_Dynamic_Scene` | 3.86 |
| `euroc_MH_03_medium` | `mast3r_mono` | **0.597** | **5.78%** | 3.74% | **2.89%** | 14.6% | 2.23% | 1.38° | 4.16% | `Early_Smooth_Drift` | 5.51 |
| `euroc_MH_03_medium` | `vggt_mono` | **0.201** | **3.51%** | 4.81% | **3.93%** | 17.3% | 1.54% | 0.81° | 6.25% | `Healthy_Dynamic_Scene` | 7.00 |
| `euroc_MH_05_difficult` | `droid_mono` | **0.128** | **13.29%** | 3.69% | **3.00%** | 24.7% | 0.56% | 0.78° | 1.32% | `Healthy_Dynamic_Scene` | 4.42 |
| `euroc_MH_05_difficult` | `droid_stereo` | **0.127** | **13.46%** | 2.81% | **2.30%** | 20.7% | 0.48% | 0.79° | 1.45% | `Healthy_Dynamic_Scene` | 4.18 |
| `euroc_MH_05_difficult` | `mast3r_mono` | **0.301** | **2.22%** | 6.20% | **4.87%** | 13.1% | 2.09% | 0.96° | 2.52% | `Early_Smooth_Drift` | 6.62 |
| `euroc_MH_05_difficult` | `vggt_mono` | **0.448** | **2.20%** | 9.54% | **7.73%** | 13.3% | 4.56% | 2.47° | 8.65% | `Moderate_Combined_Drift` | 6.99 |
| `euroc_V1_02_medium` | `droid_mono` | **0.094** | **1.91%** | 2.02% | **1.60%** | 11.0% | 0.78% | 0.29° | 1.59% | `Healthy_Dynamic_Scene` | 6.06 |
| `euroc_V1_02_medium` | `droid_stereo` | **0.094** | **1.92%** | 1.55% | **1.31%** | 13.1% | 0.74% | 0.34° | 1.47% | `Healthy_Dynamic_Scene` | 4.37 |
| `euroc_V1_02_medium` | `mast3r_mono` | **0.376** | **10.14%** | 6.43% | **4.18%** | 7.6% | 1.92% | 0.72° | 2.43% | `Healthy` | 5.67 |
| `euroc_V1_02_medium` | `vggt_mono` | **0.110** | **1.99%** | 6.41% | **4.48%** | 7.9% | 1.97% | 0.80° | 5.55% | `Healthy` | 5.70 |
| `euroc_V2_02_medium` | `droid_mono` | **0.086** | **4.42%** | 4.86% | **3.72%** | 12.0% | 0.64% | 0.41° | 3.73% | `Healthy` | 6.58 |
| `euroc_V2_02_medium` | `droid_stereo` | **0.089** | **4.17%** | 3.01% | **2.44%** | 11.9% | 0.35% | 0.24° | 0.93% | `Healthy_Dynamic_Scene` | 4.60 |
| `euroc_V2_02_medium` | `mast3r_mono` | **0.259** | **8.59%** | 9.48% | **7.81%** | 12.2% | 3.08% | 1.34° | 10.82% | `Moderate_Combined_Drift` | 6.04 |
| `euroc_V2_02_medium` | `vggt_mono` | **0.096** | **1.60%** | 5.29% | **3.66%** | 8.3% | 1.73% | 0.87° | 4.17% | `Healthy` | 6.83 |
| `tum_fr1_floor` | `droid_mono` | **0.054** | **5.16%** | 13.27% | **11.33%** | 21.4% | 1.36% | 0.64° | 4.03% | `Moderate_Structural_Drift` | 3.80 |
| `tum_fr1_floor` | `droid_rgbd` | **0.057** | **4.96%** | 8.80% | **7.94%** | 26.3% | 0.40% | 0.59° | 2.28% | `Moderate_Structural_Drift` | 4.19 |
| `tum_fr1_floor` | `mast3r_mono` | **0.135** | **7.00%** | 13.68% | **11.18%** | 22.8% | 0.61% | 0.68° | 4.22% | `Moderate_Structural_Drift` | 2.96 |
| `tum_fr1_floor` | `vggt_mono` | **0.069** | **3.05%** | 13.34% | **9.81%** | 15.8% | 1.70% | 1.90° | 3.94% | `Moderate_Structural_Drift` | 3.97 |
| `tum_fr1_plant` | `droid_mono` | **0.047** | **4.77%** | 9.36% | **8.19%** | 16.6% | 1.50% | 0.62° | 18.54% | `Moderate_Structural_Drift` | 7.84 |
| `tum_fr1_plant` | `droid_rgbd` | **0.050** | **2.88%** | 6.70% | **6.05%** | 35.3% | 0.23% | 0.34° | 1.62% | `Moderate_Structural_Drift` | 6.48 |
| `tum_fr1_plant` | `mast3r_mono` | **0.113** | **13.56%** | 4.65% | **3.87%** | 17.8% | 0.58% | 0.58° | 1.79% | `Healthy_Dynamic_Scene` | 6.61 |
| `tum_fr1_plant` | `vggt_mono` | **0.040** | **3.10%** | 4.34% | **3.54%** | 15.4% | 1.10% | 1.39° | 5.00% | `Healthy_Dynamic_Scene` | 6.57 |
| `tum_fr1_room` | `droid_mono` | **0.042** | **2.57%** | 8.73% | **7.71%** | 23.3% | 4.41% | 1.03° | 6.58% | `Moderate_Combined_Drift` | 5.25 |
| `tum_fr1_room` | `droid_rgbd` | **0.035** | **1.94%** | 6.69% | **5.71%** | 19.7% | 0.64% | 2.01° | 3.73% | `Early_Smooth_Drift` | 6.03 |
| `tum_fr1_room` | `mast3r_mono` | **0.093** | **8.25%** | 10.90% | **8.84%** | 18.8% | 2.51% | 1.36° | 13.63% | `Moderate_Combined_Drift` | 6.27 |
| `tum_fr1_room` | `vggt_mono` | **0.058** | **4.99%** | 7.16% | **5.75%** | 13.4% | 2.91% | 1.83° | 8.25% | `Early_Smooth_Drift` | 6.17 |
| `tum_fr2_desk` | `droid_mono` | **0.053** | **2.93%** | 8.97% | **6.99%** | 14.8% | 0.86% | 0.38° | 4.61% | `Moderate_Structural_Drift` | 4.82 |
| `tum_fr2_desk` | `droid_rgbd` | **0.051** | **2.60%** | 5.94% | **4.79%** | 14.2% | 0.43% | 0.59° | 3.21% | `Healthy_Dynamic_Scene` | 4.92 |
| `tum_fr2_desk` | `mast3r_mono` | **0.162** | **7.45%** | 27.13% | **23.83%** | 26.3% | 2.13% | 1.93° | 16.50% | `Severe_Collapse` | 4.76 |
| `tum_fr2_desk` | `vggt_mono` | **0.059** | **2.94%** | 12.54% | **9.78%** | 12.8% | 1.69% | 0.82° | 5.48% | `Moderate_Structural_Drift` | 7.00 |
| `tum_fr2_large_no_loop` | `droid_mono` | **0.073** | **8.50%** | 10.35% | **8.80%** | 26.5% | 1.65% | 0.66° | 2.75% | `Moderate_Structural_Drift` | 5.58 |
| `tum_fr2_large_no_loop` | `droid_rgbd` | **0.101** | **7.78%** | 8.83% | **7.89%** | 44.1% | 0.54% | 0.81° | 4.83% | `Moderate_Structural_Drift` | 4.52 |
| `tum_fr2_large_no_loop` | `mast3r_mono` | **0.278** | **14.77%** | 10.48% | **9.31%** | 42.8% | 0.97% | 0.88° | 3.16% | `Moderate_Structural_Drift` | 5.34 |
| `tum_fr2_large_no_loop` | `vggt_mono` | **0.326** | **16.01%** | 14.07% | **12.21%** | 24.5% | 1.91% | 1.44° | 4.42% | `Moderate_Structural_Drift` | 5.69 |
| `tum_fr3_long_office` | `droid_mono` | **0.045** | **5.97%** | 7.91% | **7.06%** | 22.3% | 0.67% | 0.51° | 1.40% | `Moderate_Structural_Drift` | 6.17 |
| `tum_fr3_long_office` | `droid_rgbd` | **0.023** | **2.01%** | 9.59% | **8.29%** | 25.3% | 0.14% | 0.25° | 0.97% | `Moderate_Structural_Drift` | 5.63 |
| `tum_fr3_long_office` | `mast3r_mono` | **0.207** | **15.40%** | 12.22% | **9.88%** | 21.4% | 1.90% | 2.07° | 8.25% | `Moderate_Combined_Drift` | 4.53 |
| `tum_fr3_long_office` | `vggt_mono` | **0.111** | **4.57%** | 6.31% | **5.29%** | 16.3% | 1.04% | 0.97° | 3.56% | `Healthy_Dynamic_Scene` | 6.62 |
