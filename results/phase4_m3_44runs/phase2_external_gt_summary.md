# Phase 2C / 3: True External Ground-Truth Validation (WeylTopo V2.2 vs Standard GT-Free Baselines)

## 1. Overall Combined External True-GT Rank Correlation

Evaluated **44 runs** across **11 sequences**.

> **Cross-Scale Normalization Note**: Because pooled runs span 2 m desktop rooms (`TUM`) and 50–130 m aerial halls (`EuRoC`), raw metric `ATE (m)` suffers from **Simpson's paradox** across datasets. Path-normalized **`Rel-ATE (%L)`** and **stratified per-benchmark tables (§1B)** provide scale-consistent evaluation.

| Metric (Zero-GT, Single-SLAM) | Spearman $\rho$ vs Rel-ATE (%L) ($p$) | Spearman $\rho$ vs GT ATE (m) ($p$) | Kendall $\tau$ (ATE) | Spearman $\rho$ vs GT Scale ($p$) | Pairwise Acc (All / $|\Delta\text{ATE}|\ge 2\text{cm}$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **WeylTopo_CardB_Ghost** | **+0.656 (0.0000)** | **-0.048 (0.7577)** | **-0.032** | **+0.578 (0.0000)** | **67.2% (43/64) / 69.6% (32/46)** |
| **WeylTopo_CardB_FiltrationAUC** | **+0.663 (0.0000)** | **-0.077 (0.6182)** | **-0.051** | **+0.571 (0.0001)** | **70.3% (45/64) / 73.9% (34/46)** |
| **WeylTopo_CardA_Sim3Defect** | **+0.590 (0.0000)** | **+0.298 (0.0493)** | **+0.184** | **+0.493 (0.0007)** | **81.2% (52/64) / 87.0% (40/46)** |
| **WeylTopo_CardA_Riem** | **+0.601 (0.0000)** | **+0.304 (0.0451)** | **+0.230** | **+0.469 (0.0013)** | **75.0% (48/64) / 78.3% (36/46)** |
| **WeylTopo_CardA_Curl** | **+0.450 (0.0022)** | **+0.330 (0.0286)** | **+0.227** | **+0.471 (0.0013)** | **78.1% (50/64) / 84.8% (39/46)** |
| Baseline_Merged_MME | -0.354 (0.0184) | +0.423 (0.0042) | +0.286 | -0.094 (0.5420) | 64.1% (41/64) / 60.9% (28/46) |
| Baseline_Merged_MPV | -0.239 (0.1174) | +0.504 (0.0005) | +0.341 | -0.009 (0.9522) | 73.4% (47/64) / 73.9% (34/46) |
| Baseline_Merged_Thick | -0.249 (0.1033) | +0.504 (0.0005) | +0.343 | +0.007 (0.9623) | 73.4% (47/64) / 73.9% (34/46) |
| Baseline_Single_MME | -0.211 (0.1700) | -0.051 (0.7443) | -0.032 | -0.088 (0.5709) | 51.6% (33/64) / 50.0% (23/46) |
| Baseline_Single_Thick | -0.083 (0.5911) | +0.013 (0.9316) | +0.021 | +0.043 (0.7803) | 62.5% (40/64) / 63.0% (29/46) |

## 1B. Stratified Benchmark: `EuRoC_MAV`

Evaluated **20 runs** across **5 sequences**.

| Metric (Zero-GT, Single-SLAM) | Spearman $\rho$ vs Rel-ATE (%L) ($p$) | Spearman $\rho$ vs GT ATE (m) ($p$) | Kendall $\tau$ (ATE) | Spearman $\rho$ vs GT Scale ($p$) | Pairwise Acc (All / $|\Delta\text{ATE}|\ge 2\text{cm}$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **WeylTopo_CardB_Ghost** | **+0.518 (0.0192)** | **+0.475 (0.0344)** | **+0.339** | **+0.493 (0.0271)** | **78.6% (22/28) / 81.0% (17/21)** |
| **WeylTopo_CardB_FiltrationAUC** | **+0.482 (0.0316)** | **+0.459 (0.0418)** | **+0.318** | **+0.439 (0.0527)** | **82.1% (23/28) / 85.7% (18/21)** |
| **WeylTopo_CardA_Sim3Defect** | **+0.741 (0.0002)** | **+0.673 (0.0011)** | **+0.476** | **+0.638 (0.0025)** | **89.3% (25/28) / 90.5% (19/21)** |
| **WeylTopo_CardA_Riem** | **+0.809 (0.0000)** | **+0.837 (0.0000)** | **+0.684** | **+0.509 (0.0218)** | **92.9% (26/28) / 90.5% (19/21)** |
| **WeylTopo_CardA_Curl** | **+0.673 (0.0011)** | **+0.593 (0.0059)** | **+0.402** | **+0.562 (0.0098)** | **85.7% (24/28) / 90.5% (19/21)** |
| Baseline_Merged_MME | +0.116 (0.6266) | +0.139 (0.5605) | +0.095 | +0.204 (0.3871) | 67.9% (19/28) / 61.9% (13/21) |
| Baseline_Merged_MPV | +0.236 (0.3159) | +0.302 (0.1949) | +0.201 | +0.227 (0.3357) | 71.4% (20/28) / 66.7% (14/21) |
| Baseline_Merged_Thick | +0.246 (0.2957) | +0.320 (0.1693) | +0.222 | +0.271 (0.2484) | 75.0% (21/28) / 71.4% (15/21) |
| Baseline_Single_MME | +0.286 (0.2217) | +0.098 (0.6816) | +0.053 | +0.149 (0.5310) | 64.3% (18/28) / 66.7% (14/21) |
| Baseline_Single_Thick | +0.453 (0.0449) | +0.289 (0.2166) | +0.222 | +0.188 (0.4274) | 67.9% (19/28) / 66.7% (14/21) |

## 1B. Stratified Benchmark: `TUM_RGBD`

Evaluated **24 runs** across **6 sequences**.

| Metric (Zero-GT, Single-SLAM) | Spearman $\rho$ vs Rel-ATE (%L) ($p$) | Spearman $\rho$ vs GT ATE (m) ($p$) | Kendall $\tau$ (ATE) | Spearman $\rho$ vs GT Scale ($p$) | Pairwise Acc (All / $|\Delta\text{ATE}|\ge 2\text{cm}$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **WeylTopo_CardB_Ghost** | **+0.480 (0.0176)** | **+0.464 (0.0225)** | **+0.319** | **+0.442 (0.0307)** | **58.3% (21/36) / 60.0% (15/25)** |
| **WeylTopo_CardB_FiltrationAUC** | **+0.480 (0.0175)** | **+0.464 (0.0225)** | **+0.319** | **+0.442 (0.0307)** | **61.1% (22/36) / 64.0% (16/25)** |
| **WeylTopo_CardA_Sim3Defect** | **+0.287 (0.1746)** | **+0.397 (0.0551)** | **+0.275** | **+0.255 (0.2296)** | **75.0% (27/36) / 84.0% (21/25)** |
| **WeylTopo_CardA_Riem** | **+0.334 (0.1107)** | **+0.356 (0.0872)** | **+0.275** | **+0.220 (0.3016)** | **61.1% (22/36) / 68.0% (17/25)** |
| **WeylTopo_CardA_Curl** | **+0.344 (0.0993)** | **+0.355 (0.0889)** | **+0.261** | **+0.337 (0.1079)** | **72.2% (26/36) / 80.0% (20/25)** |
| Baseline_Merged_MME | -0.018 (0.9341) | +0.064 (0.7651) | +0.051 | +0.180 (0.4000) | 61.1% (22/36) / 60.0% (15/25) |
| Baseline_Merged_MPV | +0.031 (0.8845) | +0.191 (0.3705) | +0.123 | +0.210 (0.3236) | 75.0% (27/36) / 80.0% (20/25) |
| Baseline_Merged_Thick | +0.020 (0.9277) | +0.157 (0.4652) | +0.094 | +0.241 (0.2569) | 72.2% (26/36) / 76.0% (19/25) |
| Baseline_Single_MME | -0.415 (0.0436) | -0.345 (0.0985) | -0.239 | -0.150 (0.4829) | 41.7% (15/36) / 36.0% (9/25) |
| Baseline_Single_Thick | -0.366 (0.0784) | -0.256 (0.2279) | -0.152 | -0.034 (0.8750) | 58.3% (21/36) / 60.0% (15/25) |

## 2. Per-Run Breakdown (True GT vs WeylTopo V2.2 3-Axis Profile vs Baselines)

| Sequence | SLAM | **GT ATE Sim3 (m)** | **GT Scale (%)** | Ghost (%) | Filt AUC (%) | Gap (%z) | Curl (%) | $K_{\text{riem}}$ (°) | Sim3Def (%) | Status | Single Thick (cm) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `euroc_MH_01_easy` | `droid_mono` | **0.122** | **1.05%** | 2.03% | **1.53%** | 12.5% | 1.12% | 0.44° | 2.45% | `Healthy` | 6.17 |
| `euroc_MH_01_easy` | `droid_stereo` | **0.106** | **0.99%** | 3.07% | **2.69%** | 14.2% | 0.32% | 0.27° | 1.42% | `Healthy` | 5.02 |
| `euroc_MH_01_easy` | `mast3r_mono` | **0.289** | **2.69%** | 2.53% | **1.88%** | 10.7% | 1.42% | 0.56° | 4.32% | `Healthy` | 5.69 |
| `euroc_MH_01_easy` | `vggt_mono` | **0.193** | **0.52%** | 6.26% | **5.42%** | 23.3% | 2.62% | 0.89° | 6.30% | `Early_Smooth_Drift` | 6.65 |
| `euroc_MH_03_medium` | `droid_mono` | **0.138** | **1.23%** | 3.23% | **2.57%** | 25.2% | 0.66% | 0.23° | 1.01% | `Healthy` | 3.77 |
| `euroc_MH_03_medium` | `droid_stereo` | **0.138** | **1.20%** | 2.41% | **2.10%** | 25.1% | 0.24% | 0.33° | 1.55% | `Healthy` | 3.80 |
| `euroc_MH_03_medium` | `mast3r_mono` | **0.597** | **7.50%** | 4.61% | **3.75%** | 14.8% | 2.23% | 1.72° | 6.31% | `Early_Smooth_Drift` | 5.52 |
| `euroc_MH_03_medium` | `vggt_mono` | **0.201** | **1.64%** | 4.75% | **3.74%** | 14.9% | 1.81% | 1.22° | 5.00% | `Healthy` | 6.80 |
| `euroc_MH_05_difficult` | `droid_mono` | **0.128** | **1.06%** | 5.20% | **4.50%** | 22.4% | 0.46% | 0.67° | 0.88% | `Healthy` | 6.13 |
| `euroc_MH_05_difficult` | `droid_stereo` | **0.127** | **1.01%** | 4.76% | **4.12%** | 20.9% | 0.24% | 0.62° | 0.82% | `Healthy` | 4.43 |
| `euroc_MH_05_difficult` | `mast3r_mono` | **0.301** | **3.42%** | 7.03% | **6.04%** | 23.5% | 2.31% | 1.41° | 3.27% | `Moderate_Combined_Drift` | 6.82 |
| `euroc_MH_05_difficult` | `vggt_mono` | **0.448** | **5.74%** | 10.88% | **9.33%** | 17.3% | 5.06% | 15.25° | 17.52% | `Severe_Collapse` | 7.58 |
| `euroc_V1_02_medium` | `droid_mono` | **0.094** | **1.07%** | 2.46% | **2.08%** | 15.4% | 0.23% | 0.17° | 0.98% | `Healthy` | 5.61 |
| `euroc_V1_02_medium` | `droid_stereo` | **0.094** | **1.03%** | 1.84% | **1.52%** | 14.0% | 0.18% | 0.19° | 0.93% | `Healthy` | 3.98 |
| `euroc_V1_02_medium` | `mast3r_mono` | **0.376** | **3.54%** | 7.41% | **4.74%** | 7.3% | 0.98% | 0.76° | 5.16% | `Healthy` | 5.48 |
| `euroc_V1_02_medium` | `vggt_mono` | **0.110** | **2.01%** | 9.10% | **6.68%** | 9.2% | 2.63% | 0.77° | 5.24% | `Moderate_Combined_Drift` | 5.66 |
| `euroc_V2_02_medium` | `droid_mono` | **0.086** | **1.89%** | 4.36% | **3.59%** | 14.2% | 0.81% | 0.17° | 1.34% | `Healthy` | 6.06 |
| `euroc_V2_02_medium` | `droid_stereo` | **0.089** | **1.90%** | 3.82% | **3.11%** | 13.0% | 0.83% | 0.17° | 1.34% | `Healthy` | 4.06 |
| `euroc_V2_02_medium` | `mast3r_mono` | **0.259** | **3.80%** | 10.01% | **8.02%** | 12.0% | 1.11% | 1.28° | 10.01% | `Moderate_Structural_Drift` | 5.50 |
| `euroc_V2_02_medium` | `vggt_mono` | **0.096** | **1.46%** | 5.11% | **3.90%** | 10.1% | 0.64% | 0.55° | 2.80% | `Healthy` | 5.83 |
| `tum_fr1_floor` | `droid_mono` | **0.054** | **3.20%** | 16.71% | **15.25%** | 36.5% | 0.92% | 1.19° | 5.55% | `Severe_Structural_Tear` | 3.33 |
| `tum_fr1_floor` | `droid_rgbd` | **0.057** | **3.07%** | 11.91% | **11.12%** | 30.9% | 0.42% | 0.41° | 2.55% | `Moderate_Structural_Drift` | 3.66 |
| `tum_fr1_floor` | `mast3r_mono` | **0.135** | **6.80%** | 14.89% | **12.41%** | 26.9% | 2.74% | 0.86° | 14.60% | `Moderate_Combined_Drift` | 3.25 |
| `tum_fr1_floor` | `vggt_mono` | **0.069** | **1.74%** | 11.14% | **9.62%** | 22.2% | 1.59% | 1.54° | 5.25% | `Moderate_Structural_Drift` | 3.13 |
| `tum_fr1_plant` | `droid_mono` | **0.047** | **1.75%** | 7.51% | **7.14%** | 78.7% | 0.59% | 0.54° | 38.30% | `Moderate_Structural_Drift` | 7.69 |
| `tum_fr1_plant` | `droid_rgbd` | **0.050** | **1.25%** | 5.08% | **4.85%** | 37.6% | 0.19% | 0.42° | 1.20% | `Healthy` | 6.34 |
| `tum_fr1_plant` | `mast3r_mono` | **0.113** | **6.66%** | 4.94% | **4.23%** | 39.4% | 0.85% | 0.68° | 4.96% | `Healthy` | 6.79 |
| `tum_fr1_plant` | `vggt_mono` | **0.040** | **1.50%** | 4.72% | **3.34%** | 9.6% | 1.53% | 1.16° | 2.96% | `Healthy` | 6.24 |
| `tum_fr1_room` | `droid_mono` | **0.042** | **2.60%** | 7.81% | **6.49%** | 16.7% | 5.89% | 1.84° | 5.92% | `Severe_Collapse` | 5.86 |
| `tum_fr1_room` | `droid_rgbd` | **0.035** | **0.88%** | 5.34% | **4.96%** | 26.3% | 0.78% | 1.42° | 3.08% | `Healthy` | 5.66 |
| `tum_fr1_room` | `mast3r_mono` | **0.093** | **5.88%** | 7.13% | **6.21%** | 29.7% | 3.83% | 0.84° | 5.74% | `Moderate_Combined_Drift` | 6.60 |
| `tum_fr1_room` | `vggt_mono` | **0.058** | **2.76%** | 7.26% | **5.68%** | 13.9% | 1.85% | 2.00° | 8.60% | `Early_Smooth_Drift` | 5.79 |
| `tum_fr2_desk` | `droid_mono` | **0.053** | **1.73%** | 8.48% | **7.18%** | 16.1% | 0.88% | 0.33° | 4.58% | `Moderate_Structural_Drift` | 4.50 |
| `tum_fr2_desk` | `droid_rgbd` | **0.051** | **1.65%** | 6.73% | **5.67%** | 14.8% | 0.49% | 0.61° | 2.66% | `Healthy_HighClutter` | 4.98 |
| `tum_fr2_desk` | `mast3r_mono` | **0.162** | **1.82%** | 34.25% | **29.88%** | 16.3% | 1.38% | 1.33° | 16.87% | `Severe_Structural_Tear` | 3.12 |
| `tum_fr2_desk` | `vggt_mono` | **0.059** | **2.13%** | 8.96% | **7.92%** | 18.2% | 0.91% | 0.61° | 4.06% | `Moderate_Structural_Drift` | 6.66 |
| `tum_fr2_large_no_loop` | `droid_mono` | **0.073** | **3.41%** | 12.33% | **10.43%** | 22.0% | 2.16% | 0.90° | 2.84% | `Moderate_Combined_Drift` | 5.02 |
| `tum_fr2_large_no_loop` | `droid_rgbd` | **0.101** | **4.17%** | 8.78% | **7.82%** | 19.7% | 0.46% | 0.71° | 1.61% | `Moderate_Structural_Drift` | 4.17 |
| `tum_fr2_large_no_loop` | `mast3r_mono` | **0.278** | **20.29%** | 10.66% | **8.88%** | 24.5% | 0.69% | 1.25° | 3.66% | `Moderate_Structural_Drift` | 5.47 |
| `tum_fr2_large_no_loop` | `vggt_mono` | **0.326** | **11.22%** | 13.44% | **11.17%** | 22.2% | 1.67% | 1.23° | 4.80% | `Moderate_Structural_Drift` | 5.66 |
| `tum_fr3_long_office` | `droid_mono` | **0.045** | **4.09%** | 9.35% | **8.54%** | 28.2% | 0.56% | 0.41° | 0.71% | `Moderate_Structural_Drift` | 6.38 |
| `tum_fr3_long_office` | `droid_rgbd` | **0.023** | **1.52%** | 11.36% | **10.26%** | 29.9% | 0.11% | 0.29° | 0.67% | `Moderate_Structural_Drift` | 5.19 |
| `tum_fr3_long_office` | `mast3r_mono` | **0.207** | **11.16%** | 14.89% | **12.38%** | 23.6% | 1.53% | 2.10° | 10.90% | `Moderate_Combined_Drift` | 5.22 |
| `tum_fr3_long_office` | `vggt_mono` | **0.111** | **2.67%** | 7.83% | **7.17%** | 23.2% | 1.48% | 0.95° | 5.11% | `Moderate_Structural_Drift` | 5.75 |
