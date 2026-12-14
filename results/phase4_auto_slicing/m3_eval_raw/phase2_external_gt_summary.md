# Phase 2C / 3: True External Ground-Truth Validation (WeylTopo V2.2 vs Standard GT-Free Baselines)

## 1. Overall Combined External True-GT Rank Correlation

Evaluated **16 runs** across **4 sequences**.

| Metric (Zero-GT, Single-SLAM) | Spearman $\rho$ vs GT ATE ($p$) | Kendall $\tau$ | Spearman $\rho$ vs GT Scale ($p$) | Pairwise Acc (All / $|\Delta\text{ATE}|\ge 2\text{cm}$) |
| :--- | :---: | :---: | :---: | :---: |
| **WeylTopo_CardB_Ghost** | **+0.069 (0.7991)** | **+0.059** | **+0.662 (0.0052)** | **78.3% (18/23) / 80.0% (12/15)** |
| **WeylTopo_CardB_FiltrationAUC** | **-0.063 (0.8159)** | **-0.075** | **+0.553 (0.0263)** | **78.3% (18/23) / 80.0% (12/15)** |
| **WeylTopo_CardA_Sim3Defect** | **+0.078 (0.7740)** | **+0.042** | **+0.744 (0.0009)** | **87.0% (20/23) / 86.7% (13/15)** |
| **WeylTopo_CardA_Riem** | **+0.084 (0.7574)** | **+0.092** | **+0.588 (0.0165)** | **78.3% (18/23) / 86.7% (13/15)** |
| **WeylTopo_CardA_Curl** | **+0.166 (0.5382)** | **+0.142** | **+0.832 (0.0001)** | **82.6% (19/23) / 80.0% (12/15)** |
| Baseline_Merged_MME | +0.365 (0.1645) | +0.243 | +0.462 (0.0718) | 65.2% (15/23) / 53.3% (8/15) |
| Baseline_Merged_MPV | +0.446 (0.0834) | +0.310 | +0.550 (0.0273) | 73.9% (17/23) / 66.7% (10/15) |
| Baseline_Merged_Thick | +0.440 (0.0881) | +0.310 | +0.577 (0.0194) | 69.6% (16/23) / 60.0% (9/15) |
| Baseline_Single_MME | +0.352 (0.1816) | +0.276 | +0.423 (0.1021) | 65.2% (15/23) / 53.3% (8/15) |
| Baseline_Single_Thick | +0.343 (0.1935) | +0.226 | +0.659 (0.0055) | 78.3% (18/23) / 73.3% (11/15) |

## 1B. Stratified Benchmark: `EuRoC_MAV`

Evaluated **8 runs** across **2 sequences**.

| Metric (Zero-GT, Single-SLAM) | Spearman $\rho$ vs GT ATE ($p$) | Kendall $\tau$ | Spearman $\rho$ vs GT Scale ($p$) | Pairwise Acc (All / $|\Delta\text{ATE}|\ge 2\text{cm}$) |
| :--- | :---: | :---: | :---: | :---: |
| **WeylTopo_CardB_Ghost** | **+0.731 (0.0396)** | **+0.618** | **+0.762 (0.0280)** | **81.8% (9/11) / 87.5% (7/8)** |
| **WeylTopo_CardB_FiltrationAUC** | **+0.707 (0.0501)** | **+0.545** | **+0.738 (0.0365)** | **81.8% (9/11) / 87.5% (7/8)** |
| **WeylTopo_CardA_Sim3Defect** | **+0.467 (0.2433)** | **+0.400** | **+0.905 (0.0020)** | **90.9% (10/11) / 87.5% (7/8)** |
| **WeylTopo_CardA_Riem** | **+0.898 (0.0024)** | **+0.764** | **+0.809 (0.0149)** | **100.0% (11/11) / 100.0% (8/8)** |
| **WeylTopo_CardA_Curl** | **+0.802 (0.0165)** | **+0.691** | **+0.809 (0.0149)** | **90.9% (10/11) / 87.5% (7/8)** |
| Baseline_Merged_MME | +0.359 (0.3821) | +0.255 | +0.786 (0.0208) | 81.8% (9/11) / 75.0% (6/8) |
| Baseline_Merged_MPV | +0.503 (0.2039) | +0.400 | +0.738 (0.0365) | 81.8% (9/11) / 75.0% (6/8) |
| Baseline_Merged_Thick | +0.419 (0.3013) | +0.327 | +0.762 (0.0280) | 81.8% (9/11) / 75.0% (6/8) |
| Baseline_Single_MME | +0.575 (0.1361) | +0.473 | +0.643 (0.0856) | 72.7% (8/11) / 75.0% (6/8) |
| Baseline_Single_Thick | +0.743 (0.0349) | +0.618 | +0.738 (0.0365) | 90.9% (10/11) / 87.5% (7/8) |

## 1B. Stratified Benchmark: `TUM_RGBD`

Evaluated **8 runs** across **2 sequences**.

| Metric (Zero-GT, Single-SLAM) | Spearman $\rho$ vs GT ATE ($p$) | Kendall $\tau$ | Spearman $\rho$ vs GT Scale ($p$) | Pairwise Acc (All / $|\Delta\text{ATE}|\ge 2\text{cm}$) |
| :--- | :---: | :---: | :---: | :---: |
| **WeylTopo_CardB_Ghost** | **+0.548 (0.1600)** | **+0.429** | **+0.595 (0.1195)** | **75.0% (9/12) / 71.4% (5/7)** |
| **WeylTopo_CardB_FiltrationAUC** | **+0.429 (0.2894)** | **+0.286** | **+0.309 (0.4556)** | **75.0% (9/12) / 71.4% (5/7)** |
| **WeylTopo_CardA_Sim3Defect** | **+0.667 (0.0710)** | **+0.500** | **+0.667 (0.0710)** | **83.3% (10/12) / 85.7% (6/7)** |
| **WeylTopo_CardA_Riem** | **-0.167 (0.6932)** | **-0.143** | **+0.548 (0.1600)** | **58.3% (7/12) / 71.4% (5/7)** |
| **WeylTopo_CardA_Curl** | **+0.286 (0.4927)** | **+0.214** | **+0.857 (0.0065)** | **75.0% (9/12) / 71.4% (5/7)** |
| Baseline_Merged_MME | -0.309 (0.4556) | -0.214 | +0.500 (0.2070) | 50.0% (6/12) / 28.6% (2/7) |
| Baseline_Merged_MPV | -0.143 (0.7358) | -0.071 | +0.524 (0.1827) | 66.7% (8/12) / 57.1% (4/7) |
| Baseline_Merged_Thick | -0.119 (0.7789) | -0.071 | +0.667 (0.0710) | 58.3% (7/12) / 42.9% (3/7) |
| Baseline_Single_MME | -0.071 (0.8665) | -0.071 | +0.619 (0.1017) | 58.3% (7/12) / 28.6% (2/7) |
| Baseline_Single_Thick | +0.095 (0.8225) | +0.071 | +0.619 (0.1017) | 66.7% (8/12) / 57.1% (4/7) |

## 2. Per-Run Breakdown (True GT vs WeylTopo V2.2 3-Axis Profile vs Baselines)

| Sequence | SLAM | **GT ATE Sim3 (m)** | **GT Scale (%)** | Ghost (%) | Filt AUC (%) | Gap (%z) | Curl (%) | $K_{\text{riem}}$ (°) | Sim3Def (%) | Status | Single Thick (cm) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `euroc_MH_05_difficult` | `droid_mono` | **0.128** | **1.06%** | 5.12% | **4.44%** | 22.8% | 0.47% | 0.66° | 0.88% | `Healthy_Dynamic_Scene` | 6.21 |
| `euroc_MH_05_difficult` | `droid_stereo` | **0.127** | **1.01%** | 5.28% | **4.60%** | 20.2% | 0.24% | 0.62° | 0.83% | `Healthy_Dynamic_Scene` | 4.52 |
| `euroc_MH_05_difficult` | `mast3r_mono` | **0.301** | **3.42%** | 7.03% | **6.04%** | 23.5% | 2.31% | 1.41° | 3.27% | `Moderate_Combined_Drift` | 6.82 |
| `euroc_MH_05_difficult` | `vggt_mono` | **0.448** | **5.74%** | 10.88% | **9.33%** | 17.3% | 5.06% | 15.25° | 17.52% | `Severe_Collapse` | 7.58 |
| `euroc_V1_02_medium` | `droid_mono` | **0.094** | **1.07%** | 3.18% | **2.62%** | 15.6% | 0.21% | 0.21° | 1.02% | `Healthy_Dynamic_Scene` | 5.74 |
| `euroc_V1_02_medium` | `droid_stereo` | **0.094** | **1.03%** | 2.52% | **2.20%** | 15.4% | 0.10% | 0.23° | 0.98% | `Healthy_Dynamic_Scene` | 4.23 |
| `euroc_V1_02_medium` | `mast3r_mono` | **0.376** | **3.54%** | 7.92% | **5.32%** | 7.5% | 1.11% | 0.80° | 4.46% | `Healthy` | 5.90 |
| `euroc_V1_02_medium` | `vggt_mono` | **0.110** | **2.01%** | 9.05% | **6.54%** | 8.9% | 1.29% | 0.77° | 5.57% | `Moderate_Structural_Drift` | 6.02 |
| `tum_fr1_room` | `droid_mono` | **0.042** | **2.60%** | 9.51% | **7.99%** | 21.0% | 3.75% | 1.70° | 6.26% | `Moderate_Combined_Drift` | 5.81 |
| `tum_fr1_room` | `droid_rgbd` | **0.035** | **0.88%** | 6.28% | **5.85%** | 37.6% | 0.67% | 1.42° | 3.01% | `Healthy_Dynamic_Scene` | 5.67 |
| `tum_fr1_room` | `mast3r_mono` | **0.093** | **5.88%** | 8.49% | **6.88%** | 30.1% | 2.02% | 1.43° | 8.09% | `Moderate_Combined_Drift` | 6.48 |
| `tum_fr1_room` | `vggt_mono` | **0.058** | **2.76%** | 9.15% | **7.17%** | 13.6% | 2.11% | 1.51° | 8.60% | `Moderate_Combined_Drift` | 5.87 |
| `tum_fr2_desk` | `droid_mono` | **0.053** | **1.73%** | 8.45% | **7.17%** | 16.8% | 0.87% | 0.33° | 4.58% | `Moderate_Structural_Drift` | 4.44 |
| `tum_fr2_desk` | `droid_rgbd` | **0.051** | **1.65%** | 6.47% | **5.43%** | 15.6% | 0.49% | 0.61° | 2.66% | `Healthy_Dynamic_Scene` | 4.83 |
| `tum_fr2_desk` | `mast3r_mono` | **0.162** | **1.82%** | 34.25% | **29.88%** | 16.3% | 1.38% | 1.33° | 16.87% | `Severe_Structural_Tear` | 3.12 |
| `tum_fr2_desk` | `vggt_mono` | **0.059** | **2.13%** | 8.96% | **7.92%** | 18.2% | 0.91% | 0.61° | 4.06% | `Moderate_Structural_Drift` | 6.66 |
