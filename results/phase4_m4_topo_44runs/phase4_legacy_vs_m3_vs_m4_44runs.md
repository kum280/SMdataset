# Full 44-Run 3-Way Slicing Comparison: Legacy (Time) vs M3 (Optical-Flow FOV) vs M4 (Raw-Measurement Topo Anchor) (44 Runs)

## 1. Combined 44 Runs — Dimensionless GT Scale Drift Correlation & Rel-ATE (%L) & Pairwise Acc
| Metric | Legacy ρ_Scale | M3 ρ_Scale | **M4 ρ_Scale** | Legacy PairAcc | M3 PairAcc | **M4 PairAcc** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Card B Ghost (%)** | +0.586 | +0.578 | **+0.486** | 82.6% | 69.6% | **71.7%** |
| **Card B FiltAUC (%)** | +0.580 | +0.571 | **+0.467** | 78.3% | 73.9% | **73.9%** |
| **Card A Curl (%)** | +0.275 | +0.471 | **+0.429** | 80.4% | 84.8% | **76.1%** |
| **Card A K_riem (°)** | +0.314 | +0.469 | **+0.446** | 84.8% | 78.3% | **87.0%** |
| **Card A Sim3Defect (%)** | +0.209 | +0.493 | **+0.443** | 87.0% | 87.0% | **87.0%** |

## 2. EuRoC MAV (20 Runs — Main Benchmark)
| Metric | Legacy ρ_ATE | M3 ρ_ATE | **M4 ρ_ATE** | Legacy ρ_Scale | M3 ρ_Scale | **M4 ρ_Scale** | Legacy PairAcc | M3 PairAcc | **M4 PairAcc** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Card B Ghost (%)** | +0.574 | +0.475 | **+0.503** | +0.630 | +0.493 | **+0.405** | 90.5% | 81.0% | **85.7%** |
| **Card B FiltAUC (%)** | +0.570 | +0.459 | **+0.497** | +0.553 | +0.439 | **+0.320** | 85.7% | 85.7% | **90.5%** |
| **Card A Curl (%)** | +0.715 | +0.593 | **+0.752** | +0.520 | +0.562 | **+0.413** | 95.2% | 90.5% | **85.7%** |
| **Card A K_riem (°)** | +0.742 | +0.837 | **+0.808** | +0.460 | +0.509 | **+0.484** | 95.2% | 90.5% | **95.2%** |
| **Card A Sim3Defect (%)** | +0.411 | +0.673 | **+0.802** | +0.269 | +0.638 | **+0.660** | 90.5% | 90.5% | **100.0%** |

## 3. TUM RGB-D (24 Runs — Close-Range Stress Test)
| Metric | Legacy ρ_ATE | M3 ρ_ATE | **M4 ρ_ATE** | Legacy ρ_Scale | M3 ρ_Scale | **M4 ρ_Scale** | Legacy PairAcc | M3 PairAcc | **M4 PairAcc** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Card B Ghost (%)** | +0.516 | +0.464 | **+0.327** | +0.397 | +0.442 | **+0.222** | 76.0% | 60.0% | **60.0%** |
| **Card B FiltAUC (%)** | +0.516 | +0.464 | **+0.308** | +0.444 | +0.442 | **+0.240** | 72.0% | 64.0% | **60.0%** |
| **Card A Curl (%)** | +0.290 | +0.355 | **+0.350** | +0.239 | +0.337 | **+0.243** | 68.0% | 80.0% | **68.0%** |
| **Card A K_riem (°)** | +0.363 | +0.356 | **+0.355** | +0.140 | +0.220 | **+0.201** | 76.0% | 68.0% | **80.0%** |
| **Card A Sim3Defect (%)** | +0.199 | +0.397 | **+0.323** | +0.065 | +0.255 | **+0.107** | 84.0% | 84.0% | **76.0%** |

## 4. Path-Normalized Rel-ATE (%L) & Unified Composite Score (Card A + Card B)
| Scope / Metric | Legacy (Time) | M3 (Optical-Flow FOV) | **M4 (Raw-Measurement Topo Anchor)** |
| :--- | :---: | :---: | :---: |
| **ALL 44 Runs — Composite (`ρ_RelATE`)** | +0.679 (`p<0.0001`) | +0.679 (`p<0.0001`) | **+0.764 (`p<0.0001`)** |
| **ALL 44 Runs — Card A Curl (`ρ_RelATE`)** | +0.257 (`p=0.0917`) | +0.450 (`p=0.0022`) | **+0.560 (`p=0.0001`)** |
| **EuRoC 20 Runs — Composite (`ρ_RelATE`)** | +0.688 (`p=0.0008`) | +0.642 (`p=0.0023`) | **+0.895 (`p<0.0001`)** |
| **EuRoC 20 Runs — Composite (`ρ_ATE`)** | +0.634 (`p=0.0027`) | +0.577 (`p=0.0077`) | **+0.840 (`p<0.0001`)** |
| **EuRoC 20 Runs — Composite (`ρ_Scale`)** | +0.510 (`p=0.0217`) | +0.553 (`p=0.0114`) | **+0.612 (`p=0.0041`)** |
| **EuRoC 20 Runs — Card A Sim3Defect (`All-Pair Acc`)** | 82.1% (23/28) | 89.3% (25/28) | **100.0% (28/28)** |
| **TUM 24 Runs — Composite (`ρ_RelATE`)** | **+0.458** (`p=0.0243`) | +0.400 (`p=0.0527`) | +0.376 (`p=0.0700`) |
