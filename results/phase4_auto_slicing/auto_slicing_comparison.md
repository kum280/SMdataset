# Zero-GT Automatic Submap Slicing Criteria Comparison (14 Real Sequences + 3 Stress Tests)

## 1. Physics Validation (Pre-SLAM Optical-Flow `U` vs True-GT 3D Dimensionless Motion `ψ_GT` on 11 EuRoC + TUM Sequences)
- **Optical-Flow `U_total` vs True-GT `ψ_total`**: Spearman **ρ = +0.800** (p = 0.00311), Pearson **r = +0.752**
- **Raw Time `Duration` vs True-GT `ψ_total`**: Spearman ρ = +0.364 (weaker because speed & depth vary wildly across domains!)
- **Within-Sequence 1-sec Step Tracking (`Δu` vs `Δψ_GT`)**: Mean Spearman **ρ = +0.647** across 11 sequences

## 2. Head-to-Head Summary Across 14 Heterogeneous Sequences (Zero Per-Dataset Tuning)
| Criterion | Valid 3-Overlap Seqs (`>= 2` triangles) | Submap Visual-Turnover Uniformity (CV ↓) | Submap True-GT Motion Uniformity (`ψ_GT` CV ↓) | Mid-Run 25s Pause Dead Submaps (↓) | Extreme Short 8s Handling | Extreme Long 650s Submaps |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **M1: Fixed Time (`30s / 10s`)** | 11/14 | 0.162 | 0.205 | 0 | FAILED (1) | 64 sub (30.0s) |
| **M2: Active-Time Clamped** | 14/14 | 0.153 | 0.195 | 0 | TOO_SHORT (0) | 64 sub (29.9s) |
| **M3: Dimensionless Scene Turnover (`U`)** | **14/14** | **0.029** | **0.203** | **0** | **TOO_SHORT** (`U=1.39`) | **58 sub (32.7s)** |

## 3. Per-Sequence Breakdown
| Sequence | Domain | Dur (s) | `U_total` (FOV) | `U/s` | M1 Fixed (`sub/tri`) | M2 Active-Time (`sub/tri`, W) | **M3 Scene-Turnover (`sub/tri`, U_win, avg W)** | GT `ψ` CV (M2 → M3) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `euroc_MH_01_easy` | EuRoC_MAV | 181.8 | 32.1 | 0.18 | 17/13 (OK) | 17/13 (30s) | **15/13** (`U=6.0`, 34.5s) | 0.34 → **0.25** |
| `euroc_MH_03_medium` | EuRoC_MAV | 130.7 | 37.0 | 0.28 | 12/10 (OK) | 11/9 (30s) | **17/15** (`U=6.0`, 20.1s) | 0.20 → **0.15** |
| `euroc_MH_05_difficult` | EuRoC_MAV | 109.5 | 19.8 | 0.18 | 9/7 (OK) | 9/7 (30s) | **8/6** (`U=6.0`, 30.1s) | 0.17 → **0.10** |
| `euroc_V1_02_medium` | EuRoC_MAV | 81.0 | 37.0 | 0.46 | 7/5 (OK) | 7/5 (27s) | **17/15** (`U=6.0`, 12.0s) | 0.08 → **0.09** |
| `euroc_V2_02_medium` | EuRoC_MAV | 113.1 | 47.2 | 0.42 | 10/8 (OK) | 10/8 (30s) | **22/20** (`U=6.0`, 13.7s) | 0.10 → **0.09** |
| `tum_fr1_floor` | TUM_RGBD | 46.3 | 13.8 | 0.30 | 3/1 (FEW_SUBMAPS) | 7/5 (15s) | **7/5** (`U=4.6`, 14.8s) | 0.11 → **0.11** |
| `tum_fr1_plant` | TUM_RGBD | 38.0 | 15.5 | 0.41 | 2/0 (FEW_SUBMAPS) | 7/5 (13s) | **7/5** (`U=5.2`, 12.6s) | 0.06 → **0.04** |
| `tum_fr1_room` | TUM_RGBD | 45.3 | 23.3 | 0.51 | 3/1 (FEW_SUBMAPS) | 7/5 (15s) | **10/8** (`U=6.0`, 11.4s) | 0.05 → **0.08** |
| `tum_fr2_desk` | TUM_RGBD | 98.8 | 13.9 | 0.14 | 8/6 (OK) | 8/6 (30s) | **7/5** (`U=4.7`, 32.6s) | 0.18 → **0.17** |
| `tum_fr2_large_no_loop` | TUM_RGBD | 111.9 | 30.4 | 0.27 | 10/8 (OK) | 10/8 (30s) | **14/12** (`U=6.0`, 21.7s) | 0.79 → **1.04** |
| `tum_fr3_long_office` | TUM_RGBD | 87.1 | 14.7 | 0.17 | 7/5 (OK) | 7/5 (29s) | **7/5** (`U=4.9`, 27.3s) | 0.05 → **0.11** |
| `SM_Eohakdang1116` | SMdataset_Walk | 125.7 | 10.7 | 0.09 | 11/9 (OK) | 11/9 (30s) | **7/5** (`U=3.6`, 39.3s) | N/A |
| `SM_Eohakdang_roof` | SMdataset_Walk | 227.9 | 19.8 | 0.09 | 21/19 (OK) | 21/19 (30s) | **8/6** (`U=6.0`, 64.6s) | N/A |
| `SM_ch_5th` | SMdataset_Walk | 126.2 | 19.1 | 0.15 | 11/9 (OK) | 11/9 (30s) | **8/6** (`U=6.0`, 40.7s) | N/A |
