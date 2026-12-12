# Phase 3 Bonus C4: SMdataset Real Corridor 4-SLAM Comparison (`FAST-LIVO2` vs `DROID` vs `MASt3R` vs `VGGT-SLAM 2.0`)

| Scene | SLAM | Ghost (%) | Filt AUC (%) | Gap (%z) | Curl (%) | $K_{\text{riem}}$ (°) | Sim3Def (%) | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `1116` | `FAST-LIVO2` | **1.91%** | **1.46%** | 10.4% | 0.00% | 0.00° | 0.94% | `Healthy` |
| `1116` | `DROID-SLAM` | **3.94%** | **3.06%** | 10.8% | 0.00% | 0.00° | 0.75% | `Healthy` |
| `1116` | `MASt3R-SLAM` | **12.56%** | **7.88%** | 10.6% | 0.00% | 0.00° | 2.67% | `Moderate_Structural_Drift` |
| `1116` | `VGGT-SLAM 2.0` | **13.41%** | **9.84%** | 9.4% | 0.00% | 0.00° | 2.22% | `Moderate_Structural_Drift` |
| `Eohakdang_roof` | `FAST-LIVO2` | **1.90%** | **1.42%** | 9.9% | 0.00% | 0.00° | 0.43% | `Healthy` |
| `Eohakdang_roof` | `DROID-SLAM` | **5.91%** | **4.39%** | 10.1% | 0.00% | 0.00° | 1.74% | `Healthy_Dynamic_Scene` |
| `Eohakdang_roof` | `MASt3R-SLAM` | **19.05%** | **14.69%** | 10.6% | 0.00% | 0.00° | 2.88% | `Severe_Structural_Tear` |
| `Eohakdang_roof` | `VGGT-SLAM 2.0` | **21.99%** | **17.45%** | 10.7% | 0.00% | 0.00° | 3.33% | `Severe_Structural_Tear` |
