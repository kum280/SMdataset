# Phase 3 Bonus C4: SMdataset Real Corridor 4-SLAM Comparison (`FAST-LIVO2` vs `DROID` vs `MASt3R` vs `VGGT-SLAM 2.0`)

> Card A columns (`Curl`, `Harm`, `K_riem`) incorporate the full 3-component bridge + revisit-loop Hodge audit (`results/card_a_hodge_3comp/`) where available (`—` indicates `F=0` no bridge run yet). Unified `Status` requires **both** Card A and Card B to pass.

| Scene | SLAM | Ghost (%) | Filt AUC (%) | Gap (%z) | Curl (%) | $H_{\text{weyl}}$ (%) | $K_{\text{riem}}$ (°) | Sim3Def (%) | Unified Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `1116` | `FAST-LIVO2` | **1.91%** | **1.46%** | 10.4% | 0.12% | 0.00% | 0.19° | 0.94% | `Healthy` |
| `1116` | `DROID-SLAM` | **3.94%** | **3.06%** | 10.8% | 0.13% | 0.00% | 0.12° | 0.75% | `Healthy` |
| `1116` | `MASt3R-SLAM` | **12.56%** | **7.88%** | 10.6% | 0.20% | 0.00% | 0.54° | 2.67% | `Moderate_Structural_Drift` |
| `1116` | `VGGT-SLAM 2.0` | **13.41%** | **9.84%** | 9.4% | — | — | — | 2.22% | `Moderate_Structural_Drift` *(Card B only)* |
| `Eohakdang_roof` | `FAST-LIVO2` | **1.90%** | **1.42%** | 9.9% | 0.33% | 0.06% | 2.80° (max 15.6°) | 0.43% | `Early_Smooth_Drift` |
| `Eohakdang_roof` | `DROID-SLAM` | **5.91%** | **4.39%** | 10.1% | 0.34% | 0.11% | 0.27° | 1.74% | `Healthy` |
| `Eohakdang_roof` | `MASt3R-SLAM` | **19.05%** | **14.69%** | 10.6% | 0.74% | 1.67% | 0.94° | 2.88% | `Severe_Structural_Tear` |
| `Eohakdang_roof` | `VGGT-SLAM 2.0` | **21.99%** | **17.45%** | 10.7% | — | — | — | 3.33% | `Severe_Structural_Tear` *(Card B only)* |
