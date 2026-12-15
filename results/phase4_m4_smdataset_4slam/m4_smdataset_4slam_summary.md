# Phase 4: SMdataset Real-World 4-SLAM Evaluation under M4 (Raw-Measurement Topo Anchor)

Zero-GT, Single-SLAM independent evaluation across **4 heterogeneous SLAMs** (`FAST-LIVO2`, `DROID-SLAM`, `MASt3R-SLAM`, `VGGT-SLAM 2.0`) on `Eohakdang1116` (corridor) and `Eohakdang_roof` (closed loop) using the exact same M4 Good-Cover submap slicing rule.

| Scene | SLAM | Submaps | Card B Ghost (%) *(Leg→M4)* | Filt AUC (%) | Card A Curl (%) | $K_{\text{riem}}$ (°) | Sim3Def (%) | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Eohakdang1116` | `FAST-LIVO2` | 7 | **1.68%** | **1.31%** | 0.49% | 0.04° | 0.98% | `Healthy` |
| `Eohakdang1116` | `DROID-SLAM` | 7 | **2.44%** | **1.72%** | 0.07% | 0.43° | 0.64% | `Healthy` |
| `Eohakdang1116` | `MASt3R-SLAM` | 7 | **15.31%** | **13.56%** | 1.14% | 1.70° | 2.51% | `Severe_Structural_Tear` |
| `Eohakdang1116` | `VGGT-SLAM 2.0` | 7 | **9.07%** | **6.74%** | 1.44% | 0.33° | 1.78% | `Moderate_Structural_Drift` |
| `Eohakdang_roof` | `FAST-LIVO2` | 8 | 1.90% → **4.97%** | **4.26%** | 0.51% | 1.91° | 1.62% | `Healthy` |
| `Eohakdang_roof` | `DROID-SLAM` | 8 | 5.91% → **1.92%** | **1.42%** | 0.12% | 0.40° | 0.52% | `Healthy` |
| `Eohakdang_roof` | `MASt3R-SLAM` | 8 | 19.05% → **12.86%** | **9.99%** | 0.81% | 0.89° | 1.44% | `Moderate_Structural_Drift` |
| `Eohakdang_roof` | `VGGT-SLAM 2.0` | 8 | 21.99% → **14.96%** | **12.10%** | 0.66% | 0.94° | 3.27% | `Moderate_Structural_Drift` |
