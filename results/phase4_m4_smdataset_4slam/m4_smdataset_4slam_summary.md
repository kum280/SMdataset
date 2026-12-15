# Phase 4: SMdataset Real-World 4-SLAM Evaluation under M4 (Raw-Measurement Topo Anchor)

Zero-GT, Single-SLAM independent evaluation across **4 heterogeneous SLAMs** (`FAST-LIVO2`, `DROID-SLAM`, `MASt3R-SLAM`, `VGGT-SLAM 2.0`) on `Eohakdang1116` (corridor), `Eohakdang_roof` (closed loop), `Eohakdang_stairs` (3D vertical staircase), and `Room_310D` (unseen blind test) using the exact same M4 Good-Cover submap slicing rule.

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
| `Eohakdang_stairs` | `FAST-LIVO2` | 5 | **41.17%** | **40.74%** | 0.00% | 0.00° | 84.72% | `Severe_Structural_Tear` |
| `Eohakdang_stairs` | `DROID-SLAM` | 5 | **9.29%** | **9.10%** | 0.78% | 0.34° | 15.86% | `Moderate_Structural_Drift` |
| `Eohakdang_stairs` | `MASt3R-SLAM` | 5 | **26.95%** | **26.58%** | 14.03% | 7.20° | 59.71% | `Severe_Collapse` |
| `Eohakdang_stairs` | `VGGT-SLAM 2.0` | 5 | **11.15%** | **10.46%** | 3.19% | 4.22° | 21.30% | `Moderate_Combined_Drift` |
| `Room_310D` | `FAST-LIVO2` | 8 | **34.86%** | **33.82%** | 0.00% | 0.00° | 92.54% | `Severe_Structural_Tear` |
| `Room_310D` | `DROID-SLAM` | 8 | **7.09%** | **6.23%** | 0.14% | 0.41° | 1.88% | `Moderate_Structural_Drift` |
| `Room_310D` | `MASt3R-SLAM` | 8 | **9.37%** | **8.01%** | 1.08% | 1.54° | 8.62% | `Moderate_Structural_Drift` |
| `Room_310D` | `VGGT-SLAM 2.0` | 8 | **8.76%** | **7.29%** | 0.87% | 0.73° | 2.49% | `Moderate_Structural_Drift` |
| `Library_basement_5Hz` | `FAST-LIVO2` | 4 | **12.19%** | **10.93%** | 16.07% | 9.24° | 37.67% | `Severe_Collapse` |
| `Library_basement_5Hz` | `DROID-SLAM` | 4 | **7.34%** | **6.99%** | 0.59% | 0.49° | 0.76% | `Moderate_Structural_Drift` |
| `Library_basement_5Hz` | `MASt3R-SLAM` | 4 | **10.02%** | **9.08%** | 64.33% | 2.33° | 8.61% | `Severe_Collapse` |
| `Library_basement_5Hz` | `VGGT-SLAM 2.0` | 4 | **15.78%** | **13.27%** | 2.06% | 1.63° | 3.69% | `Severe_Collapse` |
| `Logging_261117` | `FAST-LIVO2` | 7 | **10.64%** | **9.40%** | 0.26% | 0.33° | 1.40% | `Moderate_Structural_Drift` |
| `Logging_261117` | `DROID-SLAM` | 7 | **7.90%** | **7.05%** | 0.72% | 0.19° | 8.82% | `Moderate_Structural_Drift` |
| `Logging_261117` | `MASt3R-SLAM` | 7 | **8.81%** | **7.12%** | 0.34% | 0.73° | 1.06% | `Moderate_Structural_Drift` |
| `Logging_261117` | `VGGT-SLAM 2.0` | 7 | **18.16%** | **16.71%** | 11.41% | 0.92° | 7.49% | `Severe_Collapse` |
