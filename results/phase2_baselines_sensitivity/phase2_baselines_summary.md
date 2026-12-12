# Phase 2A: Head-to-Head GT-Free Baseline Comparison (MME / MPV / Thickness / MOM vs WeylTopo)

All point clouds are identically metric-scale-normalized (`1.35 m` floor height for monocular SLAMs) and voxelized (`5 cm`) before computing local baselines (`r = 0.30 m`). Lower is better for every metric.

| Scene | SLAM | Submap MME | Merged MME | Merged MPV (cm²) | SurfThick Med/P90 (cm) | MOM SurfVar | **WeylTopo Ghost (%)** | **WeylTopo Dyn (%)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Eohakdang1116` | `fastlivo2` | -3.094 | -2.884 | 30.31 | 4.62 / 8.50 | 0.0693 | **2.47%** | 1.21% |
| `Eohakdang1116` | `droid` | -2.748 | -2.635 | 32.30 | 5.15 / 7.84 | 0.0742 | **14.12%** | 1.07% |
| `Eohakdang1116` | `mast3r` | -2.943 | -2.642 | 37.33 | 5.40 / 9.02 | 0.0823 | **15.95%** | 0.82% |
| `Eohakdang_roof` | `fastlivo2` | -3.042 | -2.687 | 44.55 | 5.98 / 10.16 | 0.0974 | **2.03%** | 1.46% |
| `Eohakdang_roof` | `droid` | -2.757 | -2.338 | 57.23 | 7.29 / 9.81 | 0.1258 | **11.57%** | 0.94% |
| `Eohakdang_roof` | `mast3r` | -2.921 | -2.637 | 40.32 | 5.45 / 9.67 | 0.0877 | **23.76%** | 1.08% |
| `Renaissance1` | `droid` | -2.860 | -2.568 | 44.24 | 6.02 / 9.59 | 0.0994 | **10.10%** | 1.88% |
| `Renaissance1` | `mast3r` | -2.713 | -2.453 | 60.40 | 7.34 / 11.19 | 0.1280 | **6.68%** | 0.94% |
| `ch_5th` | `fastlivo2` | -3.095 | -2.690 | 40.26 | 5.70 / 9.48 | 0.0906 | **2.40%** | 1.06% |
| `ch_5th` | `droid` | -2.770 | -2.633 | 40.73 | 5.76 / 9.30 | 0.0915 | **7.04%** | 0.54% |
| `ch_5th` | `mast3r` | -2.735 | -2.604 | 48.92 | 6.53 / 10.23 | 0.1053 | **9.80%** | 0.74% |
| `library1` | `fastlivo2` | -2.796 | -2.563 | 61.59 | 7.21 / 11.84 | 0.1292 | **21.46%** | 1.43% |
| `library1` | `droid` | -2.600 | -2.685 | 42.06 | 5.18 / 10.36 | 0.0924 | **40.67%** | 12.19% |
| `library1` | `mast3r` | -3.211 | -2.561 | 55.02 | 7.06 / 10.61 | 0.1171 | **10.65%** | 2.26% |
| `seoul_1` | `fastlivo2_raw` | -3.030 | -2.754 | 36.41 | 5.35 / 8.94 | 0.0841 | **3.69%** | 1.24% |
| `seoul_1` | `droid` | -2.793 | -2.612 | 44.81 | 6.22 / 9.59 | 0.1016 | **16.91%** | 2.56% |
| `seoul_1` | `mast3r` | -2.629 | -2.341 | 77.17 | 8.86 / 11.98 | 0.1574 | **8.18%** | 0.89% |
