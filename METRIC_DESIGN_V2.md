# WeylTopo V2 — Formal Metric Design Specification

> **Purpose**: Formalize the **4 architectural upgrades** from the Phase 1 PoC to publication-grade **WeylTopo V2** (*Ground-Truth-Free SLAM Failure Diagnosis via Discrete Scale-Gauge Consistency and Disagreement Topology*), eliminating magic numbers, platform-specific height priors, and full-sequence bridge dependencies.

---

## Upgrade 1: Scale-Free Median Scene Depth Normalization ($\bar{z}_{\text{med}}$)

### Problem in V1
Monocular SLAMs (`DROID-SLAM`, `MASt3R-SLAM`, `VGGT-SLAM`) output point clouds in arbitrary unknown scale units. V1 normalized monocular submaps using a fixed handheld floor height prior (`floor_height = 1.35 m`), which breaks on:
- Low-clearance platforms (`ch_5th`, `h ≈ 0.33 m`),
- Aerial drones (EuRoC MAV, flying at 0.5–3.5 m with pitch/roll),
- Stairs, outdoor plazas, and vehicles.

### V2 Solution (`scale_mode="depth_free"`)
Compute the **sensor-range-independent characteristic interior scene depth** $\bar{z}_{\text{med}}$ over points whose nearest trajectory pose is an interior camera (excluding start/end forward-ray tails):
$$\bar{z}_{\text{med}} = \operatorname{median}_{p \in \mathcal{P}_{\text{int}}} \min_{c \in \mathcal{C}} \|p - c\|_2$$
*(Typical physical values: narrow corridor $\approx 1.9\text{ m}$, EuRoC hall $\approx 3.0\text{ m}$, large concourse $\approx 4.4\text{ m}$.)*  
Because $\bar{z}_{\text{med}}(c\mathcal{P}, c\mathcal{C}) = c \cdot \bar{z}_{\text{med}}(\mathcal{P}, \mathcal{C})$ for any arbitrary scale $c > 0$, defining every geometric threshold as a **dimensionless fraction of $\bar{z}_{\text{med}}$** (anchored at $\bar{z}_{\text{ref}} = 3.0\text{ m}$) guarantees **exact mathematical invariance to arbitrary global monocular scale**:

| Parameter | Dimensionless V2 Formula | Equivalent at $\bar{z}_{\text{med}} = 3.0\text{ m}$ |
| :--- | :---: | :---: |
| Voxel size $v$ | $0.0267\,\bar{z}_{\text{med}}$ | $8.0\text{ cm}$ |
| Disagreement threshold $\tau_0$ | $0.0467\,\bar{z}_{\text{med}}$ | $14.0\text{ cm}$ |
| RANSAC plane tolerance | $0.0200\,\bar{z}_{\text{med}}$ | $6.0\text{ cm}$ |
| $H_0$ clustering radius $\epsilon$ | $0.1000\,\bar{z}_{\text{med}}$ | $30.0\text{ cm}$ |
| Mutual frustum max range | $4.667\,\bar{z}_{\text{med}}$ | $14.0\text{ m}$ |
| Ghost sheet min area | $0.222\,\bar{z}_{\text{med}}^2$ | $2.0\text{ m}^2$ |
| Ghost sheet max thickness | $0.0833\,\bar{z}_{\text{med}}$ | $25.0\text{ cm}$ |

- **Metric LiDAR SLAMs** (`FAST-LIVO2`, `is_metric=True`) may report both exact physical units (`cm`, `m²`) and dimensionless `% of z_med`.
- **Implementation**: `estimate_median_scene_depth()` & `evaluate_topology_of_disagreement(..., scale_mode="depth_free")` in `scripts/10_topology_of_disagreement.py`.

---

## Upgrade 2: Multi-Scale Filtration AUC + Ghost Gap + Standard Weinmann PCA Descriptors

### Problem in V1
Relying solely on a single cutoff (`tau = 14 cm`) and binary area/thickness flags invites reviewer critique ("sensitive to magic threshold?") and ignores *how far apart* a ghost wall/floor actually tore (`16 cm` vs `85 cm`).

### V2 Solution
1. **Multi-Scale Persistence Filtration (`ghost_filtration_auc_pct`)**:
   - Sweep normalized filtration thresholds $\tau_m \in \{0.57, 0.79, 1.00, 1.43, 1.86, 2.29\} \times \tau_0$ (corresponding to `[8, 11, 14, 20, 26, 32] cm` at $\bar{z}_{\text{med}} = 3.0\text{ m}$).
   - Measure the fraction of detected ghost-sheet points persisting above each $\tau_m$, and integrate via the normalized trapezoidal AUC across the filtration span.
   - Mild border jitter decays rapidly with $\tau_m$ (small AUC), whereas severe double-floors / tracking tears persist across the entire filtration range (large AUC).
2. **Ghost Separation Distance (`ghost_gap_med_m`, `ghost_gap_p90_m`, `ghost_gap_rel_pct_zmed`)**:
   - Measures the median and 90th-percentile nearest-neighbor separation of every detected ghost-sheet point (in both meters and `% of z_med`).
3. **Standard Weinmann (2015) 3D PCA Shape Descriptors**:
   - From sorted 3D covariance singular values $s_1 \ge s_2 \ge s_3$:
     $$L = \frac{s_1 - s_2}{s_1},\quad P = \frac{s_2 - s_3}{s_1},\quad S = \frac{s_3}{s_1} \quad (L + P + S = 1)$$
   - All 4 color layers (`Gray` Static Agreement, `Red` Ghost Sheet, `Cyan` Dynamic Blob, `Yellow` Noise) and 3-View visualizations are preserved intact.

---

## Upgrade 3: Clean 3-Core-Axis Suite + Automatic 2×2 Failure Diagnosis Matrix

### Problem in V1
Reporting 8 loose metrics across Card A & Card B obscured the primary decision rule, and `Adaptive Ground-Wheel β` assumes a flat floor with constant camera height (fragile on low platforms or aerial drones).

### V2.2 Official Minimal Sufficient Set (3 Core Axes + 2 Auxiliary Reports)
*(Updated after Phase 2 V2.1 empirical validation: naive unweighted `Composite = AUC + Curl + Harm` was removed because summing heterogeneous units degraded statistical correlation on TUM from $p=0.025$ to $p=0.133$; all 3 axes are reported separately!)*

1. **Core Axis 1 — Local 3D Structural Failure (Card B, Scale-Free + Auto-FOV)**:
   - `Ghost Sheet Ratio (%)`, `Ghost Filtration AUC (%)`, `Ghost Gap (% of z_med / cm)`
   - Uses data-driven interior FOV (`auto_fov=True`) and 3D point-based pose convention detection so Kinect (58°), EuRoC (75°), handheld cameras, and LiDAR all work without hardcoded intrinsics.
   - Catches double floors, double walls, localized map warps, and tracking breaks (`>14 cm` to `>80 cm+` where local MME/Thickness fail).
2. **Core Axis 2 — Local Gauge & Non-Rigid Curvature (Card A Curl + $R^2_{\text{sim3}}$ — Early-Warning)**:
   - `Weyl Scale Curl` $K_{\text{weyl}}$ (`%`), weighted `Riemann Rotation Curl` $K_{\text{riem}}$ (`deg`), and 2-body non-rigid **`Sim3Defect`** ($\sqrt{1 - s_{\text{fwd}} s_{\text{bwd}}} \times 100\%$).
   - Detects smooth `1–8%` scale drift and `0.5–2°` rotation/calibration drift *before* walls separate past $\tau_0$, while filtering ill-conditioned short overlaps ($R^2_{\text{sim3}} < 0.75$).
3. **Core Axis 3 — Global Loop Holonomy (Card A Harmonic)**:
   - `Weyl Harmonic` $H_{\text{weyl}}$ (`%`) across unfilled spatial revisit cycles ($\beta_1 \ge 1$); mathematically $0.00\%$ on open loops ($\beta_1 = 0$).
4. **Auxiliary Reports (Non-Core)**:
   - **Dynamic Contamination Filter (`Dynamic Blob % / Count`)**: Diagnostic report of moving pedestrians cleanly separated from SLAM failure.
   - **Planar-Indoor Signed Drift (`Adaptive Ground-Wheel β`)**: Optional auxiliary indicator of shrinkage vs. expansion *only* for flat indoor wheeled/handheld runs.

### Calibrated 3-Tier Failure Diagnosis Profile (`classify_slam_failure_mode`)

| Card A (Gauge Curl / Loop) | Card B (3D Ghost Sheets) | Dynamic Blobs | Diagnosed Profile (`severity`) | Example |
| :---: | :---: | :---: | :--- | :--- |
| Low | Low (`<6%`) | Low | `Healthy` (`OK`) | `1116 FL2`, `루프 FL2` |
| Low | Low (`<6%`) | High ($\ge 1\%$) | `Healthy_Dynamic_Scene` (`OK`) | `seoul_1 FL2` (574 peds) |
| **Elevated** | Low (`<6%`) | Any | `Early_Smooth_Drift` / `Global_Loop_Drift` (`ELEVATED`) | Smooth 2–6% drift before tearing |
| Low | **Elevated** (`6–15%`) | Any | `Moderate_Structural_Drift` (`ELEVATED`) | Close-range jitter / localized corner warp |
| **Elevated** | **Elevated** (`6–15%`) | Any | `Moderate_Combined_Drift` (`ELEVATED`) | Moderate scale + structural drift |
| Any | **Severe** ($\ge 15\%$) | Any | `Severe_Structural_Tear` / `Severe_Collapse` (`SEVERE`) | `seoul_1 DROID`, `library1 FL2/DROID` |

- **Implementation**: `classify_slam_failure_mode()` in `scripts/09_weyl_hodge_scale_eval.py`, integrated into `scripts/14_phase2_baselines_and_sensitivity.py` and `scripts/15_phase2_external_gt_eval.py`.

---

## Upgrade 4: Official 3-Overlap Sliding-Window Protocol (No `FULL` Bridge Needed!)

### Problem in V1
Card A `Curl` requires filled 2-simplex triangles (3 mutually overlapping submaps). V1 relied on running an additional full-sequence pass (`FULL`) or custom `truss` bridges — which fails when memory-heavy neural SLAMs OOM on long sequences (e.g., `MASt3R-SLAM` OOM on `Renaissance1`).

### V2 Official Protocol (`plan_3overlap_windows`)
Partition any sequence $[t_{\text{start}}, t_{\text{end}}]$ with window length $W$ and stride $S \le W/3$ (default: **$W = 30\text{ s},\ S = 10\text{ s}$**, or **$W = 24\text{ s},\ S = 8\text{ s}$** for ~100 s EuRoC sequences):
- `sub00 = [0, 30]`, `sub01 = [10, 40]`, `sub02 = [20, 50]`, ...
- Every consecutive triplet `(sub_k, sub_{k+1}, sub_{k+2})` **automatically shares $W - 2S = 10\text{ s}$ of triple temporal overlap**!
- Forms $F = N - 2$ filled 2-simplex triangles directly from submaps alone — **zero full-sequence run required, zero OOM risk**, while remaining 100% backward-compatible with existing 2-overlap + bridge datasets (`1116`, `루프`, `library1`, `seoul_1`).
- **Implementation**: `plan_3overlap_windows()` in `scripts/09_weyl_hodge_scale_eval.py`.
