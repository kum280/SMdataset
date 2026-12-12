# Phase 2B: Controlled Perturbation / Sensitivity Stress Test (`1116_fastlivo2_real`)

## 1. Correlation with Injected Ground-Truth Error Magnitude (Spearman $\rho$ / Kendall $\tau$)

| Perturbation Axis | WeylTopo Card A | WeylTopo Card B (`Ghost %`) | Merged MME | Merged SurfThick | Single-Submap MME |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Scale Drift (0–18%)** | Curl: **1.000** / 1.000<br>Wheel |β|: **0.857** / 0.786 | **0.762** / 0.571 | 0.976 / 0.929 | 1.000 / 1.000 | 0.833 / 0.714 |
| **Rotation / Calib Drift (0–8°)** | $K_{\text{riem}}$: **1.000** / 1.000 | **0.943** / 0.867 | 0.486 / 0.333 | 0.486 / 0.333 | - |
| **Tracking Jump (0–80 cm)** | - | **0.893** / 0.809 | 0.143 / 0.238 | 0.214 / 0.333 | - |

## 2. Sweep Details

### Sweep 1: Internal Scale Drift
| Injected Drift (%) | $K_{\text{weyl}}$ Curl (%) | Wheel $\hat{\beta}$ (%/sub) | Ghost Sheet (%) | Merged MME | Merged Thick (cm) | Single MME |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.0% | 0.08% | +0.69% | 2.00% | -2.734 | 4.84 | -2.853 |
| 1.0% | 0.38% | +0.91% | 1.94% | -2.701 | 4.84 | -2.864 |
| 2.0% | 0.71% | -1.07% | 1.93% | -2.663 | 5.14 | -2.866 |
| 3.0% | 1.03% | -0.21% | 1.83% | -2.621 | 5.46 | -2.857 |
| 5.0% | 1.67% | -2.33% | 2.85% | -2.545 | 6.09 | -2.841 |
| 8.0% | 2.60% | -4.15% | 5.88% | -2.472 | 6.95 | -2.837 |
| 12.0% | 3.81% | -5.94% | 11.78% | -2.408 | 7.71 | -2.829 |
| 18.0% | 5.54% | -11.30% | 17.15% | -2.412 | 7.74 | -2.808 |

### Sweep 2: Rotation / Calibration Drift
| Injected Rot (°) | $K_{\text{riem}}$ (°) | Ghost Sheet (%) | Raw Disagree (%) | Merged MME | Merged Thick (cm) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0.0° | 0.01° | 2.38% | 6.74% | -2.897 | 4.66 |
| 0.5° | 0.33° | 2.28% | 6.81% | -2.740 | 5.58 |
| 1.0° | 0.66° | 4.46% | 8.80% | -2.605 | 6.47 |
| 2.0° | 1.32° | 11.17% | 16.08% | -2.595 | 6.59 |
| 4.0° | 2.64° | 17.89% | 27.14% | -2.641 | 6.36 |
| 8.0° | 5.28° | 24.48% | 38.35% | -2.694 | 5.96 |

### Sweep 3: Tracking Jump Tear
| Injected Jump (cm) | Ghost Sheet (%) | Raw Disagree (%) | Merged MME | Merged Thick (cm) |
| :---: | :---: | :---: | :---: | :---: |
| 0 cm | 2.38% | 6.74% | -2.897 | 4.66 |
| 5 cm | 2.39% | 6.79% | -2.847 | 4.68 |
| 10 cm | 2.31% | 6.87% | -2.771 | 4.95 |
| 15 cm | 3.11% | 8.22% | -2.683 | 5.85 |
| 25 cm | 9.48% | 16.65% | -2.547 | 7.06 |
| 50 cm | 13.40% | 24.33% | -2.713 | 6.04 |
| 80 cm | 13.43% | 24.71% | -2.926 | 4.48 |

### Sweep 4: Null-Space & Tilt-Invariance Verification
- **Global Constant Scale (`0.70x`) Null-Space**: `K_weyl = 0.08%`, `Ghost = 2.00%` (honestly unobservable without external scale prior).
- **Global 3D Tilt (`8.0°`) Invariance**: `K_riem = 0.01°`, `Ghost = 2.61%` (3D tilt-invariant!).
