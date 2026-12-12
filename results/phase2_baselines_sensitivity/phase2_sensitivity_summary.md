# Phase 2B: Controlled Perturbation / Sensitivity Stress Test (`1116_fastlivo2_real`)

## 1. Correlation with Injected Ground-Truth Error Magnitude (Spearman $\rho$ / Kendall $\tau$)

| Perturbation Axis | WeylTopo Card A | WeylTopo Card B (`Ghost %`) | Merged MME | Merged SurfThick | Single-Submap MME |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Scale Drift (0–18%)** | Curl: **1.000** / 1.000<br>Wheel |β|: **0.857** / 0.786 | **0.929** / 0.857 | 0.976 / 0.929 | 1.000 / 1.000 | 0.833 / 0.714 |
| **Rotation / Calib Drift (0–8°)** | $K_{\text{riem}}$: **1.000** / 1.000 | **1.000** / 1.000 | 0.486 / 0.333 | 0.486 / 0.333 | - |
| **Tracking Jump (0–80 cm)** | - | **0.929** / 0.809 | 0.143 / 0.238 | 0.214 / 0.333 | - |

## 2. Sweep Details

### Sweep 1: Internal Scale Drift
| Injected Drift (%) | $K_{\text{weyl}}$ Curl (%) | Wheel $\hat{\beta}$ (%/sub) | Ghost Sheet (%) | Merged MME | Merged Thick (cm) | Single MME |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.0% | 0.08% | +0.69% | 1.91% | -2.734 | 4.84 | -2.853 |
| 1.0% | 0.38% | +0.91% | 2.04% | -2.701 | 4.84 | -2.864 |
| 2.0% | 0.71% | -1.07% | 1.86% | -2.663 | 5.14 | -2.866 |
| 3.0% | 1.03% | -0.21% | 2.25% | -2.621 | 5.46 | -2.857 |
| 5.0% | 1.67% | -2.33% | 3.14% | -2.545 | 6.09 | -2.841 |
| 8.0% | 2.60% | -4.15% | 6.46% | -2.472 | 6.95 | -2.837 |
| 12.0% | 3.81% | -5.94% | 11.76% | -2.408 | 7.71 | -2.829 |
| 18.0% | 5.54% | -11.30% | 15.96% | -2.412 | 7.74 | -2.808 |

### Sweep 2: Rotation / Calibration Drift
| Injected Rot (°) | $K_{\text{riem}}$ (°) | Ghost Sheet (%) | Raw Disagree (%) | Merged MME | Merged Thick (cm) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0.0° | 0.01° | 1.92% | 5.82% | -2.897 | 4.66 |
| 0.5° | 0.33° | 2.01% | 6.09% | -2.740 | 5.58 |
| 1.0° | 0.66° | 4.83% | 9.56% | -2.605 | 6.47 |
| 2.0° | 1.32° | 11.53% | 16.56% | -2.595 | 6.59 |
| 4.0° | 2.64° | 16.97% | 24.02% | -2.641 | 6.36 |
| 8.0° | 5.28° | 20.12% | 32.48% | -2.694 | 5.96 |

### Sweep 3: Tracking Jump Tear
| Injected Jump (cm) | Ghost Sheet (%) | Raw Disagree (%) | Merged MME | Merged Thick (cm) |
| :---: | :---: | :---: | :---: | :---: |
| 0 cm | 1.92% | 5.82% | -2.897 | 4.66 |
| 5 cm | 1.87% | 5.87% | -2.847 | 4.68 |
| 10 cm | 4.79% | 9.82% | -2.771 | 4.95 |
| 15 cm | 8.82% | 16.24% | -2.683 | 5.85 |
| 25 cm | 10.45% | 21.65% | -2.547 | 7.06 |
| 50 cm | 12.94% | 22.71% | -2.713 | 6.04 |
| 80 cm | 10.76% | 22.84% | -2.926 | 4.48 |

### Sweep 4: Null-Space & Tilt-Invariance Verification
- **Global Constant Scale (`0.70x`) Null-Space**: `K_weyl = 0.08%`, `Ghost = 1.91%` (honestly unobservable without external scale prior).
- **Global 3D Tilt (`8.0°`) Invariance**: `K_riem = 0.01°`, `Ghost = 2.06%` (3D tilt-invariant!).
