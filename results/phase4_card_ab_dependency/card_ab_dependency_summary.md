# Card A ↔ Card B Dependency & Overlap Window Ablation (44 External GT Runs)

## Experiment 2: Decoupling Registration-Induced Ghost vs Intrinsic 3D Map Distortion

### ALL_44 (n=44)
- **Ghost Decomposition**: `Ghost_traj = 7.82%` → **Intrinsic (ICP-surviving) `Ghost_ICP = 6.55%`** (median **92.6%** of ghost survives optimal 3D ICP!), Registration-induced `1.32%`.
- **Cross-Card Coupling**: $\rho(\text{Card A}, \text{Ghost\_traj}) = +0.416$ ($p=0.0049$), drops/stays at $+0.204$ after ICP.
- **Independent Information (Partial Correlation)**:
  - $\rho_{\text{partial}}(\text{Ghost\_traj}, \text{Rel-ATE} \mid \text{Card A}) = +0.606$ (`p=0.0000`)
  - $\rho_{\text{partial}}(\text{Ghost\_ICP}, \text{Rel-ATE} \mid \text{Card A}) = +0.563$ (`p=0.0001`)
  - $\rho_{\text{partial}}(\text{Card A}, \text{Rel-ATE} \mid \text{Card B}) = +0.169$ (`p=0.2837`)
- **Incremental Rank-$R^2$**: Card A alone `0.263`, Card B alone `0.473` → **A + B Combined `0.551`** (A + B_ICP `0.498`).

### EuRoC_20 (n=20)
- **Ghost Decomposition**: `Ghost_traj = 4.90%` → **Intrinsic (ICP-surviving) `Ghost_ICP = 4.01%`** (median **89.1%** of ghost survives optimal 3D ICP!), Registration-induced `0.93%`.
- **Cross-Card Coupling**: $\rho(\text{Card A}, \text{Ghost\_traj}) = +0.580$ ($p=0.0073$), drops/stays at $+0.232$ after ICP.
- **Independent Information (Partial Correlation)**:
  - $\rho_{\text{partial}}(\text{Ghost\_traj}, \text{Rel-ATE} \mid \text{Card A}) = -0.032$ (`p=0.9019`)
  - $\rho_{\text{partial}}(\text{Ghost\_ICP}, \text{Rel-ATE} \mid \text{Card A}) = -0.216$ (`p=0.4044`)
  - $\rho_{\text{partial}}(\text{Card A}, \text{Rel-ATE} \mid \text{Card B}) = +0.631$ (`p=0.0049`)
- **Incremental Rank-$R^2$**: Card A alone `0.700`, Card B alone `0.195` → **A + B Combined `0.701`** (A + B_ICP `0.721`).

### TUM_24 (n=24)
- **Ghost Decomposition**: `Ghost_traj = 10.25%` → **Intrinsic (ICP-surviving) `Ghost_ICP = 8.66%`** (median **93.3%** of ghost survives optimal 3D ICP!), Registration-induced `1.65%`.
- **Cross-Card Coupling**: $\rho(\text{Card A}, \text{Ghost\_traj}) = +0.455$ ($p=0.0256$), drops/stays at $+0.202$ after ICP.
- **Independent Information (Partial Correlation)**:
  - $\rho_{\text{partial}}(\text{Ghost\_traj}, \text{Rel-ATE} \mid \text{Card A}) = +0.513$ (`p=0.0174`)
  - $\rho_{\text{partial}}(\text{Ghost\_ICP}, \text{Rel-ATE} \mid \text{Card A}) = +0.547$ (`p=0.0103`)
  - $\rho_{\text{partial}}(\text{Card A}, \text{Rel-ATE} \mid \text{Card B}) = -0.080$ (`p=0.7250`)
- **Incremental Rank-$R^2$**: Card A alone `0.101`, Card B alone `0.334` → **A + B Combined `0.368`** (A + B_ICP `0.381`).
