# Phase 2 P2-4: Sensor Modality Ablation — FAST-LIVO2 (`img_en=1`) vs Pure LiDAR-Inertial (`img_en=0`)

| Run | Card B Ghost (%) | Filt AUC (%) | Raw Dis (%) | Card A Curl (%) | $K_{\text{riem}}$ (deg) | Sim3 Defect (%) | Diagnosis |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `1116_FAST-LIVO2 (LIVO: LiDAR+IMU+Cam10Hz)` | **1.90%** | **1.26%** | 5.6% | 0.00% | 0.00° | 0.94% | `Healthy` |
| `1116_FAST-LIO2  (LIO-only: img_en=0)` | **2.11%** | **1.34%** | 5.6% | 0.05% | 0.09° | 0.23% | `Healthy_Dynamic_Scene` |
| `library1_FAST-LIVO2 (LIVO: LiDAR+IMU+Cam5Hz)` | **18.96%** | **18.07%** | 52.5% | 2.95% | 3.68° | 50.79% | `Severe_Collapse` |
| `library1_FAST-LIO2  (LIO-only: img_en=0)` | **15.44%** | **14.65%** | 45.4% | 0.04% | 4.64° | 55.79% | `Severe_Collapse` |
