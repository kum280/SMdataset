# WeylTopo V2.2 Runtime & Compute/VRAM Overhead Benchmark (CPU-Only Audit)

> Measured on Linux workstation CPU (zero GPU required for WeylTopo Card A & Card B). Excludes upstream SLAM execution.

| Scene | SLAM | Submaps (Pairs) | Avg Pts / Submap | Card A (Hodge) | Card B Total (Per Pair) | **Total WeylTopo Audit** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| TUM `fr1_room` | `DROID-Mono` | 4 (3) | 5,871,904 | **0.088 s** | 7.94 s (2.65 s/pair) | **8.03 s** |
| EuRoC `MH_01_easy` | `DROID-Mono` | 17 (15) | 3,294,838 | **0.587 s** | 21.36 s (1.42 s/pair) | **21.95 s** |
| SMdataset `1116` (57m) | `FAST-LIVO2` | 4 (3) | 515,209 | **0.058 s** | 6.79 s (2.26 s/pair) | **6.85 s** |
| SMdataset `1116` (57m) | `MASt3R-SLAM` | 4 (3) | 4,233,344 | **0.057 s** | 7.67 s (2.56 s/pair) | **7.72 s** |
| SMdataset `roof` (115m) | `FAST-LIVO2` | 6 (4) | 606,000 | **0.095 s** | 10.13 s (2.53 s/pair) | **10.22 s** |
| SMdataset `seoul_1` (339m) | `DROID-SLAM` | 10 (9) | 1,660,740 | **0.183 s** | 20.95 s (2.33 s/pair) | **21.13 s** |

## Submap Execution Overhead vs. VRAM / Completion Benefit

| SLAM Paradigm | Full Single-Pass (12 GB GPU) | Overlapping Submap Cover (WeylTopo Protocol) | Practical Takeaway |
| :--- | :--- | :--- | :--- |
| **FAST-LIVO2** (LiDAR-IMU-Cam) | 1× realtime, 100% completion | ~1.4–2.0× total CPU time (parallelizable) | Offline QA cost is modest (~2–6 s WeylTopo CPU audit) |
| **DROID-SLAM** (Optical-Flow DBA) | 100% completion, ~5–8 GB VRAM | ~1.5–2.2× compute, lower peak VRAM per submap | Embarrassingly parallel across submaps |
| **MASt3R-SLAM** (3D Vision ViT) | **OOM / Early-Stop** on long halls (`roof` OOM, `seoul_1` 41.3% cutoff) | **100% completion** on every submap (~9–10 GB peak VRAM) | Submapping is *required* just to run 3D ViT SLAMs on >100 m halls! |
| **VGGT-SLAM 2.0** (3D Foundation) | High peak VRAM on long sequences | **100% completion** across all 11 external + 2 SMdataset scenes | Enables bounded-VRAM auditing on consumer GPUs |
