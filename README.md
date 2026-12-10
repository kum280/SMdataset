# Submap SLAM Fusion (FAST-LIVO2 + DROID-SLAM + MASt3R-SLAM)

긴 실내 시퀀스를 한 번에 SLAM할 때 발생하는 **스케일 드리프트, 180° 턴 피치/요 붕괴, 12GB GPU VRAM OOM** 문제를 해결하기 위한 **Turn-Aware Overlapping Submap + Visual Bridge + 6-DoF/ICP 전역 최적화** 파이프라인입니다.

---

## 핵심 아키텍처 (V3 Pipeline)

```text
[하드웨어 동기화 RGB + Livox LiDAR + IMU]
   │
   ├─► 1. 이동거리 기반 + 회전 구간 회피 서브맵 분할 (Turn-Aware Overlapping Submaps)
   │      • FAST-LIVO2 궤적 거리 기준 분할 (33~40% overlap)
   │      • 180° 급회전 구간은 서브맵 내부 붕괴 방지를 위해 경계 분리
   │
   ├─► 2. 3종 SLAM 서브맵별 독립 실행
   │      • FAST-LIVO2 (Docker ROS1): 절대 스케일(Metric) + 로컬 기하 백본
   │      • DROID-SLAM (CUDA): 연속 로컬 궤적 + 180° 턴 Visual Bridge
   │      • MASt3R-SLAM (CUDA): 강력한 3D 구조 prior + 시점 변화 브릿지
   │
   ├─► 3. 하이브리드 전역 최적화
   │      • Visual Bridge (DROID/MASt3R 0.3° 정밀도)로 턴 구간 앞뒤 X축 고정
   │      • 다중 비인접 LiDAR 루프 클로저 ICP + 전역 SE(3) Pose Graph Optimization
   │      • RANSAC 바닥 평면 수평 보정 (Floor Leveling → Z_floor = 0.0m)
   │
   └─► 4. 6-DoF 자세 결합 Sim(3) + 3D Cloud-to-LiDAR ICP
          • 직선 복도의 1D Roll 퇴화(9°~45° 틀어짐)를 카메라 자세(6-DoF)로 완전 제거
          • CloudCompare 검수용 개별 서브맵 및 통합(merged) PCD 출력
```

---

## 실험 결과 요약 (Full Single-Run Before vs Submap V3 After)

| 데이터셋 | 알고리즘 | 지표 | 한 번에 실행 (Before) | 서브맵 최적화 (After) | 개선 효과 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`1116`**<br>(57m 직선 복도, 오픈루프) | **DROID** | ATE / 3D 중앙 / `<15cm` | `9.6 cm` / `2.9 cm` / `94.0%` | **`3.4 cm` / `2.2 cm` / `97.2%`** | ATE **2.8배 감소**, Roll `9°→0.4°` |
| | **MASt3R** | ATE / 3D 중앙 / `<15cm` | `38.2 cm` / `3.3 cm` / `92.1%` | **`6.7 cm` / `2.1 cm` / `98.2%`** | ATE **5.7배 감소**, Roll `15.6°→0.4°` |
| **`계단 (stairs)`**<br>(33m 실내 계단) | **DROID** | 3D 중앙 / P90 / `<15cm` | `97.9 cm` / `3.31 m` / `13.2%` | **`3.4 cm` / `0.82 m` / `73.5%`** | 3D 중앙오차 **29배 감소** |
| | **MASt3R** | ATE / 완주율 / `<15cm` | `1.50 m` / 후반 25% 붕괴 | **`0.53 m` / 100% 완주 / `78.1%`** | Cholesky 붕괴 회피 |
| **`루프 (loop)`**<br>(114.5m 왕복 복도) | **FAST-LIVO2** | Z 드리프트 / 왕복 벽 일치도 | `18.22 m` / 수 m 두 갈래 | **`0.225 m` / 중앙 `1.90 cm`** | **Z축 81배 감소**, `dY=0.00m` |
| | **DROID** | ATE / 3D 중앙 / P90 / `<15cm` | `1.48 m` / `1.22 m` / `7.25 m` / `9.6%` | **`3.7 cm` / `2.1 cm` / `7.6 cm` / `96.8%`** | ATE **40배**, P90 **95배 감소** |
| | **MASt3R** | 완주율 / ATE / 3D 중앙 / `<15cm` | 12GB VRAM OOM (완주 불가) | **100% / `9.5 cm` / `2.1 cm` / `97.7%`** | OOM·턴 이중벽 완전 해결 |

| **`르상1 (renaissance1)`**<br>(210m 2층 대형 홀·3루프) | **DROID** | ATE / 3D 중앙 / P90 / `<15cm` | `1.42 m` / `25.4 cm` / `1.09 m` / `33.6%` | **`9.0 cm` / `3.3 cm` / `21.1 cm` / `86.4%`** | **2.55× 스케일 드리프트 제거** (ATE 16배↓) |
| | **MASt3R** | 완주율 / ATE / 3D 중앙 / `<15cm` | 12GB VRAM OOM (1,957f 불가) | **100% / `18.7 cm` / `5.0 cm` / `79.1%`** | 2개 층·210m 전 구간 완주 |

### 범용 GT-Free 벤치마크 (`1116` · `루프` · `르상1` 통합)

| 맵 | DROID MME (Before→After) | DROID 벽 두께 (Before→After) | 3종 합의도 `FAST↔DROID` (Before→After) | 3종 합의도 `DROID↔MASt3R` (Before→After) |
| :--- | :---: | :---: | :---: | :---: |
| **`1116`** (57m 복도) | `-5.15 → -5.33` | `2.95 → 2.73 cm` | `8.60 → 2.57 cm` (`89.1%`) | `4.66 → 2.31 cm` (`96.2%`) |
| **`루프`** (115m 왕복) | `-5.14 → -5.31` | `3.18 → 3.00 cm` | `204.2 → 2.44 cm` (`88.6%`) | `374.9 → 2.26 cm` (`96.2%`) |
| **`르상1`** (210m 2층 홀) | `-4.80 → -5.05` | `3.19 → 3.08 cm` | `24.64 → 4.28 cm` (`78.2%`) | `OOM → 4.15 cm` (`81.2%`) |

### 시각적 검증 결과

#### 범용 GT-Free 메트릭 3개 환경 통합 비교
![GT-Free Benchmark](results/gt_free_benchmark_summary.png)

#### `르상1` (210m 2층 대형 홀) Before vs V4 After
![Renaissance1 Comparison](results/renaissance1/before_vs_after_comparison.png)

#### `루프` V3 단면 검증 (XY / XZ / YZ X=15m, 30m, 45m)
![Roof V3 Cross Section](results/loop/roof_v3_cross_section_check.png)

#### `1116` Before vs After 비교
![1116 Comparison](results/1116/before_vs_after_comparison.png)

---

## 디렉토리 구성

```text
SMdataset/
├── configs/
│   ├── smhandheld.yaml                 # FAST-LIVO2 센서 및 외부 파라미터(Rcl, Pcl, extrinsic_T)
│   └── smhandheld_mast3r_calib.yaml    # MASt3R-SLAM 핀홀 캘리브레이션
├── scripts/
│   ├── 01_plan_submaps.py              # 이동거리 기반 겹치는 서브맵 분할 계획
│   ├── 02_run_fastlivo2_submaps.py     # FAST-LIVO2 Docker 서브맵 배치 실행
│   ├── 03_run_droid_submaps.py         # DROID-SLAM 서브맵 실행 및 필터링 PCD 추출
│   ├── 04_run_mast3r_submaps.py        # MASt3R-SLAM 단일 프로세스 모델 재사용 배치 실행
│   ├── 05_run_mast3r_full.py           # MASt3R-SLAM Full 단일 실행 기준선(Baseline)
│   ├── 06_optimize_and_export.py       # 6-DoF Sim(3) + 3D ICP 및 Before/After 비교 출력
│   └── 07_optimize_roof_v3.py          # V3 Turn-Aware + Visual Bridge + Loop ICP + 수평 보정
└── results/
    ├── 1116/                           # JSON 정량 리포트 및 비교 그래프
    ├── stairs/
    └── loop/
```

> 대용량 포인트클라우드(`.pcd`), ROS bag(`.bag`), 모델 가중치(`.pth`)는 `.gitignore`로 제외되어 있습니다.
