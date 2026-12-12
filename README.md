# WeylTopo — Ground-Truth-Free 3D SLAM Failure Diagnosis

**WeylTopo**는 LiDAR GT나 MoCap 없이, **100% 단일 SLAM 독립(Zero-Fusion · Zero-GT)** 으로 3D SLAM 지도의 전역 스케일·회전 드리프트와 국소 구조 붕괴(이중 바닥·이중 벽)를 자동 진단하는 대수적 위상수학 기반 평가 프레임워크입니다.

> 상세 수학 명세: [`METRIC_DESIGN_V2.md`](METRIC_DESIGN_V2.md) · Phase 2 실행 계획: [`NEXT_EXPERIMENT_PLAN_PHASE2.md`](NEXT_EXPERIMENT_PLAN_PHASE2.md)

---

## 핵심 아키텍처 (WeylTopo V2 — 3-Core-Axis Suite)

```text
[단일 SLAM 입력 (LiDAR-Inertial / Monocular Optical-Flow / 3D Vision ViT — 융합 0%)]
   │
   ├─► 1. 겹치는 서브맵 피복 U = {U_0, ..., U_{M-1}} (3-Overlap Sliding Window / Bridges)
   │      • 스케일 자유 내부 깊이 정규화 (z_med): 플랫폼·센서·임의 단안 스케일에 완전 불변
   │
   ├─► 2. Card A — 3-Component Discrete Weyl-Riemann Hodge Decomposition
   │      • Exact Gauge (제거 가능한 단안 스케일 자유도)
   │      • Core Axis 2: Weyl Scale Curl K_weyl (%) & Riemann Rotation Curl K_riem (deg)
   │      • Core Axis 3: Weyl Harmonic H_weyl (%) — 미폐합 공간 재방문 루프 홀로노미 (beta_1 >= 1)
   │
   ├─► 3. Card B — Scale-Free Topology of Disagreement
   │      • 상호 가시성 프러스텀 마스킹 + 대칭 불일치 집합 D_ij (정적 건축물 자동 상쇄)
   │      • 3D H_0 연결성분 + Weinmann PCA 형상 분류 (2D 슬라이스 없음 → 3D 기울기 완전 불변)
   │      • Core Axis 1: Ghost Sheet Ratio (%) / Multi-Scale Filtration AUC / Ghost Gap
   │      • Auxiliary: Dynamic Blobs (보행자 등 동적 객체 자동 분리)
   │
   └─► 4. 자동 2×2 실패 모드 진단 (Healthy / Healthy_Dynamic / Early_Drift / Local_Tear / Severe_Collapse)
```

---

## 주요 실험 결과 (100% Zero-Fusion, Zero-GT)

### 1. Card A — 3-Component Discrete Weyl-Riemann Hodge (`1116` · `library1` · `roof` · `seoul_1`)

모든 12개 시퀀스에서 3성분 직교성(`Orthogonality Max <= 5.2e-15`)을 만족하며, GT 없이 각 환경의 SLAM 품질 순위와 5Hz 저주파 열화(`library1`), 대형 339m 루프 스케일 붕괴(`seoul_1` MASt3R)를 정확히 판별합니다.

| Target | Loop | $\beta_1$ | $K_{\text{weyl}}$ Curl (%) ↓ | $H_{\text{weyl}}$ Harm (%) ↓ | $K_{\text{riem}}$ (deg) ↓ | Revisit ICP $s_{\text{sym}}$ (inl%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1116_fastlivo2` | open | 0 | **0.12%** | 0.00% | 0.19° | - |
| `1116_droid` | open | 0 | 0.13% | 0.00% | **0.12°** | - |
| `1116_mast3r` | open | 0 | 0.23% | 0.00% | 0.59° | - |
| `library1_mast3r` (5Hz) | open | 0 | **2.77%** | 0.00% | **2.05°** | - |
| `library1_droid` (5Hz) | open | 0 | 14.93% | 0.00% | 2.27° | - |
| `library1_fastlivo2` (5Hz) | open | 0 | 30.51% | 0.00% | 8.58° | - |
| `roof_fastlivo2` | closed | 1 | 0.51% | **0.07%** | 7.00° | 0.998 (98%) |
| `roof_droid` | closed | 1 | **0.38%** | 0.11% | **0.25°** | 1.013 (100%) |
| `roof_mast3r` | closed | 1 | 0.87% | 1.70% | 0.93° | 1.180 (100%) |
| `seoul_1_fastlivo2` | closed | 1 | **0.11%** | **0.14%** | **0.19°** | 0.991 (100%) |
| `seoul_1_droid` | closed | 1 | 0.67% | 1.18% | 1.43° | 1.699 (96%) |
| `seoul_1_mast3r` | closed | 1 | 0.98% | **10.24%** | 1.10° | 1.234 (92%) |

> 상세 리포트: [`results/card_a_hodge_3comp/hodge_3comp_summary.md`](results/card_a_hodge_3comp/hodge_3comp_summary.md)

---

### 2. Phase 2A/2B — 기존 GT-Free 지표(MME · MPV · Thickness · MOM) 대비 우위 검증

#### A. 실제 6개 실내 환경 대조 (`phase2_baselines_summary.md`)
- **`library1` (5Hz)**: 기존 국소 지표(`Merged MME`, `MPV`, `SurfThick`, `MOM`)는 **4개 전부 완전히 붕괴된 DROID를 1등으로 오판**했지만, `WeylTopo Ghost %`는 **`MASt3R (10.65%) < FAST-LIVO2 (21.46%) < DROID (40.67%)`** 로 정확히 판별했습니다.
- **`Eohakdang_roof`**: 기존 4개 지표가 모두 붕괴된 MASt3R을 최상위로 오판한 반면, `WeylTopo Ghost %`는 **`FAST-LIVO2 (2.03%) < DROID (11.57%) < MASt3R (23.76%)`** 로 정확히 분리했습니다.
- **`seoul_1` (339m 서울역 대합실)**: `-9.8m` 기울어진 `FAST-LIVO2 raw (3.69%)`와 수평 보정본 `leveled (3.78%)`이 거의 동일한 점수로 3D 기울기 불변성을 입증했고, 대합실 보행자 574개(`Dyn 1.24%`)를 구조 오류에서 자동 분리했습니다.

#### B. 제어 섭동 스트레스 테스트 (`1116_fastlivo2`, Spearman $\rho$ / Kendall $\tau$)

| 섭동 축 (Injected Error) | **WeylTopo Card A** | **WeylTopo Card B (`Ghost %`)** | Merged MME | Merged SurfThick |
| :--- | :---: | :---: | :---: | :---: |
| **Scale Drift (`0–18% / sub`)** | Curl: **1.000** / 1.000 | **0.929** / 0.857 | 0.976 / 0.929 | 1.000 / 1.000 |
| **Rotation Drift (`0–8° / sub`)** | $K_{\text{riem}}$: **1.000** / 1.000 | **1.000** / 1.000 | 0.486 / 0.333 | 0.486 / 0.333 |
| **Tracking Jump (`0–80 cm`)** | — | **0.929** / 0.809 | 0.143 / 0.238 *(25cm↑ 역전)* | 0.214 / 0.333 *(25cm↑ 역전)* |

- **3D Tilt Invariance (`8.0°` 전역 기울기)**: `K_riem = 0.01°`, `Ghost = 2.06%` vs `1.92%` (`0.14%p` 차, 완전 불변)
- **Global Constant Scale Null-Space (`0.70×`)**: `K_weyl = 0.08%`, `Ghost = 1.91% == 1.91%` (완전 불변)

![Phase 2B Sensitivity Curves](results/phase2_baselines_sensitivity/phase2_sensitivity_curves.png)

> 상세 리포트: [`results/phase2_baselines_sensitivity/phase2_baselines_summary.md`](results/phase2_baselines_sensitivity/phase2_baselines_summary.md) · [`results/phase2_baselines_sensitivity/phase2_sensitivity_summary.md`](results/phase2_baselines_sensitivity/phase2_sensitivity_summary.md)

---

### 3. Phase 2C — 외부 공개 True-GT 검증 (TUM RGB-D MoCap 6개 시퀀스 × 3 SLAM = 18런)

외부 밀리미터급 MoCap GT(`tum_fr1_room`, `tum_fr1_plant`, `tum_fr1_floor`, `tum_fr2_desk`, `tum_fr2_large_no_loop`, `tum_fr3_long_office` × `droid_rgbd`, `droid_mono`, `mast3r_mono`)로 18개 런을 검증한 결과, 기존 5개 GT-Free 베이스라인은 전부 무상관~역상관으로 붕괴했으나 **WeylTopo Card B만 유일하게 통계적으로 유의한($p < 0.03$) 양의 상관관계**를 기록했습니다.

| Metric (Zero-GT, Single-SLAM) | Spearman $\rho$ vs GT ATE ($p$) | Kendall $\tau$ | Spearman $\rho$ vs GT Scale ($p$) | Pairwise Acc (전체 / $\|\Delta\text{ATE}\| \ge 2\text{cm}$) |
| :--- | :---: | :---: | :---: | :---: |
| **WeylTopo Card B Ghost** | **+0.525 (`p = 0.0252`)** | **+0.346** | +0.434 (0.072) | 66.7% (12/18) / 71.4% (10/14) |
| **WeylTopo Card B FiltrationAUC** | **+0.515 (`p = 0.0288`)** | **+0.333** | **+0.447 (0.063)** | 61.1% (11/18) / 64.3% (9/14) |
| **WeylTopo Card A Sim3Defect** | +0.300 (0.226) | +0.229 | +0.174 (0.489) | **77.8% (14/18)** / **85.7% (12/14)** |
| Baseline Merged MME | -0.116 (0.648) | -0.066 | +0.201 (0.423) | 55.6% (10/18) / 57.1% (8/14) |
| Baseline Merged Thick | -0.055 (0.829) | -0.006 | +0.189 (0.453) | 66.7% (12/18) / 71.4% (10/14) |
| Baseline Single MME | -0.457 (0.057) | -0.307 | -0.162 (0.521) | 27.8% (5/18) / — |
| Baseline Single Thick | -0.393 (0.107) | -0.242 | -0.117 (0.645) | 33.3% (6/18) / 35.7% (5/14) |

![Phase 2C External True-GT Correlation](results/phase2_external_gt/phase2_external_gt_correlation.png)

> 상세 리포트: [`results/phase2_external_gt/phase2_external_gt_summary.md`](results/phase2_external_gt/phase2_external_gt_summary.md)

---

### 4. Phase 2 P2-4 — 센서 모달리티 Ablation (`FAST-LIVO2` vs 순수 `FAST-LIO2`)

| Run | Card B Ghost (%) | Filt AUC (%) | Card A Curl (%) | $K_{\text{riem}}$ (°) | Sim3 Defect (%) | Diagnosis |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `1116` LIVO (10 Hz Cam) | **1.90%** | **1.26%** | 0.00% | 0.00° | 0.94% | `Healthy` |
| `1116` LIO-only (`img_en=0`) | **2.11%** | **1.34%** | 0.05% | 0.09° | 0.23% | `Healthy_Dynamic_Scene` |
| `library1` LIVO (5 Hz Cam) | **18.96%** | **18.07%** | **2.95%** | **3.68°** | **50.79%** | `Severe_Collapse` |
| `library1` LIO-only (`img_en=0`) | **15.44%** | **14.65%** | **0.04%** | **4.64°** | **55.79%** | `Severe_Collapse` |

- `library1`에서 5 Hz 카메라를 끄자 **스케일 Curl(`2.95% → 0.04%`)은 완전 소멸**했으나 순수 LiDAR-IMU 자체의 협소 복도 기하 퇴화(`Ghost 15.44%`, $K_{\text{riem}} = 4.64°$)가 남아, 5 Hz VIO 스케일 붕괴와 LiDAR 기하 퇴화를 **Zero-GT로 독립 분해**했습니다.

![1116 LIVO vs LIO-only](results/phase2_lio_ablation/1116_livo_vs_lio_comparison.png)
![library1 LIVO vs LIO-only vs MASt3R](results/phase2_lio_ablation/library1_livo_vs_lio_vs_mast3r_comparison.png)

> 상세 리포트: [`results/phase2_lio_ablation/lio_ablation_summary.md`](results/phase2_lio_ablation/lio_ablation_summary.md)

#### Card B 3-View 고스트 시트 시각화 예시 (`seoul_1`)
![seoul_1 FAST-LIVO2 Card B](results/card_ab_seoul1/seoul_1_fastlivo2_raw_cardB_3view.png)
![seoul_1 MASt3R Card B](results/card_ab_seoul1/seoul_1_mast3r_cardB_3view.png)

---

## 빠른 실행 (Self-Tests & Phase 2)

```bash
# 1. 단위 자가 검증 (외부 데이터 없이 5초 내 실행)
python3 scripts/09_weyl_hodge_scale_eval.py --self-test --out-dir /tmp/weyl_selftest
python3 scripts/10_topology_of_disagreement.py --self-test --out-dir /tmp/disagree_selftest
python3 scripts/13_run_next_experiment_plan.py --self-test-revisit
python3 scripts/14_phase2_baselines_and_sensitivity.py --self-test
python3 scripts/15_phase2_external_gt_eval.py --self-test

# 2. Phase 2 실행 (P2-1 Revisit ICP / P2-2 Baselines & Stress Test / P2-3 External True-GT)
python3 scripts/13_run_next_experiment_plan.py --task 3
python3 scripts/14_phase2_baselines_and_sensitivity.py --mode all
python3 scripts/15_phase2_external_gt_eval.py --auto-root /home/jiji/Desktop/external_gt_bench --out-dir results/phase2_external_gt
```

---

## 디렉토리 구성

```text
SMdataset/
├── README.md                                  # WeylTopo V2 프로젝트 개요 및 핵심 결과
├── METRIC_DESIGN_V2.md                        # WeylTopo V2 공식 수학·알고리즘 명세
├── NEXT_EXPERIMENT_PLAN_PHASE2.md             # Phase 2 검증(외부 True-GT 포함) 실행 가이드
├── configs/
│   ├── smhandheld.yaml                        # FAST-LIVO2 LiDAR-Visual-Inertial 파라미터
│   ├── smhandheld_lio_only.yaml               # 순수 LiDAR-Inertial(img_en: 0) 비교군 설정
│   └── smhandheld_mast3r_calib.yaml           # MASt3R-SLAM 핀홀 캘리브레이션
├── scripts/
│   ├── 06_optimize_and_export.py              # 공통 PCD / 궤적 유틸리티
│   ├── 09_weyl_hodge_scale_eval.py            # Card A: 3-Component Weyl-Riemann Hodge + 3-Overlap Protocol
│   ├── 10_topology_of_disagreement.py         # Card B: Scale-Free Topology of Disagreement + Filtration AUC
│   ├── 11_build_full_cardb_merged_pcds.py     # Card B CloudCompare Z-up RGB PCD 생성기
│   ├── 12_render_cardb_pcd_snapshots.py       # Card B 3-View 스냅샷 렌더러
│   ├── 13_run_next_experiment_plan.py         # Card A/B & Reciprocal-Overlap Revisit ICP 실행기
│   ├── 14_phase2_baselines_and_sensitivity.py # Phase 2A(GT-free 비교군) & 2B(섭동 스트레스 테스트)
│   ├── 15_phase2_external_gt_eval.py          # Phase 2C(외부 공개 데이터셋 True-GT 상관 검증)
│   ├── 16a_run_tum_droid.py                   # TUM RGB-D DROID-SLAM(RGB-D & Mono) 배치 실행기
│   ├── 16b_run_tum_mast3r.py                  # TUM RGB-D MASt3R-SLAM 배치 실행기
│   ├── 17_run_lio_only_ablation.py            # Phase 2 P2-4 순수 LiDAR-Inertial(img_en=0) Ablation
│   └── run_card_ab_linux.py                   # SMdataset Card A/B 일괄 실행기
├── results/
│   ├── card_a_hodge_3comp/                    # Card A 3-Component Hodge 12개 시퀀스 결과
│   ├── card_ab/                               # 1116 / roof / Renaissance1 / ch_5th Card A/B 결과
│   ├── card_ab_library1/                      # library1 (5Hz) Card A/B 결과 및 3-View 이미지
│   ├── card_ab_seoul1/                        # seoul_1 (339m) Card A/B 결과 및 3-View 이미지
│   ├── phase2_baselines_sensitivity/          # Phase 2A/2B 비교표 및 스트레스 테스트 그래프
│   ├── phase2_external_gt/                    # Phase 2C TUM MoCap 18개 런 True-GT 상관 결과
│   └── phase2_lio_ablation/                   # Phase 2 P2-4 LIVO vs LIO-only 센서 Ablation 결과
└── archive/
    ├── legacy_v1_fusion/                      # 초기 V1–V4 서브맵 융합 보정 실험 아카이브
    └── legacy_docs/                           # 완료된 Phase 1 실행 지시서 아카이브
```

> 대용량 포인트클라우드(`.pcd`), ROS bag(`.bag`, `.db3`), 모델 가중치(`.pth`)는 `.gitignore`로 제외되어 있습니다.
