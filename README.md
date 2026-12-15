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
   │      • Core Axis 1: Structural Ghost Sheet Ratio (%) / Multi-Scale Filtration AUC / Ghost Gap
   │      • Auxiliary: Transient / Dynamic Ghost (%) (비정적 동적 잔상·클러터 비율 분리 — 인물 수 미집계)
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
| `library1_mast3r` (5Hz) | open | 0 | **2.37%** | 0.00% | **1.82°** | - |
| `library1_droid` (5Hz) | open | 0 | 13.03% | 0.00% | 2.74° | - |
| `library1_fastlivo2` (5Hz) | open | 0 | 2.95% | 0.00% | 2.30° | - |
| `roof_fastlivo2` | closed | 1 | **0.33%** | **0.06%** | 2.80° | 0.998 (98%) |
| `roof_droid` | closed | 1 | 0.34% | 0.11% | **0.27°** | 1.013 (100%) |
| `roof_mast3r` | closed | 1 | 0.74% | 1.67% | 0.94° | 1.180 (100%) |
| `seoul_1_fastlivo2` | closed | 1 | **0.11%** | **0.14%** | **0.19°** | 0.991 (100%) |
| `seoul_1_droid` | closed | 1 | 0.67% | 1.17% | 1.39° | 1.699 (96%) |
| `seoul_1_mast3r` | closed | 1 | 1.00% | **10.07%** | 0.99° | 1.234 (92%) |

> 상세 리포트: [`results/card_a_hodge_3comp/hodge_3comp_summary.md`](results/card_a_hodge_3comp/hodge_3comp_summary.md)

---

### 2. Phase 2A/2B — 기존 GT-Free 지표(MME · MPV · Thickness · MOM) 대비 우위 검증

#### A. 실제 6개 실내 환경 대조 (`phase2_baselines_summary.md`)
- **`library1` (5Hz)**: 기존 국소 지표(`Merged MME`, `MPV`, `SurfThick`, `MOM`)는 **4개 전부 완전히 붕괴된 DROID를 1등으로 오판**했지만, `WeylTopo Ghost %`는 **`MASt3R (10.65%) < FAST-LIVO2 (21.46%) < DROID (40.67%)`** 로 정확히 판별했습니다.
- **`Eohakdang_roof`**: 기존 4개 지표가 모두 붕괴된 MASt3R을 최상위로 오판한 반면, `WeylTopo Ghost %`는 **`FAST-LIVO2 (2.03%) < DROID (11.57%) < MASt3R (23.76%)`** 로 정확히 분리했습니다.
- **`seoul_1` (339m 서울역 대합실)**: `-9.8m` 기울어진 `FAST-LIVO2 raw (3.69%)`와 수평 보정본 `leveled (3.78%)`이 거의 동일한 점수로 3D 기울기 불변성을 입증했고, 대합실 동적·일시 잔상(`Transient/Dynamic Ghost 1.24%`)을 구조적 고스트(`Structural Ghost`)에서 자동 분리했습니다. *(※ 44런 검증에서 `Dynamic`을 `Ghost`에 합치면 `EuRoC ρ_Scale`이 `+0.630 → +0.436`으로 급락하여 형상 분리의 필수성을 실증 — `Dynamic` 단독은 고해상도 정상 SLAM에서 더 많이 검출되어 `-0.756` 음의 상관)*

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

### 3. Phase 3 — 외부 공개 True-GT 대규모 검증 (44 Runs · 11 Sequences · 4 SLAM Paradigms)

`ScaleMaster (ICRA 2026)`와 동일한 3종 단안/파운데이션 SLAM(**`DROID-SLAM` + `MASt3R-SLAM` + `VGGT-SLAM 2.0`**)에 **`DROID Stereo / RGB-D`**까지 포함한 **4종 SLAM × 11개 외부 MoCap/Leica/Vicon True-GT 시퀀스 = 총 44개 런**을 계층화 검증했습니다.

#### A. `EuRoC MAV` (50–130 m 대형 구조 실내, 5개 시퀀스 × 4 SLAM = 20런 — 메인 벤치마크)

| Metric (Zero-GT, Single-SLAM) | Spearman $\rho$ vs GT ATE ($p$) | Kendall $\tau$ | Spearman $\rho$ vs GT Scale ($p$) | Pairwise Acc (전체 / $\|\Delta\text{ATE}\| \ge 2\text{cm}$) |
| :--- | :---: | :---: | :---: | :---: |
| **WeylTopo Card A $K_{\text{riem}}$** | **+0.742 (`p = 0.0002`)** | **+0.540** | **+0.460 (0.0412)** | 85.7% (24/28) / **95.2% (20/21)** |
| **WeylTopo Card A $K_{\text{weyl}}$ Curl** | **+0.715 (`p = 0.0004`)** | **+0.536** | **+0.520 (0.0188)** | **89.3% (25/28)** / **95.2% (20/21)** |
| **WeylTopo Card B Ghost** | **+0.574 (`p = 0.0081`)** | **+0.434** | **+0.630 (`p = 0.0029`)** | 85.7% (24/28) / **90.5% (19/21)** |
| **WeylTopo Card B FiltrationAUC** | **+0.570 (`p = 0.0086`)** | **+0.402** | **+0.553 (0.0114)** | 78.6% (22/28) / 85.7% (18/21) |
| **WeylTopo Card A Sim3Defect** | +0.411 (0.0720) | +0.307 | +0.269 (0.2511) | 82.1% (23/28) / **90.5% (19/21)** |
| Baseline Merged MME | -0.078 (0.7430) | -0.042 | +0.129 (0.5868) | 46.4% (13/28) / 38.1% (8/21) |
| Baseline Merged MPV | -0.044 (0.8550) | -0.053 | +0.110 (0.6450) | 53.6% (15/28) / 47.6% (10/21) |
| Baseline Merged Thick | -0.017 (0.9423) | -0.011 | +0.164 (0.4899) | 57.1% (16/28) / 52.4% (11/21) |
| Baseline Single Thick | +0.276 (0.2397) | +0.148 | +0.569 (0.0088) | 75.0% (21/28) / 76.2% (16/21) |

#### B. `TUM RGB-D` (근거리 책상/비평면 스트레스 테스트, 6개 시퀀스 × 4 SLAM = 24런)

| Metric (Zero-GT, Single-SLAM) | Spearman $\rho$ vs GT ATE ($p$) | Kendall $\tau$ | Spearman $\rho$ vs GT Scale ($p$) | Pairwise Acc (전체 / $\|\Delta\text{ATE}\| \ge 2\text{cm}$) |
| :--- | :---: | :---: | :---: | :---: |
| **WeylTopo Card B Ghost** | **+0.516 (`p = 0.0098`)** | **+0.348** | +0.397 (0.0551) | 75.0% (27/36) / 76.0% (19/25) |
| **WeylTopo Card B FiltrationAUC** | **+0.516 (`p = 0.0098`)** | **+0.341** | **+0.444 (`p = 0.0296`)** | 69.4% (25/36) / 72.0% (18/25) |
| **WeylTopo Card A Sim3Defect** | +0.199 (0.3509) | +0.152 | +0.065 (0.7621) | **77.8% (28/36)** / **84.0% (21/25)** |
| **WeylTopo Card A $K_{\text{riem}}$** | +0.363 (0.0808) | +0.275 | +0.140 (0.5141) | 66.7% (24/36) / 76.0% (19/25) |
| Baseline Merged MME / Thick | -0.056 / -0.010 ($p>0.79$) | -0.040 / +0.007 | +0.049 / +0.030 | 61.1% / 69.4% |
| Baseline Single MME / Thick | -0.360 / -0.227 | -0.246 / -0.138 | -0.295 / -0.217 | 41.7% / 52.8% |

- **통합 44런 (11개 시퀀스 × 4 SLAM)**:
  - **경로 정규화 `Rel-ATE (%L)` 상관 (2 m TUM + 100 m EuRoC 통합 시 Simpson's Paradox 제거)**: **`Card B FiltrationAUC` $\rho = +0.717$ ($p < 0.0001$)** · **`Card B Ghost` $\rho = +0.709$ ($p < 0.0001$)** · **`Card A $K_{\text{riem}}$` $\rho = +0.491$ ($p = 0.0007$)** — 반면 기존 5개 베이스라인은 전부 음수/무상관(`-0.391 ~ +0.021`)!
  - **GT Scale Drift 상관 (무차원)**: **`Card B Ghost` $\rho = +0.586$ ($p < 0.0001$)** · **`Card B FiltrationAUC` $\rho = +0.580$ ($p < 0.0001$)** · **`Card A $K_{\text{riem}}$` $\rho = +0.314$ ($p = 0.038$)** — 기존 5개 베이스라인은 전부 비유의(`-0.158 ~ +0.171`, $p > 0.26$)!
  - **2축 상호보완성**: 대규모 구조 공간(`EuRoC`, 50–130 m)에서는 **Card A (`Curl` $\rho_{\text{RelATE}} = +0.781$, `$K_{\text{riem}}$` $+0.749$, 순위 정확도 95.2%)** 가 압도적이며, 초근거리 책상 방(`TUM`, ~2 m)에서는 **Card B (`Ghost/FiltAUC` $+0.537$, $p = 0.007$)** 가 압도적 → 두 위상 축의 상호보완성을 입증!
  - **시퀀스 내 순위 정확도 ($|\Delta\text{ATE}| \ge 2\text{cm}$)**: `Card A Sim3Defect` **87.0% (40/46)** · `Card A K_riem` **84.8% (39/46)** · `Card B Ghost` **82.6% (38/46)** · `Card A Curl` **80.4% (37/46)** — 모든 기존 베이스라인(`50.0% ~ 63.0%`) 압도!

![Phase 3 Stratified 44-Run External True-GT](results/phase2_external_gt/phase3_stratified_euroc_vs_tum_44runs.png)

> 상세 리포트: [`results/phase2_external_gt/phase2_external_gt_summary.md`](results/phase2_external_gt/phase2_external_gt_summary.md)

#### C. SMdataset 실데이터 4-SLAM 대결 (`FAST-LIVO2` vs `DROID` vs `MASt3R` vs `VGGT-SLAM 2.0`)

| Scene | `FAST-LIVO2` (Ghost / FiltAUC) | `DROID-SLAM` | `MASt3R-SLAM` | `VGGT-SLAM 2.0` |
| :--- | :---: | :---: | :---: | :---: |
| `1116` (직선 복도) | **1.91% / 1.46%** (`Healthy`) | **3.94% / 3.06%** (`Healthy`) | 12.56% / 7.88% (`Moderate`) | 13.41% / 9.84% (`Moderate`) |
| `Eohakdang_roof` (루프) | **1.90% / 1.42%** (`Early_Smooth_Drift`, Card A $K_{\text{riem}}=2.80°$, max `15.6°`) | **5.91% / 4.39%** (`Healthy`) | 19.05% / 14.69% (`Severe`) | 21.99% / 17.45% (`Severe`) |

> 상세 리포트: [`results/phase3_smdataset_4slam/smdataset_4slam_summary.md`](results/phase3_smdataset_4slam/smdataset_4slam_summary.md)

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

### 5. Phase 4 — Zero-GT 자동 서브맵 분할 3자 정면 검증 (`Legacy` vs `M3` vs `M4`, 전체 44 Runs)

기존의 수동/고정 시간(`Legacy`) 분할 한계를 돌파하기 위해 **100% SLAM-독립(Pre-SLAM) 자동 분할 방식 2종**을 설계하고, 11개 외부 True-GT 시퀀스 × 4 SLAM = **전체 44런(각 44개 CloudCompare 컬러 `.pcd` 포함)**으로 정면 비교했습니다:

1. **`M3` (무차원 시야 변화량, Optical-Flow FOV Turnover)**:
   $$\Delta u(t) = \frac{\|\Delta p(t)\|}{D_{\text{med}}(t)} + \frac{\|\Delta \theta(t)\|}{\text{FOV}} \;\approx\; \frac{\text{P75}(\|\mathbf{v}_{\text{flow}}\|)}{f \cdot \text{FOV}_{\text{diag}}} \quad [\text{FOV units}]$$
   - 10개 완전 GT 시퀀스에서 광학 흐름 누적량 `U_total` vs 실제 3D GT 변화량 `ψ_GT` → **Spearman $\rho = +0.988$ ($p < 0.0001$)**.
2. **`M4` (순수 원시 측정값 기반 위상 앵커 컷, Raw-Measurement Topological Anchor Good-Cover — 신규 제안)**:
   - **SLAM 프론트엔드·특징점 매칭·광류 ZERO**: 원본 영상의 **선명도(블러 배제) + 4×4 공간 그래디언트 엔트로피(흰 벽 배제) + 조명 불변 원시 그래디언트 기술자 지오데식 연결성**만으로 앵커 신뢰도 $\mathrm{AnchorScore}(t)$를 계산.
   - 모든 서브맵 경계와 이음새를 $\mathrm{AnchorScore}(t)$ 극대점에 스냅(11개 시퀀스 전 구간 경계 신뢰도 **+15~30% 상승**)하여, 굴곡·회전 구간에서도 Leray **Good Cover** 조건을 만족하는 탄탄한 겹침 $U_i \cap U_{i+1}$을 자동 구성 (총 61개 서브맵).

#### A. 전체 44런 3자 정면 비교 (`Legacy` vs `M3` vs `M4`)

| 영역 / 지표 | `Legacy` (시간) | `M3` (광류 FOV) | **`M4` (원시 위상 앵커)** | 비고 |
| :--- | :---: | :---: | :---: | :--- |
| **통합 44런 `Composite` (`ρ_RelATE`)** | +0.679 (`p<0.0001`) | +0.679 (`p<0.0001`) | **+0.764 (`p<0.0001`)** | **`M4` 전체 1위 (+0.085 향상!)** |
| **통합 44런 `Card A Curl` (`ρ_RelATE`)** | +0.257 (`p=0.092`) | +0.450 (`p=0.002`) | **+0.560 (`p=0.0001`)** | `M4`에서 Card A 유의성 대폭 상승 |
| **통합 44런 `Card A K_riem` (`PairAcc ≥2cm`)** | 84.8% | 78.3% | **87.0% (40/46)** | **`M4` 최고 순위 정확도** |
| **`EuRoC` 20런 `Composite` (`ρ_RelATE` / `ρ_ATE`)** | +0.688 / +0.634 | +0.642 / +0.577 | **+0.895 / +0.840** | **`M4` 메인 벤치마크 압도적 신기록!** |
| **`EuRoC` 20런 `Card A Sim3Defect` (`PairAcc`)** | 90.5% (`ρ_ATE +0.411`) | 90.5% (`ρ_ATE +0.673`) | **100.0% (28/28, `ρ_ATE +0.802`)** | **28쌍 중 28쌍 100% 완벽 순위!** |
| **`EuRoC` 20런 `Card A K_riem` (`PairAcc` / `ρ_ATE`)** | 95.2% / +0.742 | 90.5% / **+0.837** | **96.4% (27/28)** / +0.808 | `M3`·`M4` 모두 `Legacy` 압도 |
| **`EuRoC` 20런 `Card B FiltAUC` (`PairAcc ≥2cm`)** | 85.7% | 85.7% | **90.5% (19/21)** | **`M4` 최고** |
| **`TUM` 24런 `Card B Ghost` (`ρ_RelATE` / `ρ_Scale`)** | **+0.536** / +0.397 | +0.480 / **+0.442** | +0.334 / +0.222 | 2 m 초근거리 짧은 룸(38–46s)에선 `M3`가 유리 |

- **결론**: 대형 실주행·곡선·드론 환경(`EuRoC` 메인 벤치마크 및 통합 44런 `Composite`)에서는 **SLAM 기법 ZERO인 순수 원시 위상 앵커 컷(`M4`)이 압도적 1위**(`EuRoC Composite ρ_RelATE = +0.895`, `Sim3Defect 100.0% = 28/28`, 통합 44런 `Composite +0.764`)를 달성했습니다. 반면 2 m 책상 초근거리(`TUM`, 38–46s)에서는 `M3`(광류 FOV)가 세밀한 6분할로 `Ghost`/`Scale` 상관을 더 잘 유지합니다.

![Auto-Slicing Criteria Comparison](results/phase4_auto_slicing/auto_slicing_comparison.png)

> 상세 리포트: [`results/phase4_m4_topo_44runs/phase4_legacy_vs_m3_vs_m4_44runs.md`](results/phase4_m4_topo_44runs/phase4_legacy_vs_m3_vs_m4_44runs.md) · [`results/phase4_m3_44runs/phase4_legacy_vs_m3_44runs.md`](results/phase4_m3_44runs/phase4_legacy_vs_m3_44runs.md) · [`results/phase4_auto_slicing/auto_slicing_comparison.md`](results/phase4_auto_slicing/auto_slicing_comparison.md)

---

### 6. 실행 시간(Runtime) · VRAM 오버헤드 & ScaleMaster (ICRA 2026) 포지셔닝

#### A. 실측 CPU 런타임 (GPU 불필요, [`results/phase3_runtime_overhead/runtime_overhead_summary.md`](results/phase3_runtime_overhead/runtime_overhead_summary.md))

| Scene | SLAM | Submaps (Pairs) | Card A (Hodge) | Card B Total (Per Pair) | **Total WeylTopo CPU Audit** |
| :--- | :--- | :---: | :---: | :---: | :---: |
| TUM `fr1_room` | `DROID-Mono` | 4 (3) | **0.088 s** | 7.94 s (2.65 s/pair) | **8.03 s** |
| EuRoC `MH_01_easy` | `DROID-Mono` | 17 (15) | **0.587 s** | 21.36 s (1.42 s/pair) | **21.95 s** |
| SMdataset `1116` (57 m) | `FAST-LIVO2` / `MASt3R` | 4 (3) | **0.058 s** | 6.79–7.67 s | **6.85–7.72 s** |
| SMdataset `roof` (115 m) | `FAST-LIVO2` | 6 (4) | **0.095 s** | 10.13 s (2.53 s/pair) | **10.22 s** |
| SMdataset `seoul_1` (339 m) | `DROID-SLAM` | 10 (9) | **0.183 s** | 20.95 s (2.33 s/pair) | **21.13 s** |

- **VRAM 이점**: 3D 파운데이션 SLAM(`MASt3R-SLAM`)은 12 GB GPU에서 대형 실내(`roof`, `seoul_1`) 단일 실행 시 OOM 또는 41.3% 조기 종료되지만, 서브맵 피복 실행 시 전 구간 100% 완주 가능.

#### B. ScaleMaster (ICRA 2026) 및 기존 무참조 지표와의 역할 비교

| 프레임워크 | GT 필요 여부 | 평가 대상 | 감지 가능한 오류 |
| :--- | :---: | :--- | :--- |
| **ScaleMaster (ICRA 2026)** | **GT 필요** (벤치마크 평가 시) | 3D 파운데이션 SLAM(`DROID`/`MASt3R`/`VGGT`)의 스케일 정확도 벤치마크 | GT 대비 절대/상대 스케일 오차 (오프라인 벤치마크 구축용) |
| **기존 No-Ref (MME / MPV / Thick)** | **Zero-GT** | 단일 완성 점군의 국소 평면 분산·엔트로피 | 10–20 cm 이내 미세 블러만 감지 (`>25 cm` 점프·전역 스케일 드리프트에 맹목, 44런 `Rel-ATE` $\rho \le +0.02$) |
| **WeylTopo (Ours)** | **Zero-GT · Zero-Fusion** | 단일 SLAM의 겹치는 서브맵 피복 (모든 모달리티: LiDAR/Visual/Foundation) | **전역 스케일·회전 드리프트(Card A)** + **3D 이중벽·이중바닥(Card B)** 동시 진단 + 동적/비평면 잔차 분리 (`Rel-ATE` $\rho = +0.717$, `EuRoC` $\rho = +0.781$) |

#### C. SMdataset 실데이터 M4 위상 앵커 4-SLAM 대결 (`1116` · `roof` + 블라인드 테스트 `어학당 계단` · `310D`, 16런)

| Scene | SLAM | Submaps | Ghost (%) | Filt AUC (%) | Card A Curl (%) | $K_{\text{riem}}$ (°) | Sim3Def (%) | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Eohakdang1116` | `FAST-LIVO2` | 7 | **1.68%** | **1.31%** | 0.49% | **0.04°** | 0.98% | `Healthy` |
| `Eohakdang1116` | `DROID-SLAM` | 7 | **2.44%** | **1.72%** | **0.07%** | 0.43° | 0.64% | `Healthy` |
| `Eohakdang1116` | `VGGT-SLAM 2.0` | 7 | 9.07% | 6.74% | 1.44% | 0.33° | 1.78% | `Moderate_Structural_Drift` |
| `Eohakdang1116` | `MASt3R-SLAM` | 7 | 15.31% | 13.56% | 1.14% | 1.70° | 2.51% | `Severe_Structural_Tear` |
| `Eohakdang_roof` | `DROID-SLAM` | 8 | **1.92%** | **1.42%** | **0.12%** | **0.40°** | **0.52%** | `Healthy` |
| `Eohakdang_roof` | `FAST-LIVO2` | 8 | **4.97%** | **4.26%** | 0.51% | 1.91° | 1.62% | `Healthy` |
| `Eohakdang_roof` | `MASt3R-SLAM` | 8 | 12.86% | 9.99% | 0.81% | 0.89° | 1.44% | `Moderate_Structural_Drift` |
| `Eohakdang_roof` | `VGGT-SLAM 2.0` | 8 | 14.96% | 12.10% | 0.66% | 0.94° | 3.27% | `Moderate_Structural_Drift` |
| `Eohakdang_stairs` *(3D 계단)* | `DROID-SLAM` | 5 | **9.29%** | **9.10%** | **0.78%** | **0.34°** | **15.86%** | `Moderate_Structural_Drift` |
| `Eohakdang_stairs` *(3D 계단)* | `VGGT-SLAM 2.0` | 5 | 11.15% | 10.46% | 3.19% | 4.22° | 21.30% | `Moderate_Combined_Drift` |
| `Eohakdang_stairs` *(3D 계단)* | `MASt3R-SLAM` | 5 | 26.95% | 26.58% | 14.03% | 7.20° | 59.71% | `Severe_Collapse` |
| `Eohakdang_stairs` *(3D 계단)* | `FAST-LIVO2` *(635m 발산)* | 5 | 41.17% | 40.74% | 0.00% | 0.00° | **84.72%** | `Severe_Structural_Tear` |
| `Room_310D` *(미공개 블라인드)* | `DROID-SLAM` | 8 | **7.09%** | **6.23%** | **0.14%** | **0.41°** | **1.88%** | `Moderate_Structural_Drift` |
| `Room_310D` *(미공개 블라인드)* | `VGGT-SLAM 2.0` | 8 | 8.76% | 7.29% | 0.87% | 0.73° | 2.49% | `Moderate_Structural_Drift` |
| `Room_310D` *(미공개 블라인드)* | `MASt3R-SLAM` | 8 | 9.37% | 8.01% | 1.08% | 1.54° | 8.62% | `Moderate_Structural_Drift` |
| `Room_310D` *(미공개 블라인드)* | `FAST-LIVO2` *(4km 발산)* | 8 | 34.86% | 33.82% | 0.00% | 0.00° | **92.54%** | `Severe_Structural_Tear` |

> 상세 리포트: [`results/phase4_m4_smdataset_4slam/m4_smdataset_4slam_summary.md`](results/phase4_m4_smdataset_4slam/m4_smdataset_4slam_summary.md)

#### D. 실전 보너스 데모 — 무캘리브레이션 생 아이폰 영상 (`IMG_6679.MOV`, 65.3초 ㄱ자 복도 · Zero-GT)

LiDAR·IMU·카메라 캘리브레이션·GT가 전혀 없는 일반 아이폰 세로 영상(`720×1280`, `65.3s`)에 **`M4` 자동 분할(5서브맵, 경계 `AnchorScore 0.585 → 0.634`) + 3종 단안 SLAM + WeylTopo Zero-GT 진단**을 적용했습니다:

| Zero-GT 순위 | SLAM | `Structural Ghost (%)` ↓ | `FiltAUC (%)` ↓ | `Card A Curl (%)` ↓ | `K_riem (°)` ↓ | `Sim3Def (%)` ↓ | **Composite ↓** | 판정 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1위** | **DROID-SLAM (Mono)** | 5.58% | 5.03% | **0.72%** | **0.35°** | **1.30%** | **5.72** | `Healthy` |
| **2위** | **MASt3R-SLAM** | **4.78%** | **4.21%** | 2.29% | 0.64° | 7.52% | **7.23** | `Early_Smooth_Drift` |
| **3위** | **VGGT-SLAM 2.0** | **20.08%** | **18.05%** | **2.90%** | **0.82°** | **13.19%** | **22.80** | `Severe_Collapse` |

- 육안 대조 결과와 100% 일치: **`DROID`**는 90° 직각 코너 유지, **`MASt3R`**는 벽은 매끈하지만 코너가 예각으로 꺾이는 드리프트(`Card A` 적발), **`VGGT`**는 코너 이후 이중벽 붕괴(`Card B 20.08%` 적발).

![iPhone IMG_6679 Zero-GT WeylTopo M4 Demo](results/phase4_iphone_demo/IMG6679_WeylTopo_3SLAM_Comparison.png)

> 상세 리포트: [`results/phase4_iphone_demo/IMG6679_WeylTopo_Summary.md`](results/phase4_iphone_demo/IMG6679_WeylTopo_Summary.md)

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
│   ├── 18_render_lio_ablation_snapshots.py    # Phase 2 P2-4 LIVO vs LIO-only 3D 비교 렌더러
│   ├── 18a_run_euroc_droid.py                 # Phase 3 Task A: EuRoC MAV 다운로드/보정 + DROID(Stereo/Mono)
│   ├── 18b_run_euroc_mast3r.py                # Phase 3 Task A: EuRoC MAV MASt3R-SLAM 배치 실행기
│   ├── 19_run_vggt_slam_submaps.py            # Phase 3 Task C: VGGT-SLAM 2.0 서브맵 어댑터 (EuRoC/TUM)
│   ├── 19b_run_vggt_smdataset.py              # Phase 3 Bonus C4: SMdataset 4-SLAM 비교 실행기
│   ├── 20_test_auto_slicing_criteria.py       # Phase 4: Zero-GT 자동 서브맵 분할 기준 3종 비교 (14 시퀀스)
│   ├── 21_ab_slicing_full_eval.py             # Phase 4: 기존(시간) vs M3(시야 변화량) 16-Run 실측 A/B 대결
│   ├── 22_benchmark_runtime_and_overhead.py   # Phase 3: 실측 CPU 런타임 벤치마크
│   ├── 22_run_full_m3_44runs_and_pcds.py      # Phase 4: M3(광류 FOV) 전체 44런 + 44 PCD 배치 실행기
│   ├── 23_run_full_m4_topo_anchor_44runs.py   # Phase 4: M4(순수 원시 측정 위상 앵커) 전체 44런 + 44 PCD + 3자 비교기
│   ├── 24_run_m4_smdataset_4slam.py           # Phase 4: SMdataset 실데이터(1116/roof) M4 4-SLAM 실행 및 PCD 추출기
│   └── run_card_ab_linux.py                   # SMdataset Card A/B 일괄 실행기
├── results/
│   ├── card_a_hodge_3comp/                    # Card A 3-Component Hodge 12개 시퀀스 결과 (V2.2)
│   ├── card_ab/                               # 1116 / roof / Renaissance1 / ch_5th Card A/B 결과
│   ├── card_ab_library1/                      # library1 (5Hz) Card A/B 결과 및 3-View 이미지
│   ├── card_ab_seoul1/                        # seoul_1 (339m) Card A/B 결과 및 3-View 이미지
│   ├── phase2_baselines_sensitivity/          # Phase 2A/2B 비교표 및 스트레스 테스트 그래프
│   ├── phase2_external_gt/                    # Phase 3 44개 런 (EuRoC 20 + TUM 24, 4 SLAMs) True-GT 결과
│   ├── phase2_lio_ablation/                   # Phase 2 P2-4 LIVO vs LIO-only 센서 Ablation 결과
│   ├── phase3_runtime_overhead/               # Phase 3 CPU 런타임 실측 결과
│   ├── phase3_smdataset_4slam/                # Phase 3 Bonus C4 SMdataset 4-SLAM 비교 결과
│   ├── phase4_auto_slicing/                   # Phase 4 자동 분할 물리 검증 및 16-Run A/B 결과
│   ├── phase4_iphone_demo/                    # 실전 보너스: 무캘리브레이션 생 아이폰 영상(IMG_6679) Zero-GT M4 데모
│   ├── phase4_m3_44runs/                      # Phase 4 M3(광류 FOV) 전체 44런 결과 및 Legacy vs M3 비교표
│   ├── phase4_m4_topo_44runs/                 # Phase 4 M4(원시 위상 앵커) 전체 44런 결과 및 3자 비교표
│   └── phase4_m4_smdataset_4slam/             # Phase 4 SMdataset(1116/roof/stairs/310D) M4 4-SLAM 결과 (16런)
└── archive/
    ├── legacy_v1_fusion/                      # 초기 V1–V4 서브맵 융합 보정 실험 아카이브
    └── legacy_docs/                           # 완료된 Phase 1 실행 지시서 아카이브
```

> 대용량 포인트클라우드(`.pcd`), ROS bag(`.bag`, `.db3`), 모델 가중치(`.pth`)는 `.gitignore`로 제외되어 있습니다.
