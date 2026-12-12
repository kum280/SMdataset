# 다음 실험 지시서 (Linux 워크스테이션 실행용 — Card A & Card B Go/No-Go 확정)

> **목적**: Mac 쪽 분석 결과를 바탕으로 **컷(CUT)할 항목**과 **메인 논문 2축(Card B + Card A)**을 확정하고, Linux PC에서 바로 실행해야 할 3가지 핵심 검증 실험을 정리한 실행 지시서입니다.  
> **원칙**: 100% 단일 SLAM 독립 (Zero-Fusion, Zero-GT). 결과물(`.md`, `.json`, `.png`, 대용량 `.pcd` 제외)은 `results/`에 정리해 GitHub에 `git push` + 노션에 업로드합니다.

---

## 0. 연구 방향 확정 요약 (CUT vs KEEP)

- ❌ **CUT (더 이상 메인으로 쓰지 않음)**
  - `scripts/08_eval_scale_drift_metrics.py`의 **`CSTI`** (복도 폭/높이 불변 가정 — `1116` X=28m 넓어짐 및 문 투과에서 정상 `FAST-LIVO2`가 59% 오경보 발생하는 한계 확인됨)
  - `TRI` 단독 지표, 2D 수평 슬라이스 $H_1$, 정적 단일 점군 $H_0$, 서브맵 강체 보정(Map Repair) 메인화
- ✅ **KEEP (논문 메인 2축)**
  - **메인 축 1 (Local — Card B)**: `scripts/10_topology_of_disagreement.py` — **불일치 집합의 위상 (Topology of Disagreement)**  
    상호 카메라 가시권(Frustum) 교집합의 불일치 점군에서 **3D RANSAC 유령 시트(이중 바닥/이중 벽 = 빨강)** vs **잔여 $H_0$ 동적 덩어리(보행자 = 파랑)** 분리.  
    *(이미 `1116`, `루프`, `ch_5th`, `Renaissance1` 4개 실데이터셋에서 100% 정답 순위 + `ch_5th` 찢어진 복도 국소화 입증 완료!)*
  - **메인 축 2 (Global — Card A)**: `scripts/09_weyl_hodge_scale_eval.py` — **Discrete Weyl–Riemann 3성분 Hodge 분해 (`Exact` / `Curl` / `Harmonic` + `K_riem`) + Adaptive Ground-Wheel $\hat{\beta}$**  
    *(이중벽 없이 서서히 크기만 쪼그라드는 전역 스케일 드리프트 포착)*

---

## 1. [Task 1 — 최우선 Go/No-Go #1] `seoul_1` (서울역 339m) Card B 검증

**목표**: 보행자가 많은 실제 서울역 대합실(`seoul_1`)에서 **기울기 불변성**과 **보행자(파랑) vs 이중 바닥(빨강) 분리력**을 입증.

### 실행 대상 (총 4개 비교!)
1. `seoul_1` **FAST-LIVO2 (기울어진 원본 `-9.8m`)**
2. `seoul_1` **FAST-LIVO2 (수평 보정본)**
3. `seoul_1` **DROID-SLAM**
4. `seoul_1` **MASt3R-SLAM (이중 바닥 발생 케이스)**

### 실행 방법
- `/home/jiji/Desktop/MAP test/위상수학_seoul_1/` (또는 `seoul_1` 서브맵 작업 디렉토리)의 서브맵 PCD + 궤적을 대상으로 `scripts/run_card_ab_linux.py` (또는 `scripts/10_topology_of_disagreement.py` + 기존 3-View 컬러 시각화 스크립트) 실행.
- **중요**: `FAST-LIVO2` 기울어진 원본과 수평 보정본을 **반드시 둘 다** 돌려 3D 회전/기울기 불변성을 정량 증명할 것!

### Go/No-Go 통과 기준
- [ ] `FAST-LIVO2 (기울어진 원본)` ≈ `FAST-LIVO2 (수평 보정본)` 모두 **Ghost Sheet(빨강) 비율 낮음**
- [ ] 서울역 보행자들이 Ghost Sheet가 아니라 **Dynamic Blob(파랑)** 으로 분리됨
- [ ] `MASt3R (이중 바닥)` 의 **Ghost Sheet(빨강) 비율·면적이 FAST-LIVO2 대비 3배 이상** 뚜렷하게 높게 검출됨

### 저장 경로
- `results/card_ab_seoul1/card_ab_summary.md`
- `results/card_ab_seoul1/card_ab_report.json`
- `results/card_ab_seoul1/seoul_1_{fastlivo2_raw,fastlivo2_leveled,droid,mast3r}_cardB_3view.png`

---

## 2. [Task 2 — 최우선 Go/No-Go #2] `library1 (5Hz)` Card B + Card A 역전 검증

**목표**: 5Hz 저프레임 열화로 LiDAR가 무너지고 MASt3R가 1등이 되는 **사전 예상 역전 시나리오**에서, Card B (`Ghost Sheet %`)와 Card A (`Curl`, `Wheel β`) 모두 GT 없이 **`MASt3R < FAST-LIVO2 < DROID`** 순위를 정확히 맞히는지 확인.

### 실행 대상
- `library1 (5Hz)`: `MASt3R-SLAM`, `FAST-LIVO2`, `DROID-SLAM` (경로: `/home/jiji/Desktop/MAP test/위상수학_library1/` 및 서브맵 작업 폴더)

### Go/No-Go 통과 기준
- [ ] Card B (`Ghost Sheet %`) 순위: **`MASt3R < FAST-LIVO2 < DROID`**
- [ ] Card A (`K_weyl Curl %` 및 `K_riem deg`) 순위: **`MASt3R < FAST-LIVO2 < DROID`**

### 저장 경로
- `results/card_ab_library1/card_ab_summary.md`
- `results/card_ab_library1/card_ab_report.json`
- `results/card_ab_library1/library1_{fastlivo2,droid,mast3r}_cardB_3view.png`

---

## 3. [Task 3 — Card A 핵심] 브리지 + 루프 포함 **3성분 Weyl Hodge (`Exact` / `Curl` / `Harmonic`)** 실데이터 분리 실행

**배경**: 이전 `run_card_ab_linux.py` 실행에서는 `map_test_work`에 브리지 서브맵(`bridge*`)과 공간 재방문 루프 엣지(`revisit_edges`)가 없어 `K_weyl(Curl)`과 `H_weyl(Harmonic)`이 계산되지 않고 `Wheel β`만 출력되었음.

### 실행 방법
- `1116`, `루프`, `library1`, `seoul_1` 의 3종 SLAM에 대해, 기존 `위상 수학` 실험에서 사용한 **서브맵 + 브리지(또는 전체 궤적 브리지) + 물리적 재방문 루프 엣지(`루프`, `seoul_1`)** 를 `cover_spec.json` 형식으로 구성해 `scripts/09_weyl_hodge_scale_eval.py --cover-json` 실행.
  - **주의 (수학적 엄밀성)**:
    - 실제 삼중 시간 겹침($U_i \cap U_j \cap B_k \neq \emptyset$)만 2-simplex(면)로 채워 **`K_weyl(Curl)`** 계산
    - 물리적 공간 재방문 엣지(`revisit_edges`: 예 `루프`의 `sub00↔sub05`, `seoul_1` 재방문 쌍)는 2-simplex로 채우지 않고 비워 두어 $\beta_1 \ge 1$ **진짜 `H_weyl(Harmonic)`** 계산!

### Go/No-Go 통과 기준
- [ ] 오픈루프(`1116`, `library1`): $\beta_1 = 0$, `H_weyl(Harm) = 0.00%`, 국소 드리프트가 `K_weyl(Curl)`과 `K_riem`으로 깔끔히 출력
- [ ] 폐루프(`루프`, `seoul_1`): $\beta_1 \ge 1$, **국소 `K_weyl(Curl)`과 전역 재방문 `H_weyl(Harm)`이 서로 직교 분리**(`orthogonality_check_max < 1e-10`)되어 출력

### 저장 경로
- `results/card_a_hodge_3comp/hodge_3comp_summary.md`
- `results/card_a_hodge_3comp/hodge_3comp_report.json`

---

## 4. [Task 4 — 선택 보강] `ch_5th` Wheel 원인 체크 & LiDAR-only 1건 (여유 시)
1. `ch_5th` FAST-LIVO2에서 `Wheel β = +9.91% (rms 17.07%)`가 튄 것이 원본 기울기(`Z-span 5.49m`) 때문인지, 수평 보정/서브맵 바닥 RANSAC 체크로 1줄 확인.
2. 여유가 되면 `configs/smhandheld_lio_only.yaml` (`img_en: 0`)로 `1116` 또는 `루프`에서 **순수 LiDAR-Inertial (LIO)** 1건 실행 → Camera vs LiDAR vs Camera+LiDAR 비교군 확보.

---

## 5. 완료 후 GitHub 업로드 체크리스트
- [ ] `results/card_ab_seoul1/` (`.md`, `.json`, `_3view.png`)
- [ ] `results/card_ab_library1/` (`.md`, `.json`, `_3view.png`)
- [ ] `results/card_a_hodge_3comp/` (`.md`, `.json`)
- [ ] `git add results/ && git commit -m "Add seoul_1 & library1 Card A/B and 3-component Weyl Hodge results" && git push`

> **다음 마일스톤 (Task 1~3 Go 통과 후 진행)**: 외부 진짜 GT 공개 데이터셋(`ScaleMaster` 또는 `EuRoC`/`Hilti`) 1~2개 시퀀스 + `VGGT-SLAM` 추가 및 `MME` / `MPV` / `MOM` 정면 순위 상관(Kendall $\tau$ / Spearman $\rho$) 벤치마크!
