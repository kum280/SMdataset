# Linux 실행 가이드 (Card A · Card B · Scale Drift 평가)

## 1. 새로 추가된 파일 구성

```text
SMdataset/
├── configs/
│   └── smhandheld_lio_only.yaml        # 순수 LiDAR-Inertial(img_en: 0) 비교군 설정
├── scripts/
│   ├── 08_eval_scale_drift_metrics.py  # 맵 기반 CSTI(무참조) + LSDF(스케일/강체 분해) + Cross-Session 1116↔루프
│   ├── 09_weyl_hodge_scale_eval.py     # [카드 A] Discrete Weyl-Riemann 3성분 Hodge + Adaptive Ground-Wheel
│   ├── 10_topology_of_disagreement.py  # [카드 B] 불일치 집합의 위상 (이중 바닥/벽 vs 서울역 보행자 분리)
│   └── run_card_ab_linux.py            # [원클릭 통합 실행기] 폴더 자동 탐색 → 카드 A + 카드 B 일괄 실행
└── LINUX_RUN_GUIDE.md                  # 이 문서
```

필수 패키지: `numpy`, `scipy`, `matplotlib` (기존 `06_optimize_and_export.py` 돌리던 Python 환경 그대로 사용 가능)

---

## 2. Linux PC에서 3단계 실행 방법

### Step 0. 환경 & 파일 자동 점검 (`--scan`)
```bash
cd ~/Desktop/SMdataset
python3 scripts/run_card_ab_linux.py --scan
```
> `/home/jiji/Desktop/SMdataset/data_2611/map_test_work` 와 `MAP TEST` / `MAP test` 아래에 있는 서브맵·궤적·PCD 개수를 자동으로 확인합니다.

---

### Step 1. [카드 A + 카드 B] 통합 실행 (`1116`, `루프`, `seoul_1`, `library1`)

#### (A) `map_test_work` 전체 자동 실행 (`1116` · `루프` 등)
```bash
python3 scripts/run_card_ab_linux.py \
  --work-root "/home/jiji/Desktop/SMdataset/data_2611/map_test_work" \
  --out-dir "/home/jiji/Desktop/MAP TEST/card_ab_results"
```

#### (B) `seoul_1` / `library1` 등 원하는 폴더 직접 지정 실행
```bash
python3 scripts/run_card_ab_linux.py \
  --slam-dir "seoul1_FL2=/path/to/seoul_1/fastlivo2" \
  --slam-dir "seoul1_DROID=/path/to/seoul_1/droid" \
  --slam-dir "seoul1_MASt3R=/path/to/seoul_1/mast3r" \
  --out-dir "/home/jiji/Desktop/MAP TEST/card_ab_seoul1"
```

> **출력물**: `card_ab_summary.md` (논문용 통합 표) + `card_ab_report.json` (상세 수치)

---

### Step 2. `1116` · `루프` 맵 스케일 드리프트 & Cross-Session (`1116 ↔ 루프`) 평가 (`08`)
```bash
python3 scripts/08_eval_scale_drift_metrics.py \
  --map-root "/home/jiji/Desktop/MAP TEST" \
  --out-dir "/home/jiji/Desktop/MAP TEST/scale_drift_eval"
```
> **출력물**: `1116_scale_drift_analysis.png`, `loop_xsession_scale_drift_analysis.png` (4패널 그래프) + `*_summary.md` + `*_report.json`

---

### Step 3. (선택) 카드 B 단독 — `seoul_1` 이중바닥 쌍 1:1 정밀 점검
```bash
python3 scripts/10_topology_of_disagreement.py \
  --pcd-a "/path/to/sub00.pcd" --traj-a "/path/to/sub00_traj.txt" \
  --pcd-b "/path/to/sub01.pcd" --traj-b "/path/to/sub01_traj.txt" \
  --tau 0.14 \
  --out-dir "/home/jiji/Desktop/MAP TEST/disagree_check"
```

---

## 3. 결과 공유 (GitHub로 올리면 바로 분석!)
실행 후 생성된 작은 결과 파일들(`.md`, `.json`, `.png` — 대용량 `.pcd`는 `.gitignore`로 자동 제외됨)을 `results/` 아래에 복사해 `git push`해 주시면 바로 Go/No-Go 판정 및 논문 표/그림 정리를 이어서 진행합니다!
