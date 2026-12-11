# 분자 구조로 예측하는 향의 쾌적도 (Tabular Regression)

사람이 향 분자를 맡았을 때 느끼는 **쾌적도(0~100)** 를 평가자 정보, 농도, 그리고 **RDKit으로 계산한 분자 구조 피처**로 예측하는 회귀 문제입니다.
실습과제(기온 예보 오차 예측, 전력 수요 예측)와 같은 형식으로 문제를 직접 정의하고 해결했습니다.

## 1. 문제 정의

이 데이터셋은 Keller & Vosshall(2016)의 후각 실험 결과를 바탕으로 합니다. 이 실험에서는 구조가 다양한 향 분자 480종을 두 가지 농도로 준비해 평가자 55명이 평가했습니다.
여기에 각 분자의 구조식(SMILES)에서 RDKit으로 계산한 물성·작용기 피처를 붙여, **해당 시행의 쾌적도(pleasantness)** 를 예측하는 회귀(regression) 문제를 만들었습니다.
각 행은 평가자 한 명이 향 하나를 맡은 시행 한 번입니다. 그 평가자의 정보, 향 이름과 농도, 같은 시행에서 매긴 강도·익숙함, 분자 구조 피처가 주어집니다.
일부 값에는 입력 오류 코드(이상치)가 섞여 있고, 비어 있는(결측) 값도 있습니다. train과 test 모두에 이상치와 결측치가 있습니다.

| 컬럼 | 설명 |
|---|---|
| record_id | 기록 관리용 번호 (숫자형, 정수) |
| subject_id | 평가자 번호 (문자형, P01~P55) |
| gender, age | 평가자 성별 (문자형), 나이 (숫자형) |
| odor_name | 향 분자 이름 (문자형) |
| dilution | 희석 비율 (문자형: 1_10, 1_1000, 1_100000, 1_10000000) |
| log_concentration | 농도의 log10 값 |
| intensity | 같은 시행에서 매긴 향의 강도 (0~100) |
| familiarity | 같은 시행에서 매긴 익숙함 (0~100) |
| knows_odor | 무슨 냄새인지 안다고 답했는지 (문자형: Yes, No) |
| mol_weight | 분자량 (g/mol) |
| logp | 지질친화도 (Crippen logP) |
| tpsa | 극성 표면적 (Å²) |
| h_donors, h_acceptors | 수소결합 주개·받개 수 |
| rot_bonds | 회전 가능한 결합 수 |
| n_rings, n_aromatic_rings | 고리 수, 방향족 고리 수 |
| heavy_atoms | 수소를 뺀 원자 수 |
| frac_sp3 | sp3 탄소 비율 |
| n_oxygen, n_nitrogen | 산소·질소 원자 수 |
| n_ester, n_aldehyde, n_ketone, n_alcohol, n_acid, n_amine | 작용기 개수 (에스터, 알데하이드, 케톤, 알코올, 카복실산, 아민) |
| n_sulfur | 황 원자 수 |
| panel_code | 기록 관리용 코드 (문자형) |
| session_slot | 기록 관리용 번호 (1~4) |
| **pleasantness** | **향의 쾌적도 (0~100) ← 예측할 정답** |

- 샘플 수: 훈련 28,902개, 테스트 12,387개 / 피처 수: 31개 (숫자형 25개, 문자형 6개)
- 테스트 데이터는 정답이 없고 각 행을 구분하는 `index` 열이 있다는 점을 빼면 훈련 데이터와 구성이 같습니다.
- 테스트의 모든 행(12,387개)에 대해 예측값을 제출해야 합니다. 이상치·결측치가 있는 행도 지우지 말고 예측하세요.
- **평가: MAE (Mean Absolute Error)**, Baseline **MAE 18.0** 이하 달성 시 통과.
  (참고: train 평균으로 모두 찍으면 MAE 23.11, 향마다 평균을 내서 찍으면 20.44)

## 2. 폴더 구조

```
fragrance-pleasantness/
├── README.md
├── solution.ipynb            # 풀이 코드 (Colab에서 바로 실행)
├── make_dataset.py           # 원본 → train/test/sample_submission 생성 (RDKit 분자 피처 계산)
└── data/
    ├── train.csv             # 학습 데이터 (정답 포함)
    ├── test.csv              # 테스트 데이터 (정답 없음)
    ├── sample_submission.csv # 제출 양식
    ├── solution/solution.csv # 테스트 정답 (채점용)
    └── raw/                  # 원본 분자·자극·평가자 정보 (molecules, stimuli, subjects)
```

전체 용량 약 6MB (25MB 미만). 원본 평가 기록 `behavior.csv`(68MB)는 용량 제한 때문에 넣지 않았고, `make_dataset.py` 가 Pyrfume GitHub에서 자동으로 내려받습니다.

## 3. 실행 방법 (Colab 기준)

1. https://colab.research.google.com 접속 → **파일 → 노트북 열기 → GitHub** 탭
2. 이 저장소 주소 `https://github.com/yangseungyu/fragrance-pleasantness` 를 입력하고 `solution.ipynb` 선택
3. **런타임 → 모두 실행**
   - 첫 셀이 이 저장소를 `git clone` 해서 `data/` 폴더의 데이터를 읽고, 모델 셀에서 `catboost` 를 설치합니다.
   - 실행이 끝나면 `sample_submission.csv` (예측값이 채워진 제출 파일)가 생성되고, 마지막 셀에 TEST MAE가 출력됩니다 (15.99).
   - 전체 실행 시간 약 1분 (CPU)

데이터를 처음부터 다시 만들고 싶다면:
```
pip install rdkit
python make_dataset.py      # seed 고정, 같은 결과 생성
```

## 4. 해결 방법과 결과

1. `get_dummies` 로 문자형 컬럼 원-핫 인코딩, `align` 으로 train/test 컬럼 맞추기
2. 오류 코드 `-999`, `9999` → 결측(NaN)
3. `interpolate` + 중앙값으로 결측 채우기
4. `CatBoostRegressor(depth=8, l2_leaf_reg=10, loss_function='MAE')` 학습 후 예측

| 방법 | Test MAE |
|---|---|
| train 평균으로 예측 | 23.11 |
| 향별 평균으로 예측 | 20.44 |
| 통과 기준 | 18.00 |
| **CatBoost (본 풀이)** | **15.99** |

중요 피처: familiarity(익숙함) > intensity(강도) > n_sulfur(황 원자 수) > n_acid(카복실산 수) > age

화학적으로 보면 황 원자가 있는 분자의 평균 쾌적도는 30.5, 카복실산은 34.1로 낮았고, 에스터는 51.0으로 높았습니다 (전체 평균 45.1).

## 5. 데이터 출처

- Keller A, Vosshall LB (2016). *Olfactory perception of chemically diverse molecules.* BMC Neuroscience 17:55.
  https://doi.org/10.1186/s12868-016-0287-2 (CC BY 4.0)
- 정리본: Pyrfume 데이터 저장소 https://github.com/pyrfume/pyrfume-data (`keller_2016` 폴더)

원본에서 '냄새를 맡았다'고 답한 시행만 사용했고, 분자 구조 피처 계산(RDKit), 기록 관리용 컬럼 추가, 결측치·이상치 주입, train/test 분할을 적용했습니다 (`make_dataset.py`).
평가자의 인종·민족 정보는 예측 피처로 사용하지 않았습니다.
