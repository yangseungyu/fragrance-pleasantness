# 향 분자 쾌적도 예측

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yangseungyu/fragrance-pleasantness/blob/main/solution.ipynb)

머신러닝 기말 개별 프로젝트입니다.

향 분자를 맡았을 때 사람이 느끼는 쾌적도(0~100)를 예측하는 회귀 문제입니다. Keller & Vosshall(2016)의 후각 실험 데이터를 사용했고, 각 분자의 구조식(SMILES)에서 RDKit으로 분자량, logP, 작용기 개수 같은 화학 피처를 계산해서 붙였습니다.

## 데이터

| 파일 | 행 수 | 설명 |
|---|---|---|
| data/train.csv | 28,902 | 학습 데이터 (정답 `pleasantness` 포함) |
| data/test.csv | 12,387 | 테스트 데이터 (정답 없음, `index` 열 있음) |
| data/sample_submission.csv | 12,387 | 제출 양식 |
| data/solution/solution.csv | 12,387 | 테스트 정답 (채점용) |

한 행은 평가자 한 명이 향 하나를 맡은 한 번의 시행입니다. train과 test 모두 결측치와 입력 오류 값(-999, 9999)이 섞여 있습니다.

평가는 MAE로 하고, MAE 18.0 이하면 통과입니다. 참고로 train 평균으로 모두 예측하면 23.11, 향마다 평균을 내서 예측하면 20.44입니다.

### 컬럼

| 컬럼 | 설명 |
|---|---|
| record_id | 기록 관리용 번호 |
| subject_id | 평가자 번호 (P01~P55) |
| gender, age | 평가자 성별, 나이 |
| odor_name | 향 분자 이름 |
| dilution | 희석 비율 (1_10, 1_1000, 1_100000, 1_10000000) |
| log_concentration | 농도의 log10 값 |
| intensity | 같은 시행에서 매긴 향의 강도 (0~100) |
| familiarity | 같은 시행에서 매긴 익숙함 (0~100) |
| knows_odor | 무슨 냄새인지 안다고 답했는지 (Yes/No) |
| mol_weight | 분자량 |
| logp | 지질친화도 (Crippen logP) |
| tpsa | 극성 표면적 |
| h_donors, h_acceptors | 수소결합 주개·받개 수 |
| rot_bonds | 회전 가능한 결합 수 |
| n_rings, n_aromatic_rings | 고리 수, 방향족 고리 수 |
| heavy_atoms | 수소를 제외한 원자 수 |
| frac_sp3 | sp3 탄소 비율 |
| n_oxygen, n_nitrogen | 산소, 질소 원자 수 |
| n_ester, n_aldehyde, n_ketone, n_alcohol, n_acid, n_amine | 작용기 개수 |
| n_sulfur | 황 원자 수 |
| panel_code, session_slot | 기록 관리용 코드, 번호 |
| pleasantness | 쾌적도 (0~100), 예측할 값 |

## 실행 방법

위의 Open In Colab 버튼을 누르거나, Colab에서 파일 > 노트북 열기 > GitHub 탭에 `yangseungyu/fragrance-pleasantness`를 입력해 `solution.ipynb`를 엽니다. 그다음 런타임 > 모두 실행을 누르면 됩니다.

첫 셀에서 이 저장소를 clone해서 data 폴더의 파일을 읽고, 모델 셀에서 catboost를 설치합니다. 실행이 끝나면 `sample_submission.csv`에 예측값이 저장되고, 마지막 셀에 테스트 MAE가 출력됩니다. 1~2분 정도 걸립니다.

데이터를 처음부터 다시 만들려면 `pip install rdkit` 후 `python make_dataset.py`를 실행하면 됩니다. 원본 평가 기록(behavior.csv, 68MB)은 용량 때문에 저장소에 넣지 않았고, 스크립트가 Pyrfume 저장소에서 받아옵니다.

## 풀이

- `get_dummies`로 문자형 컬럼 원-핫 인코딩 후 `align`으로 train/test 컬럼 맞춤
- -999, 9999를 결측으로 바꾸고 `interpolate`와 중앙값으로 채움
- CatBoostRegressor (depth=8, l2_leaf_reg=10, loss_function='MAE')

## 결과

| 방법 | Test MAE |
|---|---|
| train 평균으로 예측 | 23.11 |
| 향별 평균으로 예측 | 20.44 |
| CatBoost | 15.99 |

중요도가 높았던 피처는 familiarity, intensity, n_sulfur, n_acid, age 순이었습니다. 황 원자가 있는 분자의 평균 쾌적도는 30.5, 카복실산은 34.1로 낮았고 에스터는 51.0으로 높았습니다(전체 평균 45.1).

## 출처

- Keller A, Vosshall LB (2016). Olfactory perception of chemically diverse molecules. BMC Neuroscience 17:55. https://doi.org/10.1186/s12868-016-0287-2 (CC BY 4.0)
- Pyrfume 데이터 저장소 https://github.com/pyrfume/pyrfume-data (keller_2016)

원본에서 냄새를 맡았다고 답한 시행만 사용했고, 평가자의 인종·민족 정보는 피처로 사용하지 않았습니다.
