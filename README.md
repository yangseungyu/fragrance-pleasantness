# 향 분자 쾌적도 예측

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yangseungyu/fragrance-pleasantness/blob/main/solution.ipynb)

기계학습실습 기말 개별 프로젝트입니다.

향 분자를 맡았을 때 사람이 느끼는 쾌적도(0\~100)를 예측하는 회귀 문제입니다. Keller & Vosshall(2016)의 후각 실험 데이터를 사용했고, 각 분자의 구조식(SMILES)에서 RDKit으로 분자량, logP, 작용기 개수 같은 화학 피처를 계산해서 붙였습니다.

인공지능 전공과 화학 복수전공을 함께 살릴 수 있는 주제를 찾다가, 분자 구조로 사람이 느끼는 향의 좋고 나쁨을 예측하는 문제를 골랐습니다.

## 문제 정의

- 입력: 평가자 정보, 향 이름과 희석 비율, 같은 시행에서 매긴 강도·익숙함, 분자 구조 피처 (17개 컬럼)
- 예측할 값: `pleasantness` (쾌적도, 0\~100)
- 평가: MAE (작을수록 좋음)
- 통과 기준: MAE 18.0 이하
- 참고: train 평균으로 모두 예측하면 MAE 23.11, 향마다 평균을 내서 예측하면 20.44

한 행은 평가자 한 명이 향 하나를 맡은 한 번의 시행입니다. 실습과제의 "도시 × 날짜"처럼 "평가자 × 향 분자" 형태로 만들었습니다. train과 test 모두 결측치와 입력 오류 값(-999, 9999)이 섞여 있고, 예측과 관계없는 기록 관리용 컬럼(record_id, panel_code)도 들어 있습니다. 테스트 데이터의 모든 행(12,387개)에 대해 예측값을 제출해야 하며, 이상치나 결측치가 있는 행도 지우지 않고 예측합니다.

## 저장소 파일

| 위치 | 설명 |
|---|---|
| `solution.ipynb` | 풀이 노트북. 실행 결과가 저장되어 있어 GitHub에서 바로 볼 수 있고, Colab에서 그대로 실행하면 학습부터 제출 파일 생성, 점수 확인까지 진행됨 |
| `make_dataset.py` | 원본 실험 데이터로 train/test/sample_submission을 만드는 스크립트 |
| `data/train.csv` | 학습 데이터 28,902행, 18열 (정답 `pleasantness` 포함) |
| `data/test.csv` | 테스트 데이터 12,387행, 18열 (정답 없음, 첫 열이 `index`) |
| `data/sample_submission.csv` | 제출 양식. `index`, `pleasantness` 두 열이고 `pleasantness`는 0으로 채워져 있음 |
| `data/solution/solution.csv` | 테스트 데이터의 정답. 노트북 마지막 셀에서 MAE를 계산할 때 사용 |
| `data/raw/molecules.csv` | 원본 분자 정보 (PubChem CID, 이름, SMILES) |
| `data/raw/stimuli.csv` | 원본 자극 정보 (분자, 희석 비율, 농도) |
| `data/raw/subjects.csv` | 원본 평가자 정보 |
| `data/raw/manifest.toml` | 원본 데이터 출처 정보 (Pyrfume) |

노트북은 `data/train.csv`, `data/test.csv`, `data/sample_submission.csv`, `data/solution/solution.csv` 네 파일만 사용합니다. `data/raw`는 데이터를 다시 만들 때만 필요합니다.

### 컬럼

| 컬럼 | 설명 |
|---|---|
| record_id | 기록 관리용 번호 |
| subject_id | 평가자 번호 (P01\~P55) |
| gender, age | 평가자 성별, 나이 |
| odor_name | 향 분자 이름 |
| dilution | 희석 비율 (1_10, 1_1000, 1_100000, 1_10000000) |
| intensity | 같은 시행에서 매긴 향의 강도 (0\~100) |
| familiarity | 같은 시행에서 매긴 익숙함 (0\~100) |
| mol_weight | 분자량 |
| logp | 지질친화도 (Crippen logP) |
| tpsa | 극성 표면적 |
| n_aromatic_rings | 방향족 고리 수 |
| n_ester | 에스터 작용기 개수 (과일 향) |
| n_aldehyde | 알데하이드 작용기 개수 |
| n_acid | 카복실산 작용기 개수 |
| n_sulfur | 황 원자 수 |
| panel_code | 기록 관리용 코드 |
| pleasantness | 쾌적도 (0\~100), 예측할 값 |

숫자형 12개, 문자형 5개(subject_id, gender, odor_name, dilution, panel_code)입니다.

## 실행 방법

결과를 확인하는 방법은 두 가지입니다. 실행 없이 코드와 결과만 보려면 방법 1, 직접 실행해 보려면 방법 2를 따르면 됩니다.

### 방법 1. GitHub에서 바로 보기 (실행 없이)

이 저장소에서 `solution.ipynb`를 누르면 브라우저에서 바로 코드와 실행 결과를 볼 수 있습니다. 설치나 로그인은 필요 없습니다.

https://github.com/yangseungyu/fragrance-pleasantness/blob/main/solution.ipynb

노트북에는 실제로 실행한 결과가 저장되어 있어서 데이터 미리보기, 전처리 결과, 학습 로그(100회마다 MAE), 예측값, 마지막 셀의 테스트 MAE(16.036...)까지 확인할 수 있습니다. 노트북이 바로 안 보이거나 "Unable to render" 메시지가 나오면 새로고침하면 됩니다.

### 방법 2. Colab에서 직접 실행하기

#### 1) 노트북 열기

다음 두 방법 중 하나로 엽니다.

- 이 README 맨 위의 **Open in Colab** 버튼을 누른다.
- 또는 브라우저 주소창에 아래 주소를 붙여 넣는다.
  https://colab.research.google.com/github/yangseungyu/fragrance-pleasantness/blob/main/solution.ipynb

데이터 파일을 따로 내려받거나 Colab에 업로드할 필요는 없습니다.

#### 2) 전체 실행

Colab 메뉴에서 `런타임 > 모두 실행`을 누릅니다. "이 노트북은 Google에서 작성하지 않았습니다"라는 경고가 뜨면 `무시하고 계속`을 누르면 됩니다. GPU는 필요 없고 기본 CPU 런타임으로 1\~2분 정도 걸립니다.

#### 3) 셀별로 하는 일

1. 첫 번째 코드 셀에서 이 저장소를 `git clone`하고 저장소 폴더(`/content/fragrance-pleasantness`)로 이동한 뒤, `data/` 폴더에서 train, test, sample_submission을 읽습니다.
2. train과 test를 출력해 데이터 모양을 확인합니다.
3. train에서 정답 `pleasantness`를 `train_y`로, 나머지를 `train_x`로 나눕니다.
4. 전처리(원-핫 인코딩, 컬럼 맞추기, 오류 값 처리, 결측치 채우기)를 합니다.
5. `pip install catboost`로 CatBoost를 설치하고 모델을 만듭니다. Colab에는 catboost가 기본으로 없어서 이 셀에서 설치합니다.
6. 모델을 학습합니다. 100회마다 학습 MAE가 출력됩니다.
7. test를 예측하고, 예측값을 `sample_submission`의 `pleasantness` 열에 넣어 `sample_submission.csv`로 저장합니다.
8. 마지막 셀에서 `data/solution/solution.csv`의 정답과 비교해 테스트 MAE를 출력합니다.

#### 4) 결과 확인

- 마지막 셀에 `TEST MAE: 16.036...`가 나오면 정상입니다. 라이브러리 버전에 따라 소수점 아래가 조금 다를 수 있습니다.
- 예측값이 채워진 제출 파일은 Colab 왼쪽 파일 패널의 `fragrance-pleasantness/sample_submission.csv`에 저장됩니다. 오른쪽 클릭 > 다운로드로 받을 수 있습니다.

#### 참고: 다시 실행할 때

같은 런타임에서 다시 `모두 실행`을 눌러도 됩니다. 첫 셀이 이미 받아 둔 저장소가 있으면 clone을 건너뛰고 그대로 데이터를 읽습니다.

#### 참고: 데이터를 처음부터 다시 만들 때

```
pip install rdkit
python make_dataset.py
```

저장소 폴더에서 실행하면 `data/` 아래 파일들이 다시 만들어집니다. 시드가 고정되어 있어 같은 결과가 나옵니다. 원본 평가 기록(behavior.csv, 68MB)은 용량 제한(25MB) 때문에 저장소에 넣지 않았고, 스크립트가 Pyrfume 저장소에서 자동으로 받아옵니다.

## 풀이

### 전처리

```python
train_x=pd.get_dummies(train_x)
test=pd.get_dummies(test)

train_x, test=train_x.align(test, join='left', axis=1, fill_value=0)

train_x=train_x.replace([-999,9999],np.nan)
test=test.replace([-999,9999],np.nan)

train_x=train_x.interpolate(limit_direction='both')
test=test.interpolate(limit_direction='both')

train_x.fillna(train_x.median())
test.fillna(train_x.median())
```

1. 원-핫 인코딩: `subject_id`, `gender`, `odor_name`, `dilution`, `panel_code` 같은 문자형 컬럼을 `get_dummies`로 0/1 컬럼으로 바꿨습니다. 평가자마다 향을 좋아하는 정도가 다르기 때문에 평가자 번호도 피처로 그대로 사용했습니다.
2. 컬럼 맞추기: train과 test는 문자형 값의 종류가 조금씩 달라서, 원-핫 인코딩 후 컬럼 구성이 달라집니다. `align(join='left')`로 test의 컬럼을 train 기준으로 맞추고, test에 없는 컬럼은 0으로 채웠습니다. 이 과정에서 test에만 있는 `index` 열도 빠집니다. 전처리 후 컬럼 수는 852개입니다.
3. 오류 값 처리: 나이, 강도, 익숙함, 분자량, logP, 극성 표면적에 들어 있는 -999, 9999는 실제 값이 아니라 입력 오류이므로 결측치(NaN)로 바꿨습니다.
4. 결측치 채우기: `interpolate`로 앞뒤 값을 이용해 채우고, 남는 값은 train의 중앙값으로 채우도록 했습니다.

### 모델

```python
from catboost import CatBoostRegressor
model=CatBoostRegressor(random_state=42, depth=8, l2_leaf_reg=10, loss_function='MAE', verbose=100)
model.fit(train_x, train_y)
pred=model.predict(test)
```

실습과제에서 가장 안정적이었던 CatBoost 회귀를 사용했습니다.

- `loss_function='MAE'`: 평가지표가 MAE라서 손실함수도 MAE로 맞췄습니다.
- `depth=8`: 분자 구조와 평가자 취향 사이의 상호작용을 학습할 수 있도록 트리를 깊게 했습니다.
- `l2_leaf_reg=10`: 쾌적도는 사람마다 주관적으로 매긴 값이라 잡음이 커서 규제를 강하게 줬습니다.
- 반복 횟수는 기본값(1000회)이고, 학습 MAE는 22.81(0회) → 17.64(100회) → 15.93(500회) → 14.92(1000회)로 줄었습니다.

## 결과

| 방법 | Test MAE |
|---|---|
| train 평균으로 예측 | 23.11 |
| 향별 평균으로 예측 | 20.44 |
| 통과 기준 | 18.00 |
| CatBoost | **16.04** |

통과 기준 18.0을 넘었고, train 평균으로 예측했을 때보다 오차가 약 31% 줄었습니다.

중요도가 높았던 피처는 다음과 같습니다.

| 순위 | 피처 | 중요도 |
|---|---|---|
| 1 | familiarity (익숙함) | 23.5 |
| 2 | intensity (강도) | 20.7 |
| 3 | n_sulfur (황 원자 수) | 8.2 |
| 4 | mol_weight (분자량) | 5.3 |
| 5 | n_acid (카복실산 수) | 3.9 |

익숙한 향일수록 쾌적도가 높고, 강하게 느낄수록 낮았습니다. 그다음으로 RDKit으로 직접 계산한 황 원자 수, 분자량, 카복실산 수가 중요했습니다. 실제로 train에서 황 원자가 있는 분자의 평균 쾌적도는 30.5, 카복실산은 34.1로 전체 평균(45.1)보다 낮았고, 과일 향을 내는 에스터는 51.0으로 높았습니다. 가장 쾌적도가 높았던 향은 바닐린(82.7), 가장 낮았던 향은 황 화합물인 메틸 싸이오뷰티레이트(11.0)였습니다. 화학 구조에서 계산한 피처가 실제 예측에 쓰였다는 점을 확인할 수 있었습니다.

## 개선할 점

- 기록 관리용 컬럼(`record_id`, `panel_code`)을 제거하면 원-핫 인코딩 후 컬럼 수를 크게 줄일 수 있습니다(852개 중 299개가 `panel_code`에서 생김).
- 쾌적도는 0\~100 범위인데 음수로 예측한 값이 144개, 100을 넘는 값이 31개 있어, 예측값을 0\~100으로 자르면 오차가 줄어듭니다.
- 행 순서가 섞여 있어 `interpolate`보다 중앙값으로 채우는 쪽이 더 적절하고, `fillna` 결과도 다시 변수에 저장해야 합니다.
- 분자 지문(Morgan fingerprint) 같은 분자 표현을 추가하고, 학습에 없던 새 분자에 대한 예측 성능도 확인해 볼 수 있습니다.

## 출처

- Keller A, Vosshall LB (2016). Olfactory perception of chemically diverse molecules. BMC Neuroscience 17:55. https://doi.org/10.1186/s12868-016-0287-2 (CC BY 4.0)
- Pyrfume 데이터 저장소 https://github.com/pyrfume/pyrfume-data (keller_2016)

원본에서 냄새를 맡았다고 답한 시행만 사용했고, 평가자의 인종·민족 정보는 피처로 사용하지 않았습니다.
