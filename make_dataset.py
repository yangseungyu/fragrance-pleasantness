"""
원본 Keller & Vosshall (2016) 후각 실험 데이터 → 실습과제 형식(train/test/sample_submission) 변환 스크립트

원본 출처
- Keller A, Vosshall LB (2016). Olfactory perception of chemically diverse molecules.
  BMC Neuroscience 17:55. https://doi.org/10.1186/s12868-016-0287-2 (CC BY 4.0)
- 정리본: Pyrfume 데이터 저장소 https://github.com/pyrfume/pyrfume-data (keller_2016 폴더)

실행: python make_dataset.py
  - data/raw/ 의 molecules.csv, stimuli.csv, subjects.csv 사용
  - behavior.csv(68MB)는 용량 제한 때문에 저장소에 넣지 않고 Pyrfume GitHub에서 내려받음
  - 분자 피처 계산에 RDKit 필요: pip install rdkit
"""
import os
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
SEED = 2026
rng = np.random.default_rng(SEED)
RAW = "data/raw"
BEHAVIOR_URL = "https://raw.githubusercontent.com/pyrfume/pyrfume-data/main/keller_2016/behavior.csv"

# 1) 시행(trial)별 평가 정리: 원본은 한 시행이 26줄(질문 26개) ----------------------------
path = f"{RAW}/behavior.csv" if os.path.exists(f"{RAW}/behavior.csv") else BEHAVIOR_URL
b = pd.read_csv(path, index_col=0)
b["trial"] = np.arange(len(b)) // 26
w = b.pivot(index="trial", columns="MeasurementValue", values="Value")
w = w.join(b.groupby("trial")[["Stimulus", "Subject"]].first())
w = w[w["CAN OR CAN'T SMELL"] == "I smell something"]        # 냄새를 맡은 시행만 사용
df = pd.DataFrame({
    "stimulus": w["Stimulus"].astype(int),
    "subject": w["Subject"].astype(int),
    "intensity": pd.to_numeric(w["HOW STRONG IS THE SMELL?"]),
    "familiarity": pd.to_numeric(w["HOW FAMILIAR IS THE SMELL?"]),
    "knows_odor": np.where(w["KNOW OR DON'T KNOW THE SMELL"] == "I know what the odor is", "Yes", "No"),
    "pleasantness": pd.to_numeric(w["HOW PLEASANT IS THE SMELL?"]),
}).reset_index(drop=True)

# 2) 자극(분자 + 희석 비율), 평가자 정보 결합 ------------------------------------------------
st = pd.read_csv(f"{RAW}/stimuli.csv", index_col=0)
st["CIDs"] = pd.to_numeric(st["CIDs"].replace({"109-19-0": "8038", "3796-70-1": "1549778"}))  # 원본에서 CAS로 적힌 2개 보정
st["dilution"] = st["Ratio"].str.replace("/", "_", regex=False)    # 예: 1_1000
st["log_concentration"] = np.log10(st["Concentration"])
df = df.merge(st[["Stimulus", "CIDs", "dilution", "log_concentration"]],
              left_on="stimulus", right_on="Stimulus").drop(columns="Stimulus")

subj = pd.read_csv(f"{RAW}/subjects.csv", index_col=0)
# 인종·민족 정보는 예측 피처로 쓰지 않음 (성별·나이만 사용)
subj = subj.rename(columns={"Subjects": "subject", "Gender": "gender", "Age": "age"})[["subject", "gender", "age"]]
df = df.merge(subj, on="subject")
df["subject_id"] = df["subject"].map(lambda v: f"P{v:02d}")

# 3) 분자 구조(SMILES) → RDKit 화학 피처 -----------------------------------------------------
mol = pd.read_csv(f"{RAW}/molecules.csv", index_col=0).drop_duplicates("CID")
FIX = {8038: "CC(C)COC(C)=O",                 # isobutyl acetate
       1549778: "CC(=O)CCC=C(C)CCC=C(C)C"}    # geranylacetone
mol["CanonicalSMILES"] = mol.apply(lambda r: FIX.get(r["CID"], r["CanonicalSMILES"]), axis=1)

PATTERNS = {   # 향료 화학에서 자주 보는 작용기
    "n_ester": "[CX3](=O)[OX2H0][#6]",
    "n_aldehyde": "[CX3H1](=O)[#6]",
    "n_ketone": "[#6][CX3](=O)[#6]",
    "n_alcohol": "[OX2H][CX4]",
    "n_acid": "[CX3](=O)[OX2H1]",
    "n_amine": "[NX3;!$(N-C=[O,S,N])]",
    "n_sulfur": "[#16]",
}
PAT = {k: Chem.MolFromSmarts(v) for k, v in PATTERNS.items()}

def featurize(smi):
    m = Chem.MolFromSmiles(smi)
    f = {
        "mol_weight": Descriptors.MolWt(m),
        "logp": Descriptors.MolLogP(m),
        "tpsa": rdMolDescriptors.CalcTPSA(m),
        "h_donors": rdMolDescriptors.CalcNumHBD(m),
        "h_acceptors": rdMolDescriptors.CalcNumHBA(m),
        "rot_bonds": rdMolDescriptors.CalcNumRotatableBonds(m),
        "n_rings": rdMolDescriptors.CalcNumRings(m),
        "n_aromatic_rings": rdMolDescriptors.CalcNumAromaticRings(m),
        "heavy_atoms": m.GetNumHeavyAtoms(),
        "frac_sp3": rdMolDescriptors.CalcFractionCSP3(m),
        "n_oxygen": sum(a.GetSymbol() == "O" for a in m.GetAtoms()),
        "n_nitrogen": sum(a.GetSymbol() == "N" for a in m.GetAtoms()),
    }
    f.update({k: len(m.GetSubstructMatches(p)) for k, p in PAT.items()})
    return f

feat = pd.DataFrame([featurize(s) for s in mol["CanonicalSMILES"]])
feat["CIDs"] = mol["CID"].values
feat["odor_name"] = mol["OdorName"].str.strip().str.lower().values
df = df.merge(feat, on="CIDs").drop(columns=["CIDs", "stimulus", "subject"])
num_cols = ["mol_weight", "logp", "tpsa", "frac_sp3"]
df[num_cols] = df[num_cols].round(3)

# 4) 기록 관리용 컬럼 (예측과 무관) -------------------------------------------------------
n = len(df)
df["record_id"] = rng.choice(np.arange(100000, 1000000), size=n, replace=False)
df["panel_code"] = [f"K{v:04d}" for v in rng.integers(1, 300, size=n)]
df["session_slot"] = rng.integers(1, 5, size=n)

cols = ["record_id", "subject_id", "gender", "age", "odor_name", "dilution", "log_concentration",
        "intensity", "familiarity", "knows_odor",
        "mol_weight", "logp", "tpsa", "h_donors", "h_acceptors", "rot_bonds", "n_rings",
        "n_aromatic_rings", "heavy_atoms", "frac_sp3", "n_oxygen", "n_nitrogen",
        "n_ester", "n_aldehyde", "n_ketone", "n_alcohol", "n_acid", "n_amine", "n_sulfur",
        "panel_code", "session_slot", "pleasantness"]
df = df[cols].copy()

# 5) 결측치 주입 (정답 제외) -----------------------------------------------------------------
miss = {"age": 0.03, "gender": 0.02, "intensity": 0.04, "familiarity": 0.04, "knows_odor": 0.02,
        "log_concentration": 0.02, "logp": 0.03, "tpsa": 0.03, "mol_weight": 0.02,
        "h_donors": 0.02, "h_acceptors": 0.02, "rot_bonds": 0.03, "frac_sp3": 0.03}
for c, r in miss.items():
    df.loc[rng.random(n) < r, c] = np.nan

# 6) 이상치(입력 오류 코드) 주입: -999, 9999 ----------------------------------------------------
outl = {"age": (-999, 0.01), "intensity": (9999, 0.01), "familiarity": (-999, 0.01),
        "mol_weight": (9999, 0.008), "logp": (-999, 0.008), "tpsa": (9999, 0.006)}
for c, (v, r) in outl.items():
    m = (rng.random(n) < r) & df[c].notna()
    df.loc[m, c] = v

# 7) 셔플 후 train / test 분할 (7:3) --------------------------------------------------------
df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
n_train = int(n * 0.7)
train = df.iloc[:n_train].reset_index(drop=True)
test_full = df.iloc[n_train:].reset_index(drop=True)
test = test_full.drop(columns=["pleasantness"])
test.insert(0, "index", np.arange(len(test)))

os.makedirs("data/solution", exist_ok=True)
pd.DataFrame({"index": test["index"], "pleasantness": test_full["pleasantness"]}).to_csv("data/solution/solution.csv", index=False)
pd.DataFrame({"index": test["index"], "pleasantness": 0}).to_csv("data/sample_submission.csv", index=False)
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)
print("train", train.shape, "test", test.shape)
