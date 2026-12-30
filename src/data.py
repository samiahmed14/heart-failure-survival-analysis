"""Load clinical records and hold out patients before preprocessing."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data"/"heart_failure_clinical_records_dataset.csv"
FEATURES=["age","anaemia","creatinine_phosphokinase","diabetes","ejection_fraction","high_blood_pressure","platelets","serum_creatinine","serum_sodium","sex","smoking"]
CLINICAL=["age","ejection_fraction","serum_creatinine","serum_sodium","high_blood_pressure","smoking","anaemia"]
BINARY=["anaemia","diabetes","high_blood_pressure","sex","smoking"]
TIME="time"
EVENT="DEATH_EVENT"
def load_data(path=DATA):
    d=pd.read_csv(path)
    if set(d)!=set(FEATURES+[TIME,EVENT]):
        raise ValueError("Unexpected dataset schema")
    if not np.isfinite(d.to_numpy(dtype=float)).all() or (d[TIME]<=0).any():
        raise ValueError("Invalid numeric values or follow-up")
    for c in BINARY+[EVENT]:
        if not d[c].isin([0,1]).all(): raise ValueError(f"{c} must be 0 or 1")
    return d

def split(d,seed=42):
    """Rows represent distinct subjects in the source dataset."""
    a,b=train_test_split(np.arange(len(d)),test_size=.25,random_state=seed,stratify=d[EVENT])
    assert not set(a)&set(b)
    return d.iloc[a].copy(),d.iloc[b].copy()
