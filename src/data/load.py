"""Download the three datasets once and cache them in data/raw/.

The loading code is the same as in the EDA notebooks, so the cached files
can be shared between the notebooks and the scripts.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"

ADULT_COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education-num", "marital-status",
    "occupation", "relationship", "race", "sex", "capital-gain", "capital-loss",
    "hours-per-week", "native-country", "income",
]
ADULT_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/"

CREDIT_COLUMNS = (
    ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"]
    + ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    + [f"BILL_AMT{i}" for i in range(1, 7)]
    + [f"PAY_AMT{i}" for i in range(1, 7)]
    + ["default"]
)


def load_adult():
    cache_file = RAW_DIR / "adult.csv"
    if cache_file.exists():
        return pd.read_csv(cache_file)
    train = pd.read_csv(ADULT_URL + "adult.data", header=None, names=ADULT_COLUMNS, skipinitialspace=True)
    test = pd.read_csv(ADULT_URL + "adult.test", header=None, names=ADULT_COLUMNS, skipinitialspace=True, skiprows=1)
    df = pd.concat([train, test], ignore_index=True)
    df.to_csv(cache_file, index=False)
    return df


def load_credit():
    cache_file = RAW_DIR / "credit_default.csv"
    if cache_file.exists():
        return pd.read_csv(cache_file)
    from sklearn.datasets import fetch_openml

    raw = fetch_openml(data_id=42477, as_frame=True, parser="auto").frame
    raw = raw.loc[:, [c for c in raw.columns if c.lower() != "id"]]
    assert raw.shape[1] == len(CREDIT_COLUMNS), f"Expected 24 columns, got {raw.shape[1]}"
    raw.columns = CREDIT_COLUMNS
    df = raw.apply(lambda col: pd.to_numeric(col.astype(str))).astype("int64")
    df.to_csv(cache_file, index=False)
    return df


def load_california():
    cache_file = RAW_DIR / "california_housing.csv"
    if cache_file.exists():
        return pd.read_csv(cache_file)
    from sklearn.datasets import fetch_california_housing

    df = fetch_california_housing(as_frame=True).frame
    df.to_csv(cache_file, index=False)
    return df


LOADERS = {"adult": load_adult, "credit": load_credit, "california": load_california}


def load_raw(name):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    return LOADERS[name]()
