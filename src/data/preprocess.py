"""Preprocessing decisions for M2 (same choices for every generator).

Each function returns the cleaned dataframe and an `info` dict that says
which column is the target, the task type, and which columns are
categorical or numerical. The generators and the evaluation read the
column types from `info`, so they are defined in one place only.
"""
from .load import load_raw


def preprocess_adult(df):
    df = df.copy()
    cat_cols = ["workclass", "education", "marital-status", "occupation",
                "relationship", "race", "sex", "native-country", "income"]
    num_cols = ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
    for col in cat_cols:
        df[col] = df[col].astype(str).str.strip()
    # Keep "?" as its own category instead of dropping ~7% of rows
    df[cat_cols] = df[cat_cols].replace("?", "Missing")
    # adult.test labels end with "." (">50K." instead of ">50K")
    df["income"] = df["income"].str.rstrip(".")
    # education-num duplicates education; both are kept for comparability with the papers
    info = {"target": "income", "task": "classification",
            "categorical": cat_cols, "numerical": num_cols}
    return df, info


def preprocess_credit(df):
    df = df.copy()
    df = df.drop(columns=[c for c in df.columns if c.lower() == "id"])
    pay_cols = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    # PAY_x go to the generators as categorical, so every generated code is a real code.
    # Undocumented EDUCATION (0, 5, 6) and MARRIAGE (0) codes are kept as they are.
    cat_cols = ["SEX", "EDUCATION", "MARRIAGE"] + pay_cols + ["default"]
    num_cols = ["LIMIT_BAL", "AGE"] + [f"BILL_AMT{i}" for i in range(1, 7)] + [f"PAY_AMT{i}" for i in range(1, 7)]
    for col in cat_cols:
        df[col] = df[col].astype(int).astype(str)
    info = {"target": "default", "task": "classification",
            "categorical": cat_cols, "numerical": num_cols}
    return df, info


def preprocess_california(df):
    # No missing values; capped values and outliers are kept on purpose
    df = df.copy()
    num_cols = [c for c in df.columns]
    info = {"target": "MedHouseVal", "task": "regression",
            "categorical": [], "numerical": num_cols}
    return df, info


PREPROCESSORS = {"adult": preprocess_adult, "credit": preprocess_credit, "california": preprocess_california}


def load_dataset(name):
    """Load the raw data and apply the preprocessing for `name`."""
    return PREPROCESSORS[name](load_raw(name))


def apply_types(df, info):
    """Restore column types after reading a CSV (categories as strings, numbers as floats)."""
    df = df.copy()
    for col in info["categorical"]:
        df[col] = df[col].astype(str)
    for col in info["numerical"]:
        df[col] = df[col].astype(float)
    return df
