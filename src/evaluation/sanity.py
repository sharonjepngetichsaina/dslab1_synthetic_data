"""Quick checks for M2 that the pipeline works end to end.

This is not the full M3 metric suite. It gives, for one synthetic table:
- the SDMetrics quality score (column shapes and column pair trends),
- one TSTR vs TRTR score with a random forest,
- simple validity checks (unseen categories, values outside the real range).
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import f1_score, r2_score, roc_auc_score, root_mean_squared_error


def quality_score(real, synthetic, info):
    from sdmetrics.reports.single_table import QualityReport  # pinned sdmetrics version, see requirements.txt

    metadata = {"columns": {c: {"sdtype": "categorical"} for c in info["categorical"]}}
    metadata["columns"].update({c: {"sdtype": "numerical"} for c in info["numerical"]})
    report = QualityReport()
    report.generate(real, synthetic, metadata, verbose=False)
    props = report.get_properties().set_index("Property")["Score"]
    return {"quality_score": report.get_score(),
            "column_shapes": props.get("Column Shapes"),
            "column_pair_trends": props.get("Column Pair Trends")}


def _encode(train, test, info):
    """One-hot encode categorical features with the categories seen in training."""
    target = info["target"]
    features = [c for c in train.columns if c != target]
    X_train = pd.get_dummies(train[features], columns=[c for c in info["categorical"] if c != target])
    X_test = pd.get_dummies(test[features], columns=[c for c in info["categorical"] if c != target])
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)
    return X_train, X_test


def _fit_score(train, test, info, seed):
    target = info["target"]
    X_train, X_test = _encode(train, test, info)
    if info["task"] == "regression":
        model = RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=-1)
        model.fit(X_train, train[target])
        pred = model.predict(X_test)
        return {"r2": r2_score(test[target], pred),
                "rmse": root_mean_squared_error(test[target], pred)}
    # positive class = minority class in the real test set
    positive = test[target].value_counts().idxmin()
    y_train = (train[target] == positive).astype(int)
    y_test = (test[target] == positive).astype(int)
    if y_train.nunique() < 2:  # generator produced only one class
        return {"f1": 0.0, "auc": 0.5}
    model = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    return {"f1": f1_score(y_test, proba >= 0.5), "auc": roc_auc_score(y_test, proba)}


def tstr(real_train, synthetic, test, info, seed):
    """Train on synthetic, test on real (TSTR), next to train on real, test on real (TRTR)."""
    trtr = _fit_score(real_train, test, info, seed)
    tstr_ = _fit_score(synthetic, test, info, seed)
    out = {f"trtr_{k}": v for k, v in trtr.items()}
    out.update({f"tstr_{k}": v for k, v in tstr_.items()})
    return out


def validity(real, synthetic, info):
    unseen = 0
    for col in info["categorical"]:
        unseen += int((~synthetic[col].isin(real[col].unique())).sum())
    out_of_range = 0
    for col in info["numerical"]:
        out_of_range += int(((synthetic[col] < real[col].min()) | (synthetic[col] > real[col].max())).sum())
    return {"unseen_category_cells": unseen,
            "out_of_range_cells": out_of_range,
            "missing_cells": int(synthetic.isna().sum().sum())}


def sanity_check(real_train, synthetic, test, info, seed):
    row = {}
    row.update(quality_score(real_train, synthetic, info))
    row.update(tstr(real_train, synthetic, test, info, seed))
    row.update(validity(real_train, synthetic, info))
    return {k: (round(v, 4) if isinstance(v, (float, np.floating)) else v) for k, v in row.items()}
