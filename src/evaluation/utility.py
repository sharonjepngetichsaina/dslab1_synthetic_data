"""Utility: is the synthetic table useful for machine learning?

TSTR = train on synthetic, test on real.  TRTR = train on real, test on real.
Both models are scored on the same real TEST split, which no generator saw.
A good generator gives TSTR close to TRTR.

I use two downstream models, so a result does not depend on one model:
- random forest (non-linear),
- logistic regression for classification / ridge regression for regression (linear).

Scores: F1 and ROC AUC for Adult and Credit Default (positive class = the
minority class), R^2 and RMSE for California Housing.
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, r2_score, roc_auc_score, root_mean_squared_error

from .encode import TableEncoder


def make_model(name, task, seed):
    if name == "rf":
        if task == "classification":
            return RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
        return RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=-1)
    if name == "linear":
        if task == "classification":
            return LogisticRegression(max_iter=2000)
        return Ridge(alpha=1.0)
    raise ValueError(name)


def fit_and_score(train, test, info, model_name, seed):
    """Train one model on `train` (real or synthetic) and score it on the real `test`."""
    target = info["target"]
    # features are scaled / one-hot encoded with the categories of `train`;
    # TableEncoder drops test categories that `train` never had
    enc = TableEncoder(info, drop_target=True).fit(train)
    X_train, X_test = enc.transform(train), enc.transform(test)

    if info["task"] == "regression":
        model = make_model(model_name, "regression", seed).fit(X_train, train[target].astype(float))
        pred = model.predict(X_test)
        return {"r2": r2_score(test[target], pred), "rmse": root_mean_squared_error(test[target], pred)}

    positive = test[target].value_counts().idxmin()  # minority class of the real data
    y_train = (train[target] == positive).astype(int)
    y_test = (test[target] == positive).astype(int)
    if y_train.nunique() < 2:  # the generator produced only one class: no model can be trained
        return {"f1": 0.0, "auc": 0.5}
    model = make_model(model_name, "classification", seed).fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    return {"f1": f1_score(y_test, proba >= 0.5), "auc": roc_auc_score(y_test, proba)}


def utility(train_data, test, info, seed, prefix, models=("rf", "linear")):
    """Scores for every downstream model, e.g. {'tstr_rf_f1': ..., 'tstr_linear_auc': ...}."""
    out = {}
    for m in models:
        for metric, value in fit_and_score(train_data, test, info, m, seed).items():
            out[f"{prefix}_{m}_{metric}"] = float(value)
    return out


def utility_gaps(row):
    """TRTR minus TSTR for every score (0 = no loss of utility).

    For RMSE the sign is flipped, so for every gap a larger value means more lost utility.
    """
    gaps = {}
    for key in list(row):
        if not key.startswith("tstr_"):
            continue
        real_key = "trtr_" + key[len("tstr_"):]
        if real_key in row:
            gap = row[real_key] - row[key]
            gaps["gap_" + key[len("tstr_"):]] = -gap if key.endswith("rmse") else gap
    return {k: float(np.round(v, 6)) for k, v in gaps.items()}
