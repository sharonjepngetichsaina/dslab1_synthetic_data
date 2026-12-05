"""Fidelity: how close is the synthetic table to the real train table?

Every metric compares the synthetic data with the real TRAIN split (the data
the generator learned from). Lower is better for all distances; for the
detection AUC 0.5 is best; for alpha-precision and beta-recall 1 is best.

1. Single columns (marginals)
   - KS statistic for numerical columns
   - Wasserstein distance for numerical columns (on standardised values,
     so columns with large units such as fnlwgt do not dominate)
   - Total variation distance (TVD) for categorical columns
2. Pairs of columns
   - Spearman correlation matrix difference (numerical pairs)
   - Cramer's V matrix difference (categorical pairs)
3. Whole table
   - Detection AUC: can a classifier tell real rows from synthetic rows?
   - pMSE: the same idea with a logistic regression (Snoke et al., 2018)
   - alpha-precision and beta-recall (Alaa et al., 2022), simplified version
"""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp, wasserstein_distance
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import NearestNeighbors

from .encode import TableEncoder, sample_rows


# ---------------------------------------------------------------- 1. columns
def column_metrics(real, synthetic, info):
    """One row per column with its marginal distance. Returns a dataframe."""
    rows = []
    for col in info["numerical"]:
        r = real[col].astype(float).dropna()
        s = synthetic[col].astype(float).dropna()
        std = r.std() or 1.0
        rows.append({"column": col, "type": "numerical",
                     "ks": ks_2samp(r, s).statistic,
                     "wasserstein": wasserstein_distance(r / std, s / std)})
    for col in info["categorical"]:
        p = real[col].astype(str).value_counts(normalize=True)
        q = synthetic[col].astype(str).value_counts(normalize=True)
        p, q = p.align(q, fill_value=0)  # categories missing on one side get share 0
        rows.append({"column": col, "type": "categorical",
                     "tvd": 0.5 * (p - q).abs().sum()})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 2. pairs
def cramers_v(x, y):
    table = pd.crosstab(x, y)
    if min(table.shape) < 2:  # a constant column has no association
        return 0.0
    chi2 = chi2_contingency(table, correction=False)[0]
    return float(np.sqrt(chi2 / (table.to_numpy().sum() * (min(table.shape) - 1))))


def cramers_v_matrix(df, cols):
    m = pd.DataFrame(np.eye(len(cols)), index=cols, columns=cols)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            m.loc[a, b] = m.loc[b, a] = cramers_v(df[a].astype(str), df[b].astype(str))
    return m


def mean_upper_diff(m_real, m_syn):
    """Mean absolute difference over the pairs (upper triangle, no diagonal)."""
    diff = (m_real - m_syn).abs().to_numpy()
    upper = np.triu_indices_from(diff, k=1)
    return float(np.nanmean(diff[upper]))


def pair_metrics(real, synthetic, info):
    out = {"corr_diff": np.nan, "cramers_v_diff": np.nan}
    num = info["numerical"]
    if len(num) >= 2:
        # Spearman (rank) correlation, so a few outliers cannot dominate
        s_real = real[num].astype(float).corr(method="spearman")
        s_syn = synthetic[num].astype(float).corr(method="spearman").fillna(0)  # constant column -> 0
        out["corr_diff"] = mean_upper_diff(s_real, s_syn)
    cat = info["categorical"]
    if len(cat) >= 2:
        out["cramers_v_diff"] = mean_upper_diff(cramers_v_matrix(real, cat), cramers_v_matrix(synthetic, cat))
    return out


# ------------------------------------------------------------- 3. whole table
def _real_vs_synthetic(real, synthetic, info, max_rows, seed):
    """Stack equal-sized samples of real (label 0) and synthetic (label 1) rows."""
    n = min(len(real), len(synthetic), max_rows or len(real))
    r = sample_rows(real, n, seed)
    s = sample_rows(synthetic, n, seed)
    enc = TableEncoder(info).fit(r)
    X = np.vstack([enc.transform(r), enc.transform(s)])
    y = np.r_[np.zeros(n), np.ones(n)]
    return X, y


def detection_auc(real, synthetic, info, seed, max_rows=10000, folds=5):
    """5-fold cross-validated AUC of a gradient boosting real-vs-synthetic classifier."""
    X, y = _real_vs_synthetic(real, synthetic, info, max_rows, seed)
    clf = HistGradientBoostingClassifier(random_state=seed)
    return float(cross_val_score(clf, X, y, cv=folds, scoring="roc_auc").mean())


def pmse(real, synthetic, info, seed, max_rows=10000):
    """Propensity score mean squared error.

    A logistic regression predicts the probability p that a row is synthetic.
    If the two tables cannot be told apart, every p is close to c = 0.5
    (equal sizes) and pMSE = mean((p - c)^2) is close to 0. Maximum is 0.25.
    """
    X, y = _real_vs_synthetic(real, synthetic, info, max_rows, seed)
    model = LogisticRegression(max_iter=2000).fit(X, y)
    p = model.predict_proba(X)[:, 1]
    return float(np.mean((p - y.mean()) ** 2))


def alpha_precision_beta_recall(real, synthetic, info, seed, max_rows=5000, k=5):
    """Simplified alpha-precision / beta-recall (Alaa et al., 2022).

    Rows are encoded (see encode.py) and compared with Euclidean distances.
    - alpha-precision: the alpha-support of the real data is the ball around
      the real centre that holds a share alpha of the real rows. For a good
      generator, a share alpha of the synthetic rows also falls in that ball.
    - beta-recall: the same idea in the other direction. Take the synthetic
      rows inside the beta-support of the synthetic data; a real row counts
      as covered if one of them lies within its k-nearest-neighbour radius.
    Each curve is summarised as 1 - 2 * mean |curve(a) - a| over a grid of a,
    so 1 means a perfect match. The paper uses a learned embedding; I use the
    encoded table directly, which keeps the metric simple and deterministic.
    Even a perfect sample does not reach 1 here, so I read these two scores
    next to the "real_holdout" reference row, not against 1.
    """
    r = sample_rows(real, max_rows, seed)
    s = sample_rows(synthetic, max_rows, seed)
    enc = TableEncoder(info).fit(r)
    R, S = enc.transform(r), enc.transform(s)
    grid = np.linspace(0.05, 1.0, 20)

    # alpha-precision
    centre = R.mean(axis=0)
    d_real = np.linalg.norm(R - centre, axis=1)
    d_syn = np.linalg.norm(S - centre, axis=1)
    precision_curve = np.array([(d_syn <= np.quantile(d_real, a)).mean() for a in grid])

    # beta-recall
    knn_radius = NearestNeighbors(n_neighbors=k + 1).fit(R).kneighbors(R)[0][:, -1]  # +1: itself
    d_syn_own = np.linalg.norm(S - S.mean(axis=0), axis=1)
    recall_curve = []
    for b in grid:
        support = S[d_syn_own <= np.quantile(d_syn_own, b)]
        nearest = NearestNeighbors(n_neighbors=1).fit(support).kneighbors(R)[0][:, 0]
        recall_curve.append((nearest <= knn_radius).mean())
    recall_curve = np.array(recall_curve)

    return {"alpha_precision": float(1 - 2 * np.mean(np.abs(precision_curve - grid))),
            "beta_recall": float(1 - 2 * np.mean(np.abs(recall_curve - grid)))}


# ------------------------------------------------------------------ summary
def fidelity(real, synthetic, info, seed, settings=None):
    """All fidelity metrics for one synthetic table.

    Returns (summary dict, per-column dataframe).
    """
    settings = settings or {}
    cols = column_metrics(real, synthetic, info)
    out = {"ks_mean": cols["ks"].mean() if "ks" in cols else np.nan,
           "wasserstein_mean": cols["wasserstein"].mean() if "wasserstein" in cols else np.nan,
           "tvd_mean": cols["tvd"].mean() if "tvd" in cols else np.nan}
    out.update(pair_metrics(real, synthetic, info))
    out["detection_auc"] = detection_auc(real, synthetic, info, seed, settings.get("max_rows", 10000))
    out["pmse"] = pmse(real, synthetic, info, seed, settings.get("max_rows", 10000))
    out.update(alpha_precision_beta_recall(real, synthetic, info, seed,
                                           settings.get("max_rows_distance", 5000), settings.get("k", 5)))
    return out, cols
