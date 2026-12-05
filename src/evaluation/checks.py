"""Validity checks: does the synthetic table contain impossible or odd values?

These follow the issues I found in the EDA:
- categories that do not exist in the real data, values outside the real range, missing cells,
- zero-inflated columns (Adult capital-gain / capital-loss, Credit PAY_AMT):
  does the generator keep the share of exact zeros?
- capped columns (California MedHouseVal, HouseAge): does the generator keep
  the spike of rows sitting exactly at the cap?
- columns that must agree (Adult education and education-num).
"""
import numpy as np

# Pairs of columns where the first one decides the second (one value of B per value of A)
CONSISTENT_PAIRS = {"adult": [("education", "education-num")]}


def basic_validity(real, synthetic, info):
    unseen = sum(int((~synthetic[c].astype(str).isin(real[c].astype(str).unique())).sum())
                 for c in info["categorical"])
    out_of_range = sum(int(((synthetic[c] < real[c].min()) | (synthetic[c] > real[c].max())).sum())
                       for c in info["numerical"])
    return {"unseen_category_share": unseen / synthetic.size,
            "out_of_range_share": out_of_range / synthetic.size,
            "missing_share": float(synthetic.isna().to_numpy().mean())}


def zero_shares(real, synthetic, info, min_share=0.2):
    """Real and synthetic share of zeros for columns that are at least 20% zeros in the real data."""
    rows = []
    for col in info["numerical"]:
        real_share = (real[col] == 0).mean()
        if real_share >= min_share:
            rows.append({"column": col, "zero_share_real": real_share,
                         "zero_share_synthetic": (synthetic[col].round(6) == 0).mean()})
    return rows


def cap_shares(real, synthetic, info, min_share=0.005):
    """Share of rows at the maximum, for columns where at least 0.5% of real rows sit at the max (a cap)."""
    rows = []
    for col in info["numerical"]:
        cap = real[col].max()
        real_share = np.isclose(real[col], cap).mean()
        if real_share >= min_share:
            rows.append({"column": col, "cap_share_real": real_share,
                         "cap_share_synthetic": np.isclose(synthetic[col], cap, rtol=1e-4).mean()})
    return rows


def inconsistent_share(real, synthetic, pairs):
    """Share of synthetic rows where B is not the value that A always has in the real data."""
    shares = []
    for a, b in pairs:
        mapping = real.groupby(a)[b].agg(lambda v: v.mode().iloc[0])
        expected = synthetic[a].map(mapping)
        shares.append(float((~np.isclose(synthetic[b], expected.astype(float))).mean()))
    return float(np.mean(shares))


def validity(dataset, real, synthetic, info):
    """Returns (summary dict, list of per-column rows for zero shares and caps)."""
    out = basic_validity(real, synthetic, info)
    zeros = zero_shares(real, synthetic, info)
    caps = cap_shares(real, synthetic, info)
    out["zero_share_diff"] = (float(np.mean([abs(z["zero_share_real"] - z["zero_share_synthetic"]) for z in zeros]))
                              if zeros else np.nan)
    out["cap_share_diff"] = (float(np.mean([abs(c["cap_share_real"] - c["cap_share_synthetic"]) for c in caps]))
                             if caps else np.nan)
    if dataset in CONSISTENT_PAIRS:
        out["inconsistent_share"] = inconsistent_share(real, synthetic, CONSISTENT_PAIRS[dataset])
    return out, zeros + caps
