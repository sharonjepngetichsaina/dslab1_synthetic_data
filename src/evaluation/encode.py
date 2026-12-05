"""Turn a mixed table into numbers so that classifiers and distances can use it.

All scaling is learned on the REAL data only, so a synthetic table is
always measured in the same units as the real one:
- numerical columns: standardised with the real mean and standard deviation,
- categorical columns: one-hot encoded with the real categories
  (a category that only exists in the synthetic data becomes all zeros).
"""
import numpy as np
import pandas as pd


class TableEncoder:
    def __init__(self, info, drop_target=False):
        self.info = info
        self.drop_target = drop_target

    def _columns(self, cols):
        if self.drop_target:
            return [c for c in cols if c != self.info["target"]]
        return list(cols)

    def fit(self, real):
        self.num_cols = self._columns(self.info["numerical"])
        self.cat_cols = self._columns(self.info["categorical"])
        self.mean = real[self.num_cols].mean()
        self.std = real[self.num_cols].std().replace(0, 1)
        self.categories = {c: sorted(real[c].astype(str).unique()) for c in self.cat_cols}
        return self

    def transform(self, df):
        parts = []
        if self.num_cols:
            # a missing number in synthetic data is put at the real mean (counted separately in checks)
            num = df[self.num_cols].astype(float).fillna(self.mean)
            parts.append(((num - self.mean) / self.std).to_numpy())
        for col in self.cat_cols:
            values = pd.Categorical(df[col].astype(str), categories=self.categories[col])
            parts.append(pd.get_dummies(values).to_numpy(dtype=float))
        return np.hstack(parts)


def sample_rows(df, max_rows, seed):
    """Random subsample (used to keep the slower metrics fast on big tables)."""
    if max_rows is None or len(df) <= max_rows:
        return df.reset_index(drop=True)
    return df.sample(n=max_rows, random_state=seed).reset_index(drop=True)
