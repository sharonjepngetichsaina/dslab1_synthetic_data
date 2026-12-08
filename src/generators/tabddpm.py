"""TabDDPM through the Synthcity `ddpm` plugin.

Runs in its own environment (requirements-tabddpm.txt) because Synthcity
needs older versions of torch, numpy and scipy than SDV.

Synthcity expects numbers, so categorical columns are turned into integer
codes before training and turned back into the original labels after
sampling.

Sampling settings (changed in M3): by default Synthcity throws away every
generated row that breaks its own range checks and samples again, up to 500
times. That made generation run for hours or never finish. I switch this off
(strict=False, sampling_patience=1) and instead do the same as the SDV models:
numerical values are clipped to the training range, and category codes are
rounded to a valid code.
"""
import random

import numpy as np
import pandas as pd


class TabDDPMGenerator:
    def __init__(self, **params):
        self.params = params
        self.model = None

    def fit(self, train, info, seed):
        from synthcity.plugins import Plugins
        from synthcity.plugins.core.dataloader import GenericDataLoader
        import torch

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        self.info = info
        self.columns = list(train.columns)
        self.categories = {}
        # training range of every numerical column, used to clip the samples
        self.ranges = {col: (train[col].min(), train[col].max()) for col in info["numerical"]}
        data = train.copy()
        for col in info["categorical"]:
            codes, uniques = pd.factorize(data[col], sort=True)
            data[col] = codes
            self.categories[col] = uniques

        self.model = Plugins().get(
            "ddpm",
            is_classification=info["task"] == "classification",
            random_state=seed,
            strict=False,          # do not drop rows that fail Synthcity's checks ...
            sampling_patience=1,   # ... and sample only once (see the note at the top)
            **self.params,
        )
        self._use_my_column_types(info["categorical"])
        self.model.fit(GenericDataLoader(data, target_column=info["target"]))
        return self

    def _use_my_column_types(self, cat_cols):
        """Make Synthcity use my categorical columns instead of guessing them.

        By default Synthcity treats a column as categorical only if it has at
        most 10 distinct values, so education (16 levels), occupation (15),
        native-country (42) and PAY_x (11) would be modelled as numbers.
        """
        import synthcity.plugins.core.models.tabular_ddpm as ddpm_module

        encoder = self.model.encoder
        encoder_fit = encoder.fit
        encoder.fit = lambda raw_data, discrete_columns=None: encoder_fit(
            raw_data, discrete_columns=[c for c in cat_cols if c in raw_data.columns])

        def my_discrete_columns(X, max_classes=10, return_counts=False):
            cols = [c for c in X.columns if c in cat_cols]
            return [(c, X[c].nunique()) for c in cols] if return_counts else cols

        ddpm_module.discrete_columns = my_discrete_columns

    def sample(self, n):
        data = self.model.generate(count=n).dataframe()
        for col, uniques in self.categories.items():
            codes = np.clip(np.round(data[col].astype(float)), 0, len(uniques) - 1).astype(int)
            data[col] = uniques[codes]
        for col, (low, high) in self.ranges.items():
            # same as enforce_min_max_values=True in the SDV models
            data[col] = data[col].astype(float).clip(low, high)
        return data[self.columns].reset_index(drop=True)
