"""Gaussian Copula, CTGAN and TVAE from SDV, behind one small interface.

Every generator has fit(train, info, seed) and sample(n), so the run
script can treat all four baselines the same way.
"""
import random

import numpy as np


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def build_metadata(train, info):
    """SDV metadata with the column types from preprocessing (not SDV's guess)."""
    from sdv.metadata import Metadata

    columns = {col: {"sdtype": "categorical"} for col in info["categorical"]}
    columns.update({col: {"sdtype": "numerical"} for col in info["numerical"]})
    columns = {col: columns[col] for col in train.columns}  # keep the column order
    return Metadata.load_from_dict({"tables": {"data": {"columns": columns}}})


class SDVGenerator:
    """Wraps one SDV single-table synthesizer."""

    def __init__(self, name, **params):
        self.name = name
        self.params = params
        self.model = None

    def _make_model(self, metadata):
        from sdv.single_table import (CTGANSynthesizer, GaussianCopulaSynthesizer,
                                      TVAESynthesizer)
        classes = {"gaussian_copula": GaussianCopulaSynthesizer,
                   "ctgan": CTGANSynthesizer,
                   "tvae": TVAESynthesizer}
        # enforce_min_max_values keeps generated numbers inside the training range
        # (e.g. no California values above the caps)
        return classes[self.name](metadata, enforce_min_max_values=True, **self.params)

    def fit(self, train, info, seed):
        set_seed(seed)
        self.model = self._make_model(build_metadata(train, info))
        self.model.fit(train)
        return self

    def sample(self, n):
        return self.model.sample(num_rows=n)
