"""70/10/20 train/holdout/test split, saved to disk so every generator uses the same rows.

- train:   the only data the generators see
- holdout: real data the generators never see; reference for privacy (DCR/NNDR)
- test:    only used to score TSTR/TRTR models
"""
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .preprocess import apply_types, load_dataset

ROOT = Path(__file__).resolve().parents[2]
SPLIT_DIR = ROOT / "data" / "splits"


def make_split(df, target, seed, stratify):
    strat = df[target] if stratify else None
    # first cut off the 20% test set, then split the remaining 80% into 70/10
    rest, test = train_test_split(df, test_size=0.20, random_state=seed, stratify=strat)
    strat_rest = rest[target] if stratify else None
    train, holdout = train_test_split(rest, test_size=0.125, random_state=seed, stratify=strat_rest)  # 0.125 * 0.8 = 0.1
    return train.reset_index(drop=True), holdout.reset_index(drop=True), test.reset_index(drop=True)


def save_splits(name, seeds):
    df, info = load_dataset(name)
    stratify = info["task"] == "classification"
    for seed in seeds:
        out = SPLIT_DIR / name / f"seed{seed}"
        out.mkdir(parents=True, exist_ok=True)
        parts = make_split(df, info["target"], seed, stratify)
        for part_name, part in zip(["train", "holdout", "test"], parts):
            part.to_csv(out / f"{part_name}.csv", index=False)
    with open(SPLIT_DIR / name / "info.json", "w") as f:
        json.dump(info, f, indent=2)
    return info


def load_split(name, seed):
    """Return (train, holdout, test, info) for one dataset and seed."""
    with open(SPLIT_DIR / name / "info.json") as f:
        info = json.load(f)
    folder = SPLIT_DIR / name / f"seed{seed}"
    parts = [apply_types(pd.read_csv(folder / f"{p}.csv"), info) for p in ["train", "holdout", "test"]]
    return (*parts, info)
