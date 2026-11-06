"""Step 1: download, preprocess and split the datasets.

Usage:
    python scripts/make_splits.py --config configs/m2.yaml
"""
import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.split import SPLIT_DIR, load_split, save_splits  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/m2.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(open(args.config))

    for name in config["datasets"]:
        save_splits(name, config["seeds"])
        for seed in config["seeds"]:
            train, holdout, test, info = load_split(name, seed)
            msg = f"{name} seed{seed}: train {len(train)}, holdout {len(holdout)}, test {len(test)}"
            if info["task"] == "classification":
                share = lambda d: (d[info["target"]] == test[info["target"]].value_counts().idxmin()).mean()
                msg += f" | minority share {share(train):.3f} / {share(holdout):.3f} / {share(test):.3f}"
            print(msg)
    print("Splits saved in", SPLIT_DIR)


if __name__ == "__main__":
    main()
