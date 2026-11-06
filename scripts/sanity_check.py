"""Step 3: quick evaluation of every synthetic table that exists.

Usage:
    python scripts/sanity_check.py --config configs/m2.yaml

Writes results/m2_sanity.csv (one row per dataset x generator x seed).
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.preprocess import apply_types  # noqa: E402
from src.data.split import load_split  # noqa: E402
from src.evaluation.sanity import sanity_check  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/m2.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(open(args.config))

    results_dir = ROOT / config.get("results_dir", "results")
    rows = []
    for name in config["datasets"]:
        for seed in config["seeds"]:
            train, _, test, info = load_split(name, seed)
            for gen_name in config["generators"]:
                path = results_dir / "synthetic" / name / gen_name / f"seed{seed}.csv"
                if not path.exists():
                    print(f"missing {path.relative_to(ROOT)}, skipped")
                    continue
                synthetic = apply_types(pd.read_csv(path), info)
                print(f"checking {name}/{gen_name}/seed{seed}", flush=True)
                row = {"dataset": name, "generator": gen_name, "seed": seed}
                row.update(sanity_check(train, synthetic, test, info, seed))
                rows.append(row)

    table = pd.DataFrame(rows)
    out = results_dir / "m2_sanity.csv"
    table.to_csv(out, index=False)
    print(table.to_string(index=False))
    print("Saved", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
