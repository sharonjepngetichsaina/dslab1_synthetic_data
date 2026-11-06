"""Step 2: fit each generator on the train split and save synthetic data.

Usage:
    python scripts/generate.py --config configs/m2.yaml --generators gaussian_copula ctgan tvae
    python scripts/generate.py --config configs/m2.yaml --generators tabddpm      # in the TabDDPM env
    python scripts/generate.py --config configs/m2.yaml --datasets adult --generators ctgan

Each run saves results/synthetic/{dataset}/{generator}/seed{k}.csv and adds
one line to results/runs.csv (training time, rows, settings). The quick test
config writes to results/quick_test/ instead, so it never mixes with real runs.
"""
import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.split import load_split  # noqa: E402
from src.generators import get_generator  # noqa: E402


def log_run(runs_file, row):
    new_file = not runs_file.exists()
    runs_file.parent.mkdir(parents=True, exist_ok=True)
    with open(runs_file, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/m2.yaml")
    parser.add_argument("--datasets", nargs="*", help="default: all datasets in the config")
    parser.add_argument("--generators", nargs="*", help="default: all generators in the config")
    parser.add_argument("--overwrite", action="store_true", help="redo runs that already have a CSV")
    args = parser.parse_args()
    config = yaml.safe_load(open(args.config))

    datasets = args.datasets or config["datasets"]
    generators = args.generators or list(config["generators"])
    results_dir = ROOT / config.get("results_dir", "results")

    for name in datasets:
        for seed in config["seeds"]:
            train, _, _, info = load_split(name, seed)
            for gen_name in generators:
                out = results_dir / "synthetic" / name / gen_name / f"seed{seed}.csv"
                if out.exists() and not args.overwrite:
                    print(f"skip {name}/{gen_name}/seed{seed} (already done)")
                    continue
                params = config["generators"].get(gen_name) or {}
                print(f"fit {gen_name} on {name}, seed {seed}, {len(train)} rows ...", flush=True)
                start = time.time()
                model = get_generator(gen_name, params).fit(train, info, seed)
                fit_time = time.time() - start
                synthetic = model.sample(len(train))
                out.parent.mkdir(parents=True, exist_ok=True)
                synthetic.to_csv(out, index=False)
                print(f"  done in {fit_time / 60:.1f} min -> {out.relative_to(ROOT)}")
                log_run(results_dir / "runs.csv", {"timestamp": datetime.now().isoformat(timespec="seconds"),
                         "dataset": name, "generator": gen_name, "seed": seed,
                         "train_rows": len(train), "synthetic_rows": len(synthetic),
                         "fit_seconds": round(fit_time, 1), "params": json.dumps(params)})


if __name__ == "__main__":
    main()
