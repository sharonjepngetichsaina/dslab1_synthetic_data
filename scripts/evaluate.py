"""Step 4 (M3): fidelity, utility, privacy and validity for every synthetic table that exists.

Usage:
    python scripts/evaluate.py --config configs/m3.yaml
    python scripts/evaluate.py --config configs/m3.yaml --datasets adult --generators ctgan
    python scripts/evaluate.py --config configs/quick_test.yaml          # check the code runs

Run it in the main environment (dslab), also for the TabDDPM tables.

For every dataset x generator x seed it saves
    results/metrics/runs/{dataset}/{generator}/seed{k}.json          all scores of the run
    results/metrics/runs/{dataset}/{generator}/seed{k}_columns.csv   per-column scores
Runs that already have a JSON are skipped (use --overwrite to redo them), so
the script can be run again after new tables are generated.

At the end it collects all runs into
    results/metrics/all_runs.csv   one row per run
    results/metrics/summary.csv    mean and standard deviation over the seeds

Reference row "real_holdout": the real holdout split is scored as if it were
a synthetic table. It shows what a perfect generator would get, given that
any sample differs a little from the train data (it has fewer rows, so its
utility scores are a bit lower than TRTR).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.preprocess import apply_types  # noqa: E402
from src.data.split import load_split  # noqa: E402
from src.evaluation.checks import validity  # noqa: E402
from src.evaluation.fidelity import fidelity  # noqa: E402
from src.evaluation.privacy import privacy  # noqa: E402
from src.evaluation.utility import utility, utility_gaps  # noqa: E402

REFERENCE = "real_holdout"


def to_json(d):
    return {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in d.items()}


def trtr_scores(metrics_dir, name, seed, train, test, info, models, overwrite):
    """Train on real, test on real. The same for every generator, so it is computed once and cached."""
    path = metrics_dir / "trtr" / f"{name}_seed{seed}.json"
    if path.exists() and not overwrite:
        return json.load(open(path))
    scores = utility(train, test, info, seed, "trtr", models)
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(scores, open(path, "w"), indent=2)
    return scores


def evaluate_run(name, gen_name, seed, train, holdout, test, synthetic, info, trtr, settings, models):
    start = time.time()
    row = {"dataset": name, "generator": gen_name, "seed": seed, "rows": len(synthetic)}
    fid, columns = fidelity(train, synthetic, info, seed, settings)
    val, special_columns = validity(name, train, synthetic, info)
    row.update(fid)
    row.update(val)
    row.update(trtr)
    row.update(utility(synthetic, test, info, seed, "tstr", models))
    row.update(utility_gaps(row))
    # privacy compares synthetic rows with train vs holdout; it means nothing for the
    # holdout reference itself (it IS the holdout), so it is left empty there
    if gen_name != REFERENCE:
        row.update(privacy(train, holdout, synthetic, info, seed, settings.get("max_rows_distance", 5000)))
    row["eval_seconds"] = round(time.time() - start, 1)

    # per-column table: marginal distance plus zero / cap shares where they apply
    special = pd.DataFrame(special_columns)
    if len(special):
        special = special.groupby("column", as_index=False).first()
        columns = columns.merge(special, on="column", how="left")
    return row, columns


def collect(metrics_dir):
    rows = [json.load(open(p)) for p in sorted((metrics_dir / "runs").glob("*/*/seed*.json"))]
    if not rows:
        print("No evaluated runs yet.")
        return
    table = pd.DataFrame(rows)
    table.to_csv(metrics_dir / "all_runs.csv", index=False)
    scores = [c for c in table.columns if c not in ("dataset", "generator", "seed")]
    summary = table.groupby(["dataset", "generator"])[scores].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary["n_seeds"] = table.groupby(["dataset", "generator"]).size()
    summary.round(4).to_csv(metrics_dir / "summary.csv")
    print(f"Collected {len(table)} runs -> {(metrics_dir / 'all_runs.csv').relative_to(ROOT)}, summary.csv")
    show = ["ks_mean", "tvd_mean", "corr_diff", "detection_auc", "alpha_precision", "beta_recall",
            "dcr_closer_to_train_share", "mia_auc"]
    show += [c for c in table.columns if c.startswith("gap_rf_")]
    print(table.groupby(["dataset", "generator"])[[c for c in show if c in table]].mean().round(3).to_string())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/m3.yaml")
    parser.add_argument("--datasets", nargs="*", help="default: all datasets in the config")
    parser.add_argument("--generators", nargs="*", help="default: all generators in the config")
    parser.add_argument("--overwrite", action="store_true", help="re-evaluate runs that already have a JSON")
    args = parser.parse_args()
    config = yaml.safe_load(open(args.config))

    results_dir = ROOT / config.get("results_dir", "results")
    metrics_dir = results_dir / "metrics"
    settings = config.get("evaluation", {})
    models = settings.get("utility_models", ["rf", "linear"])
    generators = args.generators or list(config["generators"])
    if settings.get("reference", True) and not args.generators:
        generators.append(REFERENCE)

    for name in args.datasets or config["datasets"]:
        for seed in config["seeds"]:
            train, holdout, test, info = load_split(name, seed)
            trtr = trtr_scores(metrics_dir, name, seed, train, test, info, models, args.overwrite)
            for gen_name in generators:
                out = metrics_dir / "runs" / name / gen_name / f"seed{seed}.json"
                if out.exists() and not args.overwrite:
                    continue
                if gen_name == REFERENCE:
                    synthetic = holdout
                else:
                    path = results_dir / "synthetic" / name / gen_name / f"seed{seed}.csv"
                    if not path.exists():
                        print(f"missing {path.relative_to(ROOT)}, skipped")
                        continue
                    synthetic = apply_types(pd.read_csv(path), info)
                print(f"evaluating {name}/{gen_name}/seed{seed} ...", flush=True)
                row, columns = evaluate_run(name, gen_name, seed, train, holdout, test, synthetic, info,
                                            trtr, settings, models)
                out.parent.mkdir(parents=True, exist_ok=True)
                json.dump(to_json(row), open(out, "w"), indent=2)
                columns.round(6).to_csv(out.with_name(f"seed{seed}_columns.csv"), index=False)
                print(f"  done in {row['eval_seconds']} s")
    collect(metrics_dir)


if __name__ == "__main__":
    main()
