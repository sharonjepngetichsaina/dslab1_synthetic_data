"""Step 5 (M3): do the metrics agree on which generator is best, and is that stable?

Usage (after evaluate.py, in the main environment):
    python scripts/ranking.py --config configs/m3.yaml

Reads results/metrics/all_runs.csv and writes to results/metrics/ranking/:
    ranks.csv              rank of each generator (1 = best) per dataset, seed and metric
    tau_metrics.csv        Kendall's tau between every pair of metrics (do two metrics rank the generators the same way?)
    tau_seeds.csv          Kendall's tau between every pair of seeds, per dataset and metric (is a ranking stable across seeds?)
    tau_datasets.csv       Kendall's tau between datasets, per metric (does the best generator depend on the data?)
    metric_correlation.csv Spearman correlation between metric values over all runs
and a heatmap of the metric agreement in figures/m3/.

Kendall's tau: +1 = same order, 0 = unrelated, -1 = reversed order.
With 4 generators there are only 6 pairs, so one tau is noisy; I always report
the mean over seeds / datasets, never a single value.
"""
import argparse
import itertools
from pathlib import Path

import matplotlib
import pandas as pd
import yaml
from scipy.stats import kendalltau

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# metric -> True if a higher value is better
METRICS = {
    "ks_mean": False, "wasserstein_mean": False, "tvd_mean": False,
    "corr_diff": False, "cramers_v_diff": False,
    "detection_auc": False, "pmse": False,
    "alpha_precision": True, "beta_recall": True,
    "gap_rf_auc": False, "gap_rf_f1": False, "gap_linear_auc": False,
    "gap_rf_r2": False, "gap_linear_r2": False,
    # privacy: here a HIGHER distance / lower attack success is better (more private)
    "dcr_train_median": True, "dcr_closer_to_train_share": False, "mia_auc": False,
}


def add_ranks(runs):
    """Rank the generators within each dataset x seed, separately for every metric (1 = best)."""
    rows = []
    for (dataset, seed), group in runs.groupby(["dataset", "seed"]):
        for metric, higher_better in METRICS.items():
            if metric not in group or group[metric].isna().all():
                continue
            ranks = group[metric].rank(ascending=not higher_better, method="average")
            for gen, r in zip(group["generator"], ranks):
                rows.append({"dataset": dataset, "seed": seed, "metric": metric, "generator": gen, "rank": r})
    return pd.DataFrame(rows)


def tau(a, b):
    """Kendall's tau between two rankings given as Series indexed by generator."""
    a, b = a.align(b, join="inner")
    if len(a) < 3 or a.nunique() < 2 or b.nunique() < 2:
        return float("nan")
    return float(kendalltau(a, b).statistic)


def tau_between_metrics(ranks):
    rows = []
    for (dataset, seed), g in ranks.groupby(["dataset", "seed"]):
        table = g.pivot(index="generator", columns="metric", values="rank")
        for m1, m2 in itertools.combinations(table.columns, 2):
            rows.append({"dataset": dataset, "seed": seed, "metric_1": m1, "metric_2": m2,
                         "tau": tau(table[m1], table[m2])})
    return pd.DataFrame(rows)


def tau_between_seeds(ranks):
    rows = []
    for (dataset, metric), g in ranks.groupby(["dataset", "metric"]):
        table = g.pivot(index="generator", columns="seed", values="rank")
        for s1, s2 in itertools.combinations(table.columns, 2):
            rows.append({"dataset": dataset, "metric": metric, "seed_1": s1, "seed_2": s2,
                         "tau": tau(table[s1], table[s2])})
    return pd.DataFrame(rows)


def tau_between_datasets(ranks):
    # mean rank over seeds first, then compare datasets
    mean_rank = ranks.groupby(["metric", "dataset", "generator"])["rank"].mean().reset_index()
    rows = []
    for metric, g in mean_rank.groupby("metric"):
        table = g.pivot(index="generator", columns="dataset", values="rank")
        for d1, d2 in itertools.combinations(table.columns, 2):
            rows.append({"metric": metric, "dataset_1": d1, "dataset_2": d2,
                         "tau": tau(table[d1], table[d2])})
    return pd.DataFrame(rows)


def heatmap(matrix, title, path):
    fig, ax = plt.subplots(figsize=(0.55 * len(matrix) + 3, 0.5 * len(matrix) + 2))
    im = ax.imshow(matrix.to_numpy(dtype=float), cmap="RdBu", vmin=-1, vmax=1)
    ax.set_xticks(range(len(matrix)), matrix.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(matrix)), matrix.index)
    for i in range(len(matrix)):
        for j in range(len(matrix)):
            v = matrix.iat[i, j]
            if pd.notna(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/m3.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(open(args.config))
    results_dir = ROOT / config.get("results_dir", "results")
    out = results_dir / "metrics" / "ranking"
    fig_dir = ROOT / "figures" / "m3"
    out.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    runs = pd.read_csv(results_dir / "metrics" / "all_runs.csv")
    runs = runs[runs["generator"] != "real_holdout"]  # only rank the four generators

    ranks = add_ranks(runs)
    ranks.to_csv(out / "ranks.csv", index=False)
    t_metrics = tau_between_metrics(ranks)
    t_metrics.to_csv(out / "tau_metrics.csv", index=False)
    t_seeds = tau_between_seeds(ranks)
    t_seeds.to_csv(out / "tau_seeds.csv", index=False)
    t_data = tau_between_datasets(ranks)
    t_data.to_csv(out / "tau_datasets.csv", index=False)

    # metric agreement matrix: mean tau over datasets and seeds
    mean_tau = t_metrics.groupby(["metric_1", "metric_2"])["tau"].mean().unstack()
    names = [m for m in METRICS if m in set(t_metrics["metric_1"]) | set(t_metrics["metric_2"])]
    agree = mean_tau.reindex(index=names, columns=names)
    agree = agree.combine_first(agree.T)
    for m in names:
        agree.loc[m, m] = 1.0
    agree.round(3).to_csv(out / "tau_metrics_matrix.csv")
    heatmap(agree, "Agreement of generator rankings (mean Kendall's tau)", fig_dir / "metric_agreement_tau.png")

    # correlation of the metric values themselves over all runs
    cols = [m for m in METRICS if m in runs and runs[m].notna().any()]
    corr = runs[cols].corr(method="spearman")
    corr.round(3).to_csv(out / "metric_correlation.csv")
    heatmap(corr, "Spearman correlation between metrics (all runs)", fig_dir / "metric_correlation.png")

    print("Mean rank per generator (1 = best), averaged over seeds:")
    print(ranks.groupby(["dataset", "metric", "generator"])["rank"].mean().unstack().round(2).to_string())
    if len(t_seeds):
        print("\nStability across seeds (mean tau per dataset):")
        print(t_seeds.groupby("dataset")["tau"].mean().round(3).to_string())
    print(f"\nSaved tables in {out.relative_to(ROOT)} and figures in {fig_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
