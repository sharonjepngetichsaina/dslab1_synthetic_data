"""M3 results: summary tables and figures for the report.

Run after evaluate.py and ranking.py (main environment, from the repository root):
    python scripts/summarize_results.py

Reads
    results/metrics/all_runs.csv            one row per run (from evaluate.py)
    results/metrics/ranking/tau_seeds.csv   ranking agreement between seeds (from ranking.py)
    results/runs.csv, results/runs_tabddpm.csv   training times

Writes to results/metrics/tables/
    main_results.csv / .tex   mean ± std over the 5 seeds for the main metrics (best generator in bold)
    paired_wins.csv           best vs second-best generator, seed by seed (fair comparison check)
    mean_ranks.csv            mean rank of each generator per dataset and metric group
    linear_r2_median.csv      California linear-model R², median over seeds (the mean is dominated by outliers)
    training_time.csv         mean training time per run in minutes (laptop CPU vs Colab GPU)
and figures to figures/m3/:
    fidelity.png, utility.png, privacy.png, validity.png, mean_ranks.png, seed_stability.png

Fair comparison rules used here:
    - every generator is scored on the same splits, seeds, synthetic table size and evaluation subsamples
    - results are mean ± std over 5 seeds, never a single run
    - "A beats B" is only claimed when A is better in most of the 5 paired seeds (paired_wins.csv)
    - the real_holdout row is a reference, not a competitor (it is never ranked)
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = ROOT / "results" / "metrics"
TABLE_DIR = METRICS_DIR / "tables"
FIG_DIR = ROOT / "figures" / "m3"

GENERATORS = ["gaussian_copula", "ctgan", "tvae", "tabddpm"]
LABELS = {"gaussian_copula": "Gaussian Copula", "ctgan": "CTGAN", "tvae": "TVAE",
          "tabddpm": "TabDDPM", "real_holdout": "Real holdout"}
COLORS = {"gaussian_copula": "#257de0", "ctgan": "#f47230", "tvae": "#00b894", "tabddpm": "#f2a600"}
DATASETS = ["adult", "credit", "california"]
DATA_LABELS = {"adult": "Adult", "credit": "Credit", "california": "Housing"}

# metric -> (label, higher is better)
MAIN_METRICS = {
    "ks_mean": ("KS (mean)", False),
    "wasserstein_mean": ("Wasserstein (mean)", False),
    "tvd_mean": ("TVD (mean)", False),
    "corr_diff": ("Spearman corr. diff.", False),
    "cramers_v_diff": ("Cramér's V diff.", False),
    "detection_auc": ("Detection AUC", False),
    "alpha_precision": ("α-precision", True),
    "beta_recall": ("β-recall", True),
    "tstr_rf_auc": ("TSTR AUC (RF)", True),
    "tstr_rf_f1": ("TSTR F1 (RF)", True),
    "tstr_rf_r2": ("TSTR R² (RF)", True),
    "dcr_closer_to_train_share": ("Closer-to-train share", None),  # 0.5 is ideal
    "mia_auc": ("MIA AUC", None),                                 # 0.5 is ideal
    "exact_copy_share": ("Exact copies", False),
}
GROUPS = {
    "fidelity": ["ks_mean", "wasserstein_mean", "tvd_mean", "corr_diff", "cramers_v_diff",
                 "detection_auc", "pmse", "alpha_precision", "beta_recall"],
    "utility": ["gap_rf_auc", "gap_rf_f1", "gap_linear_auc", "gap_rf_r2", "gap_linear_r2"],
    "privacy": ["dcr_closer_to_train_share", "mia_auc"],
}
# metrics where |value - 0.5| is what matters (no generator can be "more than private")
HALF_IS_IDEAL = {"dcr_closer_to_train_share", "mia_auc"}
HIGHER_BETTER = {"alpha_precision", "beta_recall", "tstr_rf_auc", "tstr_rf_f1", "tstr_rf_r2"}


def better(metric, a, b):
    """True if value a is better than value b for this metric."""
    if metric in HALF_IS_IDEAL:
        return abs(a - 0.5) < abs(b - 0.5)
    if metric in HIGHER_BETTER:
        return a > b
    return a < b


def score(metric, values):
    """Turn values into 'lower is better' scores, so the best one is the minimum."""
    if metric in HALF_IS_IDEAL:
        return (values - 0.5).abs()
    if metric in HIGHER_BETTER:
        return -values
    return values


# ---------------------------------------------------------------- tables
def main_table(runs):
    stats = runs.groupby(["dataset", "generator"])[list(MAIN_METRICS)].agg(["mean", "std"])
    rows, tex_rows = [], []
    for dataset in DATASETS:
        for metric, (label, _) in MAIN_METRICS.items():
            means = stats.loc[dataset][(metric, "mean")]
            if means.isna().all():
                continue
            gens = means.reindex(GENERATORS)
            best = score(metric, gens).idxmin()
            row = {"dataset": DATA_LABELS[dataset], "metric": label}
            tex = [DATA_LABELS[dataset], label]
            for gen in GENERATORS + ["real_holdout"]:
                m, s = stats.loc[(dataset, gen), (metric, "mean")], stats.loc[(dataset, gen), (metric, "std")]
                text = "–" if pd.isna(m) else f"{m:.3f} ± {s:.3f}"
                row[LABELS[gen]] = text
                cell = "--" if pd.isna(m) else f"{m:.3f} $\\pm$ {s:.3f}"
                if gen == best:
                    cell = f"\\textbf{{{m:.3f}}} $\\pm$ {s:.3f}"
                tex.append(cell)
            row["best"] = LABELS[best]
            rows.append(row)
            tex_rows.append(" & ".join(tex) + r" \\")
    table = pd.DataFrame(rows)
    table.to_csv(TABLE_DIR / "main_results.csv", index=False)
    header = ("\\begin{tabular}{llccccc}\n\\toprule\nDataset & Metric & Gaussian Copula & CTGAN & TVAE "
              "& TabDDPM & Real holdout \\\\\n\\midrule\n")
    with open(TABLE_DIR / "main_results.tex", "w", encoding="utf-8") as f:
        f.write(header + "\n".join(tex_rows) + "\n\\bottomrule\n\\end{tabular}\n")
    return table


def paired_wins(runs):
    """Best vs runner-up per dataset and metric: in how many of the paired seeds does the best one win?"""
    rows = []
    gen_runs = runs[runs["generator"].isin(GENERATORS)]
    for dataset in DATASETS:
        d = gen_runs[gen_runs["dataset"] == dataset]
        for metric in [m for g in GROUPS.values() for m in g]:
            if metric not in d or d[metric].isna().all():
                continue
            table = d.pivot(index="seed", columns="generator", values=metric)
            order = score(metric, table.mean()).sort_values().index
            best, second = order[0], order[1]
            wins = sum(better(metric, a, b) for a, b in zip(table[best], table[second]))
            rows.append({"dataset": dataset, "metric": metric, "best": LABELS[best],
                         "second": LABELS[second], "best_mean": round(table[best].mean(), 4),
                         "second_mean": round(table[second].mean(), 4),
                         "seeds_won": f"{wins}/{len(table)}",
                         "clear_winner": wins == len(table)})
    table = pd.DataFrame(rows)
    table.to_csv(TABLE_DIR / "paired_wins.csv", index=False)
    return table


def mean_ranks(runs):
    """Rank the 4 generators per dataset, seed and metric (1 = best), then average per metric group.

    Ranks are computed here and not taken from ranking.py, because for the privacy
    metrics the fair target is 0.5 (no memorisation): a value far below 0.5 is not
    "more private", so the score is the distance from 0.5. Raw DCR is left out: it
    mostly measures fidelity (realistic rows are close to real rows anyway).
    """
    gen_runs = runs[runs["generator"].isin(GENERATORS)]
    rows = []
    for group, metrics in GROUPS.items():
        for metric in metrics:
            if metric not in gen_runs:
                continue
            for (dataset, seed), g in gen_runs.groupby(["dataset", "seed"]):
                if g[metric].isna().all():
                    continue
                ranks = score(metric, g[metric]).rank(method="average")
                for gen, r in zip(g["generator"], ranks):
                    rows.append({"dataset": dataset, "group": group, "generator": gen, "rank": r})
    table = pd.DataFrame(rows).groupby(["dataset", "group", "generator"])["rank"].mean().unstack("generator")
    table = table[GENERATORS].round(2)
    table.to_csv(TABLE_DIR / "mean_ranks.csv")
    return table


def side_tables(runs):
    cal = runs[runs["dataset"] == "california"]
    lin = cal.groupby("generator")[["tstr_linear_r2", "trtr_linear_r2"]].agg(["median", "min"]).round(3)
    lin.to_csv(TABLE_DIR / "linear_r2_median.csv")
    times = []
    for name in ["runs.csv", "runs_tabddpm.csv"]:
        path = ROOT / "results" / name
        if path.exists():
            times.append(pd.read_csv(path))
    if times:
        t = pd.concat(times).drop_duplicates(["dataset", "generator", "seed"], keep="last")
        t = (t.groupby(["dataset", "generator"])["fit_seconds"].mean() / 60).round(1).unstack()
        t.to_csv(TABLE_DIR / "training_time.csv")


# ---------------------------------------------------------------- figures
def grouped_bars(ax, runs, metric, datasets, ideal=None):
    stats = runs.groupby(["dataset", "generator"])[metric].agg(["mean", "std"])
    width = 0.8 / len(GENERATORS)
    x = np.arange(len(datasets))
    for i, gen in enumerate(GENERATORS):
        means = [stats.loc[(d, gen), "mean"] if (d, gen) in stats.index else np.nan for d in datasets]
        stds = [stats.loc[(d, gen), "std"] if (d, gen) in stats.index else np.nan for d in datasets]
        ax.bar(x + (i - 1.5) * width, means, width * 0.92, yerr=stds, color=COLORS[gen],
               label=LABELS[gen], capsize=2, error_kw={"elinewidth": 0.8, "ecolor": "#444444"})
    ref = [stats.loc[(d, "real_holdout"), "mean"] if (d, "real_holdout") in stats.index else np.nan
           for d in datasets]
    if not np.all(np.isnan(ref)):
        ax.scatter(x, ref, marker="_", s=900, color="#222222", linewidths=1.6, zorder=5, label="Real holdout")
    if ideal is not None:
        ax.axhline(ideal, color="#888888", linestyle="--", linewidth=1)
    ax.set_xticks(x, [DATA_LABELS[d] for d in datasets])
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
    ax.set_axisbelow(True)


def figure(runs, panels, path, title, ncols=3):
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.2 * nrows), squeeze=False)
    for ax, (metric, label, datasets, ideal) in zip(axes.flat, panels):
        grouped_bars(ax, runs, metric, datasets, ideal)
        ax.set_title(label, fontsize=10)
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    handles, labels = {}, []
    for ax in axes.flat[:len(panels)]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    handles, labels = list(handles.values()), list(handles)
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def rank_heatmap(table, path):
    groups = ["fidelity", "utility", "privacy"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), sharey=True)
    for ax, dataset in zip(axes, DATASETS):
        m = table.loc[dataset].reindex(groups)
        ax.imshow(m.to_numpy(dtype=float), cmap="Blues_r", vmin=1, vmax=4)
        ax.set_xticks(range(len(GENERATORS)), [LABELS[g] for g in GENERATORS], rotation=30, ha="right")
        ax.set_yticks(range(len(groups)), [g.capitalize() for g in groups])
        for i in range(len(groups)):
            for j in range(len(GENERATORS)):
                v = m.iat[i, j]
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=9,
                        color="white" if v < 2 else "black")
        ax.set_title(DATA_LABELS[dataset], fontsize=10)
    fig.suptitle("Mean rank per metric group (1 = best, averaged over metrics and 5 seeds)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def seed_stability(tau_seeds, path):
    t = tau_seeds.groupby(["metric", "dataset"])["tau"].mean().unstack().reindex(columns=DATASETS)
    t = t.loc[t.mean(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(t) + 1.5))
    y = np.arange(len(t))
    h = 0.26
    shades = {"adult": "#257de0", "credit": "#f47230", "california": "#00b894"}
    for i, d in enumerate(DATASETS):
        ax.barh(y + (i - 1) * h, t[d], h * 0.92, color=shades[d], label=DATA_LABELS[d])
    ax.set_yticks(y, t.index, fontsize=8)
    ax.axvline(0, color="#888888", linewidth=0.8)
    ax.set_xlabel("Mean Kendall's tau between the rankings of two seeds (1 = same order every seed)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("How stable is each metric's ranking of the 4 generators across seeds?", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    runs = pd.read_csv(METRICS_DIR / "all_runs.csv")
    tau_seeds = pd.read_csv(METRICS_DIR / "ranking" / "tau_seeds.csv")

    main_table(runs)
    wins = paired_wins(runs)
    ranks_table = mean_ranks(runs)
    side_tables(runs)

    cls, alld = ["adult", "credit"], DATASETS
    figure(runs, [("ks_mean", "KS statistic, mean over columns (lower = better)", alld, None),
                  ("wasserstein_mean", "Wasserstein, standardised (lower = better)", alld, None),
                  ("corr_diff", "Spearman correlation difference (lower = better)", alld, None),
                  ("detection_auc", "Detection AUC (0.5 = indistinguishable)", alld, 0.5),
                  ("alpha_precision", "α-precision (higher = more realistic rows)", alld, None),
                  ("beta_recall", "β-recall (higher = more diversity)", alld, None)],
           FIG_DIR / "fidelity.png", "Fidelity: how similar is the synthetic data to the real data?")
    figure(runs, [("tstr_rf_auc", "TSTR AUC, random forest", cls, None),
                  ("tstr_rf_f1", "TSTR F1, random forest", cls, None),
                  ("tstr_rf_r2", "TSTR R², random forest", ["california"], None)],
           FIG_DIR / "utility.png", "Utility: train on synthetic, test on real (higher = better; black line = real holdout)")
    figure(runs, [("dcr_closer_to_train_share", "Share of synthetic rows closer to train than holdout", alld, 0.5),
                  ("mia_auc", "Membership inference AUC", alld, 0.5),
                  ("dcr_train_median", "Median distance to closest train row", alld, None)],
           FIG_DIR / "privacy.png", "Privacy: dashed line 0.5 = no sign of memorisation")
    figure(runs, [("zero_share_diff", "Share of zeros, difference to real (lower = better)", cls, None),
                  ("cap_share_diff", "Share at the cap, difference to real (lower = better)", ["adult", "california"], None),
                  ("inconsistent_share", "education vs education-num mismatch (Adult)", ["adult"], None)],
           FIG_DIR / "validity.png", "Validity checks: does the synthetic data follow the real data's rules?")
    rank_heatmap(ranks_table, FIG_DIR / "mean_ranks.png")
    seed_stability(tau_seeds, FIG_DIR / "seed_stability.png")

    print(wins.to_string(index=False))
    print(f"\nTables in {TABLE_DIR.relative_to(ROOT)}, figures in {FIG_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
