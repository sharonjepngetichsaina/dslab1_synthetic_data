# Evaluation of Synthetic Tabular Data

Data Science Lab I project

## Project overview

Synthetic data generators create artificial tables that aim to preserve the characteristics of real data. This project investigates how the quality of synthetic tabular data can be evaluated, comparing several generation methods across three dimensions:

- **Fidelity**: how closely the synthetic data resembles the real data (feature distributions, relationships between variables)
- **Utility**: how useful the synthetic data is for downstream machine learning, e.g. Train-on-Synthetic, Test-on-Real (TSTR)
- **Privacy**: how much information about the original records may be exposed

Generators: Gaussian Copula, CTGAN, TVAE (SDV) and TabDDPM (Synthcity).
Datasets: Adult, Default of Credit Card Clients, California Housing.

## Repository structure

```
├── configs/       # m2.yaml (seed 0), m3.yaml (seeds 0-4, all experiments), quick_test.yaml
├── data/          # raw/ and splits/ are created by the scripts (not committed)
├── notebooks/     # Exploratory data analysis
├── scripts/       # make_splits.py, generate.py, sanity_check.py, evaluate.py, ranking.py, summarize_results.py
├── src/
│   ├── data/          # loading, preprocessing, 70/10/20 split
│   ├── generators/    # Gaussian Copula, CTGAN, TVAE (SDV) and TabDDPM (Synthcity)
│   └── evaluation/    # fidelity, utility, privacy and validity metrics
├── results/       # run logs and metric tables (synthetic tables are not committed)
├── figures/       # EDA plots and M3 result plots
├── requirements.txt           # main environment
├── requirements-tabddpm.txt   # separate environment for TabDDPM
└── README.md
```

## Setup

I use two Python 3.11 environments, because Synthcity (TabDDPM) needs older
versions of torch, numpy and scipy than SDV.

```bash
git clone https://github.com/sharonjepngetichsaina/dslab1_synthetic_data.git
cd dslab1_synthetic_data

conda create -n dslab python=3.11 -y
conda activate dslab
pip install -r requirements.txt

conda create -n dslab-tabddpm python=3.11 -y
conda activate dslab-tabddpm
pip install -r requirements-tabddpm.txt
```

## Reproducing the M3 experiments

All M3 settings are in `configs/m3.yaml`: 3 datasets x 4 generators x 5 seeds = 60 runs.
Run the commands from the repository root.

```bash
# 1. download, preprocess and split the data (70/10/20, seeds 0-4)
conda activate dslab
python scripts/make_splits.py --config configs/m3.yaml

# 2. train the generators and sample the synthetic tables
python scripts/generate.py --config configs/m3.yaml --generators gaussian_copula ctgan tvae

conda activate dslab-tabddpm
python scripts/generate.py --config configs/m3.yaml --generators tabddpm

# 3. evaluate every run, then compare the generator rankings
conda activate dslab
python scripts/evaluate.py --config configs/m3.yaml
python scripts/ranking.py --config configs/m3.yaml
python scripts/summarize_results.py      # result tables and figures
```

`generate.py` and `evaluate.py` skip runs that are already done, so they can be
stopped and started again. `--datasets adult` limits a run to one dataset.

### Hardware

I ran Gaussian Copula, CTGAN and TVAE on my laptop CPU (CTGAN took about 73 min per
Adult seed). TabDDPM ran on a Google Colab T4 GPU (about 16 min per Adult seed,
10 min for Credit, 4 min for Housing), in a Python 3.11 environment made from
`requirements-tabddpm.txt`. Its run log is `results/runs_tabddpm.csv`; the other
runs are logged in `results/runs.csv`.

### Change to TabDDPM sampling

With Synthcity's defaults (`strict=True`, `sampling_patience=500`) sampling kept
re-drawing rows and did not finish on my laptop. In `src/generators/tabddpm.py`
I use `strict=False` and `sampling_patience=1`, and clip numerical values to the
training range, as the SDV models do.

## Evaluation

| Group | Metrics | Code |
|---|---|---|
| Fidelity | KS, Wasserstein, TVD, Spearman correlation and Cramér's V matrix differences, detection AUC, pMSE, α-precision, β-recall | `src/evaluation/fidelity.py` |
| Utility | TSTR vs TRTR with a random forest and a linear model: F1 and AUC (Adult, Credit), R² and RMSE (Housing) | `src/evaluation/utility.py` |
| Privacy | DCR to train vs holdout, share of rows closer to train, exact copies, NNDR, distance-based membership inference AUC | `src/evaluation/privacy.py` |
| Validity | unseen categories, out-of-range values, missing cells, share of zeros, share at the cap, education vs education-num | `src/evaluation/checks.py` |
| Ranking stability | Kendall's tau between metrics, seeds and datasets | `scripts/ranking.py` |

The row `real_holdout` scores the real holdout split as if it were synthetic data.
It shows what a perfect generator would get.

## Results files

| File | Content |
|---|---|
| `results/runs.csv`, `results/runs_tabddpm.csv` | training time and settings of every run |
| `results/metrics/all_runs.csv` | all scores, one row per run (60 runs + 15 `real_holdout` rows) |
| `results/metrics/summary.csv` | mean and standard deviation over the 5 seeds |
| `results/metrics/runs/` | scores and per-column scores of each run |
| `results/metrics/ranking/` | generator ranks and Kendall's tau tables |
| `results/metrics/tables/` | main results table (mean ± std, also as LaTeX), paired seed-by-seed wins, mean ranks, training times |
| `results/README.md` | initial analysis of the M3 results |
| `figures/m3/` | fidelity, utility, privacy and validity bar charts, mean ranks, seed stability, metric agreement heatmaps |

The synthetic tables (`results/synthetic/`) and the splits (`data/splits/`) are not
committed because they are large. The commands above recreate them.

## Project status

- [x] M1: Literature review, dataset selection & project setup
- [x] M2: Baselines & methodology
- [x] M3: Implementation & experiments (all 60 runs evaluated)
- [ ] Final submission: report and DS Lab II proposal
