# Evaluation of Synthetic Tabular Data

Data Science Lab I project

## Project overview

Synthetic data generators create artificial tables that aim to preserve the characteristics of real data. This project investigates how the quality of synthetic tabular data can be evaluated, comparing several generation methods across three dimensions:

- **Fidelity**: how closely the synthetic data resembles the real data (feature distributions, relationships between variables)
- **Utility**: how useful the synthetic data is for downstream machine learning, e.g. Train-on-Synthetic, Test-on-Real (TSTR)
- **Privacy**: how much information about the original records may be exposed

## Repository structure

```
├── configs/       # Experiment settings (datasets, seeds, generators, training budget)
├── data/          # raw/ and splits/ are created by the scripts (not committed)
├── notebooks/     # Exploratory data analysis
├── scripts/       # make_splits.py, generate.py, sanity_check.py
├── src/
│   ├── data/          # loading, preprocessing, 70/10/20 split
│   ├── generators/    # Gaussian Copula, CTGAN, TVAE (SDV) and TabDDPM (Synthcity)
│   └── evaluation/    # metrics (M2: quick sanity check)
├── results/       # runs.csv, metric tables (synthetic tables are not committed)
├── figures/       # Plots used in the report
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

## Reproducing the results

All settings are in `configs/m2.yaml`. Run the commands from the repository root.

```bash
conda activate dslab
python scripts/make_splits.py --config configs/m2.yaml          # download, preprocess, split
python scripts/generate.py --config configs/m2.yaml --generators gaussian_copula ctgan tvae

conda activate dslab-tabddpm
python scripts/generate.py --config configs/m2.yaml --generators tabddpm

conda activate dslab
python scripts/sanity_check.py --config configs/m2.yaml         # writes results/m2_sanity.csv
```

### M3: all 60 runs and the full evaluation

`configs/m3.yaml` has the same settings as M2 with seeds 0 to 4.

```bash
conda activate dslab
python scripts/make_splits.py --config configs/m3.yaml
python scripts/generate.py --config configs/m3.yaml --generators gaussian_copula ctgan tvae

conda activate dslab-tabddpm
python scripts/generate.py --config configs/m3.yaml --generators tabddpm

conda activate dslab
python scripts/evaluate.py --config configs/m3.yaml
```

`evaluate.py` scores every synthetic table against the real train split and writes
`results/metrics/all_runs.csv` (one row per run) and `results/metrics/summary.csv`
(mean and standard deviation over the seeds). Runs that are already scored are skipped,
so it can be run again whenever new tables are ready.

| Group | Metrics | Code |
|---|---|---|
| Fidelity | KS, Wasserstein, TVD, Spearman correlation and Cramér's V matrix differences, detection AUC, pMSE, α-precision, β-recall | `src/evaluation/fidelity.py` |
| Utility | TSTR vs TRTR with a random forest and a linear model: F1 and AUC (Adult, Credit), R² and RMSE (Housing) | `src/evaluation/utility.py` |
| Validity | unseen categories, out-of-range values, missing cells, share of zeros, share at the cap, education vs education-num | `src/evaluation/checks.py` |

The row `real_holdout` scores the real holdout split as if it were synthetic data. It shows
what a perfect generator would get.

`results/runs.csv` records the training time and settings of every run.

## Project status

- [x] M1: Literature review, dataset selection & project setup (due 20 Oct 2026)
- [ ] M2: Baselines & methodology (due 15 Nov 2026)
- [ ] M3: Implementation & experiments (due 10 Jan 2027)
- [ ] Final submission (due 20 Jan 2027)
