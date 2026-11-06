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

`results/runs.csv` records the training time and settings of every run.

## Project status

- [x] M1: Literature review, dataset selection & project setup (due 20 Oct 2026)
- [ ] M2: Baselines & methodology (due 15 Nov 2026)
- [ ] M3: Implementation & experiments (due 10 Jan 2027)
- [ ] Final submission (due 20 Jan 2027)
