# M3 results and initial analysis

All numbers are my own experiments: 4 generators x 3 datasets x 5 seeds = 60 runs, mean ± std over the 5 seeds.
Tables are in `results/metrics/tables/`, figures in `figures/m3/`. Re-create them with
`python scripts/summarize_results.py` after `evaluate.py` and `ranking.py`.

## How I kept the comparison fair

- **Same input for every generator:** the same 70/10/20 splits and seeds, the same number of synthetic rows (equal to the train size), and the same evaluation subsamples.
- **No tuning for anyone:** each generator uses its library defaults (CTGAN/TVAE 300 epochs, TabDDPM 1000 iterations). No model got extra tuning.
- **Same post-processing:** the SDV models keep values inside the training range by default. I gave TabDDPM the same rule (clipping, see the main README), so no model gets an advantage from cleaner output.
- **Seeds, not single runs:** I only call a generator "clearly better" when it beats the runner-up in all 5 paired seeds (`paired_wins.csv`).
- **A reference point:** `real_holdout` scores real data the generator never saw. It shows what a perfect generator would get, and it is never ranked.
- **What is not comparable:** training times. TabDDPM ran on a Colab GPU and the others on my laptop CPU (`training_time.csv`).

## Main findings

**1. TabDDPM is the best generator overall.** It has the best fidelity on Adult and Housing in all 5 seeds for almost every metric. For example, KS on Adult is 0.015 vs 0.141 for the runner-up TVAE, which is close to the real holdout's 0.009. It is also the only generator that a classifier cannot easily tell apart from real data: detection AUC is 0.57 to 0.84, while the others score 0.88 to 1.00. Its utility gap (TSTR vs TRTR, in AUC or R²) is the smallest in 5/5 seeds on all three datasets. On Housing, TSTR R² is 0.77 vs 0.66 for TVAE (0.80 when training on the real train set).

![Fidelity](../figures/m3/fidelity.png)
![Utility](../figures/m3/utility.png)

**2. Gaussian Copula is the weakest, but some metrics hide this.** It has the best TVD (0.004 on Adult) and the best Spearman correlation difference on Adult. This happens because it copies each column's category frequencies and linear correlations exactly. However, it misses everything else:
- β-recall on Adult is only 0.12, so it covers few real patterns.
- On Adult, its share of zeros in capital-gain and capital-loss is off by 0.69.
- 89% of rows mix up education and education-num.
- A model trained on its data almost never predicts the minority class (TSTR F1 0.04 vs 0.66 for real data).

A report that used only TVD would rank it first.

**3. CTGAN and TVAE are close.** TVAE is slightly better on most fidelity metrics and has the best β-recall (diversity) on Adult and Housing. CTGAN was the slowest model (about 87 min per Adult run on my CPU, vs 33 min for TVAE).

**4. Credit is the hardest dataset.** Here TabDDPM wins less clearly: KS and α-precision 4/5 seeds, and TVAE has a better F1 gap in 3/5 seeds. TabDDPM also has the worst Wasserstein distance (1.28, vs about 0.10 for CTGAN and TVAE). The per-column scores show why: the payment and bill amounts have long tails, and TabDDPM produces too many extreme values. KS, which looks at shape, barely notices this; Wasserstein, which looks at size, punishes it. Rankings are also less stable across seeds on Credit (mean Kendall's tau 0.65, vs 0.76 on Adult and Housing).

**5. No generator memorises its training data.**
- There are no exact copies.
- The share of synthetic rows closer to train than to holdout is 0.45 to 0.53.
- The membership inference AUC is 0.50 to 0.51.

All of these are at the "no leak" value of 0.5. The privacy rankings change from seed to seed (tau about 0.1), so the differences between generators are noise. The raw distance to the closest train row (DCR) is lowest for TVAE and TabDDPM. That reflects realism, not leakage: their rows are just as close to holdout rows they never saw. So raw DCR on its own would wrongly flag the best generators as the least private.

![Privacy](../figures/m3/privacy.png)

**6. Validity.** No generator produced unseen categories or out-of-range values. TabDDPM best reproduces the share of zeros, the spike at the Housing price cap, and the education consistency.

![Validity](../figures/m3/validity.png)

## Do the metrics agree? (towards the research gap)

`figures/m3/metric_agreement_tau.png`, `figures/m3/seed_stability.png`

- Several fidelity metrics rank the generators in a similar order: KS vs detection AUC tau = 0.84, KS vs α-precision 0.87, and KS vs utility gap (AUC) 0.80.
- TVD disagrees with almost every other metric (tau -0.53 to 0.33), because of the Gaussian Copula effect in finding 2.
- The privacy metrics are unrelated to the fidelity metrics, or negatively related (DCR vs detection AUC -0.62). This shows the fidelity/privacy trade-off.
- Some rankings change from dataset to dataset: Wasserstein has a tau of only 0.11 between datasets.
- Some rankings change from seed to seed: pMSE and α-precision on Credit have a tau of 0.33 to 0.40.

So which generator "wins" depends on the metric, the dataset and the seed. This matches the problem I found in the literature (P11). It is the starting point for my DS Lab II proposal: which metrics can be trusted, and how many seeds a fair ranking needs.

![Mean ranks](../figures/m3/mean_ranks.png)

## Limitations

- I used library defaults without tuning, so a tuned CTGAN or TVAE might close part of the gap.
- 5 seeds is enough to see clear wins, but too few for formal significance tests.
- The real holdout is smaller than the synthetic tables (for example 4,885 vs 34,188 rows on Adult). For metrics that depend on sample size it is not a strict upper bound. This is why Gaussian Copula's TVD and TVAE's β-recall can beat it.
- The linear-model R² on Housing is unstable: some seeds are far below 0 (for example -35 for TVAE), because the linear model extrapolates on outliers. I report the random forest and the median (`linear_r2_median.csv`) instead of the mean.
- The privacy attack is a simple distance-based one. Stronger attacks might find leaks this one misses.
- Training times are not comparable between generators because they ran on different hardware.
