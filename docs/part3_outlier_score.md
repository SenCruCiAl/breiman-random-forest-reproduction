# Part 3: MAD Normalisation of Proximity Outlier Scores, a Multi-Dataset Study

This is the third stage of the Breiman Random Forest reproduction.

- **Part 1** ([`part1_reproduction.md`](part1_reproduction.md), [`part1_report.md`](part1_report.md)) found that
  per-class median/MAD normalisation of the proximity outlier score breaks on
  the Wisconsin Breast Cancer data: the benign MAD was 78× smaller than the
  malignant MAD, so a fixed cutoff of 3 flagged 28% of rows and a global
  top-5% cutoff flagged only benign rows.
- **Part 2** ([`part2_gini_vs_entropy.md`](part2_gini_vs_entropy.md)) showed that switching Gini to
  entropy does not change forest accuracy, so any criterion effect on
  outlier scores would be an effect on proximities, not on classifier
  strength.

Part 3 asks:

> Is the MAD problem specific to one near-separable dataset? Is it caused by
> duplicate records or by genuine class compactness? Which normalisation
> rule actually finds anomalous records? And does the split criterion change
> the proximities?

The Part 1 and Part 2 code and results are unchanged. Part 3 reuses them
through imports only (`proximity.py` for scores, `split_criteria.py` for
Gini/entropy forests).

**Extended study.** `extended_study.py` and `extended_analysis.py` carry all
three parts to ten datasets and remove several limitations listed below (more
error rates, boundary errors, forest sizes, out-of-bag proximities, 20 seeds per
MAD ratio). Results are in [`results/extended_study.txt`](../results/extended_study.txt).

**Later finding.** The raw score used below includes each record's proximity to
itself. The extended study shows that this term, not the choice of normalisation,
causes most of the poor recall: without it, per-class MAD finds 0.67 of the
flipped labels instead of 0.52 and beats the percentile rule. Read the rule
comparisons below as results for the score *with* the self term.

## Design

| Item | Choice |
|---|---|
| Datasets | WBC (Original), WDBC, Glass (6 classes, noisy), Wine (3 classes), Iris (3 classes). WBC is also run *with* duplicates, as in Parts 1–2. |
| De-duplication | Exact duplicate (features, label) rows dropped, first kept. No dataset has feature-duplicates with conflicting labels (asserted). |
| Known anomalies | Each trial flips a random 5% of labels to a uniformly random other class. |
| Forests per trial | 100 trees, `m = ⌊√p⌋`, fully grown: Gini (seed t), entropy (seed t) and Gini (seed t + 10000) as a run-to-run baseline. |
| Score | Part 1 raw score, `class size / Σ prox²` over same-class rows, on training proximities, using the (flipped) labels an analyst would see. |
| Rules compared | global MAD, per-class MAD (Part 1), per-class percentile rank, and two robust alternatives: per-class MAD on log(score) and per-class IQR. |
| Metric | Each rule flags exactly k = number flipped; recall@k (= precision@k). Also AUROC and the flag rate / recall of the Part 1 fixed cutoff `> 3`. |
| Trials | 20 per dataset, paired: every rule and forest sees the same flipped labels. Rules are compared by Wilcoxon signed-rank test within each dataset, Holm-adjusted over all 24 tests. |

Global MAD is an affine transform of the raw score, so its ranking equals
the unnormalised raw-score ranking.

## Results

All numbers are in [`results/mad_study.txt`](../results/mad_study.txt);
per-trial values in
[`results/mad_study_per_trial.csv`](../results/mad_study_per_trial.csv).

### 1. Duplication vs. class similarity (clean labels)

| Dataset | Rows (after dedup) | Per-class MAD of raw score | max / min MAD |
|---|---|---|---|
| WBC, with duplicates | 683 | benign 0.040, malignant 5.02 | **126×** |
| WBC, de-duplicated | 449 | benign 0.397, malignant 3.69 | **9.3×** |
| WDBC | 569 | 0.25, 0.50 | 2.0× |
| Glass | 213 | 0.12 … 14.6 | 122× |
| Wine | 178 | 0.11, 0.81, 0.44 | 7.6× |
| Iris | 149 | setosa **0.000**, 0.18, 0.09 | ∞ |

- 231 of the 444 benign WBC rows (52%) are exact duplicates; only 3 of 239
  malignant rows are. Removing them shrinks the MAD gap from 126× to 9.3×.
  De-duplication also shrinks the data, though. A size-matched control in
  `extended_study.py` (random subsets of the same class sizes, duplicates kept)
  still reduces the gap, so **duplicates explain only about half of the
  reduction** (20-seed medians: 86× → 29× size-matched → 8.5× de-duplicated).
  The gap that remains is consistent with benign cases being more alike. (Part 1's 78× was measured on
  its 546-row training split, so it differs from the 126× here.)
- The problem is **not specific to WBC.** Glass has a 122× gap after
  its single duplicate is removed, and Iris setosa has MAD = 0: setosa is separated from the
  other classes by a single split, so most setosa rows end up in one shared
  leaf and get identical scores. Per-class MAD is then undefined, and Part
  1's code falls back to an unscaled score.

### 2. Which rule recovers flipped records?

Recall@k, Gini forest, mean of 20 trials (SE in brackets):

| Dataset | global MAD | per-class MAD | per-class percentile | per-class log-MAD | per-class IQR |
|---|---|---|---|---|---|
| WBC, with dups | 0.50 (0.01) | 0.45 (0.02) | **0.62** (0.01) | 0.44 (0.03) | 0.46 (0.02) |
| WBC | **0.77** (0.01) | 0.62 (0.02) | 0.74 (0.02) | 0.60 (0.03) | 0.64 (0.02) |
| WDBC | 0.74 (0.01) | **0.77** (0.02) | 0.66 (0.02) | 0.64 (0.04) | 0.67 (0.03) |
| Glass | 0.20 (0.03) | 0.26 (0.02) | **0.48** (0.03) | 0.23 (0.02) | 0.32 (0.03) |
| Wine | 0.92 (0.02) | 0.94 (0.01) | 0.86 (0.01) | 0.87 (0.03) | **0.95** (0.02) |
| Iris | **0.81** (0.03) | 0.66 (0.04) | 0.71 (0.03) | 0.46 (0.05) | 0.69 (0.03) |

![Recall@k by rule and dataset](../figures/mad_recall.png)

Difference from per-class MAD (Holm-adjusted p; bold = p < 0.05):

| Dataset | global MAD | per-class percentile | per-class log-MAD | per-class IQR |
|---|---|---|---|---|
| WBC, with dups | +0.047 (0.73) | **+0.166 (0.004)** | −0.012 (1) | +0.015 (1) |
| WBC | **+0.148 (0.004)** | **+0.123 (0.008)** | −0.014 (1) | +0.023 (1) |
| WDBC | −0.030 (0.88) | **−0.114 (0.015)** | **−0.130 (0.009)** | **−0.107 (0.015)** |
| Glass | −0.059 (1) | **+0.218 (0.004)** | −0.027 (1) | +0.064 (0.16) |
| Wine | −0.028 (0.96) | **−0.089 (0.008)** | −0.078 (0.14) | +0.006 (1) |
| Iris | +0.150 (0.053) | +0.057 (1) | **−0.200 (0.0496)** | +0.029 (1) |

With per-class MAD, the fixed `> 3` cutoff flags **11–25% of records** when
only 5% were flipped. It catches nearly all flips on four datasets, but on
Glass it finds only half of them.

### 3. Does the split criterion change proximities?

| | Gini vs entropy (same seed) | Gini vs Gini (new seed) | Wilcoxon p (n = 100) |
|---|---|---|---|
| Spearman ρ of raw scores | 0.968 | 0.979 | 5 × 10⁻¹¹ |
| Jaccard overlap of top-k flags | 0.822 | 0.855 | 0.049 |
| \|Δ recall@k\|, per-class MAD | 0.057 | 0.036 | 0.009 |

The direction is not consistent: entropy changes recall by +0.006 on average
(p = 0.55), so neither criterion is better at finding flipped records.

## Findings

1. **The Part 1 MAD problem is not specific to WBC.** The gap is also large on
   Glass (122×), and on Iris one class has a MAD of exactly 0. It is small on
   WDBC (2×).
2. **On WBC, duplicates explain about half of the reduction in the gap.**
   Removing them cuts it from 126× to 9.3×, but a size-matched control shows
   that part of this comes from the smaller dataset. It does not fix the fixed cutoff: with flipped
   labels, `> 3` flags 20.4% of records both with and without duplicates.
3. **No rule is best everywhere.** Against per-class MAD, the percentile rule
   is significantly better on WBC (both versions) and Glass, and significantly
   worse on WDBC and Wine. Global MAD is significantly better only on
   de-duplicated WBC, and its AUROC collapses on Glass (0.68, against
   0.88–0.92 for the per-class rules).
4. **The robust alternatives don't fix the problem.** Neither log-MAD nor IQR
   is significantly better than per-class MAD on any dataset, and both are
   significantly worse on WDBC. Log-MAD is also worse on Iris, at the edge of
   significance (p = 0.0496).
5. **The criterion changes proximities slightly, but not usefully.** Gini and
   entropy scores differ a little more than two Gini forests do, with no
   consistent gain in recall.

## Limitations

- Labels are flipped uniformly at random. Real label noise concentrates near
  class boundaries and would be harder to find.
- Proximities are on training data including in-bag rows, as in Part 1. No
  OOB-only proximities were tried.
- One flip rate (5%) and one forest size (100 trees).
- Trials within a dataset reuse the same records, so the p-values describe
  these datasets, not datasets in general. The criterion tests also pool
  trials across datasets. Five datasets are too few to say which dataset
  properties decide the best rule.
- The MAD ratios in Result 1 come from one forest seed per dataset.
- The criterion comparison uses only the per-class MAD rule for |Δ recall|.

## Reproduce

```bash
pip install -r requirements.txt
python extended_study.py && python extended_analysis.py && python ieee_figures.py   # ten datasets, ~60 min with 5 workers, about 1 GB
python mad_study.py   # ~11 min with 4 workers, about 1 GB of memory; writes results/mad_study.* and figures/mad_recall.png
```

Glass is fetched from the UCI repository via `ucimlrepo` (id = 42); WDBC,
Wine and Iris ship with scikit-learn.

## References

- Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
- Breiman, L. (2002). *Manual on Setting Up, Using, and Understanding Random
  Forests V3.1*. Statistics Department, University of California, Berkeley.
- Fisher, R. A. (1936). Iris [Dataset]. UCI Machine Learning Repository.
  https://doi.org/10.24432/C56C76
- Aeberhard, S., & Forina, M. (1992). Wine [Dataset]. UCI Machine Learning
  Repository. https://doi.org/10.24432/C5PC7J
- German, B. (1987). Glass Identification [Dataset]. UCI Machine Learning
  Repository. https://doi.org/10.24432/C5WW2P
- Wolberg, W. (1990). Breast Cancer Wisconsin (Original) [Dataset]. UCI
  Machine Learning Repository. https://doi.org/10.24432/C5HP4Z
- Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). Breast
  Cancer Wisconsin (Diagnostic) [Dataset]. UCI Machine Learning Repository.
  https://doi.org/10.24432/C5DW2B
