# Pilot: Does Out-of-Bag Proximity Fix the Outlier Measure?

> **Pilot on one dataset (WBC).** [Part 3](README3.md) repeats its main checks on eight. OOB proximity being
> worse at finding label errors generalises. The OOB gain fading with forest size, and about 30% of rows
> scoring above 3, do not.

**Short answer: no.** The apparent gain from out-of-bag (OOB) proximity mostly disappears in larger
forests, and OOB proximity is *worse* at finding planted label errors. Duplicate benign rows are a
larger cause of the problem it was meant to fix.

Part 1 ([`README.md`](README.md), [`REPORT.md`](REPORT.md) §7) found that the proximity-based outlier
score flags 28% of rows at a threshold of 3, because the benign class's median absolute deviation (MAD)
is 78 times smaller than the malignant one. REPORT §7.4 tried proximities from OOB pairs only and saw
the gap halve. That was one split, one seed and 100 trees, with no test of whether the flags mean
anything. This study fills those holes.

## Definitions

- **Standard proximity:** the share of all trees in which two rows land in the same leaf.
- **OOB proximity:** the same share, over only the trees for which *both* rows were out-of-bag
  (Hastie, Tibshirani & Friedman, §15.3.3). About 0.368² ≈ 13.5% of trees count for any pair.
- **Outlier score:** class size / Σ proximity² over same-class rows, then (score − median) / MAD within
  each class.
- **MAD ratio:** malignant MAD / benign MAD. At 1, the two classes' scores would share a scale.
- **AUC:** the chance that a true target outranks a non-target; 0.5 is guessing.

## Hypotheses and verdicts

H1–H5 and the code for experiments A–D were committed in
[`86f1db3`](https://github.com/SenCruCiAl/breiman-random-forest-reproduction/commit/86f1db3)
before those experiments were run. The seed-42 pilot was already known, so H1 is a replication test.

| | Hypothesis | Verdict |
|---|---|---|
| H1 | OOB lowers the MAD ratio across splits and forest sizes, but over 10% of rows still score > 3 | **Partly held.** The flag rate stays near 30%. The MAD gain fades from 44% at 100 trees to 7% at 1000 |
| H2 | OOB scores are less repeatable at 100 trees, and the gap closes by 1000 | **Partly held.** Less repeatable, but the benign gap has not closed at 1000 |
| H3 | Duplicate benign rows cause much of the MAD gap | **Held.** Distinct rows cut the ratio from 25.3 to 8.2 |
| H4 | OOB finds planted label errors better than standard, but no better than counting OOB votes | **First half refuted:** OOB was worse in all 100 paired runs. Second half held |
| H5 | On held-out rows, OOB flags errors no better than the vote margin | **Held.** 0.889 against 0.908 |

![MAD ratio by forest size, MAD ratio with and without duplicates, and AUC for planted label errors](figures/oob_proximity_study.png)

*Dots are medians (A, B) or means (C) over 50 repetitions; bars cover the central 95% of repetitions.*

## Design

All forests are Part 1's from-scratch trees (Gini, fully grown, m = 3). Both proximities are read off
the **same forest**, so each comparison is paired. A–D use 50 repetitions.

| Experiment | What varies | Setup |
|---|---|---|
| A. Forest size | 100, 250, 500, 1000 trees | Random 80% of the 683 rows; two independent forests per repetition, to measure repeatability |
| B. Duplicates | Original rows or distinct rows | 500 trees; both arms have 170 benign and 189 malignant rows |
| C. Label errors | 5% or 10% of each class flipped | 500 trees, all 683 rows. The flipped rows are known, so detection can be scored |
| D. Held-out | – | 500 trees on 80%; the other 20% are scored against their *predicted* class, never the true label |
| E. Tree count (exploratory) | 67, 500, 2000 trees | Added **after** seeing C, to test whether its surprise was noise or a bug. 20 repetitions |

**Why experiment B.** Only 449 of the 683 rows are distinct: 61.7% of benign rows have an identical
twin, against 2.5% of malignant rows. Identical rows always share a leaf, whatever the forest does.

**Baselines without proximities.** In C, the share of a row's OOB votes that disagree with its given
label. In D, the vote margin. If a proximity score can't beat these, it isn't earning its cost.

## Results

Brackets give the central 95% of repetitions. They are **not** confidence intervals: repetitions reuse
the same 683 rows, so they are not independent. For the same reason, paired win counts are reported and
no p-values.

### A. Forest size

| Trees | MAD ratio (median), standard | OOB | OOB / standard, median | Scored > 3, standard | OOB | Benign repeatability, standard | OOB |
|---|---|---|---|---|---|---|---|
| 100 | 78.3 | 41.1 | 0.56 | 30.3% | 28.4% | 0.935 | 0.745 |
| 250 | 75.5 | 55.0 | 0.68 | 32.0% | 29.5% | 0.961 | 0.827 |
| 500 | 77.7 | 61.5 | 0.79 | 31.7% | 30.5% | 0.979 | 0.877 |
| 1000 | 72.9 | 65.6 | 0.93 | 31.2% | 30.8% | 0.986 | 0.915 |

Repeatability is the Spearman correlation of benign scores between two forests grown on the same rows.
OOB was lower in 50 of 50 repetitions at every size.

- **The pilot's halving was mostly a small-forest effect.** The standard ratio barely moves with forest
  size, while the OOB ratio climbs towards it. The OOB benign MAD falls from 0.075 to 0.054 as trees
  are added, which is what averaging out noise would do: noise had been widening the benign spread.
- **The threshold of 3 fails either way.** It flags about 30% of rows under both definitions. Breiman
  and Cutler's looser guide value of 10 still flags 17–20%.
- In 4 of 50 repetitions at 100 trees, the standard benign MAD was exactly 0. The normalised score is
  then undefined, and the code falls back to raw − median. This affects those four flag rates.

### B. Duplicate rows

| Rows | MAD ratio (median), standard | OOB | Scored > 3, standard | OOB |
|---|---|---|---|---|
| With duplicates | 25.3 | 21.0 | 29.3% | 28.8% |
| Distinct only | 8.2 | 7.9 | 25.2% | 25.8% |

- **Duplicates matter far more than in-bag counting.** Distinct rows lower the ratio in 45 of 50
  repetitions (standard), with a median cut of 71%. At the same 500 trees, switching to OOB cuts it by
  21% in experiment A.
- **They are not the whole story.** An eightfold gap and a 25% flag rate remain. The scores are heavily
  right-skewed, so a fixed number of MADs is a poor cutoff even without duplicates.

### C. Planted label errors

| Score | AUC within class, 5% flipped | 10% flipped | Precision at k, 5% | 10% |
|---|---|---|---|---|
| Standard proximity | 0.975 | 0.919 | 0.50 | 0.57 |
| OOB proximity | 0.950 | 0.882 | 0.35 | 0.42 |
| **OOB votes, no proximity** | **0.991** | **0.989** | **0.83** | **0.88** |

Precision at k: of the k top-scored rows, the share that were flipped, with k the true number flipped.

- **The outlier measure does carry signal.** This is its first check against known answers here, and it
  ranks flipped rows far above chance.
- **OOB proximity is worse than standard** in 100 of 100 paired runs, by 0.026 AUC at 5% and 0.037 at 10%.
- **Counting OOB votes beats both**, and hardly degrades as errors increase. For finding label errors,
  the proximity matrix is unnecessary on this dataset.

### D. Held-out rows

| Score | AUC for held-out errors |
|---|---|
| Vote margin | 0.908 [0.808, 0.989] |
| Standard proximity | 0.890 [0.754, 0.968] |
| OOB proximity | 0.889 [0.754, 0.968] |

This is the out-of-sample check that REPORT §8 asked for. Low proximity to the predicted class does warn
of errors, but no better than the vote margin. Splits average only 3.74 errors (one had none and is
excluded), so the ranges are wide and small differences can't be resolved.

### E. Exploratory: why was OOB worse in C?

| Trees | This repo, standard | OOB | scikit-learn, standard | OOB |
|---|---|---|---|---|
| 67 | 0.978 | 0.966 | 0.981 | 0.967 |
| 500 | 0.978 | 0.954 | 0.981 | 0.957 |
| 2000 | 0.978 | 0.951 | 0.981 | 0.955 |

- **Not a shortage of trees.** Quadrupling the trees doesn't help OOB. Standard proximity with 67 trees,
  about as many as OOB uses per pair at 500, still wins.
- **Not a bug in these trees.** scikit-learn's independent forest shows the same deficit. OOB is lower in
  20 of 20 repetitions at every size, for both.
- **A possible reason, not tested:** a fully grown tree isolates an in-bag mislabelled row in a tiny leaf.
  Standard proximity counts those trees and OOB proximity discards them, so the "memorising" that OOB is
  meant to remove may be useful signal for this task.

## Conclusions

1. Don't switch to OOB proximity to repair this outlier score. It costs repeatability, loses detection
   accuracy, and its benefit fades as the forest grows.
2. Check for duplicate rows before trusting MAD-normalised scores.
3. Don't use a fixed threshold of 3 or 10 here. Part 1's per-class top-5% rule remains reasonable, as a
   chosen review rate and not a detected outlier rate.
4. To find label errors, use OOB votes. They are simpler, cheaper and more accurate.

## Limitations

- **One dataset**, small, nearly separable and full of duplicates. The findings may not transfer.
- **Planted errors are uniformly random.** Real labelling mistakes probably cluster near the class
  boundary, where every method would do worse.
- **Natural mislabels, if any, count as clean** in C, which slightly understates all methods.
- **Dropping duplicates also changes the class's make-up**: atypical benign rows become a larger share.
  Experiment B can't separate that from the pure effect of repeated rows.
- **B's "with duplicates" arm understates the full problem.** Matching the class counts keeps only 170 of
  444 benign rows, which breaks up many twins; hence 25 there against about 78 in A.
- **Other proximity definitions were not tested**, such as RF-GAP (Rhodes, Cutler & Moon, 2023).

## How the study was done

1. Reproduced the recorded `proximity.py` output exactly before changing anything.
2. Listed what the pilot left open: one seed, one split, few trees per pair, no validity check. Counting
   distinct rows turned up the duplicate confound.
3. Wrote the experiments and tests, checked that they ran without looking at the scores, then committed
   the hypotheses and code.
4. Ran A–D. H4 came out backwards, so E was added to look for a bug or a noise effect, and is labelled
   exploratory. The summary's handling of infinite MAD ratios was also fixed at this point; the
   A–D data were not changed.
5. Re-ran one repetition each of A–D from its seed; all matched the saved files.
6. Corrected the Part 1 text that this study weakens (REPORT §7.4, README and the project page).

**Tests** (`tests/test_forest.py`) check that the study's faster proximity code equals Part 1's
`compute_proximity_matrix` for both definitions, that its votes equal `tree.predict`, the AUC function,
and the bundled dataset's published counts.

## Files and reproduction

| File | Contents |
|---|---|
| [`data/`](data/README.md) | The dataset, with source, licence, checksum and column descriptions |
| [`oob_proximity_study.py`](oob_proximity_study.py) | All five experiments and the summary |
| [`plot_oob_proximity.py`](plot_oob_proximity.py) | The figure, drawn from the saved results |
| [`results/oob_proximity_study.txt`](results/oob_proximity_study.txt) | Every summary number, including ranges |
| `results/oob_proximity_[a–e]_*.csv` | Per-repetition results |

```bash
pip install -r requirements.txt pytest
pytest -q tests
python oob_proximity_study.py               # everything, about 12 min on 4 cores
python oob_proximity_study.py d_held_out    # one experiment, then rebuild the summary
python oob_proximity_study.py summary       # summary only, from the saved CSV files
python plot_oob_proximity.py
```

## References

- Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
- Breiman, L., & Cutler, A. *Random Forests* (online documentation), sections on proximities and outliers.
- Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.),
  §15.3.3. Springer.
- Rhodes, J. S., Cutler, A., & Moon, K. R. (2023). Geometry- and accuracy-preserving random forest
  proximities. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 45(9).
- Wolberg, W. (1990). Breast Cancer Wisconsin (Original) [Dataset]. UCI Machine Learning Repository.
  https://doi.org/10.24432/C5HP4Z
