# Part 3: Gini vs. Entropy Across Eight Datasets

**Short answer:** Part 2's main result holds up. Neither criterion gives reliably better forests on any
of the eight datasets, or across them. But the evidence is weaker than Part 2 made it look: with
correct error margins, only breast cancer is precise enough to call the two *equivalent*.

[Part 2](README2.md) tested one near-separable, two-class dataset and named that as its main limitation.
Part 3 repeats its protocol on eight datasets, then does the same for the
[single-dataset proximity pilot](README3_WBC_PILOT.md).

![Entropy minus Gini error on eight datasets, and AUC for planted label errors by method](figures/multi_dataset_study.png)

## Comparison with Part 2

| Part 2 said (breast cancer only) | Part 3 found (eight datasets) | Status |
|---|---|---|
| No detectable difference in forest error | No dataset differs. Across datasets p = 0.31 | **Confirmed** |
| Confidence intervals of about ±0.2 points | They treated overlapping splits as independent. Corrected, they are about 3.5 times wider | **Corrected** |
| "The Part 1 choice of Gini is confirmed" | Equivalence within ±1 point is shown for breast cancer only; the other seven are inconclusive | **Too strong** |
| The criteria pick different splits at 9–20% of nodes, mostly large ones | 8–26%, and always more often at large nodes | **Confirmed** |
| Disagreement grows with F | On seven of eight; ecoli dips at the middle F | **Mostly confirmed** |
| "One tree": no difference | At a fixed F of ⌊log₂M + 1⌋, entropy's single trees are slightly better on all eight, by 0.45 points on average (exploratory) | **Refined** |

## Plan and verdicts

The hypotheses, decision rule and code were committed in
[`1efcf6b`](https://github.com/SenCruCiAl/breiman-random-forest-reproduction/commit/1efcf6b) before the
experiments were run. The WBC results were already known from Part 2 and the pilot.

| | Hypothesis | Verdict |
|---|---|---|
| H1 | Neither criterion is better across datasets | **Held** (p = 0.31) |
| H2 | Disagreement grows with F and with node size | **Held** for node size on 8 of 8, for F on 7 of 8 |
| H3 | OOB proximity finds planted label errors less well than standard proximity on most datasets; OOB votes do best | **Held**: worse on 7 of 8 (vowel ties); votes best on 7 of 8 |
| H4 | OOB's effect on the class MAD ratio shrinks as the forest grows | **Not supported.** It does not shrink on most datasets, so that pilot finding does not generalise |

## Datasets

All eight are bundled in [`data/`](data/README.md). Each load checks the row, feature and class counts.

| Dataset | Rows | Features | Classes | Why it's here |
|---|---|---|---|---|
| wbc | 683 | 9 | 2 | Part 2's dataset; links the studies |
| diabetes | 768 | 8 | 2 | Noisy: about 24% error |
| sonar | 208 | 60 | 2 | Many features, few rows |
| ionosphere | 351 | 34 | 2 | Many features |
| glass | 214 | 9 | 6 | Multi-class, unbalanced |
| ecoli | 336 | 7 | 8 | Multi-class, very unbalanced (two classes have 2 rows) |
| vehicle | 846 | 18 | 4 | Multi-class, balanced |
| vowel | 990 | 10 | 11 | Most classes |

## Method

**Criterion comparison.** Exactly Part 2's protocol (Breiman 2001, §4): 100 repetitions, a random 10% test
set, 100 trees, and F chosen from {1, ⌊log₂M + 1⌋} by OOB error. Both criteria get the same split and seed.

**Error margins.** The 100 training sets overlap heavily, so their results are not independent. Part 2's
standard error ignored this. Part 3 uses the Nadeau–Bengio (2003) correction, which replaces 1/J with
1/J + n_test/n_train. It is approximate and tends to be conservative.

**Decision rule.** "Different" if the corrected 95% interval excludes 0; "equivalent" if the corrected 90%
interval lies within ±1 point; otherwise "inconclusive". Across datasets, a Wilcoxon signed-rank test on
the eight mean differences.

**Speed.** The split search is compiled with Numba (`fast_tree.py`). It builds the same trees as Part 2's
code, and the WBC errors match Part 2's saved file in every one of the 100 repetitions.

## Results

### 1. Forest error (primary outcome, "Selection")

| Dataset | Gini, % | Entropy, % | Entropy − Gini | Part 2's interval | Corrected 95% interval | Verdict |
|---|---|---|---|---|---|---|
| wbc | 2.58 | 2.54 | −0.04 | −0.23, +0.15 | −0.72, +0.63 | equivalent |
| diabetes | 23.56 | 23.52 | −0.04 | −0.55, +0.47 | −1.84, +1.76 | inconclusive |
| sonar | 17.90 | 17.48 | −0.43 | −1.84, +0.98 | −5.40, +4.54 | inconclusive |
| ionosphere | 6.39 | 6.22 | −0.17 | −0.54, +0.21 | −1.50, +1.16 | inconclusive |
| glass | 24.41 | 22.95 | −1.45 | **−2.78, −0.13** | −6.13, +3.22 | inconclusive |
| ecoli | 14.62 | 14.79 | +0.18 | −0.31, +0.67 | −1.55, +1.90 | inconclusive |
| vehicle | 24.75 | 24.39 | −0.36 | −0.99, +0.26 | −2.55, +1.83 | inconclusive |
| vowel | 4.38 | 4.80 | +0.41 | −0.03, +0.86 | −1.16, +1.99 | inconclusive |

- **Across datasets:** entropy is nominally lower on 6 of 8, by 0.24 points on average; Wilcoxon p = 0.31.
  With F fixed, p is 0.84 (F = 1) and 0.20 (F = ⌊log₂M + 1⌋).
- **The correction matters.** Part 2's method would have declared entropy better on glass. scikit-learn's
  forest shows no such advantage there (entropy +0.14 and +0.77 points *worse*), which supports the
  correction.
- **"Inconclusive" is not "equal".** On sonar, a true gap of several points either way can't be ruled out.
- **Repeated WBC rows don't drive the result.** On its 449 distinct rows both criteria score 4.31%. Error is
  higher than 2.58% partly because easy repeated rows, some in both training and test sets, are gone.

### 2. Which splits differ

Share of nodes where the two criteria choose a different split, for the same rows and candidate features:

| Dataset | F = 1 | F = ⌊log₂M + 1⌋ | F = all | Nodes under 10 rows* | Nodes of 50+ rows* |
|---|---|---|---|---|---|
| wbc | 8.8% | 15.3% | 20.3% | 0.8% | 35.1% |
| diabetes | 7.5% | 15.2% | 20.0% | 1.0% | 30.7% |
| sonar | 7.6% | 16.7% | 25.9% | 0.9% | 28.4% |
| ionosphere | 8.5% | 14.8% | 26.0% | 0.0% | 25.3% |
| glass | 13.0% | 17.8% | 24.7% | 1.2% | 47.8% |
| ecoli | 15.4% | 13.6% | 18.9% | 1.8% | 29.4% |
| vehicle | 10.6% | 17.0% | 22.5% | 1.4% | 34.7% |
| vowel | 18.0% | 21.1% | 24.8% | 1.7% | 49.4% |

*At F = ⌊log₂M + 1⌋.* The trees differ, mainly near the root, yet the forests perform alike.

### 3. Single trees (exploratory)

As planned, "One tree" favoured entropy (7 of 8, p = 0.023), driven by a 4.4-point gap on vowel. **That gap
was mostly an artefact.** The measure comes from whichever forest is selected, and on vowel Gini selected
F = 1 in 72% of repetitions against entropy's 35%. Part 2's "One tree" row has the same weakness.

With F fixed, the vowel gap is under 0.6 points:

- **F = 1:** no pattern (6 of 8, p = 0.38).
- **F = ⌊log₂M + 1⌋:** entropy is lower on 8 of 8, by 0.01 to 0.94 points, p = 0.008. Averaging trees removes
  most of this: the forests show no reliable gain.

This was examined after seeing the results and is one of several tests, so treat it as a lead, not a finding.

### 4. Proximity: does the pilot generalise?

| Dataset | Label-error AUC: standard | OOB | OOB votes | MAD ratio, OOB / standard: 100 trees | 1000 trees | Scored > 3 (standard) |
|---|---|---|---|---|---|---|
| wbc | 0.971 | 0.947 | 0.992 | 0.58 | 0.90 | 31% |
| diabetes | 0.833 | 0.697 | 0.828 | 1.58 | 2.10 | 6% |
| sonar | 0.906 | 0.821 | 0.949 | 0.85 | 0.90 | 12% |
| ionosphere | 0.966 | 0.848 | 0.981 | 0.97 | 0.95 | 15% |
| glass | 0.951 | 0.925 | 0.957 | 0.46 | 0.46 | 9% |
| ecoli | 0.966 | 0.954 | 0.968 | 0.86 | 1.00 | 20% |
| vehicle | 0.919 | 0.874 | 0.926 | 0.83 | 0.61 | 5% |
| vowel | 0.997 | 0.998 | 0.999 | 0.81 | 0.82 | 8% |

20 forests per dataset; 5% of labels flipped; classes under 10 rows dropped (glass, ecoli). The MAD ratio is
the largest class MAD over the smallest.

- **Generalises:** OOB proximity is worse at finding label errors (across datasets p = 0.016), and plain OOB
  votes match or beat proximity (p = 0.039), by a small margin on most.
- **Does not generalise:** "the OOB gain fades with forest size" fails on glass, vehicle, ionosphere and
  diabetes. On diabetes, OOB makes the imbalance worse.
- **Mostly WBC-specific:** scoring about 30% of rows above 3. Elsewhere it is 5–20%.
- **Duplicates aren't the only route to a large MAD ratio.** Glass has a ratio near 120 with one repeated row.
  Its tiny classes are a possible cause, not tested.

## Problems found in Parts 1 and 2

1. **Trees described as "fully grown" sometimes stop early.** When every feature drawn at a node is constant
   there, `DecisionTree` makes a leaf, even if other features could still split it. scikit-learn keeps
   drawing. At F = 1, a tree misclassifies 25% of its own training rows on ecoli, 8% on glass and 2% on WBC.
   At F = ⌊log₂M + 1⌋ it is 0.1% or less.
   - **Effect at F = 1:** ecoli's forest error is 19.9% here against 12.9% with scikit-learn, and glass's is
     24.7% against 21.4%. Breiman reports 21.2% for glass.
   - **WBC is barely affected** (2.57% against 2.64%), so the Part 1 match with Breiman stands.
   - **The Gini–entropy conclusion doesn't depend on it.** scikit-learn's forests also show no consistent
     winner (entropy lower on 3 of 8 at each F; p = 0.20 and 0.64).
   - The code is left as it was so that recorded Part 1 and 2 results stay reproducible.
2. **Part 2's intervals and Wilcoxon p-values** assume independent splits. Its conclusion survives, since
   wider intervals still contain 0.
3. **Part 2's comparison with a "≈2%" disagreement rate** from Raileanu & Stoffel (2004) isn't like for like.
   Their paper is a theoretical analysis, not a count over nodes of grown trees. The 2% figure itself could
   not be checked here, because the full text was unreachable.

## Check against Breiman (2001), Table 2

Only rows that could be confirmed from a searchable copy of the paper are shown.

| Dataset | Selection: ours / paper | Single input: ours / paper |
|---|---|---|
| wbc | 2.58 / 2.9 | 2.57 / 2.7 |
| diabetes | 23.56 / 24.2 | 23.75 / 24.3 |
| glass | 24.41 / 20.6 | 24.73 / 21.2 |

Glass is about 3.5 points worse here. Early stopping explains it at F = 1, where scikit-learn gets 21.4. At
F = 4 the trees do grow fully, yet scikit-learn still does better (22.1 against 23.6). One untested candidate
is that these trees split *at* an observed value, not midway between two.

## Limitations

- **Low power.** Eight datasets and conservative intervals can miss a real but small difference.
- **Small tabular data only**, 208 to 990 rows, all numeric.
- **Ecoli has two classes with 2 rows each**, so a training set may contain one or none of them.
- **Planted label errors are random.** Real ones probably cluster near class boundaries.
- **Diabetes codes some missing values as 0**; they are used as they are.

## How the study was done

1. The first version of Part 3 covered the wrong question: proximity on one dataset. It is kept as a
   [pilot](README3_WBC_PILOT.md).
2. Re-read Part 2, took its stated limitation as the question, and found the overlapping-splits problem.
3. Collected seven more datasets. The WBC file matched an independent copy (CRAN `mlbench`) exactly.
   `mlbench`'s vowel data was rejected: it has a speaker number in place of one of the ten features.
4. Compiled the split search and tested that it gives the same trees as Part 2's code.
5. Committed the plan and code, then ran it.
6. Investigated two odd results: the vowel "One tree" gap, and ecoli's small trees at F = 1. This follow-up is
   exploratory, and it uncovered problem 1 above.

## Files and reproduction

| File | Contents |
|---|---|
| [`multi_dataset_study.py`](multi_dataset_study.py) | All experiments and the summary |
| [`fast_tree.py`](fast_tree.py), [`datasets.py`](datasets.py) | Compiled trees; dataset loaders with checks |
| [`plot_multi_dataset.py`](plot_multi_dataset.py) | The figure |
| [`results/multi_dataset_study.txt`](results/multi_dataset_study.txt) | Every summary table |
| `results/multi_dataset_*.csv` | Per-repetition results |

```bash
pip install -r requirements.txt pytest
pytest -q tests
python multi_dataset_study.py           # everything, about 25 min on 4 cores
python multi_dataset_study.py audit     # one part, then rebuild the summary
python multi_dataset_study.py summary   # summary only, from the saved CSV files
python plot_multi_dataset.py
```

## References

- Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
- Demšar, J. (2006). Statistical comparisons of classifiers over multiple data sets. *Journal of Machine
  Learning Research*, 7, 1–30.
- Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning*, 52, 239–281.
- Raileanu, L. E., & Stoffel, K. (2004). Theoretical comparison between the Gini Index and Information Gain
  criteria. *Annals of Mathematics and Artificial Intelligence*, 41(1), 77–93.
- Dataset sources: [`data/README.md`](data/README.md).
