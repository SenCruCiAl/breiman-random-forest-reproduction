# Breiman's Random Forests, Rebuilt and Tested

A from-scratch reproduction of Breiman (2001), *Random Forests*, extended to ten
datasets and to the forest's outlier score. Trees, forests and proximities are
written in NumPy. This work has not been peer-reviewed.

## Main finding

The usual random forest outlier score counts every record as its own neighbour.
Leaving that one term out finds far more wrong labels, on the same forests:

| Test (5% of labels switched) | With self term | Without | Datasets improved |
|---|---|---|---|
| Random errors, ten datasets | 52% found | **67%** | 10 of 10 |
| Same test, scikit-learn forests, new seeds | 50% | **66%** | 10 of 10 |
| Out-of-bag proximities, 300 trees | 36% | 43% | 7 of 10 |
| Errors near a class boundary | 43% | 43% | no real change |

[Confident learning](https://github.com/cleanlab/cleanlab), a modern detector,
finds 72% of random errors and 42% of boundary errors.

![Share of wrong labels found with and without the self-proximity term](figures/ieee_recovery.png)

In code, with `P` the proximity matrix restricted to one class of size `n`:

```python
S = (P ** 2).sum(axis=1) - 1               # drop the diagonal, which is always 1
score = n / np.maximum(S, 1 / trees ** 2)  # was n / (P ** 2).sum(axis=1)
```

## The three parts

| Part | Question | Answer |
|---|---|---|
| [1. Reproduction](docs/part1_reproduction.md) ([report](docs/part1_report.md)) | Do Breiman's error rates come back? | On breast cancer, yes: 2.58% against 2.9%. On six datasets, 6 of 12 forest results are within two standard errors |
| [2. Gini or entropy](docs/part2_gini_vs_entropy.md) | Does the split rule matter? | The trees differ, the accuracy barely does |
| [3. Outlier score](docs/part3_outlier_score.md) | Why does the score miss wrong labels? | Mostly the self term, not the class scaling |

Also found: 40% of Wisconsin Breast Cancer test records have an exact copy in the
training set. The forest never misses those, and errs on 4.25% of the rest.

## Run it

Python 3 with the packages in `requirements.txt`. The recorded outputs are in
`results/`, so the analysis and figures can be rebuilt without rerunning the experiments.

```bash
pip install -r requirements.txt

python extended_analysis.py   # statistics, from results/ (seconds)
python ieee_figures.py        # figures, needs Times New Roman (set TIMES_FONT_DIR if not on Windows)

python random_forest.py       # Part 1: one forest (seconds)
python proximity.py           # Part 1: proximities and outlier scores (seconds)
python paper_comparison.py    # Part 1: Breiman's protocol (~7 min)
python criterion_comparison.py  # Part 2
python mad_study.py           # Part 3, first version (~11 min, 4 workers)
python extended_study.py      # all parts, ten datasets (~60 min, 5 workers)
python external_checks.py     # scikit-learn repeat and confident learning (~3 min, 5 workers)
```

Datasets are downloaded from the UCI repository and OpenML or come with scikit-learn.

## Files

| Path | Contents |
|---|---|
| `decision_tree.py`, `random_forest.py`, `proximity.py` | Trees, forest, proximities and the usual outlier score |
| `split_criteria.py`, `criterion_comparison.py` | Gini and entropy comparison |
| `mad_study.py`, `extended_study.py`, `external_checks.py` | Outlier score experiments and outside checks |
| `extended_analysis.py`, `ieee_figures.py`, `paper_comparison.py`, `generate_plots.py` | Statistics and figures |
| `results/`, `figures/`, `docs/` | Recorded outputs, figures, write-ups |

`proximity.py` keeps the usual formula, self term included, so that the recorded
Part 1 results stay reproducible.

## Limits

Labels were switched artificially, the datasets are small, and R's `randomForest`
was read but not run. No method tested does well near class boundaries.

AI assistance: Claude (Anthropic) helped write the Part 3 code and documentation.

## References

- Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
- Breiman, L., & Cutler, A. [Random Forests](https://www.stat.berkeley.edu/~breiman/RandomForests/cc_home.htm).
- Northcutt, C., Jiang, L., & Chuang, I. (2021). Confident Learning. *JAIR*, 70, 1373–1411.

## License

[MIT](LICENSE)
