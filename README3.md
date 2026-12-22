# Part 3: Do the Single-Dataset Findings Hold Across Eight Datasets?

**Status: plan, committed before the experiments were run.**

Part 2 compared Gini with entropy on one near-separable, two-class dataset and named that as its main
limitation. Part 3 repeats Part 2's protocol on eight datasets, six of them new kinds of problem
(noisier, more features, or up to 11 classes). It also repeats the WBC proximity pilot on them.

Primary outcome: test error in the "Selection" setting, entropy minus Gini.

Decision rule, per dataset, with Nadeau–Bengio corrected intervals: "different" if the 95% interval
excludes 0; "equivalent" if the 90% interval lies within ±1 point; otherwise "inconclusive".
Across datasets: Wilcoxon signed-rank test on the eight mean differences.

- **H1.** Neither criterion is better across datasets (Wilcoxon p > 0.05).
- **H2.** Part 2's audit pattern generalises: the criteria disagree at more nodes when more features are
  offered, and at large nodes more than small ones.
- **H3.** OOB proximity finds planted label errors less well than standard proximity on most datasets,
  and plain OOB votes do best.
- **H4.** OOB proximity's effect on the class MAD ratio is smaller at 1000 trees than at 100 on most datasets.
