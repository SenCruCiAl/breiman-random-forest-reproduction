# Part 3: Does Out-of-Bag Proximity Fix the Outlier Measure?

**Status: plan, committed before the experiments were run.**

Pilot already known (seed 42, 100 trees, REPORT §7.4): OOB pairs halve the benign/malignant MAD
gap (78.3× → 38.9×) and barely move the share of rows scored > 3 (28.0% → 25.1%). It used one
split, one seed, and about 13 jointly-OOB trees per pair.

Hypotheses:

- **H1 (robustness).** The pilot holds across splits and forest sizes: OOB lowers the MAD ratio,
  but the share of rows scored > 3 stays above 10%.
- **H2 (noise).** With 100 trees, OOB scores are less repeatable between two forests than standard
  scores. The gap closes by 1000 trees.
- **H3 (duplicates).** Identical benign rows cause much of the MAD gap, so it shrinks on distinct rows.
- **H4 (validity).** OOB proximity finds planted label errors better than standard proximity, but
  not better than simply counting OOB votes against the given label.
- **H5 (held-out).** Scored against the predicted class, OOB proximity flags held-out errors no
  better than the vote margin does.

Design: `oob_proximity_study.py`, 50 paired repetitions per experiment.
