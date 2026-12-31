import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys
import warnings
from multiprocessing import Pool
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from extended_study import N_TRIALS, OUT, dedup, flip, load_all, load_dna, recall_with_ties

# Two checks of the main result with other people's software (about 3 minutes with 5 workers).
#   cleanlab      confident learning (Northcutt et al., 2021) on exactly the labels switched in extended_study.py
#   independent   the self-term effect with scikit-learn forests, separate scoring code and new seeds
SETTINGS = [("base", .05, {}), ("1% wrong", .01, {}), ("10% wrong", .10, {}), ("20% wrong", .20, {}), ("30 trees", .05, {"n_estimators": 30}),
            ("300 trees", .05, {"n_estimators": 300}), ("leaf >= 5", .05, {"min_samples_leaf": 5}), ("F = 1", .05, {"max_features": 1}),
            ("all features", .05, {"max_features": None}), ("entropy", .05, {"criterion": "entropy"})]


def cleanlab_trial(name, X, y, t, boundary):
    """cleanlab as documented: 5-fold out-of-sample probabilities of a random forest, then its label quality scores."""
    from cleanlab.filter import find_label_issues
    from cleanlab.rank import get_label_quality_scores
    yf, mask = flip(X, y, 0.05, np.random.default_rng(t), boundary)
    given = np.unique(yf, return_inverse=True)[1]  # cleanlab needs labels 0..K-1
    probs = np.zeros((len(y), given.max() + 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # a class with fewer records than folds
        for train, test in StratifiedKFold(5, shuffle=True, random_state=t).split(X, given):
            forest = RandomForestClassifier(100, random_state=t).fit(X[train], given[train])
            probs[test[:, None], forest.classes_] = forest.predict_proba(X[test])
        issues = find_label_issues(given, probs, n_jobs=1)
    row = {"dataset": name, "trial": t, "condition": "boundary" if boundary else "base", "switched": mask.sum(),
           "flagged": issues.sum(), "flagged switched": (issues & mask).sum()}
    for method in ("self_confidence", "normalized_margin"):
        bad = -get_label_quality_scores(given, probs, method=method)
        row |= {method: recall_with_ties(bad, mask), f"{method} auroc": roc_auc_score(mask, bad)}
    return row


def independent_trial(name, X, y, t, setting, rate, options):
    """Recall@k of the MAD rule with and without the self term; shares no scoring code with proximity.py."""
    yf, mask = flip(X, y, rate, np.random.default_rng(5000 + t))
    leaves = RandomForestClassifier(random_state=5000 + t, **options).fit(X, yf).apply(X)
    P = sum((leaf[:, None] == leaf[None]).astype(float) for leaf in leaves.T) / leaves.shape[1]
    S = np.where(yf[:, None] == yf[None], P ** 2, 0).sum(axis=1) - 1
    size, row = np.bincount(yf)[yf], {"dataset": name, "trial": t, "setting": setting}
    for tag, raw in (("with", size / (1 + S)), ("without", size / np.maximum(S, 1 / leaves.shape[1] ** 2))):
        d = pd.Series(raw) - pd.Series(raw).groupby(yf).transform("median")
        row[tag] = recall_with_ties((d / d.abs().groupby(yf).transform("median").replace(0, 1)).to_numpy(), mask)
    return row


def call(job):
    return job[0](*job[1:])


if __name__ == "__main__":
    clean = {n: dedup(X, y) for n, (X, y) in load_all().items()}
    jobs = {"cleanlab": [(cleanlab_trial, n, *clean[n], t, b) for b in (False, True) for n in clean for t in range(N_TRIALS)]
                        + [(cleanlab_trial, "DNA", *load_dna(), t, False) for t in range(10)],
            "independent": [(independent_trial, n, *clean[n], t, *s) for s in SETTINGS for n in clean for t in range(20 if s[0] == "base" else 8)]}
    with Pool(5) as pool:
        for part in sys.argv[1:] or jobs:
            pd.DataFrame(pool.map(call, jobs[part], chunksize=2)).to_csv(f"{OUT}/external_{part}.csv", index=False)
            print("saved", part, flush=True)
