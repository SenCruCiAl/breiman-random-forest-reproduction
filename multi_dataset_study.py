"""Part 3: do the single-dataset findings hold across eight datasets? See README3.md.

  criterion   Part 2's paired Gini vs. entropy comparison (Breiman 2001, Section 4 protocol)
  audit       Part 2's node-by-node split agreement
  followup    exploratory checks added after seeing the results
  proximity   the WBC pilot's OOB vs. standard proximity comparison
"""
import math
import os
import sys
from multiprocessing import Pool

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import t as t_dist, wilcoxon  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from datasets import SHAPES, load  # noqa: E402
from fast_tree import AuditTree, proximities, train_forest  # noqa: E402
from oob_proximity_study import auc, leaf_matrix, leaf_votes, oob_mask  # noqa: E402
from paper_comparison import N_REPEATS, N_TREES, TEST_SIZE  # noqa: E402
from proximity import compute_raw_outlier_scores, normalize_outlier_scores  # noqa: E402

MARGIN = 1.0           # equivalence margin, percentage points of test error
PROX_REPEATS = 20
PROX_SIZES = (100, 1000)
NOISE, NOISE_TREES = 0.05, 500
MIN_CLASS = 10         # proximity part only: a median/MAD needs a few rows per class
SETTINGS = ("Selection", "Single input (F=1)", "F=int(log2 M+1)", "One tree")


def majority(votes, use, n_classes):
    """Majority class per row over the trees in `use`; ties go to the class voted first, as in
    random_forest.forest_predict and oob_error."""
    n, n_trees = votes.shape
    score = np.zeros((n, n_classes))
    for c in range(n_classes):
        hit = (votes == c) & use
        first = np.where(hit.any(axis=1), hit.argmax(axis=1), n_trees)
        score[:, c] = hit.sum(axis=1) * (n_trees + 1) - first
    return score.argmax(axis=1)


def criterion_repeat(name, r):
    X, y = load(name)
    k, f_high = len(np.unique(y)), int(math.log2(X.shape[1]) + 1)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, random_state=r)
    rows = []
    for crit in ("gini", "entropy"):
        test, oob_err, single = {}, {}, {}
        for f in (1, f_high):
            trees = train_forest(X_tr, y_tr, N_TREES, r, f, crit)
            votes, oob = leaf_votes(trees, leaf_matrix(trees, X_tr)), oob_mask(trees, len(y_tr))
            v_te = leaf_votes(trees, leaf_matrix(trees, X_te))
            test[f] = np.mean(majority(v_te, np.ones(v_te.shape, bool), k) != y_te)
            seen = oob.any(axis=1)
            oob_err[f] = np.mean(majority(votes, oob, k)[seen] != y_tr[seen])
            single[f] = np.mean([np.mean(votes[o, t] != y_tr[o]) for t, o in enumerate(oob.T)])
        best = 1 if oob_err[1] <= oob_err[f_high] else f_high
        for s, e in zip(SETTINGS, (test[best], test[1], test[f_high], single[best])):
            rows.append({"dataset": name, "repeat": r, "criterion": crit, "setting": s, "error": 100 * e})
    return rows


def followup_repeat(name, r):
    """Exploratory, added after seeing the results. (1) "One tree" is read from the selected forest, so
    the criteria may be compared at different F: record it at fixed F. (2) These trees stop when every
    drawn feature is constant in the node; scikit-learn keeps drawing. Record impure leaves, and repeat
    the comparison with scikit-learn's forest, which is also an independent check."""
    from sklearn.ensemble import RandomForestClassifier
    X, y = load(name)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, random_state=r)
    rows = []
    for crit in ("gini", "entropy"):
        oob_err = {}
        for label, f in (("F=1", 1), ("F=log2", int(math.log2(X.shape[1]) + 1))):
            trees = train_forest(X_tr, y_tr, N_TREES, r, f, crit)
            leaves, oob = leaf_matrix(trees, X_tr), oob_mask(trees, len(y_tr))
            votes = leaf_votes(trees, leaves)
            seen = oob.any(axis=1)
            oob_err[label] = np.mean(majority(votes, oob, len(np.unique(y)))[seen] != y_tr[seen])
            skl = RandomForestClassifier(N_TREES, criterion=crit, max_features=f, random_state=r).fit(X_tr, y_tr)
            values = {"one tree": np.mean([np.mean(votes[o, t] != y_tr[o]) for t, o in enumerate(oob.T)]),
                      "in-bag error of one tree": np.mean((votes != y_tr[:, None])[~oob]),
                      "scikit-learn forest": np.mean(skl.predict(X_te) != y_te)}
            rows += [{"dataset": name, "repeat": r, "criterion": crit, "setting": f"{k}, {label}", "error": 100 * v}
                     for k, v in values.items()]
        rows.append({"dataset": name, "repeat": r, "criterion": crit, "setting": "chose F=1",
                     "error": 100.0 * (oob_err["F=1"] <= oob_err["F=log2"])})
    return rows


def audit_dataset(name, f_kind):
    X, y = load(name)
    f = {"1": 1, "log2": int(math.log2(X.shape[1]) + 1), "all": X.shape[1]}[f_kind]
    trees = train_forest(X, y, N_TREES, 0, f, "gini", AuditTree)
    a = np.array([row for tree, _ in trees for row in tree.audit])
    size, same_split, same_part = a[:, 0], a[:, 1].astype(bool), a[:, 2].astype(bool)
    row = {"dataset": name, "F": f_kind, "nodes": len(a), "differ": 100 * np.mean(~same_split),
           "differ_partition": 100 * np.mean(~same_part)}
    for lo, hi in ((2, 10), (10, 50), (50, len(y) + 1)):
        m = (size >= lo) & (size < hi)
        row[f"differ_n{lo}+"] = 100 * np.mean(~same_split[m]) if m.any() else np.nan
    return [row]


def proximity_repeat(name, r):
    X, y = load(name)
    keep = np.isin(y, np.where(np.bincount(y) >= MIN_CLASS)[0])
    X, y = X[keep], np.unique(y[keep], return_inverse=True)[1]
    k, m = y.max() + 1, max(1, int(math.sqrt(X.shape[1])))
    rows = []
    trees = train_forest(X, y, max(PROX_SIZES), [r, 1], m)
    for b, ps in proximities(leaf_matrix(trees, X), oob_mask(trees, len(y)), PROX_SIZES):
        for v, p in ps.items():
            raw = compute_raw_outlier_scores(p, y)
            mads = [np.median(np.abs(raw[y == c] - np.median(raw[y == c]))) for c in range(k)]
            rows += [{"dataset": name, "repeat": r, "variant": v, "metric": f"mad_ratio_{b}",
                      "value": max(mads) / min(mads) if min(mads) > 0 else np.inf},
                     {"dataset": name, "repeat": r, "variant": v, "metric": f"flag_gt3_{b}",
                      "value": np.mean(normalize_outlier_scores(raw, y) > 3)}]
    rng = np.random.default_rng([r, 2])
    flipped = np.zeros(len(y), dtype=bool)
    for c in range(k):
        idx = np.where(y == c)[0]
        flipped[rng.choice(idx, max(1, round(NOISE * len(idx))), replace=False)] = True
    given = np.where(flipped, (y + rng.integers(1, k, len(y))) % k, y)
    trees = train_forest(X, given, NOISE_TREES, [r, 3], m)
    leaves, oob = leaf_matrix(trees, X), oob_mask(trees, len(y))
    scores = {v: compute_raw_outlier_scores(p, given)
              for _, ps in proximities(leaves, oob, (NOISE_TREES,)) for v, p in ps.items()}
    scores["votes"] = np.sum((leaf_votes(trees, leaves) != given[:, None]) & oob, axis=1) / oob.sum(axis=1)
    for v, s in scores.items():
        rows.append({"dataset": name, "repeat": r, "variant": v, "metric": "label_error_auc",
                     "value": np.nanmean([auc(s[given == c], flipped[given == c]) for c in range(k)])})
    return rows


def corrected_interval(d, level):
    """Nadeau & Bengio (2003): splits share training rows, so 1/J becomes 1/J + n_test/n_train."""
    se = math.sqrt(d.var(ddof=1) * (1 / len(d) + TEST_SIZE / (1 - TEST_SIZE)))
    half = t_dist.ppf(0.5 + level / 2, len(d) - 1) * se
    return d.mean() - half, d.mean() + half


def summarize(crit, audit, prox, follow):
    pd.set_option("display.width", 250)
    names, out = list(SHAPES), []
    for s in SETTINGS:
        rows = []
        for name in names + ["wbc distinct"]:
            w = crit[(crit.dataset == name) & (crit.setting == s)].pivot(index="repeat", columns="criterion", values="error")
            d = w.entropy - w.gini
            naive = 1.96 * d.std(ddof=1) / math.sqrt(len(d))
            lo95, hi95 = corrected_interval(d, 0.95)
            lo90, hi90 = corrected_interval(d, 0.90)
            verdict = "different" if lo95 > 0 or hi95 < 0 else ""
            if -MARGIN < lo90 and hi90 < MARGIN:
                verdict += (" but " if verdict else "") + f"within {MARGIN:g} pt"
            rows.append({"dataset": name, "gini": w.gini.mean(), "entropy": w.entropy.mean(), "diff": d.mean(),
                         "naive95": f"[{d.mean() - naive:+.2f}, {d.mean() + naive:+.2f}]",
                         "corrected95": f"[{lo95:+.2f}, {hi95:+.2f}]", "corrected90": f"[{lo90:+.2f}, {hi90:+.2f}]",
                         "verdict": verdict or "inconclusive",
                         "g</tie/e<": f"{(d > 1e-9).sum()}/{(d.abs() <= 1e-9).sum()}/{(d < -1e-9).sum()}"})
        t = pd.DataFrame(rows)
        main = t["diff"][:len(names)]
        out += [f"## Gini vs. entropy: {s} (diff = entropy - gini, points; {N_REPEATS} paired repetitions)",
                t.to_string(index=False, float_format="%.2f"),
                f"Across the {len(names)} datasets: mean diff {main.mean():+.2f}, entropy lower on {(main < 0).sum()}, "
                f"Wilcoxon signed-rank p = {wilcoxon(main).pvalue:.3f}", ""]
    out += [f"## Split audit: % of nodes where the criteria differ ({N_TREES} Gini trees, all rows)",
            audit.to_string(index=False, float_format="%.1f"), ""]
    q = lambda v: np.percentile(v, 50, method="nearest")  # noqa: E731  (ratios can be infinite)
    rows, wins = [], []
    for name in names:
        w = prox[prox.dataset == name].pivot(index="repeat", columns=["metric", "variant"], values="value")
        row, a = {"dataset": name}, w["label_error_auc"]
        for b in PROX_SIZES:
            g = w[f"mad_ratio_{b}"]
            row |= {f"ratio std {b}": q(g.standard), f"ratio oob {b}": q(g.oob), f"oob/std {b}": q((g.oob / g.standard).fillna(1))}
        row |= {"flag>3 std": w["flag_gt3_1000"].standard.mean(), "flag>3 oob": w["flag_gt3_1000"].oob.mean()}
        rows.append(row)
        wins.append({"dataset": name, "auc standard": a.standard.mean(), "auc oob": a.oob.mean(), "auc votes": a.votes.mean(),
                     "oob - standard": (a.oob - a.standard).mean(), "oob higher in": f"{(a.oob > a.standard).sum()}/{len(a)}",
                     "votes beat standard in": f"{(a.votes > a.standard).sum()}/{len(a)}"})
    w = pd.DataFrame(wins)
    out += [f"## Proximity: largest / smallest class MAD, medians over {PROX_REPEATS} forests",
            pd.DataFrame(rows).to_string(index=False, float_format="%.2f"), "",
            f"## Proximity: finding planted label errors ({NOISE:.0%} flipped, {NOISE_TREES} trees, within-class AUC)",
            w.to_string(index=False, float_format="%.3f"),
            f"Wilcoxon across datasets: oob vs standard p = {wilcoxon(w['auc oob'], w['auc standard']).pvalue:.3f}; "
            f"votes vs standard p = {wilcoxon(w['auc votes'], w['auc standard']).pvalue:.3f}"]
    out += ["", "## Exploratory follow-up (means over repetitions, %; diff = entropy - gini)"]
    for s in follow.setting.unique():
        w = follow[follow.setting == s].pivot_table(index="dataset", columns="criterion", values="error", sort=False)
        w = w[["gini", "entropy"]].assign(diff=w.entropy - w.gini)
        p = wilcoxon(w["diff"]).pvalue if w["diff"].abs().max() > 0 else np.nan
        out += [f"{s}: entropy lower on {(w['diff'] < 0).sum()} of {len(w)}, Wilcoxon p = {p:.3f}",
                w.T.to_string(float_format="%.2f"), ""]
    return "\n".join(out)


def _run(job):
    return job[0](*job[1:])


if __name__ == "__main__":
    names = list(SHAPES)
    jobs = {"criterion": [(criterion_repeat, n, r) for n in names + ["wbc distinct"] for r in range(N_REPEATS)],
            "audit": [(audit_dataset, n, f) for n in names for f in ("1", "log2", "all")],
            "proximity": [(proximity_repeat, n, r) for n in names for r in range(PROX_REPEATS)],
            "followup": [(followup_repeat, n, r) for n in names for r in range(N_REPEATS)]}
    path = "results/multi_dataset_{}.csv".format
    only = sys.argv[1:]  # e.g. "audit" to rerun one part, "summary" to rebuild the tables
    if only != ["summary"]:
        proximity_repeat("ecoli", 0)  # compile once before the workers start
        with Pool() as pool:
            for part, todo in jobs.items():
                if not only or part in only:
                    rows = [row for res in pool.map(_run, todo, chunksize=1) for row in res]
                    pd.DataFrame(rows).to_csv(path(part), index=False, float_format="%.6f")
                    print("finished", part, flush=True)
    report = summarize(*(pd.read_csv(path(p)) for p in jobs))
    print(report)
    with open("results/multi_dataset_study.txt", "w") as fh:
        fh.write(report + "\n")
