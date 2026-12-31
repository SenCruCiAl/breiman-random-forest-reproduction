import math
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # before numpy: else each worker reserves ~1 GB for unused threads
from multiprocessing import Pool
import numpy as np
from scipy.stats import iqr, rankdata, spearmanr, wilcoxon
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.metrics import roc_auc_score
from random_forest import load_wbc
from split_criteria import train_forest
from proximity import compute_proximity_matrix, compute_raw_outlier_scores, normalize_outlier_scores

# Part 3: multi-dataset study of MAD normalisation of proximity outlier scores.
# Per dataset and trial: flip the labels of a known random 5% of records, grow three
# forests on the flipped data (Gini seed t, entropy seed t, Gini seed t+10000), compute
# training proximities and Part 1 raw outlier scores, then ask how many flipped records
# each normalisation rule recovers when it flags exactly k = (number flipped) records.
N_TRIALS = 20
FLIP_RATE = 0.05
N_TREES = 100
N_WORKERS = 4  # about 0.2 GB each
SEED2_OFFSET = 10_000
THRESHOLD = 3.0  # Part 1 fixed cutoff on normalised scores
RULES = ("global MAD", "per-class MAD", "per-class percentile", "per-class log-MAD", "per-class IQR")
FORESTS = (("gini", 0), ("entropy", 0), ("gini", SEED2_OFFSET))  # (criterion, seed offset)
OUT_RES, OUT_FIG = "results", "figures"


def load_glass():
    from ucimlrepo import fetch_ucirepo
    ds = fetch_ucirepo(id=42)
    return ds.data.features.to_numpy(dtype=float), ds.data.targets.iloc[:, 0].to_numpy()


def dedup(X, y):
    """Drop exact duplicate (features, label) rows, keeping the first; refuse feature-duplicates with
    conflicting labels (none occur in the datasets used here)."""
    _, keep = np.unique(np.column_stack([X, y]), axis=0, return_index=True)
    keep = np.sort(keep)
    X, y = X[keep], y[keep]
    assert len(np.unique(X, axis=0)) == len(X), "feature-duplicate rows with conflicting labels"
    return X, y


def load_datasets():
    """name -> (X, y with labels 0..K-1, rows before dedup). WBC is kept twice: as in Parts 1-2 and de-duplicated."""
    raw = {"WBC (orig, with dups)": load_wbc(),
           "WBC": load_wbc(),
           "WDBC": load_breast_cancer(return_X_y=True),
           "Glass": load_glass(),
           "Wine": load_wine(return_X_y=True),
           "Iris": load_iris(return_X_y=True)}
    out = {}
    for name, (X, y) in raw.items():
        n0 = len(y)
        if "with dups" not in name:
            X, y = dedup(X, y)
        out[name] = (X, np.unique(y, return_inverse=True)[1], n0)
    return out


def flip_labels(y, rng):
    """Flip a random FLIP_RATE of labels to a uniformly random other class; return (y_flipped, mask)."""
    k = max(1, round(FLIP_RATE * len(y)))
    idx = rng.choice(len(y), k, replace=False)
    n_cls = y.max() + 1
    yf = y.copy()
    yf[idx] = (y[idx] + rng.integers(1, n_cls, size=k)) % n_cls  # shift by 1..K-1: always a different class
    mask = np.zeros(len(y), dtype=bool)
    mask[idx] = True
    assert np.all(yf[mask] != y[mask]) and np.all(yf[~mask] == y[~mask])
    return yf, mask


def score_rules(raw, y):
    """Each rule -> (ranking score, score the fixed > 3 cutoff applies to, or None)."""
    med = np.median(raw)
    glob = (raw - med) / np.median(np.abs(raw - med))
    per_mad = normalize_outlier_scores(raw, y)
    per_log = normalize_outlier_scores(np.log(raw), y)
    pct, per_iqr = np.zeros_like(raw), np.zeros_like(raw)
    for c in np.unique(y):
        i = np.where(y == c)[0]
        pct[i] = rankdata(raw[i]) / len(i)  # within-class percentile rank in (0, 1], ties share their mean rank
        per_iqr[i] = (raw[i] - np.median(raw[i])) / (iqr(raw[i]) or 1.0)  # zero spread: unscaled, as in Part 1
    return {"global MAD": (glob, glob), "per-class MAD": (per_mad, per_mad),
            "per-class percentile": (pct, None),
            "per-class log-MAD": (per_log, per_log), "per-class IQR": (per_iqr, per_iqr)}


def evaluate(raw, y, mask):
    """Per rule: recall@k (= precision@k, k = flipped count), AUROC, and flag rate / recall at > 3."""
    k = mask.sum()
    res = {}
    for rule, (rank, thr) in score_rules(raw, y).items():
        top = np.argsort(-rank, kind="stable")[:k]
        res[rule] = {"recall@k": mask[top].mean(), "auroc": roc_auc_score(mask, rank),
                     "rate>3": np.nan if thr is None else (thr > THRESHOLD).mean(),
                     "recall>3": np.nan if thr is None else (thr[mask] > THRESHOLD).mean()}
    return res


def one_trial(name, X, y, t):
    yf, mask = flip_labels(y, np.random.default_rng(t))
    m = max(1, int(math.sqrt(X.shape[1])))
    raws, out = {}, {"dataset": name, "trial": t}
    for crit, off in FORESTS:
        tag = f"{crit}{'2' if off else ''}"
        trees = train_forest(X, yf, n_trees=N_TREES, seed=t + off, n_features=m, criterion=crit)
        raws[tag] = compute_raw_outlier_scores(compute_proximity_matrix(trees, X), yf)
        for rule, metrics in evaluate(raws[tag], yf, mask).items():
            for metric, v in metrics.items():
                out[(tag, rule, metric)] = v
    k = mask.sum()
    for a, b in (("gini", "entropy"), ("gini", "gini2")):
        out[("rho", a, b)] = spearmanr(raws[a], raws[b]).statistic
        ta = set(np.argsort(-normalize_outlier_scores(raws[a], yf), kind="stable")[:k])
        tb = set(np.argsort(-normalize_outlier_scores(raws[b], yf), kind="stable")[:k])
        out[("jaccard", a, b)] = len(ta & tb) / len(ta | tb)
    return out


def class_mads(X, y, seed=0):
    """Per-class (class, n, median, MAD) of raw outlier scores on clean labels (Gini forest, m = floor(sqrt p))."""
    trees = train_forest(X, y, n_trees=N_TREES, seed=seed, n_features=max(1, int(math.sqrt(X.shape[1]))))
    raw = compute_raw_outlier_scores(compute_proximity_matrix(trees, X), y)
    return [(c, int((y == c).sum()), np.median(raw[y == c]),
             np.median(np.abs(raw[y == c] - np.median(raw[y == c])))) for c in np.unique(y)]


def self_check():
    """Toy case: class 0 tight, class 1 wide. Per-class MAD must rank the tight class's max first,
    global MAD the wide class's max, and the percentile rule must give both maxima the same score."""
    y = np.array([0] * 20 + [1] * 20)
    raw = np.concatenate([1 + 0.01 * np.arange(19), [2.0], 5 + np.arange(20.0)])  # row 19: tight-class outlier
    s = score_rules(raw, y)
    assert np.argmax(s["per-class MAD"][0]) == 19
    assert np.argmax(s["global MAD"][0]) == 39
    assert s["per-class percentile"][0][19] == s["per-class percentile"][0][39] == 1.0
    assert paired_p([0.3, 0.2, 0.5], [0.2, 0.1, 0.4]) == paired_p([3, 2, 5], [2, 1, 4])
    assert np.allclose(holm([0.04, 0.01, 0.03]), [0.06, 0.03, 0.06])
    _, mask = flip_labels(np.repeat([0, 1, 2], 40), np.random.default_rng(0))
    assert mask.sum() == 6


def paired_p(a, b):
    """Wilcoxon signed-rank p; differences are rounded so that equal ones tie despite float noise."""
    d = np.round(np.asarray(a) - np.asarray(b), 9)
    return wilcoxon(d).pvalue if np.any(d != 0) else 1.0


def holm(ps):
    """Holm-adjusted p-values."""
    ps = np.asarray(ps)
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    adj[order] = np.minimum(1, np.maximum.accumulate(ps[order] * (len(ps) - np.arange(len(ps)))))
    return adj


def mean_se(a):
    a = np.asarray(a, dtype=float)
    return a.mean(), a.std(ddof=1) / math.sqrt(len(a))


if __name__ == "__main__":
    self_check()
    os.makedirs(OUT_RES, exist_ok=True)
    os.makedirs(OUT_FIG, exist_ok=True)
    data = load_datasets()
    with Pool(N_WORKERS) as pool:
        trials = pool.starmap(one_trial, [(n, X, y, t) for n, (X, y, _) in data.items() for t in range(N_TRIALS)],
                              chunksize=1)
        mads = dict(zip(data, pool.starmap(class_mads, [(X, y) for X, y, _ in data.values()])))

    L = [f"Part 3: MAD normalisation of proximity outlier scores. {N_TRIALS} trials per dataset; each trial "
         f"flips {FLIP_RATE:.0%} of labels, grows {N_TREES}-tree forests (m = floor(sqrt p)) on the flipped data "
         "and flags exactly k = #flipped records.", "", "Datasets (labels re-indexed 0..K-1):"]
    for n, (X, y, n0) in data.items():
        L.append(f"  {n:<22} rows {n0} -> {len(y)} after dedup, p={X.shape[1]}, K={y.max() + 1}, "
                 f"class sizes {np.bincount(y).tolist()}, k flipped {max(1, round(FLIP_RATE * len(y)))}")

    L += ["", "1. Clean-label per-class raw score median / MAD (Gini forest, seed 0):"]
    for n, rows in mads.items():
        mad_vals = [r[3] for r in rows]
        L.append(f"  {n:<22} " + "; ".join(f"c{c} n={nc}: med {md:.3f} MAD {mad:.4f}" for c, nc, md, mad in rows)
                 + "  | max/min MAD = "
                 + (f"{max(mad_vals) / min(mad_vals):.1f}x" if min(mad_vals) > 1e-9 else "undefined (a class MAD is 0)"))

    L += ["", "2. Recovery of flipped records, Gini forest (mean over trials, SE in brackets):",
          f"  {'dataset':<22}{'rule':<22}{'recall@k':>15}{'AUROC':>15}{'flag rate >3':>14}{'recall >3':>11}"]
    for n in data:
        rows = [o for o in trials if o["dataset"] == n]
        for rule in RULES:
            r = mean_se([o[("gini", rule, "recall@k")] for o in rows])
            a = mean_se([o[("gini", rule, "auroc")] for o in rows])
            fr, rc = (np.mean([o[("gini", rule, m)] for o in rows]) for m in ("rate>3", "recall>3"))
            L.append(f"  {n:<22}{rule:<22}{f'{r[0]:.3f} ({r[1]:.3f})':>15}{f'{a[0]:.3f} ({a[1]:.3f})':>15}"
                     + (f"{fr:>14.1%}{rc:>11.1%}" if not np.isnan(fr) else f"{'-':>14}{'-':>11}"))

    pooled = [o for o in trials if "with dups" not in o["dataset"]]
    others = [rule for rule in RULES if rule != "per-class MAD"]
    L += ["", "3. Paired rule comparison within each dataset (Gini forest): recall@k minus per-class MAD, mean over "
          f"{N_TRIALS} trials,", "   with Wilcoxon p Holm-adjusted over all dataset x rule tests:",
          f"  {'dataset':<22}" + "".join(f"{rule:>30}" for rule in others)]
    diffs = {(n, rule): np.array([o[("gini", rule, "recall@k")] - o[("gini", "per-class MAD", "recall@k")]
                                  for o in trials if o["dataset"] == n]) for n in data for rule in others}
    adj = dict(zip(diffs, holm([paired_p(d, 0) for d in diffs.values()])))
    for n in data:
        L.append(f"  {n:<22}" + "".join(f"{f'{diffs[n, rule].mean():+.3f} (p={adj[n, rule]:.2g})':>30}" for rule in others))
    L.append(f"  {'mean of 5 dedup sets':<22}" + "".join(
        f"{f'{np.mean([diffs[n, rule].mean() for n in data if 'with dups' not in n]):+.3f}':>30}" for rule in others))

    L += ["", "4. Criterion effect on proximities: Gini vs entropy (same seed) against Gini vs Gini (seed +10000):",
          f"  {'dataset':<22}{'rho g-e':>9}{'rho g-g2':>10}{'Jacc g-e':>10}{'Jacc g-g2':>11}"
          f"{'|dRecall| g-e':>15}{'|dRecall| g-g2':>16}{'dRecall e-g':>13}  (per-class MAD rule)"]
    for n in list(data) + ["pooled (dedup)"]:
        rows = pooled if n.startswith("pooled") else [o for o in trials if o["dataset"] == n]
        v = {key: np.array([o[key] for o in rows]) for key in
             [("rho", "gini", "entropy"), ("rho", "gini", "gini2"),
              ("jaccard", "gini", "entropy"), ("jaccard", "gini", "gini2")]}
        rg = np.array([o[("gini", "per-class MAD", "recall@k")] for o in rows])
        re = np.array([o[("entropy", "per-class MAD", "recall@k")] for o in rows])
        de = np.abs(re - rg)
        dg = np.abs(rg - [o[("gini2", "per-class MAD", "recall@k")] for o in rows])
        L.append(f"  {n:<22}{v[('rho', 'gini', 'entropy')].mean():>9.3f}{v[('rho', 'gini', 'gini2')].mean():>10.3f}"
                 f"{v[('jaccard', 'gini', 'entropy')].mean():>10.3f}{v[('jaccard', 'gini', 'gini2')].mean():>11.3f}"
                 f"{de.mean():>15.3f}{dg.mean():>16.3f}{(re - rg).mean():>+13.3f}")
        if n.startswith("pooled"):
            for lab, a, b in (("rho", v[("rho", "gini", "entropy")], v[("rho", "gini", "gini2")]),
                              ("Jaccard", v[("jaccard", "gini", "entropy")], v[("jaccard", "gini", "gini2")]),
                              ("|dRecall|", de, dg)):
                p = paired_p(a, b)
                L.append(f"  Wilcoxon, {lab} g-e vs g-g2 (paired, n={len(a)}): mean diff {np.mean(a - b):+.4f}, "
                         f"p = {p:.2g}")
            p = paired_p(re, rg)
            L.append(f"  Wilcoxon, recall entropy vs gini (signed, n={len(re)}): mean diff {np.mean(re - rg):+.4f}, p = {p:.2g}")
    L.append("rho = Spearman correlation of raw outlier scores; Jacc = Jaccard overlap of the top-k flags.")

    report = "\n".join(L)
    print(report)
    with open(os.path.join(OUT_RES, "mad_study.txt"), "w", encoding="utf-8") as fh:
        fh.write(report + "\n")

    keys = [k for k in trials[0] if k not in ("dataset", "trial")]
    with open(os.path.join(OUT_RES, "mad_study_per_trial.csv"), "w", encoding="utf-8") as fh:
        fh.write("dataset,trial," + ",".join("|".join(k) for k in keys) + "\n")
        for o in trials:
            fh.write(f"\"{o['dataset']}\",{o['trial']}," + ",".join(f"{o[k]:.6f}" for k in keys) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(data)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    w = 0.16
    for j, rule in enumerate(RULES):
        ms = [mean_se([o[("gini", rule, "recall@k")] for o in trials if o["dataset"] == n]) for n in names]
        ax.bar(np.arange(len(names)) + (j - 2) * w, [m for m, _ in ms], w, yerr=[1.96 * s for _, s in ms],
               label=rule, capsize=2)
    ax.set_xticks(np.arange(len(names)), names, rotation=15)
    ax.set_ylabel("flipped records recovered (recall@k)")
    ax.set_ylim(0, 1.15)
    ax.set_title(f"Recovery of {FLIP_RATE:.0%} flipped labels, Gini forest, {N_TRIALS} trials (95% CI)")
    ax.legend(fontsize=8, ncol=5, loc="upper center")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_FIG, "mad_recall.png"), dpi=150)
    print(f"Saved {OUT_RES}/mad_study.txt, {OUT_RES}/mad_study_per_trial.csv, {OUT_FIG}/mad_recall.png")
