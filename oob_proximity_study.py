"""WBC pilot: does out-of-bag (OOB) proximity fix the proximity outlier measure?

Four experiments on Wisconsin Breast Cancer (see README3_WBC_PILOT.md for hypotheses and results):
  A. robustness and forest size   B. duplicate rows as a cause of the benign MAD collapse
  C. planted label errors (ground truth)   D. held-out rows, label-free
plus E, an exploratory follow-up to C on the number of trees.
Every comparison is paired: both proximity definitions are read off the same forest.
"""
import os
import sys
from multiprocessing import Pool

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one thread per worker process

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import rankdata, spearmanr  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from proximity import compute_raw_outlier_scores, normalize_outlier_scores  # noqa: E402
from random_forest import load_wbc, train_forest  # noqa: E402

N_REPEATS = 50
SIZES = (100, 250, 500, 1000)   # experiment A, nested prefixes of one forest
N_TREES = 500                   # experiments B, C, D
NOISE = (0.05, 0.10)            # experiment C, fraction of each class whose label is flipped
N_REPEATS_E = 20                # experiment E (exploratory)
SIZES_E = (67, 500, 2000)       # 67 ~ 500 * 0.135, the jointly-OOB trees per pair at 500
OUT_DIR = "results"
VARIANTS = ("standard", "oob")


def leaf_matrix(trees, X):
    """Leaf id of every row of X in every tree, shape (n_rows, n_trees)."""
    out = np.empty((len(X), len(trees)), dtype=np.int64)
    for t, (tree, _) in enumerate(trees):
        stack = [(tree.root, np.arange(len(X)))]
        while stack:
            node, rows = stack.pop()
            if node.is_leaf_node():
                out[rows, t] = node.leaf_id
            else:
                left = X[rows, node.feature] <= node.threshold
                stack += [(node.left, rows[left]), (node.right, rows[~left])]
    return out


def leaf_votes(trees, leaves):
    """Class predicted by every tree for every row, read off a leaf matrix (same as tree.predict)."""
    value = {}
    for tree, _ in trees:
        stack = [tree.root]
        while stack:
            node = stack.pop()
            if node.is_leaf_node():
                value[node.leaf_id] = node.value
            else:
                stack += [node.left, node.right]
    ids = np.array(sorted(value))
    return np.array([value[i] for i in ids])[np.searchsorted(ids, leaves)]


def oob_mask(trees, n):
    mask = np.zeros((n, len(trees)), dtype=bool)
    for t, (_, oob) in enumerate(trees):
        mask[oob, t] = True
    return mask


def proximities(leaves, oob, sizes):
    """Yield (size, {variant: matrix}) at each prefix size; equals proximity.compute_proximity_matrix."""
    n, n_trees = leaves.shape
    shared, shared_oob, counted = (np.zeros((n, n)) for _ in range(3))
    for t in range(n_trees):
        same = leaves[:, t, None] == leaves[None, :, t]
        both = oob[:, t, None] & oob[None, :, t]
        shared += same
        shared_oob += same & both
        counted += both
        if t + 1 in sizes:
            p = np.divide(shared_oob, counted, out=np.zeros((n, n)), where=counted > 0)
            np.fill_diagonal(p, 1.0)
            yield t + 1, {"standard": shared / (t + 1), "oob": p}


def auc(score, positive):
    """P(random positive outranks random negative), ties counted half; nan if a group is empty."""
    n1, n0 = positive.sum(), (~positive).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    return (rankdata(score)[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def per_class_top(score, y, frac=0.05):
    """Boolean flags for the top `frac` of rows within each class (stable order on ties)."""
    flag = np.zeros(len(y), dtype=bool)
    for c in (0, 1):
        idx = np.where(y == c)[0]
        flag[idx[np.argsort(-score[idx], kind="stable")[:round(frac * len(idx))]]] = True
    return flag


def describe(prox, y):
    """Scale and flag-rate summary of the outlier measure for one proximity matrix."""
    raw = compute_raw_outlier_scores(prox, y)
    norm = normalize_outlier_scores(raw, y)
    mad = [np.median(np.abs(raw[y == c] - np.median(raw[y == c]))) for c in (0, 1)]
    top = np.argsort(-norm, kind="stable")[:round(0.05 * len(y))]
    return raw, norm, {
        "mad_benign": mad[0], "mad_malignant": mad[1],
        "mad_ratio": mad[1] / mad[0] if mad[0] > 0 else np.inf,
        "flag_gt3": np.mean(norm > 3), "flag_gt10": np.mean(norm > 10),
        "top5_benign_share": np.mean(y[top] == 0),
    }


def exp_a(r, X, y):
    X_tr, _, y_tr, _ = train_test_split(X, y, test_size=0.2, random_state=r)
    results = []
    for half in (0, 1):  # two independent forests on the same rows
        trees = train_forest(X_tr, y_tr, n_trees=max(SIZES), seed=[r, half])
        leaves, oob = leaf_matrix(trees, X_tr), oob_mask(trees, len(y_tr))
        results.append({(b, v): describe(p, y_tr) for b, ps in proximities(leaves, oob, SIZES)
                        for v, p in ps.items()})
    rows = []
    for key in results[0]:
        (raw1, _, d), (raw2, _, _) = results[0][key], results[1][key]
        f1, f2 = per_class_top(raw1, y_tr), per_class_top(raw2, y_tr)
        rel = [spearmanr(raw1[y_tr == c], raw2[y_tr == c])[0] for c in (0, 1)]
        rows.append({"repeat": r, "n_trees": key[0], "variant": key[1], **d,
                     "reliability_benign": rel[0], "reliability_malignant": rel[1],
                     "top5_jaccard": (f1 & f2).sum() / (f1 | f2).sum()})
    return rows


def exp_b(r, X, y):
    """Distinct rows vs. a random subset of the original rows with the same class counts."""
    rng = np.random.default_rng([r, 2])
    Xy = np.unique(np.column_stack([X, y]), axis=0)
    Xd, yd = Xy[:, :-1], Xy[:, -1].astype(int)
    counts = [round(0.8 * np.sum(yd == c)) for c in (0, 1)]
    rows = []
    for name, Xs, ys in (("with duplicates", X, y), ("distinct rows", Xd, yd)):
        idx = np.concatenate([rng.choice(np.where(ys == c)[0], counts[c], replace=False) for c in (0, 1)])
        Xi, yi = Xs[idx], ys[idx]
        trees = train_forest(Xi, yi, n_trees=N_TREES, seed=[r, 2])
        for _, ps in proximities(leaf_matrix(trees, Xi), oob_mask(trees, len(yi)), (N_TREES,)):
            for v, p in ps.items():
                rows.append({"repeat": r, "data": name, "variant": v, **describe(p, yi)[2]})
    return rows


def exp_c(r, X, y):
    rows = []
    for noise in NOISE:
        rng = np.random.default_rng([r, 3, round(noise * 100)])
        flipped = np.zeros(len(y), dtype=bool)
        for c in (0, 1):
            idx = np.where(y == c)[0]
            flipped[rng.choice(idx, round(noise * len(idx)), replace=False)] = True
        given = np.where(flipped, 1 - y, y)
        trees = train_forest(X, given, n_trees=N_TREES, seed=[r, 3])
        leaves, oob = leaf_matrix(trees, X), oob_mask(trees, len(y))
        scores = {}
        for _, ps in proximities(leaves, oob, (N_TREES,)):
            for v, p in ps.items():
                raw, norm, _ = describe(p, given)
                scores[f"{v}, normalized"] = norm
                scores[f"{v}, raw"] = raw
        # Baseline that needs no proximities: share of OOB votes against the given label
        votes = leaf_votes(trees, leaves)
        scores["OOB vote baseline"] = np.sum((votes != given[:, None]) & oob, axis=1) / oob.sum(axis=1)
        k = flipped.sum()
        for name, s in scores.items():
            top = np.argsort(-s, kind="stable")[:k]
            rows.append({"repeat": r, "noise": noise, "score": name,
                         "auc_within_class": np.mean([auc(s[given == c], flipped[given == c]) for c in (0, 1)]),
                         "auc_pooled": auc(s, flipped), "precision_at_k": flipped[top].mean()})
    return rows


def exp_d(r, X, y):
    """Held-out rows, scored against their *predicted* class, so the true label is never used."""
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=r)
    trees = train_forest(X_tr, y_tr, n_trees=N_TREES, seed=[r, 4])
    l_tr, l_te, oob = leaf_matrix(trees, X_tr), leaf_matrix(trees, X_te), oob_mask(trees, len(y_tr))
    p1 = leaf_votes(trees, l_te).mean(axis=1)
    pred = (p1 > 0.5).astype(int)
    wrong = pred != y_te
    shared, shared_oob = (np.zeros((len(y_te), len(y_tr))) for _ in range(2))
    for t in range(N_TREES):
        same = l_te[:, t, None] == l_tr[None, :, t]
        shared += same
        shared_oob += same & oob[None, :, t]
    prox = {"standard": shared / N_TREES, "oob": shared_oob / oob.sum(axis=1)}
    rows = []
    scores = {"vote margin baseline": -np.abs(2 * p1 - 1)}
    for v, p in prox.items():
        ss = np.array([np.sum(p[i, y_tr == pred[i]] ** 2) for i in range(len(pred))])
        n_c = np.array([np.sum(y_tr == c) for c in pred])
        scores[v] = n_c / np.maximum(ss, 1e-12)
    for name, s in scores.items():
        rows.append({"repeat": r, "score": name, "n_errors": wrong.sum(), "auc": auc(s, wrong)})
    return rows


def exp_e(r, X, y):
    """Exploratory, added after seeing C: is OOB worse only because it averages fewer trees, or
    because of a bug here? Vary the tree count, and repeat on scikit-learn's forest as a cross-check."""
    if r >= N_REPEATS_E:
        return []
    from sklearn.ensemble import RandomForestClassifier
    rng = np.random.default_rng([r, 3, 5])  # same flips as experiment C at 5%
    flipped = np.zeros(len(y), dtype=bool)
    for c in (0, 1):
        idx = np.where(y == c)[0]
        flipped[rng.choice(idx, round(0.05 * len(idx)), replace=False)] = True
    given = np.where(flipped, 1 - y, y)
    trees = train_forest(X, given, n_trees=max(SIZES_E), seed=[r, 5])
    skl = RandomForestClassifier(max(SIZES_E), max_features=3, random_state=r).fit(X, given)
    skl_oob = np.ones((len(y), max(SIZES_E)), dtype=bool)
    for t, idx in enumerate(skl.estimators_samples_):
        skl_oob[idx, t] = False
    rows = []
    for name, leaves, oob in (("this repo", leaf_matrix(trees, X), oob_mask(trees, len(y))),
                              ("scikit-learn", skl.apply(X), skl_oob)):
        for b, ps in proximities(leaves, oob, SIZES_E):
            for v, p in ps.items():
                s = compute_raw_outlier_scores(p, given)
                rows.append({"repeat": r, "forest": name, "variant": v, "n_trees": b,
                             "auc_within_class": np.mean([auc(s[given == c], flipped[given == c]) for c in (0, 1)])})
    return rows


EXPERIMENTS = {"a_forest_size": exp_a, "b_duplicates": exp_b, "c_label_noise": exp_c, "d_held_out": exp_d,
               "e_tree_count": exp_e}


def mean_range(v, digits=3):
    """Mean with the central 95% of repetitions (not a confidence interval)."""
    lo, hi = np.percentile(v, [2.5, 97.5])
    return f"{np.mean(v):.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def summarize(frames):
    out = [f"{N_REPEATS} repetitions. Cells: mean [2.5th, 97.5th percentile over repetitions]; "
           "mad_ratio: median instead of mean."]

    def table(df, keys, cols):
        g = df.groupby(keys, sort=False)
        return pd.DataFrame({c: g[c].apply(
            lambda v, c=c: mean_range(v) if c != "mad_ratio" else
            "{:.1f} [{:.1f}, {:.1f}]".format(*np.percentile(v, [50, 2.5, 97.5], method="nearest"))) for c in cols}).to_string()

    def paired(df, keys, col, name, a, b):
        """Paired difference a - b, and how many repetitions favour each side."""
        w = df[df[name].isin([a, b])].pivot_table(index=["repeat"] + keys, columns=name, values=col)
        lines = []
        if col == "mad_ratio":  # can be infinite (benign MAD of 0), so compare by quotient and median
            q = w[a] / w[b]
            for k, v in q.groupby(keys):
                lo, mid, hi = np.percentile(v, [2.5, 50, 97.5], method="nearest")
                lines.append(f"  {col}, {keys} {k}: {a} / {b} = median {mid:.2f} [{lo:.2f}, {hi:.2f}]; "
                             f"higher/tie/lower in {np.sum(v > 1)}/{np.sum(v == 1)}/{np.sum(v < 1)}")
            return lines
        d = (w[a] - w[b]).dropna()
        for k, v in (d.groupby(keys) if keys else [("all", d)]):
            lines.append(f"  {col}, {keys or ''} {k}: {a} - {b} = {mean_range(v)}; "
                         f"higher/tie/lower in {np.sum(v > 0)}/{np.sum(v == 0)}/{np.sum(v < 0)}")
        return lines

    a, b, c, d, e = (frames[k] for k in EXPERIMENTS)
    scale = ["mad_benign", "mad_malignant", "mad_ratio", "flag_gt3", "flag_gt10", "top5_benign_share"]
    out += ["", "## A. Forest size", table(a, ["n_trees", "variant"], scale), "",
            table(a, ["n_trees", "variant"], ["reliability_benign", "reliability_malignant", "top5_jaccard"])]
    zero = a[a.mad_benign == 0].groupby(["n_trees", "variant"]).size()
    out.append(f"  repetitions with a benign MAD of exactly 0: {zero.to_dict() or 'none'}")
    for col in ("mad_ratio", "flag_gt3", "reliability_benign", "reliability_malignant"):
        out += paired(a, ["n_trees"], col, "variant", "oob", "standard")
    out += ["", f"## B. Duplicate rows ({N_TREES} trees, equal class counts)", table(b, ["data", "variant"], scale)]
    for col in ("mad_ratio", "flag_gt3"):
        out += paired(b, ["variant"], col, "data", "distinct rows", "with duplicates")
    out += ["", f"## C. Planted label errors ({N_TREES} trees)",
            table(c, ["noise", "score"], ["auc_within_class", "auc_pooled", "precision_at_k"])]
    for col in ("auc_within_class", "precision_at_k"):
        out += paired(c, ["noise"], col, "score", "oob, normalized", "standard, normalized")
        out += paired(c, ["noise"], col, "score", "oob, normalized", "OOB vote baseline")
    ok = d.dropna(subset=["auc"])
    out += ["", f"## D. Held-out rows, label-free ({N_TREES} trees)",
            f"{ok.repeat.nunique()} of {N_REPEATS} splits have at least one error; "
            f"mean errors per split {d.groupby('repeat').n_errors.first().mean():.2f}", table(ok, ["score"], ["auc"])]
    out += paired(ok, [], "auc", "score", "oob", "standard")
    out += paired(ok, [], "auc", "score", "oob", "vote margin baseline")
    out += ["", f"## E. Exploratory: tree count and cross-check, 5% label errors ({N_REPEATS_E} repetitions)",
            table(e, ["forest", "variant", "n_trees"], ["auc_within_class"])]
    for forest, g in e.groupby("forest", sort=False):
        out += [f" {forest}:"] + paired(g, ["n_trees"], "auc_within_class", "variant", "oob", "standard")
    return "\n".join(out)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    only = sys.argv[1:]  # e.g. "e_tree_count" to rerun one experiment, "summary" to rebuild the tables
    if only != ["summary"]:
        X, y = load_wbc(verbose=True)
        with Pool() as pool:
            for name, fn in EXPERIMENTS.items():
                if only and name not in only:
                    continue
                reps = pool.starmap(fn, [(r, X, y) for r in range(N_REPEATS)], chunksize=1)
                pd.DataFrame([row for rep in reps for row in rep]).to_csv(
                    os.path.join(OUT_DIR, f"oob_proximity_{name}.csv"), index=False, float_format="%.6f")
                print(f"finished {name}", flush=True)
    frames = {k: pd.read_csv(os.path.join(OUT_DIR, f"oob_proximity_{k}.csv")) for k in EXPERIMENTS}
    report = summarize(frames)
    print(report)
    with open(os.path.join(OUT_DIR, "oob_proximity_study.txt"), "w") as fh:
        fh.write(report + "\n")
