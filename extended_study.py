import gc
import math
import os
import sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # before numpy: else each worker reserves ~1 GB for unused threads
from collections import Counter
from multiprocessing import Pool
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr
from sklearn.datasets import load_iris, load_wine, load_breast_cancer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from decision_tree import bootstrap_indices
from random_forest import load_wbc
from split_criteria import CriterionTree
from proximity import compute_raw_outlier_scores, normalize_outlier_scores
from mad_study import dedup, evaluate, load_glass

# Extended study for the combined paper: the questions of Parts 1-3 on ten datasets.
#   accuracy   Breiman (2001) Section 4 protocol, Gini and entropy, with and without duplicates
#   splits     share of nodes where entropy would choose another split than Gini
#   mad_gap    between-class MAD ratio over 20 seeds, with a size-matched control for WBC
#   redraw     effect of nodes where all drawn features are constant; errors on test rows with a copy in training
#   oracle     ceiling on recall for any rule that keeps the within-class order of the scores
#   alternatives  three definitions of the outlier score and two scores that use the other classes
#   oob        the self-proximity term under out-of-bag proximities, the default of the R package
#   dna        Breiman and Cutler's DNA mislabelling example (about 2 minutes)
#   recovery   recovery of flipped labels under nine conditions
# FastTree grows the same trees as CriterionTree (checked in self_check), only faster.
N_REPEATS, N_TRIALS, N_TREES, N_WORKERS = 100, 20, 100, 5
OUT = "results"


class FastTree(CriterionTree):
    """CriterionTree with the split search vectorised over thresholds."""

    def _scores(self, counts, n):
        ps = counts / n[:, None]
        if self.criterion == "gini":
            return 1.0 - np.sum(ps ** 2, axis=1)
        return -np.sum(ps * np.log2(np.where(ps > 0, ps, 1.0)), axis=1)

    def _best_split(self, X, y, feat_idxs):
        n, best = len(y), (-1, None, None)
        parent = self._impurity(y)
        onehot = (y[:, None] == np.arange(y.max() + 1)).astype(float)  # not np.eye(k)[y]: it leaks on Python 3.14
        total = onehot.sum(axis=0)
        for f in feat_idxs:
            order = np.argsort(X[:, f], kind="stable")
            col = X[order, f]
            pos = np.nonzero(col[1:] != col[:-1])[0]
            if len(pos) == 0:
                continue
            left, n_l = np.cumsum(onehot[order], axis=0)[pos], pos + 1
            gain = parent - ((n_l / n) * self._scores(left, n_l) + ((n - n_l) / n) * self._scores(total - left, n - n_l))
            i = np.argmax(gain)
            if gain[i] > best[0]:
                best = (gain[i], f, col[pos[i]])
        return best[1], best[2]

    def apply(self, X):
        """Leaf id and leaf label of every row of X."""
        leaf, label = np.empty(len(X), dtype=int), np.empty(len(X), dtype=int)
        stack = [(self.root, np.arange(len(X)))]
        while stack:
            node, idx = stack.pop()
            if node.is_leaf_node():
                leaf[idx], label[idx] = node.leaf_id, node.value
            else:
                left = X[idx, node.feature] <= node.threshold
                stack += [(node.left, idx[left]), (node.right, idx[~left])]
        return leaf, label


class AuditTree(FastTree):
    """Gini tree that records at every internal node whether entropy would choose the same split."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.log = []

    def _best_split(self, X, y, feat_idxs):
        g = super()._best_split(X, y, feat_idxs)
        self.criterion, self._impurity = "entropy", self._entropy
        e = super()._best_split(X, y, feat_idxs)
        self.criterion, self._impurity = "gini", self._gini
        if g[0] is not None:
            self.log.append((len(y), g != e))
        return g


class RedrawTree(FastTree):
    """If every drawn feature is constant at a node, keep drawing others until one can split it. The Part 1 tree
    stops there instead and leaves an impure leaf, which matters most for F = 1."""

    def _best_split(self, X, y, feat_idxs):
        best = super()._best_split(X, y, feat_idxs)
        if best[0] is None:
            for f in self.rng.permutation(np.setdiff1d(np.arange(X.shape[1]), feat_idxs)):
                best = super()._best_split(X, y, [f])
                if best[0] is not None:
                    break
        return best


def grow(X, y, m, seed, criterion="gini", n_trees=N_TREES, cls=FastTree):
    """Same random-number calls as split_criteria.train_forest."""
    rng = np.random.default_rng(seed)
    trees = []
    for _ in range(n_trees):
        idx, oob = bootstrap_indices(len(y), rng)
        tree = cls(n_features=m, rng=rng, criterion=criterion)
        tree.fit(X[idx], y[idx])
        tree.in_bag = np.bincount(idx, minlength=len(y))
        trees.append((tree, oob))
    return trees


def vote(labels):
    """Majority vote per column; ties go to the class voted first, as in random_forest.forest_predict."""
    return np.array([Counter(col).most_common(1)[0][0] for col in labels.T.tolist()])


def accuracy_repeat(name, X, y, r):
    """One repetition of Breiman's protocol for both criteria (errors as fractions)."""
    f_high = int(math.log2(X.shape[1]) + 1)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.1, random_state=r)
    rec = {"dataset": name, "repeat": r}
    for crit in ("gini", "entropy"):
        runs = {}
        for f in (1, f_high):
            trees = grow(X_tr, y_tr, f, r, crit)
            test = np.mean(vote(np.array([t.apply(X_te)[1] for t, _ in trees])) != y_te)
            votes, tree_err = [[] for _ in y_tr], []
            for t, oob in trees:
                pred = t.apply(X_tr[oob])[1]
                tree_err.append(np.mean(pred != y_tr[oob]))
                for i, p in zip(oob, pred.tolist()):
                    votes[i].append(p)
            seen = [i for i, v in enumerate(votes) if v]
            oob_err = 1 - np.mean([Counter(votes[i]).most_common(1)[0][0] == y_tr[i] for i in seen])
            runs[f] = (test, oob_err, np.mean(tree_err))
        best = 1 if runs[1][1] <= runs[f_high][1] else f_high
        rec |= {f"{crit} selection": runs[best][0], f"{crit} single": runs[1][0], f"{crit} one tree": runs[best][2]}
    return rec


def redraw_repeat(name, X, y, r):
    """Breiman's protocol for Gini forests of RedrawTrees, plus where the Part 1 forest errs: test rows with an
    identical copy in the training set (twins) against the others."""
    f_high = int(math.log2(X.shape[1]) + 1)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.1, random_state=r)
    rec, oob_err = {"dataset": name, "repeat": r}, {}
    for f in (1, f_high):
        trees = grow(X_tr, y_tr, f, r, cls=RedrawTree)
        rec[f"F={'1' if f == 1 else 'high'}"] = np.mean(vote(np.array([t.apply(X_te)[1] for t, _ in trees])) != y_te)
        votes = [[] for _ in y_tr]
        for t, oob in trees:
            for i, p in zip(oob, t.apply(X_tr[oob])[1].tolist()):
                votes[i].append(p)
        oob_err[f] = np.mean([Counter(v).most_common(1)[0][0] != c for v, c in zip(votes, y_tr) if v])
    rec["selection"] = rec["F=1"] if oob_err[1] <= oob_err[f_high] else rec["F=high"]
    trees = grow(X_tr, y_tr, 1, r)
    rec["impure leaves F=1"] = np.mean([np.any(t.apply(X_tr)[1][in_bag] != y_tr[in_bag]) for t, oob in trees
                                        for in_bag in [np.setdiff1d(np.arange(len(y_tr)), oob)]])
    wrong = vote(np.array([t.apply(X_te)[1] for t, _ in trees])) != y_te
    twin = np.array([np.any(np.all(X_tr == x, axis=1)) for x in X_te])
    return rec | {"twins": twin.sum(), "twins wrong": wrong[twin].sum(), "others": (~twin).sum(), "others wrong": wrong[~twin].sum()}


def oracle_trial(name, X, y, t):
    """Best recall@k that any rule keeping the within-class order could reach, by choosing how many records to flag
    in each class with knowledge of the flips (dynamic programme over classes)."""
    out = []
    for cond, boundary in (("base", False), ("boundary", True)):
        yf, mask = flip(X, y, 0.05, np.random.default_rng(t), boundary)
        raw = compute_raw_outlier_scores(proximity(grow(X, yf, sqrt_m(X), t), X), yf)
        k = mask.sum()
        best = np.full(k + 1, -np.inf)
        best[0] = 0
        for c in np.unique(yf):
            i = np.where(yf == c)[0]
            hits = np.concatenate([[0], np.cumsum(mask[i[np.argsort(-raw[i], kind="stable")]])])[:k + 1]
            best = np.array([max(best[j - a] + hits[a] for a in range(min(j, len(hits) - 1) + 1)) for j in range(k + 1)])
        out.append({"dataset": name, "trial": t, "condition": cond, "oracle": best[k] / k})
    return out


def split_audit(name, X, y):
    f = int(math.log2(X.shape[1]) + 1)
    log = np.array([e for t, _ in grow(X, y, f, 0, cls=AuditTree) for e in t.log])
    n, dis = log[:, 0], log[:, 1]
    return {"dataset": name, "F": f, "nodes": len(n), "disagree": dis.mean(),
            "disagree n<10": dis[n < 10].mean(), "disagree n>=50": dis[n >= 50].mean()}


def proximity(trees, X, oob_only=False):
    """Share of trees in which two rows share a leaf; oob_only counts only trees where both rows are out-of-bag."""
    n = len(X)
    hit, seen = np.zeros((n, n)), np.zeros((n, n))
    for t, oob in trees:
        leaf = t.apply(X)[0]
        same = leaf[:, None] == leaf[None, :]
        if oob_only:
            out = np.zeros(n, dtype=bool)
            out[oob] = True
            both = out[:, None] & out[None, :]
            same &= both
            seen += both
        hit += same
    P = np.divide(hit, seen, out=np.zeros((n, n)), where=seen > 0) if oob_only else hit / len(trees)
    np.fill_diagonal(P, 1.0)
    return P


def sqrt_m(X):
    return max(1, int(math.sqrt(X.shape[1])))


def mad_gap(name, X, y, seed, size_matched_to=None):
    """Ratio of largest to smallest class MAD on clean labels. size_matched_to: class sizes to subsample to,
    which shrinks the data like de-duplication does but keeps most of its duplicates."""
    if size_matched_to is not None:
        rng = np.random.default_rng(seed)
        keep = np.concatenate([rng.choice(np.where(y == c)[0], k, replace=False) for c, k in enumerate(size_matched_to)])
        X, y = X[keep], y[keep]
    raw = compute_raw_outlier_scores(proximity(grow(X, y, sqrt_m(X), seed), X), y)
    mads = [np.median(np.abs(raw[y == c] - np.median(raw[y == c]))) for c in np.unique(y)]
    return {"dataset": name, "seed": seed, "unique share of smallest-MAD class": len(np.unique(X[y == np.argmin(mads)], axis=0))
            / np.sum(y == np.argmin(mads)), "min MAD": min(mads), "max MAD": max(mads),
            "ratio": max(mads) / min(mads) if min(mads) > 1e-9 else np.inf,
            "flagged >3": np.mean(normalize_outlier_scores(raw, y) > 3)}


def flip(X, y, rate, rng, boundary=False):
    """Flip round(rate * n) labels. Random: any record, any other class (as in mad_study). Boundary: records among
    the 25% closest to another class (nearest-neighbour distance ratio), given that neighbour's class."""
    k, n_cls = max(1, round(rate * len(y))), y.max() + 1
    yf = y.copy()
    if boundary:
        Z = (X - X.mean(axis=0)) / np.where(X.std(axis=0) > 0, X.std(axis=0), 1)
        D = np.sqrt(((Z[:, None] - Z[None]) ** 2).sum(axis=2))
        np.fill_diagonal(D, np.inf)
        same = y[:, None] == y[None]
        other = np.where(same, np.inf, D)
        margin = other.min(axis=1) / np.where(same, D, np.inf).min(axis=1)
        idx = rng.choice(np.argsort(margin, kind="stable")[:max(k, len(y) // 4)], k, replace=False)
        yf[idx] = y[other.argmin(axis=1)[idx]]
    else:
        idx = rng.choice(len(y), k, replace=False)
        yf[idx] = (y[idx] + rng.integers(1, n_cls, size=k)) % n_cls
    mask = yf != y
    assert mask.sum() == k
    return yf, mask


def quota_mismatch(yf, mask):
    """How far the flips are from being spread over the (observed) classes in proportion to class size, 0 to 1.
    The percentile rule flags about the same share of every class, so it should lose recall when this is high."""
    k = yf.max() + 1
    return 0.5 * np.abs(np.bincount(yf[mask], minlength=k) / mask.sum() - np.bincount(yf, minlength=k) / len(yf)).sum()


def recovery_trial(name, X, y, t):
    """One trial under every condition -> (rows of metrics per condition and rule, score correlations)."""
    rows, raws, m = [], {}, sqrt_m(X)

    def add(cond, P, yf, mask):
        raws[cond] = compute_raw_outlier_scores(P, yf)
        for rule, met in evaluate(raws[cond], yf, mask).items():
            rows.append({"dataset": name, "trial": t, "condition": cond, "rule": rule} | met)

    yf, mask = flip(X, y, 0.05, np.random.default_rng(t))
    forest = grow(X, yf, m, t, n_trees=300)
    add("base", proximity(forest[:N_TREES], X), yf, mask)
    add("300 trees", proximity(forest, X), yf, mask)
    add("40 trees", proximity(forest[:40], X), yf, mask)  # control for OOB: the same number of trees per pair
    add("300 trees, OOB", proximity(forest, X, oob_only=True), yf, mask)  # a pair is jointly out-of-bag in ~1 of 7 trees
    add("entropy", proximity(grow(X, yf, m, t, "entropy"), X), yf, mask)
    add("gini2", proximity(grow(X, yf, m, t + 10_000), X), yf, mask)
    rho = {"dataset": name, "trial": t, "rho entropy": spearmanr(raws["base"], raws["entropy"]).statistic,
           "rho gini2": spearmanr(raws["base"], raws["gini2"]).statistic, "mismatch base": quota_mismatch(yf, mask)}
    for cond, rate, boundary in (("10% flipped", 0.10, False), ("20% flipped", 0.20, False), ("boundary", 0.05, True)):
        yf, mask = flip(X, y, rate, np.random.default_rng(t), boundary)
        add(cond, proximity(grow(X, yf, m, t), X), yf, mask)
        rho[f"mismatch {cond}"] = quota_mismatch(yf, mask)
    return rows, rho


def recall_with_ties(score, mask):
    """Expected recall@k when records tied at the cutoff are flagged at random."""
    k = mask.sum()
    cut = np.sort(score)[-k]
    above, tied = score > cut, score == cut
    return (mask[above].sum() + mask[tied].mean() * (k - above.sum())) / k


def raw_without_self(P, y):
    """Breiman's raw score without the record's proximity to itself; a sum of zero counts as one shared leaf."""
    P2 = np.where(y[:, None] == y[None], P, 0) ** 2
    np.fill_diagonal(P2, 0)
    return np.bincount(y)[y] / np.maximum(P2.sum(axis=1), 1 / N_TREES ** 2)


def fortran_proximity(trees, X):
    """Proximity as in Breiman and Cutler's Fortran (comprox): a pair counts when it shares a leaf with one record in the
    bag and the other out of it, weighted by 1 / in-bag size of the leaf. No self-proximity."""
    P, rows = np.zeros((len(X), len(X))), np.arange(len(X))
    for tree, _ in trees:
        leaf = np.unique(tree.apply(X)[0], return_inverse=True)[1]
        size = np.bincount(leaf, weights=tree.in_bag)
        inside = tree.in_bag > 0
        A = csr_matrix((inside / np.maximum(size[leaf], 1), (rows, leaf)))
        B = csr_matrix(((~inside).astype(float), (rows, leaf)))
        P += (A @ B.T).toarray()
    return P + P.T


def fortran_scores(P, y):
    """(raw, final) outlier measure as in comprox and locateout: mean absolute deviation, clipped at 5 medians."""
    s = np.where(y[:, None] == y[None], P ** 2, 0).sum(axis=1)
    raw = len(y) / np.where(s == 0, 1, s)
    final = np.zeros(len(y))
    for c in np.unique(y):
        i = y == c
        med = np.sort(raw[i])[(1 + i.sum()) // 2 - 1]
        final[i] = (raw[i] - med) / (np.minimum(np.abs(raw[i] - med), 5 * med).mean() or 1.0)  # zero spread: unscaled
    return raw, final


def every_score(trees, X, yf, mask):
    """name -> (recall@k, AUROC) for all scores and rules on one forest, and records over 2.73 for three definitions."""
    against, votes = np.zeros(len(yf)), np.zeros(len(yf))
    for tree, oob in trees:
        against[oob] += tree.apply(X[oob])[1] != yf[oob]
        votes[oob] += 1
    P, F = proximity(trees, X), fortran_proximity(trees, X)
    raw_f, final_f = fortran_scores(F, yf)

    def contrast(Q):
        Q2 = Q ** 2
        np.fill_diagonal(Q2, 0)
        return np.where(yf[:, None] != yf[None], Q2, 0).sum(axis=1) / np.maximum(Q2.sum(axis=1), 1e-12)

    out = {n: (recall_with_ties(v, mask), roc_auc_score(mask, v)) for n, v in (
        ("out-of-bag vote", against / np.maximum(votes, 1)), ("proximity contrast", contrast(P)),
        ("proximity contrast, Fortran", contrast(F)), ("Fortran measure", final_f))}
    over = {}
    for tag, raw, final in (("", compute_raw_outlier_scores(P, yf), None), (", no self", raw_without_self(P, yf), None),
                            (", Fortran", raw_f, final_f)):
        out |= {rule + tag: (m["recall@k"], m["auroc"]) for rule, m in evaluate(raw, yf, mask).items()}
        final = normalize_outlier_scores(raw, yf) if final is None else final
        over |= {"switched over 2.73" + tag: (final[mask] > 2.73).sum(), "unswitched over 2.73" + tag: (final[~mask] > 2.73).sum()}
    return out, over


def alternative_trial(name, X, y, t):
    """Every score and rule on the forests of the "base" and "boundary" conditions. The out-of-bag vote (share against the
    given label) and the proximity contrast (share of squared proximity in other classes) also use the other classes."""
    rows = []
    for cond, boundary in (("base", False), ("boundary", True)):
        yf, mask = flip(X, y, 0.05, np.random.default_rng(t), boundary)
        out, _ = every_score(grow(X, yf, sqrt_m(X), t), X, yf, mask)
        rows += [{"dataset": name, "trial": t, "condition": cond, "score": n, "recall@k": a, "auroc": b} for n, (a, b) in out.items()]
    return rows


def dna_trial(X, y, t):
    """Breiman and Cutler's mislabelling example: 100 of 2,000 DNA cases switched, cutoff 2.73, plus every rule and score."""
    yf, mask = flip(X, y, 0.05, np.random.default_rng(t))
    out, over = every_score(grow(X, yf, sqrt_m(X), t), X, yf, mask)
    return {"trial": t} | over | {n: a for n, (a, _) in out.items()}


def oob_trial(name, X, y, t):
    """The R package's default, out-of-bag proximities (300 trees), with and without the self-proximity term."""
    yf, mask = flip(X, y, 0.05, np.random.default_rng(t))
    P = proximity(grow(X, yf, sqrt_m(X), t, n_trees=300), X, oob_only=True)
    np.fill_diagonal(P, 1)
    return [{"dataset": name, "trial": t, "score": rule + tag, "recall@k": m["recall@k"], "auroc": m["auroc"]}
            for tag, raw in (("", compute_raw_outlier_scores(P, yf)), (", no self", raw_without_self(P, yf)))
            for rule, m in evaluate(raw, yf, mask).items()]


def dna_scores(X, y):
    """Sum of squared same-class proximities, without self, of every DNA case in one forest (for the figure)."""
    yf, mask = flip(X, y, 0.05, np.random.default_rng(0))
    return pd.DataFrame({"switched": mask, "S": np.bincount(yf)[yf] / raw_without_self(proximity(grow(X, yf, sqrt_m(X), 0), X), yf)})


def load_dna():
    """StatLog DNA (OpenML 40670, 60 four-valued sites as 180 indicators); the first 2,000 rows as the training set."""
    from sklearn.datasets import fetch_openml
    d = fetch_openml(data_id=40670, as_frame=False)
    return np.asarray(d.data, dtype=float)[:2000], np.unique(d.target, return_inverse=True)[1][:2000]


def load_all():
    """name -> (X, y) as published (complete rows only)."""
    from ucimlrepo import fetch_ucirepo

    def uci(i):
        d = fetch_ucirepo(id=i).data
        label = d.targets.iloc[:, 0].astype(str)
        ok = (d.features.notna().all(axis=1) & (label != "204")).to_numpy()  # Vehicle has one malformed row, class "204"
        return d.features.to_numpy(dtype=float)[ok], label.to_numpy()[ok]

    raw = {"WBC": load_wbc(), "WDBC": load_breast_cancer(return_X_y=True), "Glass": load_glass(),
           "Wine": load_wine(return_X_y=True), "Iris": load_iris(return_X_y=True), "Sonar": uci(151),
           "Ionosphere": uci(52), "Vehicle": uci(149), "Ecoli": uci(39), "Heart": uci(145)}
    return {n: (X, np.unique(y, return_inverse=True)[1]) for n, (X, y) in raw.items()}


def same_tree(a, b):
    if a.is_leaf_node() or b.is_leaf_node():
        return a.is_leaf_node() and b.is_leaf_node() and a.value == b.value
    return (a.feature, a.threshold) == (b.feature, b.threshold) and same_tree(a.left, b.left) and same_tree(a.right, b.right)


def self_check():
    """FastTree must grow exactly the trees of CriterionTree."""
    for X, y in (load_iris(return_X_y=True), load_wine(return_X_y=True), load_glass()):
        y = np.unique(y, return_inverse=True)[1]
        for crit in ("gini", "entropy"):
            fast = grow(X, y, 3, 1, crit, 15)
            slow = grow(X, y, 3, 1, crit, 15, CriterionTree)
            assert all(same_tree(a.root, b.root) for (a, _), (b, _) in zip(fast, slow)), crit
            assert all(np.array_equal(a.apply(X)[1], b.predict(X)) for (a, _), (b, _) in zip(fast, slow))
    P = np.array([[1, .5, .2], [.5, 1, 0], [.2, 0, 1]])
    assert np.allclose(raw_without_self(P, np.array([0, 0, 1])), [8, 8, 10_000])
    X, y = load_iris(return_X_y=True)
    trees, slow = grow(X, y, 2, 0, n_trees=3), np.zeros((150, 150))
    for tree, _ in trees:
        leaf = tree.apply(X)[0]
        for a in range(150):
            for b in range(150):
                if leaf[a] == leaf[b] and tree.in_bag[a] > 0 and tree.in_bag[b] == 0:
                    slow[a, b] += 1 / tree.in_bag[leaf == leaf[a]].sum()
    assert np.allclose(fortran_proximity(trees, X), slow + slow.T)
    flips = np.array([True, True, False, False])
    assert recall_with_ties(np.array([3., 1., 1., 0.]), flips) == 0.75 and recall_with_ties(np.array([3., 2., 1., 0.]), flips) == 1


def call(job):
    res = job[0](*job[1:])
    gc.collect()  # trees hold reference cycles
    return res


if __name__ == "__main__":
    self_check()
    print("self-check ok", flush=True)
    full = load_all()
    clean = {n: dedup(X, y) for n, (X, y) in full.items()}
    pd.DataFrame([{"dataset": n, "rows": len(full[n][1]), "unique rows": len(y), "features": X.shape[1],
                   "classes": y.max() + 1, "smallest class": np.bincount(y).min(), "largest class": np.bincount(y).max()}
                  for n, (X, y) in clean.items()]).to_csv(f"{OUT}/extended_datasets.csv", index=False)
    changed = [n for n in full if len(full[n][1]) != len(clean[n][1])]
    by_version = [(n, *full[n]) for n in full] + [(f"{n} (dedup)", *clean[n]) for n in changed]
    jobs = {
        "accuracy": [(accuracy_repeat, *v, r) for v in by_version for r in range(N_REPEATS)],
        "splits": [(split_audit, *v) for v in by_version],
        "mad_gap": [(mad_gap, *v, s) for v in by_version for s in range(N_TRIALS)]
                   + [(mad_gap, "WBC (size-matched)", *full["WBC"], s, np.bincount(clean["WBC"][1])) for s in range(N_TRIALS)],
        "redraw": [(redraw_repeat, *v, r) for v in by_version for r in range(N_REPEATS)],
        "oracle": [(oracle_trial, n, *clean[n], t) for n in clean for t in range(N_TRIALS)],
        "alternatives": [(alternative_trial, n, *clean[n], t) for n in clean for t in range(N_TRIALS)],
        "oob": [(oob_trial, n, *clean[n], t) for n in clean for t in range(10)],
        "dna": [(dna_trial, *load_dna(), t) for t in range(10)],
        "dna_scores": [(dna_scores, *load_dna())],
        "recovery": [(recovery_trial, n, *clean[n], t) for n in clean for t in range(N_TRIALS)],
    }
    with Pool(N_WORKERS, maxtasksperchild=40) as pool:
        for part in sys.argv[1:] or jobs:  # name parts on the command line to run only those
            res = pool.map(call, jobs[part], chunksize=1)
            if part == "recovery":
                pd.DataFrame([rho for _, rho in res]).to_csv(f"{OUT}/extended_rho.csv", index=False)
                res = [row for rows, _ in res for row in rows]
            if part in ("oracle", "alternatives", "oob"):
                res = [row for rows in res for row in rows]
            (res[0] if part == "dna_scores" else pd.DataFrame(res)).to_csv(f"{OUT}/extended_{part}.csv", index=False)
            print("saved", part, flush=True)
