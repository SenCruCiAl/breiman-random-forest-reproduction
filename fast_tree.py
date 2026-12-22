"""Part 3: compiled split search for the Part 2 tree. Same algorithm, arithmetic and random draws as
split_criteria.CriterionTree (tests check that the trees match); only the inner loop is faster."""
import math

import numpy as np
from numba import njit

from decision_tree import bootstrap_indices
from split_criteria import CriterionTree


@njit(cache=True)
def _impurity(counts, n, entropy):
    total = 0.0
    for c in counts:
        if c > 0:
            p = c / n
            total += p * math.log2(p) if entropy else p * p
    return -total if entropy else 1.0 - total


@njit(cache=True)
def best_split(X, y, feats, n_classes, entropy):
    n = len(y)
    parent_counts = np.zeros(n_classes, np.int64)
    for v in y:
        parent_counts[v] += 1
    parent = _impurity(parent_counts, n, entropy)
    best, best_feat, best_thr = -1.0, -1, 0.0
    for f in feats:
        col = X[:, f]
        order = np.argsort(col)
        left = np.zeros(n_classes, np.int64)
        for i in range(n - 1):
            left[y[order[i]]] += 1
            if col[order[i]] == col[order[i + 1]]:
                continue
            nl = i + 1
            nr = n - nl
            child = (nl / n) * _impurity(left, nl, entropy) + (nr / n) * _impurity(parent_counts - left, nr, entropy)
            if parent - child > best:
                best, best_feat, best_thr = parent - child, f, col[order[i]]
    return best_feat, best_thr


@njit(cache=True)
def _add_tree(leaf, oob, shared, shared_oob, counted):
    n = len(leaf)
    for i in range(n):
        for j in range(n):
            same = leaf[i] == leaf[j]
            shared[i, j] += same
            if oob[i] and oob[j]:
                counted[i, j] += 1
                shared_oob[i, j] += same


def proximities(leaves, oob, sizes):
    """Compiled version of oob_proximity_study.proximities (tests check that they agree)."""
    n, n_trees = leaves.shape
    shared, shared_oob, counted = (np.zeros((n, n)) for _ in range(3))
    for t in range(n_trees):
        _add_tree(leaves[:, t].copy(), oob[:, t].copy(), shared, shared_oob, counted)
        if t + 1 in sizes:
            p = np.divide(shared_oob, counted, out=np.zeros((n, n)), where=counted > 0)
            np.fill_diagonal(p, 1.0)
            yield t + 1, {"standard": shared / (t + 1), "oob": p}


class FastTree(CriterionTree):
    def _best_split(self, X, y, feat_idxs, criterion=None):
        f, thr = best_split(X, y, feat_idxs, int(y.max()) + 1, (criterion or self.criterion) == "entropy")
        return (None, None) if f < 0 else (f, thr)


class AuditTree(FastTree):
    """At each internal node, also ask the other criterion to split the same rows and features."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.audit = []  # (node size, same feature and threshold, same partition of the rows)

    def _best_split(self, X, y, feat_idxs):
        g = super()._best_split(X, y, feat_idxs, "gini")
        e = super()._best_split(X, y, feat_idxs, "entropy")
        if g[0] is not None:
            a, b = X[:, g[0]] <= g[1], X[:, e[0]] <= e[1]
            self.audit.append((len(y), g == e, np.array_equal(a, b) or np.array_equal(a, ~b)))
        return g


def train_forest(X, y, n_trees, seed, n_features, criterion="gini", tree_class=FastTree):
    """Same as split_criteria.train_forest, on compiled trees."""
    rng = np.random.default_rng(seed)
    trees = []
    for _ in range(n_trees):
        idx, oob = bootstrap_indices(len(y), rng)
        tree = tree_class(n_features=n_features, rng=rng, criterion=criterion)
        tree.fit(X[idx], y[idx])
        trees.append((tree, oob))
    return trees
