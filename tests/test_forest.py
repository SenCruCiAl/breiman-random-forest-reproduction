"""Fast checks on synthetic data; no network access needed."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import fast_tree  # noqa: E402
import split_criteria  # noqa: E402
from datasets import SHAPES, load  # noqa: E402
from decision_tree import DecisionTree, bootstrap_indices  # noqa: E402
from multi_dataset_study import majority  # noqa: E402
from oob_proximity_study import auc, leaf_matrix, leaf_votes, oob_mask, proximities  # noqa: E402
from proximity import compute_proximity_matrix  # noqa: E402
from random_forest import LOCAL_CSV, forest_predict, load_wbc, oob_error, train_forest  # noqa: E402


def _blobs(n=120, seed=0):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(0, 1, (n // 2, 4)), rng.normal(2.5, 1, (n // 2, 4))])
    y = np.array([0] * (n // 2) + [1] * (n // 2))
    return X, y


def test_bootstrap_coverage_matches_theory():
    rng = np.random.default_rng(0)
    cov = [1 - len(bootstrap_indices(500, rng)[1]) / 500 for _ in range(400)]
    assert abs(np.mean(cov) - (1 - 1 / math.e)) < 0.005


def test_fully_grown_tree_fits_training_data():
    X, y = _blobs()
    tree = DecisionTree(rng=np.random.default_rng(0))
    tree.fit(X, y)
    assert np.all(tree.predict(X) == y)


def test_forest_beats_chance_and_oob_is_sane():
    X, y = _blobs(seed=1)
    Xt, yt = _blobs(seed=2)
    trees = train_forest(X, y, n_trees=25, seed=0)
    assert np.mean(forest_predict(trees, Xt) == yt) > 0.85
    err, total = oob_error(trees, X, y)
    assert total == len(y) and err < 0.2


def test_proximity_structure_both_modes():
    X, y = _blobs(n=60)
    trees = train_forest(X, y, n_trees=30, seed=0)
    for oob_only in (False, True):
        P = compute_proximity_matrix(trees, X, oob_only=oob_only)
        assert np.allclose(np.diag(P), 1.0)
        assert np.allclose(P, P.T)
        assert P.min() >= 0 and P.max() <= 1
        same = (y[:, None] == y[None, :]) & ~np.eye(len(y), dtype=bool)
        assert P[same].mean() > P[y[:, None] != y[None, :]].mean()


def test_study3_proximities_match_reference():
    X, y = _blobs(n=60)
    trees = train_forest(X, y, n_trees=20, seed=0)
    leaves, oob = leaf_matrix(trees, X), oob_mask(trees, len(y))
    assert np.array_equal(leaf_votes(trees, leaves), np.column_stack([t.predict(X) for t, _ in trees]))
    fast = fast_tree.proximities(leaves, oob, (10, 20))
    for (size, ps), (_, fast_ps) in zip(proximities(leaves, oob, (10, 20)), fast):
        assert all(np.allclose(ps[v], fast_ps[v]) for v in ps)
        assert np.allclose(ps["standard"], compute_proximity_matrix(trees[:size], X))
        assert np.allclose(ps["oob"], compute_proximity_matrix(trees[:size], X, oob_only=True))


def test_auc():
    pos = np.array([False, False, True, True])
    assert auc(np.array([1, 2, 3, 4]), pos) == 1.0
    assert auc(np.array([4, 3, 2, 1]), pos) == 0.0
    assert auc(np.ones(4), pos) == 0.5


def test_bundled_dataset_matches_published_counts():
    assert LOCAL_CSV.exists()
    X, y = load_wbc()
    assert X.shape == (683, 9) and list(np.bincount(y)) == [444, 239]
    assert X.min() == 1 and X.max() == 10


def _same_tree(a, b):
    if a.is_leaf_node() or b.is_leaf_node():
        return a.value == b.value
    return (a.feature, a.threshold) == (b.feature, b.threshold) and _same_tree(a.left, b.left) \
        and _same_tree(a.right, b.right)


def test_fast_trees_equal_part2_trees():
    for name in ("wbc", "glass"):
        X, y = load(name)
        for criterion in ("gini", "entropy"):
            slow = split_criteria.train_forest(X, y, n_trees=5, seed=1, n_features=3, criterion=criterion)
            fast = fast_tree.train_forest(X, y, 5, 1, 3, criterion)
            assert all(_same_tree(s.root, f.root) for (s, _), (f, _) in zip(slow, fast)), (name, criterion)


def test_majority_matches_part1_voting():
    X, y = load("glass")
    trees = fast_tree.train_forest(X, y, 10, 0, 3)  # few trees, so ties occur
    votes, oob = leaf_votes(trees, leaf_matrix(trees, X)), oob_mask(trees, len(y))
    assert np.array_equal(majority(votes, np.ones_like(oob), 6), forest_predict(trees, X))
    seen = oob.any(axis=1)
    assert np.isclose(np.mean(majority(votes, oob, 6)[seen] != y[seen]), oob_error(trees, X, y)[0])


def test_all_datasets_load():
    for name in SHAPES:
        load(name)  # raises if rows, features or classes are not as documented
