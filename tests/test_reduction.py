"""Run: python -m pytest tests -q   (uses synthetic data, no downloads)"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.splits import make_split
from src.reduction import reduce_features, correlation_prune, mi_rank


def synth(n_per=300, d=60, classes=10, seed=0):
    rng = np.random.RandomState(seed)
    y = np.repeat(np.arange(classes), n_per)
    X = rng.randn(len(y), d).astype(np.float32)
    X[:, :5] += y[:, None] * 0.8            # first 5 features informative
    X[:, 5] = X[:, 0] * 1.0 + 0.01 * rng.randn(len(y))   # near-duplicate of feature 0
    return X, y


def get_split(classes=(1, 3, 5, 7), seed=0):
    X, y = synth(); Xt, yt = synth(seed=1)
    return make_split(X, y, Xt, yt, list(classes), {"train": 400, "val": 100, "test": 100}, seed)


def test_split_balanced_and_disjoint_labels():
    s = get_split()
    assert s["Xtr"].shape == (400, 60) and s["Xva"].shape[0] == 100 and s["Xte"].shape[0] == 100
    assert set(np.unique(s["ytr"])) == {0, 1, 2, 3}
    assert np.all(np.bincount(s["ytr"]) == 100)


def test_standardisation_uses_train_only():
    s = get_split()
    assert np.allclose(s["Xtr"].mean(0), 0, atol=1e-4)      # train is exactly standardised
    assert not np.allclose(s["Xva"].mean(0), 0, atol=1e-4)  # val is NOT refit on itself


def test_fixed_methods_shape_and_range():
    s = get_split()
    r = reduce_features("pca", s, 4, 0)
    assert r.mode == "fixed" and r.Xtr.shape[1] == 4
    for X in (r.Xtr, r.Xva, r.Xte):
        assert X.min() >= 0 and X.max() <= np.pi + 1e-6


def test_correlation_pruning_removes_duplicate():
    s = get_split()
    order, _ = mi_rank(s["Xtr"], s["ytr"], 0)
    kept = correlation_prune(s["Xtr"], order[:30], 0.9)
    assert not ({0, 5} <= set(kept.tolist()))               # near-duplicate pair not both kept
    assert len(kept) < 30


def test_selection_ignores_val_and_test():
    """No leakage: changing val/test data must not change selected features."""
    s = get_split()
    a = reduce_features("proposed", s, 4, 0, mi_top_k=30, corr_threshold=0.9)
    s2 = dict(s); s2["Xva"] = s["Xva"] * 5 + 3; s2["Xte"] = s["Xte"] * -2
    b = reduce_features("proposed", s2, 4, 0, mi_top_k=30, corr_threshold=0.9)
    assert a.info == b.info and np.array_equal(a.Xtr, b.Xtr)


def test_project_methods_dims():
    s = get_split()
    assert reduce_features("direct_linear", s, 4, 0).out_dim == 60
    assert reduce_features("mi_only", s, 4, 0, mi_top_k=30).out_dim == 30
    p = reduce_features("proposed", s, 4, 0, mi_top_k=30, corr_threshold=0.9)
    assert p.out_dim == p.info["in_dim"] < 30
