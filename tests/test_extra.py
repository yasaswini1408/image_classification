"""Run: python -m pytest tests -q   (synthetic data, no downloads)"""
import os, sys
import numpy as np
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.splits import make_split
from src.reduction import reduce_features
from src.reduction_extra import reduce_extra


def synth(n_per=300, d=60, classes=10, seed=0):
    rng = np.random.RandomState(seed)
    y = np.repeat(np.arange(classes), n_per)
    X = rng.randn(len(y), d).astype(np.float32)
    X[:, :5] += y[:, None] * 0.8
    X[:, 5] = X[:, 0] + 0.01 * rng.randn(len(y))
    return X, y


def get_split(classes, seed=0):
    X, y = synth(); Xt, yt = synth(seed=1)
    return make_split(X, y, Xt, yt, list(classes), {"train": 400, "val": 100, "test": 100}, seed)


def test_mrmr_selects_same_number_as_proposed():
    s = get_split((1, 3, 5, 7))
    kw = dict(mi_top_k=30, corr_threshold=0.6)
    p = reduce_features("proposed", s, 4, 0, **kw)
    m = reduce_extra("mrmr", s, 4, 0, **kw)
    assert m.mode == "project" and m.out_dim == p.out_dim


def test_lda_limits_dimensions_and_pads_with_zero_angles():
    s2 = get_split((2, 4))
    r = reduce_extra("lda", s2, 2, 0)
    assert r.out_dim == 2 and r.info["lda_dims"] == 1 and np.all(r.Xtr[:, 1] == 0)
    s4 = get_split((1, 3, 5, 7))
    r = reduce_extra("lda", s4, 4, 0)
    assert r.out_dim == 4 and r.info["lda_dims"] == 3 and np.all(r.Xte[:, 3] == 0)
    assert r.Xtr.min() >= 0 and r.Xtr.max() <= np.pi + 1e-6


def test_mi_prune_lda_shape_padding_and_range():
    s4 = get_split((1, 3, 5, 7))
    r = reduce_extra("mi_prune_lda", s4, 4, 0, mi_top_k=30, corr_threshold=0.6)
    assert r.mode == "fixed" and r.out_dim == 4 and r.info["lda_dims"] == 3
    assert np.all(r.Xtr[:, 3] == 0) and r.Xtr.min() >= 0 and r.Xtr.max() <= np.pi + 1e-6
    assert r.info["selected"] <= 30


def test_random_projection_shape_and_range():
    r = reduce_extra("random_projection", get_split((1, 3, 5, 7)), 4, 0)
    assert r.mode == "fixed" and r.out_dim == 4 and r.Xtr.min() >= 0 and r.Xtr.max() <= np.pi + 1e-6


def test_full_keeps_all_features():
    r = reduce_extra("full", get_split((1, 3)), 2, 0)
    assert r.out_dim == 60


def test_noise_circuit_matches_trained_circuit_and_noise_shrinks_signal():
    qml = pytest.importorskip("pennylane")
    from src.noise import circuit_expvals
    rng = np.random.RandomState(0)
    for q in (2, 4):
        L = 3
        x = rng.rand(7, q) * np.pi; w = 0.3 * rng.randn(L, q, 3)
        dev = qml.device("default.qubit", wires=q)

        @qml.qnode(dev)
        def original(x, w):
            qml.AngleEmbedding(x, wires=range(q), rotation="Y")
            qml.StronglyEntanglingLayers(w, wires=range(q))
            return [qml.expval(qml.PauliZ(i)) for i in range(q)]

        ref = np.stack([np.asarray(o) for o in original(x, w)], 1)
        assert np.allclose(circuit_expvals(x, w, q, L), ref, atol=1e-8)
        noisy = circuit_expvals(x, w, q, L, p=0.05)
        assert np.abs(noisy).mean() < np.abs(ref).mean()
        sh = circuit_expvals(x, w, q, L, shots=4000, seed=1)
        assert np.abs(sh - ref).mean() < 0.05
