"""Extra baselines requested by reviewers (all fit on the TRAIN split only).

 mrmr              : classic Max-Relevance Min-Redundancy selection (Peng et al., 2005), correlation
                     used as the redundancy measure. Selects EXACTLY as many features as our
                     Proposed method keeps, so the comparison isolates the selection strategy.
 lda               : supervised linear reducer. Limited to (classes - 1) dimensions; unused
                     qubits are set to angle 0.
 random_projection : Gaussian random projection (unsupervised, label-free).
 mi_prune_lda      : Proposed's MI ranking + correlation pruning, then LDA instead of a trained projection.
 full              : all 1280 features, no reduction (used by the classical full-feature MLP).
"""
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.random_projection import GaussianRandomProjection

from .reduction import Reduced, AngleScaler, mi_rank, correlation_prune


def _angles(Z, n_qubits):
    sc = AngleScaler().fit(Z[0])
    out = [sc.transform(z) for z in Z]
    if out[0].shape[1] < n_qubits:                       # pad unused qubits with angle 0
        pad = n_qubits - out[0].shape[1]
        out = [np.hstack([o, np.zeros((len(o), pad), dtype=np.float32)]) for o in out]
    return out


def reduce_mrmr(s, n_qubits, seed, mi_top_k=256, corr_threshold=0.6, **kw):
    Xtr = s["Xtr"]
    order, mi = mi_rank(Xtr, s["ytr"], seed)
    k = len(correlation_prune(Xtr, order[:mi_top_k], corr_threshold))   # same size as Proposed
    rel = mi / max(mi.max(), 1e-12)
    std = Xtr.std(0)
    Z = (Xtr - Xtr.mean(0)) / np.where(std < 1e-8, 1.0, std)
    C = np.abs(np.nan_to_num(Z.T @ Z / len(Z))).astype(np.float32)      # |correlation| matrix
    sel = [int(np.argmax(rel))]
    taken = np.zeros(len(rel), dtype=bool)
    taken[sel[0]] = True
    red_sum = C[sel[0]].copy()
    while len(sel) < k:
        score = rel - red_sum / len(sel)                                 # relevance - mean redundancy
        score[taken] = -np.inf
        j = int(np.argmax(score))
        sel.append(j); taken[j] = True; red_sum += C[j]
    sel = np.array(sel)
    return Reduced(s["Xtr"][:, sel], s["Xva"][:, sel], s["Xte"][:, sel], mode="project",
                   info={"in_dim": len(sel)})


def reduce_lda(s, n_qubits, seed, **kw):
    m = min(n_qubits, s["n_classes"] - 1)
    lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto", n_components=m)
    lda.fit(s["Xtr"], s["ytr"])
    Z = [lda.transform(s[k]) for k in ("Xtr", "Xva", "Xte")]
    a = _angles(Z, n_qubits)
    return Reduced(*a, mode="fixed", info={"lda_dims": m})


def reduce_mi_prune_lda(s, n_qubits, seed, mi_top_k=256, corr_threshold=0.6, **kw):
    """Same first two steps as Proposed (MI ranking, correlation pruning), but the last step is a
    closed-form supervised LDA squeeze to the qubit budget instead of a trainable projection."""
    order, _ = mi_rank(s["Xtr"], s["ytr"], seed)
    sel = correlation_prune(s["Xtr"], order[:mi_top_k], corr_threshold)
    m = min(n_qubits, s["n_classes"] - 1)
    lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto", n_components=m)
    lda.fit(s["Xtr"][:, sel], s["ytr"])
    Z = [lda.transform(s[k][:, sel]) for k in ("Xtr", "Xva", "Xte")]
    return Reduced(*_angles(Z, n_qubits), mode="fixed", info={"selected": len(sel), "lda_dims": m})


def reduce_random_projection(s, n_qubits, seed, **kw):
    rp = GaussianRandomProjection(n_components=n_qubits, random_state=seed).fit(s["Xtr"])
    Z = [rp.transform(s[k]) for k in ("Xtr", "Xva", "Xte")]
    return Reduced(*_angles(Z, n_qubits), mode="fixed", info={})


def reduce_full(s, n_qubits, seed, **kw):
    return Reduced(s["Xtr"], s["Xva"], s["Xte"], mode="project", info={"in_dim": s["Xtr"].shape[1]})


EXTRA_METHODS = {
    "mrmr": reduce_mrmr,
    "lda": reduce_lda,
    "mi_prune_lda": reduce_mi_prune_lda,
    "random_projection": reduce_random_projection,
    "full": reduce_full,
}


def reduce_extra(method, split, n_qubits, seed, **kw):
    return EXTRA_METHODS[method](split, n_qubits, seed, **kw)
