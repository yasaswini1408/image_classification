"""Feature-reduction methods. Every fit uses the TRAIN split only.

Two kinds of output:
  mode="fixed"   -> already n_qubits-dim, scaled to [0, pi] (PCA, Autoencoder).
  mode="project" -> k-dim selected features; a trainable Linear(k -> n_qubits)
                    is added in the model (Direct Linear, MI-only, Proposed).
All circuit inputs live in [0, pi] so RY angle encoding has no collisions.
"""
from dataclasses import dataclass, field
import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif


@dataclass
class Reduced:
    Xtr: np.ndarray
    Xva: np.ndarray
    Xte: np.ndarray
    mode: str                      # "fixed" or "project"
    info: dict = field(default_factory=dict)

    @property
    def out_dim(self):
        return self.Xtr.shape[1]


# ---------- helpers ----------
class AngleScaler:
    """Map each dimension to [0, pi] using train 1st-99th percentiles (clipped)."""

    def fit(self, X):
        self.lo = np.percentile(X, 1, axis=0)
        self.hi = np.percentile(X, 99, axis=0)
        self.hi = np.where(self.hi - self.lo < 1e-8, self.lo + 1.0, self.hi)
        return self

    def transform(self, X):
        return (np.clip((X - self.lo) / (self.hi - self.lo), 0, 1) * np.pi).astype(np.float32)


def mi_rank(Xtr, ytr, seed):
    """Feature indices sorted by mutual information with the label (best first)."""
    mi = mutual_info_classif(Xtr, ytr, random_state=seed, n_jobs=-1)
    return np.argsort(-mi), mi


def correlation_prune(Xtr, ranked_idx, threshold=0.9):
    """Greedy: walk features best-MI-first, keep one only if |corr| with every kept
    feature is below `threshold`. Correlations computed on train only."""
    sub = Xtr[:, ranked_idx]
    std = sub.std(axis=0)
    sub = (sub - sub.mean(axis=0)) / np.where(std < 1e-8, 1.0, std)
    corr = np.abs(np.nan_to_num(sub.T @ sub / len(sub)))
    kept = []
    for j in range(len(ranked_idx)):
        if all(corr[j, k] < threshold for k in kept):
            kept.append(j)
    return ranked_idx[np.array(kept)]


# ---------- methods ----------
def reduce_pca(s, n_qubits, seed, **kw):
    pca = PCA(n_components=n_qubits, random_state=seed).fit(s["Xtr"])
    Z = [pca.transform(s[k]) for k in ("Xtr", "Xva", "Xte")]
    sc = AngleScaler().fit(Z[0])
    return Reduced(*[sc.transform(z) for z in Z], mode="fixed",
                   info={"explained_var": float(pca.explained_variance_ratio_.sum())})


def reduce_autoencoder(s, n_qubits, seed, ae_hidden=128, ae_epochs=40, **kw):
    import torch, torch.nn as nn                      # lazy: only this method needs torch
    torch.manual_seed(seed)
    d = s["Xtr"].shape[1]
    enc = nn.Sequential(nn.Linear(d, ae_hidden), nn.ReLU(), nn.Linear(ae_hidden, n_qubits))
    dec = nn.Sequential(nn.Linear(n_qubits, ae_hidden), nn.ReLU(), nn.Linear(ae_hidden, d))
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=1e-3)
    X = torch.from_numpy(s["Xtr"])
    g = torch.Generator().manual_seed(seed)
    for _ in range(ae_epochs):                        # unsupervised: labels never used
        for b in torch.randperm(len(X), generator=g).split(128):
            loss = nn.functional.mse_loss(dec(enc(X[b])), X[b])
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        Z = [enc(torch.from_numpy(s[k])).numpy() for k in ("Xtr", "Xva", "Xte")]
    sc = AngleScaler().fit(Z[0])
    return Reduced(*[sc.transform(z) for z in Z], mode="fixed", info={"final_mse": float(loss.detach())})


def reduce_direct(s, n_qubits, seed, **kw):
    """Baseline 4 (Mari et al. style): all 1280 features -> trainable linear layer."""
    return Reduced(s["Xtr"], s["Xva"], s["Xte"], mode="project", info={"in_dim": s["Xtr"].shape[1]})


def reduce_mi_only(s, n_qubits, seed, mi_top_k=256, **kw):
    """Ablation: MI top-k, NO correlation pruning, then trainable projection."""
    order, _ = mi_rank(s["Xtr"], s["ytr"], seed)
    sel = order[:mi_top_k]
    return Reduced(s["Xtr"][:, sel], s["Xva"][:, sel], s["Xte"][:, sel], mode="project",
                   info={"in_dim": len(sel)})


def reduce_proposed(s, n_qubits, seed, mi_top_k=256, corr_threshold=0.9, **kw):
    """Proposed: MI top-k -> correlation pruning -> trainable budget-aware projection."""
    order, _ = mi_rank(s["Xtr"], s["ytr"], seed)
    sel = correlation_prune(s["Xtr"], order[:mi_top_k], corr_threshold)
    return Reduced(s["Xtr"][:, sel], s["Xva"][:, sel], s["Xte"][:, sel], mode="project",
                   info={"in_dim": len(sel), "mi_top_k": mi_top_k, "pruned": mi_top_k - len(sel)})


METHODS = {
    "pca": reduce_pca,
    "autoencoder": reduce_autoencoder,
    "mi_only": reduce_mi_only,
    "direct_linear": reduce_direct,
    "proposed": reduce_proposed,
}


def reduce_features(method, split, n_qubits, seed, **kw):
    return METHODS[method](split, n_qubits, seed, **kw)
