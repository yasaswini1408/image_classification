"""Per-seed, class-balanced train/val/test splits drawn from the cached pool.

Labels are remapped to 0..C-1 for the chosen class subset. Features are
standardised using statistics from the TRAIN split only (no leakage).
"""
import numpy as np
from sklearn.preprocessing import StandardScaler


def _take(rng, y, classes, per_class):
    """Pick `per_class` random indices for each class in `classes`."""
    out = []
    for c in classes:
        idx = np.where(y == c)[0]
        if len(idx) < per_class:
            raise ValueError(f"class {c}: need {per_class}, pool has {len(idx)}")
        out.append(rng.choice(idx, size=per_class, replace=False))
    return np.concatenate(out)


def make_split(X_pool, y_pool, X_test_pool, y_test_pool, classes, sizes, seed):
    """Return dict with Xtr,ytr,Xva,yva,Xte,yte (labels remapped, features standardised)."""
    rng = np.random.RandomState(seed)
    C = len(classes)
    n_tr, n_va, n_te = sizes["train"] // C, sizes["val"] // C, sizes["test"] // C

    # train and val come from the train pool, disjoint from each other
    picked = _take(rng, y_pool, classes, n_tr + n_va).reshape(C, n_tr + n_va)
    tr_idx = picked[:, :n_tr].ravel()
    va_idx = picked[:, n_tr:].ravel()
    te_idx = _take(rng, y_test_pool, classes, n_te)

    remap = {c: i for i, c in enumerate(classes)}
    f = np.vectorize(remap.get)
    ytr, yva, yte = f(y_pool[tr_idx]), f(y_pool[va_idx]), f(y_test_pool[te_idx])

    scaler = StandardScaler().fit(X_pool[tr_idx])          # train statistics only
    out = dict(
        Xtr=scaler.transform(X_pool[tr_idx]).astype(np.float32), ytr=ytr,
        Xva=scaler.transform(X_pool[va_idx]).astype(np.float32), yva=yva,
        Xte=scaler.transform(X_test_pool[te_idx]).astype(np.float32), yte=yte,
        n_classes=C,
    )
    # shuffle train so batches are mixed
    p = rng.permutation(len(out["ytr"]))
    out["Xtr"], out["ytr"] = out["Xtr"][p], out["ytr"][p]
    return out
