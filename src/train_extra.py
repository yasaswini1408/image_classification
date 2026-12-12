"""Same training as src/train.py, but at the end the model is restored to its BEST-VALIDATION
epoch (needed so the noise experiment evaluates exactly the model whose clean accuracy we report)."""
import copy
import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import precision_recall_fscore_support

from .train import _predict


def train_model_keep_best(net, red, split, seed, epochs=100, bs=64, lr_classical=3e-3, lr_circuit=3e-2):
    torch.manual_seed(seed)
    T = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt)
    Xtr, Xva, Xte = T(red.Xtr), T(red.Xva), T(red.Xte)
    ytr, yva = T(split["ytr"], torch.long), T(split["yva"], torch.long)
    yte = np.asarray(split["yte"])

    circ = [p for n, p in net.named_parameters() if n == "q_weights"]
    rest = [p for n, p in net.named_parameters() if n != "q_weights"]
    groups = [{"params": rest, "lr": lr_classical, "weight_decay": 1e-4}]
    if circ:
        groups.append({"params": circ, "lr": lr_circuit})
    opt = torch.optim.Adam(groups)

    g = torch.Generator().manual_seed(seed)
    best_val, best_pred, best_state = -1.0, None, None
    t0 = time.time()
    for _ in range(epochs):
        net.train()
        for b in torch.randperm(len(Xtr), generator=g).split(bs):
            loss = nn.functional.cross_entropy(net(Xtr[b]), ytr[b])
            opt.zero_grad(); loss.backward(); opt.step()
        val = (_predict(net, Xva) == yva).float().mean().item()
        if val > best_val:
            best_val, best_pred = val, _predict(net, Xte).numpy()
            best_state = copy.deepcopy(net.state_dict())
    net.load_state_dict(best_state)
    train_secs = time.time() - t0

    t1 = time.time(); _predict(net, Xte); infer_secs = time.time() - t1
    p, r, f1, _ = precision_recall_fscore_support(yte, best_pred, average="macro", zero_division=0)
    return {"val_acc": best_val, "test_acc": float((best_pred == yte).mean()),
            "macro_f1": f1, "precision": p, "recall": r,
            "n_params": sum(x.numel() for x in net.parameters()),
            "circuit_depth": net.circuit_depth(),
            "train_secs": train_secs, "infer_secs": infer_secs}
