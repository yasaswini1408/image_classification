"""Classical proxy for the hybrid model: reduction -> (trainable projection) -> small MLP head.

The head plays the role of the VQC. This lets us test the paper's central claim
(supervised, redundancy-aware reduction beats PCA/AE at a 2/4/8-dim budget)
in seconds, before spending time on quantum simulation.
All reduced inputs live in [0, pi]; the trainable projection outputs pi * sigmoid(.).
"""
import numpy as np
import torch
import torch.nn as nn


class BottleneckNet(nn.Module):
    def __init__(self, in_dim, n_qubits, n_classes, project, hidden=32):
        super().__init__()
        self.proj = nn.Linear(in_dim, n_qubits) if project else None
        self.head = nn.Sequential(nn.Linear(n_qubits, hidden), nn.ReLU(),
                                  nn.Linear(hidden, n_classes))

    def forward(self, x):
        if self.proj is not None:
            x = torch.pi * torch.sigmoid(self.proj(x))
        return self.head(x)


@torch.no_grad()
def _acc(net, X, y):
    net.eval()
    return (net(X).argmax(1) == y).float().mean().item()


def train_bottleneck(red, split, n_qubits, seed, epochs=60, lr=3e-3, bs=128, wd=1e-4):
    """Train on train, pick the epoch with best VAL accuracy, report test at that epoch."""
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    T = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=dev)
    Xtr, Xva, Xte = T(red.Xtr), T(red.Xva), T(red.Xte)
    ytr, yva, yte = (T(split[k], torch.long) for k in ("ytr", "yva", "yte"))

    net = BottleneckNet(red.out_dim, n_qubits, split["n_classes"], red.mode == "project").to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    g = torch.Generator().manual_seed(seed)
    best_val, best_test = -1.0, 0.0
    for _ in range(epochs):
        net.train()
        for b in torch.randperm(len(Xtr), generator=g).split(bs):
            b = b.to(dev)
            loss = nn.functional.cross_entropy(net(Xtr[b]), ytr[b])
            opt.zero_grad(); loss.backward(); opt.step()
        v = _acc(net, Xva, yva)
        if v > best_val:
            best_val, best_test = v, _acc(net, Xte, yte)
    return {"val_acc": best_val, "test_acc": best_test,
            "n_params": sum(p.numel() for p in net.parameters())}
