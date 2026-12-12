"""Classical upper-bound model: an MLP on ALL 1280 CNN features (ignores the qubit budget)."""
import torch.nn as nn


class FullMLP(nn.Module):
    def __init__(self, in_dim, n_classes, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, n_classes))

    def forward(self, x):
        return self.net(x)

    def circuit_depth(self):
        return None
