"""Hybrid quantum model and its parameter-matched classical control.

HybridQNN:  [trainable projection k->q, pi*sigmoid]  ->  AngleEmbedding(RY)
            -> StronglyEntanglingLayers -> <Z> on every qubit -> Linear(q -> classes)
For PCA / Autoencoder the input is already q-dim, so there is no projection.

The final Linear(q -> classes) lets ONE design serve 2, 4 and 8 qubits, including the
8-qubit / 10-class case (8 expectation values cannot be 10 logits directly).
"""
import torch
import torch.nn as nn
import pennylane as qml

from .budget import matched_hidden


class HybridQNN(nn.Module):
    def __init__(self, in_dim, n_qubits, n_classes, project, n_layers=3):
        super().__init__()
        self.n_qubits, self.n_layers = n_qubits, n_layers
        self.proj = nn.Linear(in_dim, n_qubits) if project else None
        self.q_weights = nn.Parameter(0.3 * torch.randn(n_layers, n_qubits, 3))
        self.readout = nn.Linear(n_qubits, n_classes)

        dev = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def circuit(x, w):
            qml.AngleEmbedding(x, wires=range(n_qubits), rotation="Y")
            qml.StronglyEntanglingLayers(w, wires=range(n_qubits))
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        self.circuit = circuit

    def forward(self, x):
        if self.proj is not None:
            x = torch.pi * torch.sigmoid(self.proj(x))
        z = self.circuit(x, self.q_weights)
        if isinstance(z, (list, tuple)):
            z = torch.stack(list(z), dim=1)          # (batch, q)
        elif z.shape[0] != x.shape[0]:
            z = z.T
        return self.readout(z.float())

    def circuit_depth(self):
        """Real depth after decomposition into basic gates (device level). Best effort."""
        try:
            x = torch.zeros(self.n_qubits)
            s = qml.specs(self.circuit, level="device")(x, self.q_weights.detach())
            return int(s.resources.depth)
        except Exception:
            return None


class ClassicalControl(nn.Module):
    """Same projection as the hybrid model, but a small MLP replaces the quantum circuit.
    Hidden width is set so head parameters match the VQC head (see budget.py)."""

    def __init__(self, in_dim, n_qubits, n_classes, n_layers=3):
        super().__init__()
        h = matched_hidden(n_qubits, n_layers, n_classes)
        self.proj = nn.Linear(in_dim, n_qubits)
        self.head = nn.Sequential(nn.Linear(n_qubits, h), nn.ReLU(), nn.Linear(h, n_classes))

    def forward(self, x):
        return self.head(torch.pi * torch.sigmoid(self.proj(x)))

    def circuit_depth(self):
        return None
