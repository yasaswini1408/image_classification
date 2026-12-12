"""Evaluate a TRAINED hybrid model under hardware-like imperfections.

 * finite shots : expectation values are estimated from a limited number of measurements
 * depolarizing noise : after the encoding and after every circuit layer, each qubit suffers
   a depolarizing channel with probability p (a simple, standard noise model)

The circuit is rebuilt layer by layer with explicit `ranges`, so at p=0 / shots=None it is
numerically IDENTICAL to the circuit that was trained (verified in tests/test_extra.py).
No retraining: we ask "if we ran this trained model on noisy hardware, how much accuracy is left?"
"""
import numpy as np
import pennylane as qml


def build_circuit(n_qubits, n_layers, p=0.0, shots=None, seed=0):
    dev = qml.device("default.mixed" if p > 0 else "default.qubit", wires=n_qubits, seed=seed)

    @qml.qnode(dev)
    def circuit(x, w):
        qml.AngleEmbedding(x, wires=range(n_qubits), rotation="Y")
        if p > 0:
            for i in range(n_qubits):
                qml.DepolarizingChannel(p, wires=i)
        for l in range(n_layers):
            qml.StronglyEntanglingLayers(w[l:l + 1], wires=range(n_qubits),
                                         ranges=[(l % (n_qubits - 1)) + 1])
            if p > 0:
                for i in range(n_qubits):
                    qml.DepolarizingChannel(p, wires=i)
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return qml.set_shots(circuit, shots=shots) if shots else circuit


def circuit_expvals(x, w, n_qubits, n_layers, p=0.0, shots=None, seed=0, chunk=100):
    """x: (n, n_qubits) angles, w: (layers, qubits, 3). Returns (n, n_qubits) <Z> values."""
    circuit = build_circuit(n_qubits, n_layers, p, shots, seed)
    out = []
    for i in range(0, len(x), chunk):
        out.append(np.stack([np.asarray(o) for o in circuit(x[i:i + chunk], w)], axis=1))
    return np.concatenate(out)


def evaluate_noisy(net, X, y, n_layers, p=0.0, shots=None, seed=0):
    """Accuracy and macro-F1 of a trained HybridQNN under (p, shots)."""
    import torch
    from sklearn.metrics import f1_score
    with torch.no_grad():
        x = torch.as_tensor(X, dtype=torch.float32)
        if net.proj is not None:
            x = torch.pi * torch.sigmoid(net.proj(x))
        z = circuit_expvals(x.numpy().astype(np.float64),
                            net.q_weights.detach().numpy().astype(np.float64),
                            net.n_qubits, n_layers, p, shots, seed)
        pred = net.readout(torch.as_tensor(z, dtype=torch.float32)).argmax(1).numpy()
    y = np.asarray(y)
    return float((pred == y).mean()), float(f1_score(y, pred, average="macro"))
