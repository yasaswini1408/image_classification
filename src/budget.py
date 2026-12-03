"""Parameter counting helpers (pure python, no torch). Used to build a FAIR classical control.

Quantum head  = circuit weights (3 * layers * qubits) + readout Linear(q -> classes).
Control head  = small MLP  q -> h -> classes, with h chosen so the head parameter
counts are as close as possible. Both share the same trainable projection in front.
"""


def circuit_params(n_qubits, n_layers):
    return 3 * n_layers * n_qubits


def vqc_head_params(n_qubits, n_layers, n_classes):
    return circuit_params(n_qubits, n_layers) + n_qubits * n_classes + n_classes


def mlp_head_params(n_qubits, hidden, n_classes):
    return n_qubits * hidden + hidden + hidden * n_classes + n_classes


def matched_hidden(n_qubits, n_layers, n_classes):
    """Hidden width so that mlp_head_params ~= vqc_head_params."""
    h = round((3 * n_layers * n_qubits + n_qubits * n_classes) / (n_qubits + 1 + n_classes))
    return max(1, h)
