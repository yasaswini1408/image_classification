# image_classification

Qubit-Budget-Aware Adaptive Feature Reduction for Hybrid Quantum-Classical Image Classification.

Pipeline: frozen MobileNetV2 -> Mutual-Information selection -> correlation pruning
-> budget-aware projection (2/4/8 qubits) -> Variational Quantum Circuit (PennyLane).

## Setup
```bash
pip install -r requirements.txt
```

## Step 1: cache CNN features (run once per dataset)
```bash
python scripts/extract_features.py --config configs/fashion_mnist.yaml
python scripts/extract_features.py --config configs/mnist.yaml
```
Features are saved to `cache/` (not committed).

## Project status
See `docs/progress_log.md`.
