# image_classification

**Qubit-Budget-Aware Adaptive Feature Reduction for Hybrid Quantum-Classical Image Classification**

Pretrained CNN features (1,280-d) must be compressed hard before they fit on 2, 4 or 8 qubits.
Instead of unsupervised compression (PCA / autoencoder), we reduce features in a supervised,
qubit-budget-aware way and classify with a Variational Quantum Circuit (VQC).

## Pipeline
1. Frozen **MobileNetV2** -> 1,280 features per image (images resized to 64x64, 3 channels).
2. **Mutual Information** ranking, top-256 (fit on the training split only).
3. **Correlation pruning** (greedy, |corr| threshold 0.6, training split only).
4. **Budget-aware projection**: trainable Linear(k -> n_qubits), output pi*sigmoid.
5. **VQC** (PennyLane `default.qubit`): AngleEmbedding (RY) -> 3x StronglyEntanglingLayers ->
   Pauli-Z on every qubit -> Linear(n_qubits -> classes).
6. **Classical control**: same projection, small MLP head with a matched parameter count.

Compared methods (all with the same VQC head, same splits): PCA, Autoencoder, MI-only,
Direct Linear (Mari et al. style), Proposed (MI + correlation pruning + projection),
plus the parameter-matched classical control.

## Setup used for the reported results
| Item | Value |
|---|---|
| Datasets | Fashion-MNIST, MNIST |
| Qubit budgets / classes | 2q: 2 classes, 4q: 4 classes, 8q: all 10 classes (fixed in `configs/`) |
| Split per run | 2000 train / 500 val / 500 test, class-balanced |
| Seeds | 5 (0-4) |
| Training | 100 epochs, batch 64, Adam (lr 3e-3 classical, 3e-2 circuit), best epoch chosen on validation |
| VQC | 3 layers |
| Feature selection | MI top-256, correlation threshold 0.6 (chosen on validation data, same for all runs) |

## Headline results (test accuracy, mean of 5 seeds)
| | Fashion 2q | Fashion 4q | Fashion 8q | MNIST 2q | MNIST 4q | MNIST 8q |
|---|---|---|---|---|---|---|
| PCA + VQC | 0.759 | 0.919 | 0.639 | 0.780 | 0.690 | 0.552 |
| Autoencoder + VQC | 0.770 | 0.930 | 0.661 | 0.807 | 0.778 | 0.571 |
| MI-only + VQC | 0.863 | 0.960 | 0.692 | 0.959 | 0.935 | 0.776 |
| Direct Linear + VQC | 0.876 | 0.956 | 0.654 | 0.963 | 0.930 | 0.712 |
| **Proposed + VQC** | 0.860 | 0.949 | 0.680 | 0.949 | 0.927 | 0.766 |
| Classical control (MLP) | 0.852 | 0.954 | 0.774 | 0.948 | 0.929 | 0.837 |

Full tables (std, F1, precision, recall, parameters, circuit depth, timing) and paired
statistical tests: `analysis/summary.md`. Figures: `analysis/figures/`.

**Findings.** (1) Supervised reduction beats PCA / autoencoder by large margins.
(2) Proposed uses 6-16x fewer parameters than Direct Linear at similar accuracy.
(3) Pruning shrinks the model (27-69% fewer parameters than MI-only) for about 1 point of accuracy.
(4) The VQC matches the classical control at 2 and 4 qubits, but trails it at 8 qubits / 10 classes.
No quantum-advantage claim is made.

## Reproduce
```bash
pip install -r requirements.txt          # or requirements-lock.txt for the exact versions used
python scripts/extract_features.py --config configs/fashion_mnist.yaml
python scripts/extract_features.py --config configs/mnist.yaml
python scripts/run_experiments.py --config configs/fashion_mnist.yaml --seeds 5 --epochs 100 --layers 3 --out-dir results
python scripts/run_experiments.py --config configs/mnist.yaml --seeds 5 --epochs 100 --layers 3 --out-dir results
python analysis/summarize.py --results-dir results --out-dir analysis
```
Runs are resumable (finished runs are skipped). Roughly 3.5 h per dataset on a free Colab CPU.
Other scripts: `scripts/sweep_pruning.py` (choose the correlation threshold on validation data),
`scripts/check_reduction.py` and `scripts/check_bottleneck.py` (fast classical sanity checks),
`python -m pytest tests` (unit tests, including a no-leakage test).

## Layout
`src/` library code - `scripts/` runnable scripts - `configs/` experiments - `results/` raw CSVs -
`analysis/` tables and figures - `tests/` - `docs/progress_log.md`

## Limitations
Small test sets (500 images per run) and 5 seeds; 15 pairwise comparisons per dataset are
uncorrected unless stated. Circuits are simulated noiselessly. 8-qubit VQC runs are noisy.
Only two datasets, both small grayscale images.
