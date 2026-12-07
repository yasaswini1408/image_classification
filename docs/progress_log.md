# Progress log

## Week 1
- [x] Repo scaffold, configs, requirements
- [x] Feature extraction (MobileNetV2): verified on Colab, (15000,1280) train / (3000,1280) test for MNIST + Fashion-MNIST
- [x] Leakage-safe splits (src/splits.py) + unit tests (6 passing on Colab)
- [x] Reduction methods: PCA, Autoencoder, MI-only, Direct Linear, Proposed
- [x] Finding: corr threshold 0.9 pruned 0 features (proposed == mi_only) -> threshold must be tuned on validation
- [ ] scripts/sweep_pruning.py: choose threshold (validation only), set in configs
- [ ] scripts/check_bottleneck.py: classical proxy comparison PCA/AE vs proposed
- [ ] Parameter-matched MLP control
Blockers: none

## Weeks 2-3
- [x] Full experiments: 2 datasets x 3 qubit budgets x 6 methods x 5 seeds = 180 runs
- [x] Found and fixed a config error (MNIST pruning threshold 0.9 -> 0.6); re-ran affected methods
- [x] Analysis: tables, paired tests, figures (analysis/)
- [ ] Paper draft