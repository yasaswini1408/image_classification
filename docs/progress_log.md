# Progress log

## Week 1
- [x] Repo scaffold, configs, requirements
- [x] Feature extraction code (MobileNetV2, cached 1280-d features)
- [x] Leakage-safe splits (src/splits.py)
- [x] Reduction methods: PCA, Autoencoder, MI-only, Direct Linear, Proposed (src/reduction.py)
- [x] Unit tests (tests/test_reduction.py): shapes, ranges, no train/val/test leakage
- [ ] Run extraction + scripts/check_reduction.py on Colab
- [ ] Parameter-matched MLP control
Blockers: none
