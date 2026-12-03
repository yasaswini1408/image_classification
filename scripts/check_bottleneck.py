"""Classical proxy of the full pipeline: does supervised, redundancy-aware reduction beat
PCA / Autoencoder at a q-dim budget? Mean +- std over seeds. Needs torch (run in Colab).

Usage: python scripts/check_bottleneck.py --config configs/fashion_mnist.yaml --setup 4q --seeds 3 [--threshold 0.6]
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import load_config
from src.features import load_feature_cache
from src.splits import make_split
from src.reduction import METHODS, reduce_features
from src.bottleneck import train_bottleneck

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--setup", default="4q")
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--threshold", type=float, default=None)
a = ap.parse_args()

cfg = load_config(a.config)
setup = next(s for s in cfg["setups"] if s["name"] == a.setup)
q = setup["n_qubits"]
red_cfg = dict(cfg["reduction"])
if a.threshold is not None:
    red_cfg["corr_threshold"] = a.threshold
Xp, yp, Xt, yt = load_feature_cache(cfg)

print(f"{cfg['dataset']} {a.setup} ({q} dims), seeds={a.seeds}, {red_cfg}\n")
print(f"{'method':<15}{'val acc':>16}{'test acc':>16}{'params':>9}{'kept':>7}")
for m in METHODS:
    va, te, info = [], [], None
    for seed in range(a.seeds):
        s = make_split(Xp, yp, Xt, yt, setup["classes"], cfg["split"], seed)
        r = reduce_features(m, s, q, seed, **red_cfg)
        out = train_bottleneck(r, s, q, seed)
        va.append(out["val_acc"]); te.append(out["test_acc"]); info = (out["n_params"], r.out_dim)
    f = lambda x: f"{np.mean(x):.3f}+-{np.std(x):.3f}"
    print(f"{m:<15}{f(va):>16}{f(te):>16}{info[0]:>9}{info[1]:>7}")
