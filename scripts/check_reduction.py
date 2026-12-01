"""Sanity check (classical only, runs in ~1-2 min): for one setup, run every
reduction method and fit a logistic-regression probe on its output features.
This shows whether class information survives reduction BEFORE any quantum step.

Usage: python scripts/check_reduction.py --config configs/fashion_mnist.yaml --setup 4q --seed 0
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.linear_model import LogisticRegression
from src.config import load_config
from src.features import load_feature_cache
from src.splits import make_split
from src.reduction import METHODS, reduce_features

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--setup", default="4q")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

cfg = load_config(a.config)
setup = next(s for s in cfg["setups"] if s["name"] == a.setup)
Xp, yp, Xt, yt = load_feature_cache(cfg)
split = make_split(Xp, yp, Xt, yt, setup["classes"], cfg["split"], a.seed)
print(f"{cfg['dataset']} {a.setup} classes={setup['classes']} "
      f"train={split['Xtr'].shape} val={split['Xva'].shape} test={split['Xte'].shape}\n")

print(f"{'method':<14}{'mode':<9}{'out_dim':>8}{'probe val acc':>15}{'secs':>7}  info")
for m in METHODS:
    t = time.time()
    r = reduce_features(m, split, setup["n_qubits"], a.seed,
                        mi_top_k=256, corr_threshold=0.9)
    clf = LogisticRegression(max_iter=2000).fit(r.Xtr, split["ytr"])
    acc = clf.score(r.Xva, split["yva"])
    print(f"{m:<14}{r.mode:<9}{r.out_dim:>8}{acc:>15.3f}{time.time()-t:>7.1f}  {r.info}")
print("\nNote: 'project' methods are probed on their k-dim input to the (not yet trained) "
      "projection, so they are not directly comparable to 'fixed' methods.")
