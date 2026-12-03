"""How many features survive correlation pruning at each threshold? (classical, ~1 min)
Choose the threshold on VALIDATION data only, then fix it in the config.

Usage: python scripts/sweep_pruning.py --config configs/fashion_mnist.yaml --setup 8q --seed 0
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.linear_model import LogisticRegression
from src.config import load_config
from src.features import load_feature_cache
from src.splits import make_split
from src.reduction import mi_rank, correlation_prune

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--setup", default="8q")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

cfg = load_config(a.config)
setup = next(s for s in cfg["setups"] if s["name"] == a.setup)
Xp, yp, Xt, yt = load_feature_cache(cfg)
s = make_split(Xp, yp, Xt, yt, setup["classes"], cfg["split"], a.seed)
k = cfg["reduction"]["mi_top_k"]
order, _ = mi_rank(s["Xtr"], s["ytr"], a.seed)
top = order[:k]

sub = s["Xtr"][:, top]
sub = (sub - sub.mean(0)) / np.where(sub.std(0) < 1e-8, 1, sub.std(0))
c = np.abs(np.nan_to_num(sub.T @ sub / len(sub)))[np.triu_indices(k, 1)]
print(f"{cfg['dataset']} {a.setup}: |corr| among top-{k} MI features: "
      f"median={np.median(c):.2f}  95th pct={np.percentile(c,95):.2f}  max={c.max():.2f}\n")

print(f"{'threshold':>9}{'kept':>7}{'removed':>9}{'probe val acc':>15}")
for th in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    kept = correlation_prune(s["Xtr"], top, th)
    acc = LogisticRegression(max_iter=2000).fit(s["Xtr"][:, kept], s["ytr"]).score(
        s["Xva"][:, kept], s["yva"])
    print(f"{th:>9.1f}{len(kept):>7}{k-len(kept):>9}{acc:>15.3f}")
