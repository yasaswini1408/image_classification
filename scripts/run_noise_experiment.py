"""Noise and finite-shots robustness of TRAINED hybrid models. Resumable.
For each (seed, setup, method): train exactly like the main experiments (clean), keep the
best-validation weights, then evaluate the SAME weights under finite shots and depolarizing noise.
Results go to results_noise/ (new folder).

Smoke test:  python scripts/run_noise_experiment.py --config configs/fashion_mnist.yaml --setups 2q --seeds 1 --methods proposed --epochs 2 --out-dir /content/tmp_noise
Full run:    python scripts/run_noise_experiment.py --config configs/fashion_mnist.yaml --seeds 5 --out-dir results_noise
"""
import argparse, csv, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from src.config import load_config
from src.features import load_feature_cache
from src.splits import make_split
from src.reduction import reduce_features
from src.models import HybridQNN
from src.train_extra import train_model_keep_best
from src.noise import evaluate_noisy

CONDITIONS = [                      # (name, depolarizing p, shots)
    ("clean", 0.0, None),
    ("shots_1000", 0.0, 1000), ("shots_200", 0.0, 200), ("shots_50", 0.0, 50),
    ("depol_0.001", 0.001, None), ("depol_0.005", 0.005, None),
    ("depol_0.01", 0.01, None), ("depol_0.02", 0.02, None),
    ("depol_0.01+shots_1000", 0.01, 1000),
]
FIELDS = ["dataset", "setup", "n_qubits", "method", "seed", "condition", "depol_p", "shots",
          "test_acc", "macro_f1", "trained_test_acc", "n_layers", "epochs"]

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--setups", nargs="*", default=["2q", "4q"])      # 8q density-matrix simulation is very slow
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--methods", nargs="*", default=["proposed", "pca", "direct_linear"])
ap.add_argument("--epochs", type=int, default=100)
ap.add_argument("--layers", type=int, default=3)
ap.add_argument("--out-dir", default="results_noise")
a = ap.parse_args()

cfg = load_config(a.config)
os.makedirs(a.out_dir, exist_ok=True)
out_path = os.path.join(a.out_dir, f"{cfg['dataset']}_noise.csv")
done = set()
if os.path.exists(out_path):
    with open(out_path, newline="") as f:
        done = {(r["dataset"], r["setup"], r["method"], r["seed"]) for r in csv.DictReader(f)}
Xp, yp, Xt, yt = load_feature_cache(cfg)
setups = [s for s in cfg["setups"] if s["name"] in a.setups]
seeds = cfg["seeds"][: a.seeds]
print(f"{cfg['dataset']}: setups={[s['name'] for s in setups]} seeds={seeds} methods={a.methods}; "
      f"already done: {len(done)}; saving to {out_path}\n")

for seed in seeds:
    for setup in setups:
        q = setup["n_qubits"]
        split = None
        for method in a.methods:
            key = (cfg["dataset"], setup["name"], method, str(seed))
            if key in done:
                continue
            if split is None:
                split = make_split(Xp, yp, Xt, yt, setup["classes"], cfg["split"], seed)
            red = reduce_features(method, split, q, seed, **cfg["reduction"])
            torch.manual_seed(seed)
            net = HybridQNN(red.out_dim, q, split["n_classes"], red.mode == "project", a.layers)
            t = time.time()
            m = train_model_keep_best(net, red, split, seed, epochs=a.epochs)
            rows = []
            for name, p, shots in CONDITIONS:
                acc, f1 = evaluate_noisy(net, red.Xte, split["yte"], a.layers, p, shots, seed=seed)
                rows.append(dict(dataset=cfg["dataset"], setup=setup["name"], n_qubits=q, method=method,
                                 seed=seed, condition=name, depol_p=p, shots=shots or "exact",
                                 test_acc=acc, macro_f1=f1, trained_test_acc=m["test_acc"],
                                 n_layers=a.layers, epochs=a.epochs))
            clean = rows[0]["test_acc"]
            flag = "" if abs(clean - m["test_acc"]) < 0.01 else "  <-- CHECK: clean eval differs from training eval"
            new = not os.path.exists(out_path)
            with open(out_path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                if new:
                    w.writeheader()
                w.writerows(rows)
            worst = rows[6]["test_acc"]
            print(f"seed {seed} {setup['name']} {method:<14} trained={m['test_acc']:.3f} clean={clean:.3f} "
                  f"shots50={rows[3]['test_acc']:.3f} depol0.01={worst:.3f} time={time.time()-t:.0f}s{flag}",
                  flush=True)
print("\nAll requested runs finished.")
