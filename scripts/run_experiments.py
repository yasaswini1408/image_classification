"""Resumable experiment runner. Results go to results/<dataset>_results.csv, one row per run.
Safe to stop and restart: finished runs are skipped.

Quick smoke test (~1-2 min):
  python scripts/run_experiments.py --config configs/fashion_mnist.yaml --setups 2q --seeds 1 --methods proposed classical_control --epochs 2
Full run:
  python scripts/run_experiments.py --config configs/fashion_mnist.yaml --seeds 5
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import load_config
from src.features import load_feature_cache
from src.splits import make_split
from src.reduction import reduce_features
from src.models import HybridQNN, ClassicalControl
from src.train import train_model
from src.results_io import load_done, make_key, append_row

# method name -> (reduction used, head)
VARIANTS = {
    "pca": ("pca", "vqc"),
    "autoencoder": ("autoencoder", "vqc"),
    "mi_only": ("mi_only", "vqc"),
    "direct_linear": ("direct_linear", "vqc"),
    "proposed": ("proposed", "vqc"),
    "classical_control": ("proposed", "mlp"),
}

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--setups", nargs="*", default=None)
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--methods", nargs="*", default=list(VARIANTS))
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--layers", type=int, default=3)
ap.add_argument("--batch-size", type=int, default=64)
ap.add_argument("--lr-classical", type=float, default=3e-3)
ap.add_argument("--lr-circuit", type=float, default=3e-2)
ap.add_argument("--out-dir", default="results")
a = ap.parse_args()

cfg = load_config(a.config)
out_path = os.path.join(a.out_dir, f"{cfg['dataset']}_results.csv")
done = load_done(out_path)
Xp, yp, Xt, yt = load_feature_cache(cfg)
setups = [s for s in cfg["setups"] if a.setups is None or s["name"] in a.setups]
seeds = cfg["seeds"][: a.seeds]
print(f"{cfg['dataset']}: setups={[s['name'] for s in setups]} seeds={seeds} "
      f"methods={a.methods}; already done: {len(done)}; saving to {out_path}\n")

for seed in seeds:
    for setup in setups:
        q = setup["n_qubits"]
        split = None
        cache = {}
        for method in a.methods:
            key = make_key(cfg["dataset"], setup["name"], method, seed)
            if key in done:
                continue
            if split is None:
                split = make_split(Xp, yp, Xt, yt, setup["classes"], cfg["split"], seed)
            red_name, head = VARIANTS[method]
            if red_name not in cache:
                cache[red_name] = reduce_features(red_name, split, q, seed, **cfg["reduction"])
            red = cache[red_name]
            project = red.mode == "project"
            torch_seed = seed
            import torch; torch.manual_seed(torch_seed)
            net = (HybridQNN(red.out_dim, q, split["n_classes"], project, a.layers)
                   if head == "vqc" else ClassicalControl(red.out_dim, q, split["n_classes"], a.layers))
            t = time.time()
            m = train_model(net, red, split, seed, epochs=a.epochs, bs=a.batch_size,
                            lr_classical=a.lr_classical, lr_circuit=a.lr_circuit)
            row = dict(dataset=cfg["dataset"], setup=setup["name"], n_qubits=q,
                       classes="-".join(map(str, setup["classes"])), method=method, seed=seed,
                       head=head, n_layers=a.layers, epochs=a.epochs, in_dim=red.out_dim,
                       batch_size=a.batch_size, lr_classical=a.lr_classical,
                       lr_circuit=a.lr_circuit, **m)
            append_row(out_path, row)
            print(f"seed {seed} {setup['name']} {method:<18} val={m['val_acc']:.3f} "
                  f"test={m['test_acc']:.3f} f1={m['macro_f1']:.3f} params={m['n_params']} "
                  f"depth={m['circuit_depth']} time={time.time()-t:.0f}s", flush=True)
print("\nAll requested runs finished.")
