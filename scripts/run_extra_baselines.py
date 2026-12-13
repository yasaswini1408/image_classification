"""Extra baselines (mRMR, LDA, random projection, full-feature MLP). Resumable.
Results go to a NEW folder (results_extra/), so the original 180 results are never touched.
Same splits, seeds and training settings as run_experiments.py.

Smoke test (about 1 minute):
  python scripts/run_extra_baselines.py --config configs/fashion_mnist.yaml --setups 2q --seeds 1 --epochs 2 --out-dir /content/tmp_extra
Full run:
  python scripts/run_extra_baselines.py --config configs/fashion_mnist.yaml --seeds 5 --epochs 100 --layers 3 --out-dir results_extra
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from src.config import load_config
from src.features import load_feature_cache
from src.splits import make_split
from src.reduction_extra import reduce_extra
from src.models import HybridQNN
from src.models_extra import FullMLP
from src.train import train_model
from src.results_io import load_done, make_key, append_row

VARIANTS = {                       # method -> (reduction, head)
    "mrmr": ("mrmr", "vqc"),
    "lda": ("lda", "vqc"),
    "mi_prune_lda": ("mi_prune_lda", "vqc"),
    "random_projection": ("random_projection", "vqc"),
    "mlp_full": ("full", "mlp"),
}

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--setups", nargs="*", default=None)
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--methods", nargs="*", default=list(VARIANTS))
ap.add_argument("--epochs", type=int, default=100)
ap.add_argument("--layers", type=int, default=3)
ap.add_argument("--batch-size", type=int, default=64)
ap.add_argument("--lr-classical", type=float, default=3e-3)
ap.add_argument("--lr-circuit", type=float, default=3e-2)
ap.add_argument("--out-dir", default="results_extra")
a = ap.parse_args()

cfg = load_config(a.config)
out_path = os.path.join(a.out_dir, f"{cfg['dataset']}_results.csv")
done = load_done(out_path)
Xp, yp, Xt, yt = load_feature_cache(cfg)
setups = [s for s in cfg["setups"] if a.setups is None or s["name"] in a.setups]
seeds = cfg["seeds"][: a.seeds]
print(f"{cfg['dataset']}: setups={[s['name'] for s in setups]} seeds={seeds} methods={a.methods}; "
      f"already done: {len(done)}; saving to {out_path}\n")

for seed in seeds:
    for setup in setups:
        q = setup["n_qubits"]
        split = None
        for method in a.methods:
            if make_key(cfg["dataset"], setup["name"], method, seed) in done:
                continue
            if split is None:
                split = make_split(Xp, yp, Xt, yt, setup["classes"], cfg["split"], seed)
            red_name, head = VARIANTS[method]
            red = reduce_extra(red_name, split, q, seed, **cfg["reduction"])
            torch.manual_seed(seed)
            net = (HybridQNN(red.out_dim, q, split["n_classes"], red.mode == "project", a.layers)
                   if head == "vqc" else FullMLP(red.out_dim, split["n_classes"]))
            t = time.time()
            m = train_model(net, red, split, seed, epochs=a.epochs, bs=a.batch_size,
                            lr_classical=a.lr_classical, lr_circuit=a.lr_circuit)
            append_row(out_path, dict(dataset=cfg["dataset"], setup=setup["name"], n_qubits=q,
                       classes="-".join(map(str, setup["classes"])), method=method, seed=seed,
                       head=head, n_layers=a.layers, epochs=a.epochs, in_dim=red.out_dim,
                       batch_size=a.batch_size, lr_classical=a.lr_classical,
                       lr_circuit=a.lr_circuit, **m))
            print(f"seed {seed} {setup['name']} {method:<18} val={m['val_acc']:.3f} test={m['test_acc']:.3f} "
                  f"f1={m['macro_f1']:.3f} params={m['n_params']} time={time.time()-t:.0f}s", flush=True)
print("\nAll requested runs finished.")
