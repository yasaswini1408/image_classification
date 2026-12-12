"""Tables and figures for the noise / finite-shots experiment.

Usage: python analysis/summarize_noise.py --results-dir results_noise --out-dir analysis/noise
"""
import argparse, glob, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAME = {"pca": "PCA+VQC", "proposed": "Proposed+VQC", "direct_linear": "DirectLinear+VQC",
        "mi_only": "MI-only+VQC", "autoencoder": "AE+VQC"}
DEPOL = [("clean", 0.0), ("depol_0.001", 0.001), ("depol_0.005", 0.005), ("depol_0.01", 0.01), ("depol_0.02", 0.02)]
SHOTS = [("shots_50", "50"), ("shots_200", "200"), ("shots_1000", "1000"), ("clean", "exact")]

ap = argparse.ArgumentParser()
ap.add_argument("--results-dir", default="results_noise")
ap.add_argument("--out-dir", default="analysis/noise")
a = ap.parse_args()
os.makedirs(os.path.join(a.out_dir, "tables"), exist_ok=True)
os.makedirs(os.path.join(a.out_dir, "figures"), exist_ok=True)
df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(a.results_dir, "*_noise.csv")))],
               ignore_index=True)
md = []
for ds, d in df.groupby("dataset"):
    cond_order = list(dict.fromkeys(d.condition))
    tab = (d.groupby(["setup", "method", "condition"]).test_acc
             .agg(lambda x: f"{x.mean():.3f} ± {x.std(ddof=1) if len(x) > 1 else 0:.3f}").unstack("condition"))
    tab = tab[[c for c in cond_order if c in tab.columns]].reset_index()
    tab["method"] = tab["method"].map(lambda m: NAME.get(m, m))
    tab.to_csv(os.path.join(a.out_dir, "tables", f"{ds}_noise_summary.csv"), index=False)
    md += [f"\n## {ds}: test accuracy under noise / finite shots (mean ± std over seeds)\n", tab.to_markdown(index=False)]

    setups = sorted(d.setup.unique())
    for kind, spec, xlabel in (("depol", DEPOL, "depolarizing probability p (per qubit, per layer)"),
                               ("shots", SHOTS, "measurement shots (exact = infinite)")):
        fig, axs = plt.subplots(1, len(setups), figsize=(4.6 * len(setups), 3.6), squeeze=False)
        for ax, s in zip(axs[0], setups):
            for m in sorted(d.method.unique()):
                mu, sd = [], []
                for cname, _ in spec:
                    x = d[(d.setup == s) & (d.method == m) & (d.condition == cname)].test_acc
                    mu.append(x.mean()); sd.append(x.std(ddof=1) if len(x) > 1 else 0)
                ax.errorbar(range(len(spec)), mu, yerr=sd, marker="o", capsize=2, label=NAME.get(m, m))
            ax.set_xticks(range(len(spec))); ax.set_xticklabels([str(lab) for _, lab in spec])
            ax.set_xlabel(xlabel, fontsize=8); ax.set_title(f"{s}")
        axs[0][0].set_ylabel("Test accuracy"); axs[0][-1].legend(fontsize=7)
        fig.suptitle(f"{ds}: robustness to {'noise' if kind == 'depol' else 'finite shots'}"); fig.tight_layout()
        fig.savefig(os.path.join(a.out_dir, "figures", f"{ds}_{kind}.png"), dpi=200); plt.close(fig)

with open(os.path.join(a.out_dir, "summary.md"), "w") as f:
    f.write("# Noise and finite-shots summary\n" + "\n".join(md) + "\n")
print(open(os.path.join(a.out_dir, "summary.md")).read())
