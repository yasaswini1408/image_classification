"""Combine the MAIN results and the EXTRA-baseline results into one comparison.

Usage: python analysis/summarize_all.py --results-dirs results results_extra --out-dir analysis/all
Outputs: <out>/tables/*.csv, <out>/summary.md, <out>/figures/*.png
"""
import argparse, glob, os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ORDER = ["pca", "autoencoder", "random_projection", "lda", "mrmr", "mi_only", "direct_linear",
         "proposed", "mi_prune_lda", "classical_control", "mlp_full"]
NAME = {"pca": "PCA+VQC", "autoencoder": "AE+VQC", "random_projection": "RandomProj+VQC",
        "lda": "LDA+VQC", "mrmr": "mRMR+VQC", "mi_only": "MI-only+VQC",
        "direct_linear": "DirectLinear+VQC", "proposed": "Proposed+VQC", "mi_prune_lda": "MI+Prune+LDA+VQC",
        "classical_control": "Classical control (MLP, reduced)", "mlp_full": "Full-feature MLP (no budget)"}

ap = argparse.ArgumentParser()
ap.add_argument("--results-dirs", nargs="+", default=["results", "results_extra"])
ap.add_argument("--out-dir", default="analysis/all")
ap.add_argument("--reference", default="proposed")
a = ap.parse_args()
os.makedirs(os.path.join(a.out_dir, "tables"), exist_ok=True)
os.makedirs(os.path.join(a.out_dir, "figures"), exist_ok=True)

files = [f for d in a.results_dirs for f in sorted(glob.glob(os.path.join(d, "*_results.csv")))]
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
df = df.drop_duplicates(["dataset", "setup", "method", "seed"])
present = [m for m in ORDER if m in set(df.method)]
df["method"] = pd.Categorical(df["method"], present, ordered=True)
md = []


def pm(x, d=3):
    return f"{np.mean(x):.{d}f} ± {np.std(x, ddof=1) if len(x) > 1 else 0:.{d}f}"


for ds, d in df.groupby("dataset"):
    rows = []
    for (setup, method), g in d.groupby(["setup", "method"], observed=True):
        rows.append(dict(setup=setup, method=NAME[method], seeds=len(g), test_acc=pm(g.test_acc),
                         macro_f1=pm(g.macro_f1), params=f"{g.n_params.mean():.0f}",
                         depth="-" if g.circuit_depth.isna().all() else f"{g.circuit_depth.iloc[0]:.0f}"))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(a.out_dir, "tables", f"{ds}_all_methods.csv"), index=False)
    md += [f"\n## {ds}: all methods, mean ± std over seeds (test split)\n", t.to_markdown(index=False)]

    pr = []
    for setup, g in d.groupby("setup"):
        ref = g[g.method == a.reference].set_index("seed").test_acc
        for m in present:
            if m == a.reference:
                continue
            oth = g[g.method == m].set_index("seed").test_acc
            idx = ref.index.intersection(oth.index)
            if len(idx) < 2:
                continue
            diff = (ref[idx] - oth[idx]).values
            n = len(diff)
            if diff.std(ddof=1) > 0:
                p = stats.ttest_rel(ref[idx], oth[idx]).pvalue
                h = stats.t.ppf(0.975, n - 1) * diff.std(ddof=1) / np.sqrt(n)
            else:
                p, h = np.nan, np.nan
            pr.append(dict(setup=setup, comparison=f"{NAME[a.reference]} - {NAME[m]}", n_seeds=n,
                           mean_diff=round(diff.mean(), 4), ci95=f"±{h:.3f}" if h == h else "n/a",
                           p_paired_t=round(p, 4) if p == p else "n/a"))
    pt = pd.DataFrame(pr)
    pt.to_csv(os.path.join(a.out_dir, "tables", f"{ds}_all_paired_tests.csv"), index=False)
    md += [f"\n### {ds}: paired difference in test accuracy ({NAME[a.reference]} minus others)\n",
           pt.to_markdown(index=False)]

    setups = sorted(d.setup.unique())
    fig, ax = plt.subplots(figsize=(11, 4.2))
    w = 0.8 / len(present)
    for i, m in enumerate(present):
        mu = [d[(d.setup == s) & (d.method == m)].test_acc.mean() for s in setups]
        sd = [d[(d.setup == s) & (d.method == m)].test_acc.std(ddof=1) for s in setups]
        ax.bar(np.arange(len(setups)) + (i - (len(present) - 1) / 2) * w, mu, w, yerr=sd, capsize=1.5, label=NAME[m])
    ax.set_xticks(range(len(setups))); ax.set_xticklabels([s.replace("q", " qubits") for s in setups])
    ax.set_ylabel("Test accuracy"); ax.set_ylim(0.4, 1.0)
    ax.set_title(f"{ds}: all methods under a qubit budget"); ax.legend(fontsize=6, ncol=2); fig.tight_layout()
    fig.savefig(os.path.join(a.out_dir, "figures", f"{ds}_all_accuracy.png"), dpi=200); plt.close(fig)

with open(os.path.join(a.out_dir, "summary.md"), "w") as f:
    f.write("# Results summary (main + extra baselines)\n" + "\n".join(md) + "\n")
print(open(os.path.join(a.out_dir, "summary.md")).read())
