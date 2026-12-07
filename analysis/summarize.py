"""Make paper tables, paired statistics and figures from the result CSVs.

Usage:  python analysis/summarize.py --results-dir results --out-dir analysis
Outputs: <out>/tables/*.csv, <out>/summary.md, <out>/figures/*.png
"""
import argparse, glob, os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ORDER = ["pca", "autoencoder", "mi_only", "direct_linear", "proposed", "classical_control"]
NAME = {"pca": "PCA+VQC", "autoencoder": "AE+VQC", "mi_only": "MI-only+VQC",
        "direct_linear": "DirectLinear+VQC", "proposed": "Proposed+VQC",
        "classical_control": "Classical control (MLP)"}

ap = argparse.ArgumentParser()
ap.add_argument("--results-dir", default="results")
ap.add_argument("--out-dir", default="analysis")
ap.add_argument("--reference", default="proposed", help="method compared against all others")
a = ap.parse_args()
os.makedirs(os.path.join(a.out_dir, "tables"), exist_ok=True)
os.makedirs(os.path.join(a.out_dir, "figures"), exist_ok=True)

files = sorted(glob.glob(os.path.join(a.results_dir, "*_results.csv")))
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
df["method"] = pd.Categorical(df["method"], ORDER, ordered=True)
md = []


def pm(x, d=3):
    return f"{np.mean(x):.{d}f} ± {np.std(x, ddof=1) if len(x) > 1 else 0:.{d}f}"


for ds, d in df.groupby("dataset"):
    rows = []
    for (setup, method), g in d.groupby(["setup", "method"], observed=True):
        rows.append(dict(setup=setup, method=NAME[method], seeds=len(g), test_acc=pm(g.test_acc),
                         macro_f1=pm(g.macro_f1), precision=pm(g.precision) if g.precision.notna().all() else "n/a",
                         recall=pm(g.recall) if g.recall.notna().all() else "n/a",
                         params=f"{g.n_params.mean():.0f}",
                         depth="-" if g.circuit_depth.isna().all() else f"{g.circuit_depth.iloc[0]:.0f}",
                         train_secs=f"{g.train_secs.mean():.0f}",
                         infer_ms=(f"{g.infer_secs.mean()*1000:.0f}" if "infer_secs" in g and g.infer_secs.notna().all() else "n/a")))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(a.out_dir, "tables", f"{ds}_summary.csv"), index=False)
    md += [f"\n## {ds}: mean ± std over seeds (test split)\n", t.to_markdown(index=False)]

    # paired comparison of the reference method against every other (same seeds)
    pr = []
    for setup, g in d.groupby("setup"):
        ref = g[g.method == a.reference].set_index("seed").test_acc
        for m in ORDER:
            if m == a.reference:
                continue
            oth = g[g.method == m].set_index("seed").test_acc
            idx = ref.index.intersection(oth.index)
            diff = (ref[idx] - oth[idx]).values
            n = len(diff)
            if n > 1 and diff.std(ddof=1) > 0:
                p = stats.ttest_rel(ref[idx], oth[idx]).pvalue
                h = stats.t.ppf(0.975, n - 1) * diff.std(ddof=1) / np.sqrt(n)
            else:
                p, h = np.nan, np.nan
            pr.append(dict(setup=setup, comparison=f"{NAME[a.reference]} - {NAME[m]}", n_seeds=n,
                           mean_diff=round(diff.mean(), 4), ci95=f"±{h:.3f}" if h == h else "n/a",
                           p_paired_t=round(p, 4) if p == p else "n/a"))
    pt = pd.DataFrame(pr)
    pt.to_csv(os.path.join(a.out_dir, "tables", f"{ds}_paired_tests.csv"), index=False)
    md += [f"\n### {ds}: paired difference in test accuracy ({NAME[a.reference]} minus others)\n",
           pt.to_markdown(index=False)]

    # figure 1: accuracy bars
    fig, ax = plt.subplots(figsize=(9, 4))
    setups = sorted(d.setup.unique())
    w = 0.13
    for i, m in enumerate(ORDER):
        mu = [d[(d.setup == s) & (d.method == m)].test_acc.mean() for s in setups]
        sd = [d[(d.setup == s) & (d.method == m)].test_acc.std(ddof=1) for s in setups]
        ax.bar(np.arange(len(setups)) + (i - 2.5) * w, mu, w, yerr=sd, capsize=2, label=NAME[m])
    ax.set_xticks(range(len(setups))); ax.set_xticklabels([s.replace("q", " qubits") for s in setups])
    ax.set_ylabel("Test accuracy"); ax.set_title(f"{ds}: accuracy under a qubit budget")
    ax.set_ylim(0.4, 1.0); ax.legend(fontsize=7, ncol=2); fig.tight_layout()
    fig.savefig(os.path.join(a.out_dir, "figures", f"{ds}_accuracy.png"), dpi=200); plt.close(fig)

    # figure 2: accuracy vs trainable parameters (efficiency)
    fig, axs = plt.subplots(1, len(setups), figsize=(4 * len(setups), 3.4), sharey=False)
    for ax, s in zip(np.atleast_1d(axs), setups):
        for m in ORDER:
            g = d[(d.setup == s) & (d.method == m)]
            ax.errorbar(g.n_params.mean(), g.test_acc.mean(), yerr=g.test_acc.std(ddof=1), fmt="o", label=NAME[m])
        ax.set_xscale("log"); ax.set_xlabel("trainable parameters"); ax.set_title(f"{s}")
    np.atleast_1d(axs)[0].set_ylabel("Test accuracy"); np.atleast_1d(axs)[-1].legend(fontsize=6)
    fig.suptitle(f"{ds}: accuracy vs model size"); fig.tight_layout()
    fig.savefig(os.path.join(a.out_dir, "figures", f"{ds}_params_vs_acc.png"), dpi=200); plt.close(fig)

with open(os.path.join(a.out_dir, "summary.md"), "w") as f:
    f.write("# Results summary\n" + "\n".join(md) + "\n")
print(open(os.path.join(a.out_dir, "summary.md")).read())
