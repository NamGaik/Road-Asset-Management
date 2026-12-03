"""Figure for the paper: budget curves of the optimizer vs baselines (reads results/baselines/budget_curve.csv).
Usage: python scripts/plot_budget_curve.py results/baselines/budget_curve.csv results/baselines/budget_curve.png"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SERIES = [("mckp_safety", "Safety-weighted knapsack (ours)", "#257de0", "-"),
          ("mckp_condition", "Condition-only knapsack", "#f47230", "-"),
          ("worst_first", "Worst-first rule", "#00b894", "-"),
          ("greedy_ratio", "Greedy benefit per rupee", "#f2a600", "-"),
          ("random", "Random order (mean)", "#9c9c9c", "--")]
PANELS = [("unseen_pct", "(a) Safety risk removed, unseen weights\n(% of maximum, mean of 500 re-weightings)"),
          ("pothole_det_pct", "(b) Pothole detections treated\n(% of all, no weights)")]

curve = pd.read_csv(sys.argv[1])
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
for ax, (metric, title) in zip(axes, PANELS):
    for key, label, color, ls in SERIES:
        d = curve[curve.method == key].sort_values("budget_inr")
        ax.plot(d.budget_inr / 1e5, d[metric], ls, color=color, lw=2 if key == "mckp_safety" else 1.5, label=label)
    ax.set_xscale("log")
    ax.set_xticks([0.1, 0.25, 0.5, 1, 2, 4, 10, 25, 69])
    ax.set_xticklabels(["0.1", "0.25", "0.5", "1", "2", "4", "10", "25", "69"])
    ax.minorticks_off()
    ax.set_xlabel("Budget (Rs lakh, log scale)")
    ax.set_title(title, fontsize=10, loc="left", color="#191919")
    ax.set_ylim(0, 100)
    ax.grid(True, color="#e6e6e6", lw=0.8)
    ax.axvline(1.0, color="#666666", lw=0.8, ls=":")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors="#666666")
axes[0].set_ylabel("%")
axes[0].legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(sys.argv[2], dpi=200)
fig.savefig(sys.argv[2].rsplit(".", 1)[0] + ".pdf")
print("saved", sys.argv[2])
