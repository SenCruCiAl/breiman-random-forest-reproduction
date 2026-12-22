"""Part 3 figure, drawn from the recorded CSV files in results/."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from datasets import SHAPES
from multi_dataset_study import MARGIN, corrected_interval

BLUE, ORANGE, TEXT, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": TEXT, "axes.titlesize": 10.5, "axes.spines.top": False, "axes.spines.right": False})
names = list(SHAPES)
ypos = np.arange(len(names))[::-1]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))

ax = axes[0]
crit = pd.read_csv("results/multi_dataset_criterion.csv")
ax.axvspan(-MARGIN, MARGIN, color=GRID, alpha=0.6, lw=0, label="±1 point (equivalence margin)")
ax.axvline(0, color=MUTED, lw=1)
for y, n in zip(ypos, names):
    w = crit[(crit.dataset == n) & (crit.setting == "Selection")].pivot(index="repeat", columns="criterion", values="error")
    d = w.entropy - w.gini
    half = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
    first = y == ypos[0]
    ax.hlines(y, *corrected_interval(d, 0.95), color=BLUE, lw=2, alpha=0.45, label="corrected 95% interval" if first else None)
    ax.hlines(y, d.mean() - half, d.mean() + half, color=ORANGE, lw=5, label="Part 2's method (too narrow)" if first else None)
    ax.plot(d.mean(), y, "o", color=TEXT, ms=5)
ax.set_yticks(ypos, names)
ax.set_xlabel("entropy − Gini test error, percentage points\n(← entropy better · Gini better →)")
ax.set_title("Gini vs. entropy: no dataset shows a difference", loc="left", pad=44)
ax.legend(frameon=False, fontsize=8.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)

ax = axes[1]
prox = pd.read_csv("results/multi_dataset_proximity.csv")
auc = prox[prox.metric == "label_error_auc"].groupby(["dataset", "variant"]).value.mean().unstack()
for v, c, m, label in (("standard", BLUE, "o", "standard proximity"), ("oob", ORANGE, "s", "OOB proximity"),
                       ("votes", MUTED, "D", "OOB votes (no proximity)")):
    ax.plot(auc.loc[names, v], ypos, m, color=c, ms=7, alpha=0.85, label=label)
ax.set_yticks(ypos, names)
ax.set_xlabel("AUC for finding planted label errors (within class)")
ax.set_title("OOB proximity finds label errors less well", loc="left", pad=44)
ax.legend(frameon=False, fontsize=8.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, columnspacing=1, handletextpad=0.2)
for ax in axes:
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig("figures/multi_dataset_study.png", dpi=150, bbox_inches="tight", facecolor="white")
