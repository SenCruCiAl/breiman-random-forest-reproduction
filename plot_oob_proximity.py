"""WBC pilot figure, drawn from the recorded CSV files in results/ (no recomputation)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = {"standard": "#2a78d6", "oob": "#eb6834", "OOB vote baseline": "#52514e"}
LABELS = {"standard": "standard proximity", "oob": "OOB proximity", "OOB vote baseline": "OOB votes (no proximity)"}
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.titlecolor": TEXT, "axes.titlesize": 10.5,
                     "axes.spines.top": False, "axes.spines.right": False})


def series(ax, x, groups, key, center=np.median):
    """One dot per x: the center, with a bar over the central 95% of repetitions."""
    mid = [center(g) for g in groups]
    lo, hi = zip(*[np.percentile(g, [2.5, 97.5], method="nearest") for g in groups])
    ax.vlines(x, lo, np.minimum(hi, 1e6), color=COLORS[key], lw=2, alpha=0.45)
    ax.plot(x, mid, "o", ms=7, color=COLORS[key], label=LABELS[key])


a = pd.read_csv("results/oob_proximity_a_forest_size.csv")
b = pd.read_csv("results/oob_proximity_b_duplicates.csv")
c = pd.read_csv("results/oob_proximity_c_label_noise.csv")
fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))

ax, sizes = axes[0], sorted(a.n_trees.unique())
for v, dx in (("standard", -0.1), ("oob", 0.1)):
    series(ax, np.arange(len(sizes)) + dx, [a[(a.n_trees == n) & (a.variant == v)].mad_ratio for n in sizes], v)
ax.set_xticks(range(len(sizes)), sizes)
ax.set_xlabel("trees in the forest")
ax.set_title("A. The OOB advantage fades with forest size", loc="left")

ax, data = axes[1], ["with duplicates", "distinct rows"]
for v, dx in (("standard", -0.1), ("oob", 0.1)):
    series(ax, np.arange(2) + dx, [b[(b.data == d) & (b.variant == v)].mad_ratio for d in data], v)
ax.set_xticks(range(2), data)
ax.set_xlim(-0.6, 1.6)
ax.set_title("B. Dropping duplicate rows shrinks the gap", loc="left")
for ax in axes[:2]:
    ax.set_yscale("log")
    ax.set_ylim(2, 1000)
    ax.set_ylabel("malignant MAD / benign MAD (log scale)")

ax, noise = axes[2], sorted(c.noise.unique())
for key, name, dx in (("standard", "standard, normalized", -0.15), ("oob", "oob, normalized", 0),
                      ("OOB vote baseline", "OOB vote baseline", 0.15)):
    series(ax, np.arange(2) + dx, [c[(c.noise == n) & (c.score == name)].auc_within_class for n in noise], key, np.mean)
ax.set_xticks(range(2), [f"{n:.0%} of labels flipped" for n in noise])
ax.set_xlim(-0.6, 1.6)
ax.set_ylabel("AUC for finding flipped labels, within class")
ax.set_title("C. OOB proximity finds label errors less well", loc="left")

for ax in axes:
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
handles, labels = axes[2].get_legend_handles_labels()
fig.legend(handles, labels, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.06))
fig.tight_layout()
fig.savefig("figures/oob_proximity_study.png", dpi=150, bbox_inches="tight", facecolor="white")
