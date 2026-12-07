"""Convergence of forked continuations, one curve per target.

Four panels, one per measure, all drawn as distances so every curve falls
toward zero and the figure reads in one direction. Each curve is the spread
between continuations of a trajectory; easy targets are drawn in blue and hard
in red, so the split stays visible without pooling them.

Error bars are the standard error over trajectories, not over designs, since
the continuations within a trajectory share a prefix and are not independent.

    python plot_reference.py --csv reference.csv -o reference
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from binder_geometry import REPO

PANELS = [
    ("spread", "backbone C$\\alpha$ RMSD ($\\AA$)", 1.5),
    ("seqid_sib", "sequence distance (1 - identity)", None),
    ("jac_sib", "interface contact distance (1 - Jaccard)", None),
    ("iseq_sib", "interface sequence distance", None),
]
TARGETS = [
    ("04_IFNAR2", "easy", "#1f4e79", "o"),
    ("01_PD1", "easy", "#2e75b6", "s"),
    ("02_PDL1", "easy", "#7ba7d7", "^"),
    ("05_CD45", "hard", "#b03030", "D"),
    ("27_HER2_AAV", "hard", "#d98080", "v"),
]


def curve(df, col, invert):
    per = df.groupby(["branch_step", "origin"])[col].mean().reset_index()
    per["v"] = (1.0 - per[col]) if invert else per[col]
    g = per.groupby("branch_step")["v"]
    m, s, n = g.mean(), g.std(ddof=1), g.count()
    return m.index.to_numpy(), m.to_numpy(), (s / np.sqrt(n)).to_numpy()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("-o", default="reference")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.8))

    for ax, (col, label, mark) in zip(axes.ravel(), PANELS):
        invert = col != "spread"
        for target, cls, colour, marker in TARGETS:
            sub = df[df["target"] == target]
            if sub.empty:
                continue
            x, y, e = curve(sub, col, invert)
            ax.errorbar(x, y, yerr=e, color=colour, linewidth=1.3,
                        marker=marker, markersize=4.2, markerfacecolor=colour,
                        markeredgecolor="black", markeredgewidth=0.5,
                        capsize=2, elinewidth=0.8,
                        label=f"{target} ({cls})")
        if mark is not None:
            ax.axhline(mark, color="black", linewidth=0.8, linestyle=":")
            ax.text(362, mark + 0.35, f"{mark} $\\AA$", fontsize=8, ha="right")
        ax.set_xlabel("fork step (of 400)")
        ax.set_ylabel(label, fontsize=9)
        ax.set_xlim(0, 365)
        ax.set_ylim(bottom=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("bottom", "left"):
            ax.spines[side].set_color("black")
        ax.tick_params(colors="black", labelsize=8)

    axes[0][0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    res = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    for ext in ("png", "pdf"):
        fig.savefig(f"{res}/{args.o}.{ext}", dpi=200, bbox_inches="tight")
    print(f"wrote {res}/{args.o}.png and .pdf")
