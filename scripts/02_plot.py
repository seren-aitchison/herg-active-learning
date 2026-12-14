"""Render the three figures from results/learning_curves.csv.

  learning_curve_auroc.png -- test AUROC vs labelling budget (model quality)
  hit_discovery.png        -- share of pool actives found vs budget (discovery)
  tradeoff.png             -- the two axes against each other at a fixed budget
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "learning_curves.csv"
FIG = ROOT / "figures"
ORDER = ["random", "uncertainty", "greedy", "ucb"]
COLORS = {"random": "#888888", "uncertainty": "#1b7837",
          "greedy": "#b2182b", "ucb": "#2166ac"}
LABELS = {"random": "Random (baseline)", "uncertainty": "Uncertainty",
          "greedy": "Greedy (exploit)", "ucb": "UCB (balanced)"}


def agg(df, col):
    g = df.groupby(["strategy", "n_labeled"])[col].agg(["mean", "std", "count"])
    g["sem"] = g["std"] / np.sqrt(g["count"].clip(lower=1))
    return g.reset_index()


def curve(ax, df, col, ylabel, title):
    a = agg(df, col)
    for strat in ORDER:
        s = a[a.strategy == strat].sort_values("n_labeled")
        if s.empty:
            continue
        ax.plot(s.n_labeled, s["mean"], color=COLORS[strat],
                label=LABELS[strat], lw=2)
        ax.fill_between(s.n_labeled, s["mean"] - s["sem"], s["mean"] + s["sem"],
                        color=COLORS[strat], alpha=0.15, lw=0)
    ax.set_xlabel("Molecules labelled (experimental budget)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=9)


def main():
    df = pd.read_csv(RES)
    FIG.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 5))
    curve(ax, df, "test_auroc", "Test AUROC (scaffold-disjoint)",
          "Model quality vs labelling budget")
    fig.tight_layout(); fig.savefig(FIG / "learning_curve_auroc.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    curve(ax, df, "frac_hits_found", "Fraction of pool actives found",
          "Hit discovery vs labelling budget")
    # diagonal = random-in-expectation reference is already the 'random' line
    fig.tight_layout(); fig.savefig(FIG / "hit_discovery.png", dpi=150)
    plt.close(fig)

    # tradeoff at a fixed mid budget
    budget = 800
    sub = df[df.n_labeled.between(budget - 25, budget + 25)]
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for strat in ORDER:
        s = sub[sub.strategy == strat]
        if s.empty:
            continue
        ax.scatter(s.frac_hits_found.mean(), s.test_auroc.mean(),
                   s=140, color=COLORS[strat], zorder=3)
        ax.annotate(LABELS[strat],
                    (s.frac_hits_found.mean(), s.test_auroc.mean()),
                    textcoords="offset points", xytext=(8, 6), fontsize=9)
    ax.set_xlabel(f"Fraction of actives found (at ~{budget} labels)")
    ax.set_ylabel(f"Test AUROC (at ~{budget} labels)")
    ax.set_title("The two goals pull apart:\ndiscovery (x) vs model quality (y)")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG / "tradeoff.png", dpi=150)
    plt.close(fig)
    print(f"wrote 3 figures to {FIG.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
