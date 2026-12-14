"""Print the headline table used in the README and claim tests, and write
results/summary.csv. Reads results/learning_curves.csv."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "results" / "learning_curves.csv")
ORDER = ["random", "uncertainty", "greedy", "ucb"]


def nearest_budget_grid(df):
    # labelling budgets are shared across strategies (same seed-set/batch)
    return sorted(df.n_labeled.unique())


def table_at(budget, tol=30):
    sub = df[df.n_labeled.between(budget - tol, budget + tol)]
    g = (sub.groupby("strategy")
            .agg(test_auroc=("test_auroc", "mean"),
                 auroc_sd=("test_auroc", "std"),
                 frac_hits=("frac_hits_found", "mean"),
                 hits_sd=("frac_hits_found", "std"))
            .reindex(ORDER))
    return g


def auc_of_curve(col):
    # area under the (budget, metric) curve per strategy, trapezoid, normalised
    out = {}
    for s in ORDER:
        d = df[df.strategy == s].groupby("n_labeled")[col].mean().sort_index()
        trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
        out[s] = trapz(d.values, d.index) / (d.index.max() - d.index.min())
    return out


rows = []
for b in [300, 600, 800, 1000, 1200, 1600]:
    if df.n_labeled.max() < b - 30:
        continue
    t = table_at(b)
    print(f"\n==== budget ~{b} labels ====")
    print(t.round(3).to_string())
    for strat in ORDER:
        if strat in t.index and not np.isnan(t.loc[strat, "test_auroc"]):
            rows.append(dict(budget=b, strategy=strat,
                             test_auroc=round(t.loc[strat, "test_auroc"], 4),
                             frac_hits_found=round(t.loc[strat, "frac_hits"], 4)))

print("\n==== area under learning curve (normalised) ====")
alc_auroc = auc_of_curve("test_auroc")
alc_hits = auc_of_curve("frac_hits_found")
for s in ORDER:
    print(f"  {s:<12} AUROC-ALC={alc_auroc[s]:.4f}   hits-ALC={alc_hits[s]:.4f}")

seed_auroc = df[df.n_labeled == df.n_labeled.min()].groupby("strategy")["test_auroc"].mean()
print(f"\nseed-set ({int(df.n_labeled.min())} labels) test AUROC ~ "
      f"{seed_auroc.mean():.3f}")
print(f"max budget reached: {int(df.n_labeled.max())}  seeds: {df.seed.nunique()}")

pd.DataFrame(rows).to_csv(ROOT / "results" / "summary.csv", index=False)
print(f"\nwrote results/summary.csv")
