"""Run the active-learning experiment and write results/learning_curves.csv.

Each (strategy, seed) run starts from the same random seed-set, then reveals
labels BATCH at a time according to the strategy, retraining a RandomForest
each round and recording two outcomes on the fixed scaffold-disjoint test set:
  * test_auroc / test_ap  -- how good the model is  (model-improvement axis)
  * frac_hits_found       -- share of pool actives already in hand  (discovery)

Config is overridable by env vars so CI can run a fast subset:
  AL_N_SEEDS   (default 10)
  AL_MAX_LABELS(default 1600)
"""
from __future__ import annotations
import os, sys, time
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common as C  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "herg_chembl240_ic50.csv"
OUT = ROOT / "results" / "learning_curves.csv"

N_SEEDS = int(os.environ.get("AL_N_SEEDS", 10))
MAX_LABELS = int(os.environ.get("AL_MAX_LABELS", 1600))
N_TREES = 200


def one_run(X, y, test_mask, strategy, seed):
    rng = np.random.RandomState(1000 + seed)
    pool = np.where(~test_mask)[0].copy()
    rng.shuffle(pool)
    n_pool_pos = int(y[pool].sum())
    labelled = list(pool[:C.SEED_SET])
    unlabelled = list(pool[C.SEED_SET:])
    yt = y[test_mask]
    Xt = X[test_mask]
    rows = []
    while True:
        clf = RandomForestClassifier(n_estimators=N_TREES, n_jobs=-1,
                                     random_state=seed)
        clf.fit(X[labelled], y[labelled])
        tp = clf.predict_proba(Xt)[:, 1]
        rows.append(dict(
            strategy=strategy, seed=seed, n_labeled=len(labelled),
            test_auroc=roc_auc_score(yt, tp),
            test_ap=average_precision_score(yt, tp),
            frac_hits_found=int(y[labelled].sum()) / n_pool_pos,
        ))
        if len(labelled) >= MAX_LABELS or not unlabelled:
            break
        cand = np.array(unlabelled)
        k = min(C.BATCH, len(cand))
        if strategy == "random":
            pick = rng.choice(len(cand), size=k, replace=False)
        elif strategy in ("uncertainty", "greedy"):
            # these need only the mean P(blocker): one fast forest call
            mean_p = clf.predict_proba(X[cand])[:, 1]
            score = C.acquisition_scores(strategy, mean_p, None)
            pick = np.argsort(-score)[:k]
        else:  # ucb: needs the per-tree disagreement as its exploration signal
            mean_p, tstd = C.tree_probabilities(clf, X[cand])
            score = C.acquisition_scores("ucb", mean_p, tstd)
            pick = np.argsort(-score)[:k]
        picked = cand[pick].tolist()
        labelled += picked
        taken = set(picked)
        unlabelled = [u for u in unlabelled if u not in taken]
    return rows


def main():
    df = pd.read_csv(DATA)
    y = (df["pIC50"].values >= C.BLOCKER_THRESHOLD).astype(int)
    print(f"[featurize] {len(df)} molecules ...", flush=True)
    X = C.featurize(df["smiles"].values)
    test_mask = C.scaffold_test_mask(df["scaffold"].values, C.TEST_FRAC, seed=0)
    print(f"[split] pool={int((~test_mask).sum())} test={int(test_mask.sum())} "
          f"pool_actives={int(y[~test_mask].sum())} "
          f"test_active_rate={y[test_mask].mean():.3f}", flush=True)
    print(f"[config] seeds={N_SEEDS} max_labels={MAX_LABELS} "
          f"strategies={','.join(C.STRATEGIES)}", flush=True)

    all_rows, t0 = [], time.time()
    for strategy in C.STRATEGIES:
        ts = time.time()
        for seed in range(N_SEEDS):
            all_rows.extend(one_run(X, y, test_mask, strategy, seed))
        print(f"  {strategy:<12} done ({time.time()-ts:.0f}s)", flush=True)

    res = pd.DataFrame(all_rows)
    OUT.parent.mkdir(exist_ok=True)
    res.to_csv(OUT, index=False)
    print(f"[done] {len(res)} rows -> {OUT.relative_to(ROOT)} "
          f"({time.time()-t0:.0f}s total)", flush=True)


if __name__ == "__main__":
    main()
