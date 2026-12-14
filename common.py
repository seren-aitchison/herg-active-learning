"""Shared building blocks for the active-learning experiment.

Featurization (Morgan), a scaffold-disjoint test split, and the four
acquisition functions. Kept in one place so the experiment script and the
tests use exactly the same definitions.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

BLOCKER_THRESHOLD = 6.0  # pIC50 >= 6.0  (IC50 <= 1 uM): standard hERG blocker cut
FP_BITS = 2048
FP_RADIUS = 2
SEED_SET = 100           # initial randomly-labelled molecules
BATCH = 50               # molecules revealed per round
TEST_FRAC = 0.20         # fraction of molecules held out (by whole scaffolds)
STRATEGIES = ("random", "uncertainty", "greedy", "ucb")
UCB_BETA = 1.0           # exploration weight on the tree-disagreement term


def featurize(smiles: np.ndarray) -> np.ndarray:
    """Binary Morgan fingerprints. Deterministic, ~2 s for the whole set."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_BITS)
    X = np.zeros((len(smiles), FP_BITS), dtype=np.uint8)
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"unparseable SMILES at row {i}: {smi!r}")
        fp = gen.GetFingerprint(mol)
        X[i] = np.frombuffer(bytes(fp.ToBitString(), "ascii"), np.uint8) - ord("0")
    return X


def scaffold_test_mask(scaffolds: np.ndarray, frac: float = TEST_FRAC,
                       seed: int = 0) -> np.ndarray:
    """Hold out whole Bemis-Murcko scaffolds until ~`frac` of molecules are in
    the test set. The test set therefore shares no scaffold with the pool, so
    test performance measures generalisation to unseen chemistry, not recall of
    memorised series."""
    rng = np.random.RandomState(seed)
    uniq = list(pd.unique(scaffolds))
    rng.shuffle(uniq)
    counts = pd.Series(scaffolds).value_counts().to_dict()
    chosen, total, target = set(), 0, int(frac * len(scaffolds))
    for s in uniq:
        if total >= target:
            break
        chosen.add(s)
        total += counts[s]
    return pd.Series(scaffolds).isin(chosen).values


def acquisition_scores(strategy: str, mean_proba: np.ndarray,
                       tree_std: np.ndarray) -> np.ndarray:
    """Return a score per candidate; the top-`BATCH` scores are acquired.

    uncertainty  -> most uncertain first  (closest to p=0.5): improves the model
    greedy       -> highest predicted activity first:          finds hits
    ucb          -> predicted activity + beta * disagreement:   a compromise
    (random is handled by the caller; it needs no model.)
    """
    if strategy == "uncertainty":
        return -np.abs(mean_proba - 0.5)
    if strategy == "greedy":
        return mean_proba
    if strategy == "ucb":
        if tree_std is None:
            raise ValueError("ucb needs the per-tree disagreement (tree_std)")
        return mean_proba + UCB_BETA * tree_std
    raise ValueError(f"unknown strategy {strategy!r}")


def tree_probabilities(clf, X):
    """Per-tree P(blocker) -> (mean, std across the forest). The std is the
    model's epistemic disagreement, used as the exploration signal."""
    per_tree = np.stack([t.predict_proba(X)[:, 1] for t in clf.estimators_])
    return per_tree.mean(0), per_tree.std(0)
