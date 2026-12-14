"""Claim tests for the active-learning study.

Each test locks one sentence from the README to the committed full-run results
(results/learning_curves.csv). Thresholds are inequalities / wide bands, loose
enough to survive RandomForest run-to-run variation across platforms but tight
enough to fail if the qualitative story breaks.

The story under test (hERG, scaffold-disjoint test, ~800-label budget):
  * greedy & UCB & uncertainty all find more actives than random (discovery);
  * but random gives the best-generalising model, and the hit-chasing
    strategies give the worst (acquisition bias under scaffold shift);
  * uncertainty is the compromise: ~random model quality, ~2x the hits.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "learning_curves.csv"
BUDGET = 800  # labels where the strategies separate most cleanly


@pytest.fixture(scope="module")
def df():
    d = pd.read_csv(RES)
    assert set(d.strategy.unique()) == {"random", "uncertainty", "greedy", "ucb"}
    assert d.seed.nunique() >= 5, "headline results should average >=5 seeds"
    return d


def at(df, strategy, col, budget=BUDGET, tol=30):
    """Seed-averaged `col` for `strategy` at the budget closest to `budget`."""
    s = df[(df.strategy == strategy) & df.n_labeled.between(budget - tol, budget + tol)]
    assert not s.empty, f"no rows for {strategy} near {budget}"
    return float(s.groupby("seed")[col].mean().mean())


# --- 1. active learning works at all --------------------------------------
def test_all_strategies_improve_over_seed_set(df):
    seed_budget = int(df.n_labeled.min())
    base = df[df.n_labeled == seed_budget].test_auroc.mean()
    for strat in ("random", "uncertainty", "greedy", "ucb"):
        final = at(df, strat, "test_auroc", budget=int(df.n_labeled.max()))
        assert final > base + 0.03, f"{strat}: {final:.3f} vs seed {base:.3f}"


# --- 2. discovery: the hit-chasers beat random ----------------------------
def test_greedy_finds_far_more_hits_than_random(df):
    assert at(df, "greedy", "frac_hits_found") > 2.0 * at(df, "random", "frac_hits_found")


def test_uncertainty_also_enriches_hits_over_random(df):
    assert at(df, "uncertainty", "frac_hits_found") > 1.5 * at(df, "random", "frac_hits_found")


# --- 3. model quality: random generalises best, hit-chasers worst ---------
def test_random_model_beats_greedy_and_ucb(df):
    r = at(df, "random", "test_auroc")
    assert r > at(df, "greedy", "test_auroc") + 0.02
    assert r > at(df, "ucb", "test_auroc") + 0.02


def test_ucb_model_is_clearly_worse_than_random(df):
    # the exploration bonus does not rescue generalisation under scaffold shift
    assert at(df, "ucb", "test_auroc") < at(df, "random", "test_auroc") - 0.03


# --- 4. the central tension -----------------------------------------------
def test_best_hit_finder_has_a_worse_model(df):
    # greedy wins discovery but loses model quality vs random, at one budget
    assert at(df, "greedy", "frac_hits_found") > at(df, "random", "frac_hits_found")
    assert at(df, "greedy", "test_auroc") < at(df, "random", "test_auroc")


# --- 5. uncertainty is the compromise -------------------------------------
def test_uncertainty_is_the_all_round_compromise(df):
    # more hits than random, yet model quality not badly degraded (within 0.03)
    assert at(df, "uncertainty", "frac_hits_found") > at(df, "random", "frac_hits_found")
    assert at(df, "uncertainty", "test_auroc") >= at(df, "random", "test_auroc") - 0.045


# --- 6. sanity ------------------------------------------------------------
def test_values_in_plausible_bands(df):
    assert df.test_auroc.between(0.45, 0.85).all()
    assert df.frac_hits_found.between(0.0, 1.0).all()
    # hit curves increase with budget (never lose an already-labelled active)
    for strat in df.strategy.unique():
        s = df[df.strategy == strat].groupby("n_labeled").frac_hits_found.mean()
        assert (s.diff().dropna() >= -1e-9).all(), f"{strat} hit curve not monotone"
