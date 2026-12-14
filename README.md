# Active learning for hERG: which compound should the lab test next?

**One question, two answers that disagree.** A screening campaign can only
afford to assay a fraction of a compound library. Which molecules you label
next depends on what you actually want — *a better model* or *more hits* —
and those two goals pull the acquisition strategy in opposite directions.
This repo measures that tension on real hERG data under a scaffold-disjoint
test, with four acquisition strategies run from an identical starting point.

> **Data provenance: Real.** 9,778 human hERG (CHEMBL240) IC50 measurements
> from ChEMBL, aggregated to one pIC50 per molecule. A molecule is a *blocker*
> if pIC50 ≥ 6.0 (IC50 ≤ 1 µM) — the standard cardiotoxicity cut. 20% of
> molecules are held out as a **scaffold-disjoint** test set (no Bemis–Murcko
> scaffold is shared with the labelling pool), so test performance measures
> generalisation to unseen chemistry, not recall of memorised series.

## The setup

Every run starts from the same 100 randomly labelled molecules, then reveals
labels 50 at a time. Each round we retrain a RandomForest on Morgan
fingerprints and record two things on the fixed test set:

| Axis | Metric | The lab goal it stands for |
|---|---|---|
| **Model quality** | test AUROC (scaffold-disjoint) | *"build a predictor that generalises"* |
| **Hit discovery** | fraction of the pool's actives already in hand | *"find blockers with the fewest assays"* |

Four strategies decide which 50 molecules to reveal each round:

- **Random** — the baseline every strategy must beat.
- **Uncertainty** — label where the model is least sure (P(blocker) ≈ 0.5).
- **Greedy** — label the molecules predicted *most* likely to be blockers.
- **UCB** — predicted activity **+** forest disagreement; explore *and* exploit.

Results below average **10 seeds**; shaded bands are ± standard error.

## Headline result

**The strategies that find the most hits produce the worst-generalising
models.** Chasing predicted actives (greedy, UCB) delivers roughly 2.7× the
hit rate of random labelling — but it biases the training set so hard that the
resulting model generalises to new scaffolds *worse* than if you had labelled
at random. You cannot maximise both from one campaign.

![Model quality vs budget](figures/learning_curve_auroc.png)
![Hit discovery vs budget](figures/hit_discovery.png)

At a budget of ~800 labelled molecules (10 seeds):

| Strategy | Test AUROC ↑ *(model quality)* | Actives found ↑ *(discovery)* |
|---|---|---|
| **Random** (baseline) | **0.683** *(best model)* | 10% *(fewest hits)* |
| **Uncertainty** | 0.656 | 21% |
| **Greedy** (exploit) | 0.634 | **28%** *(most hits)* |
| **UCB** (balanced) | 0.622 *(worst model)* | 28% |

![The two goals pull apart](figures/tradeoff.png)

## What this shows

- **There is no free lunch.** The rank order on *discovery* (greedy ≈ UCB >
  uncertainty > random) is almost the reverse of the rank order on *model
  quality* (random ≈ uncertainty > greedy > UCB). The acquisition policy that
  best serves one goal is close to the worst for the other.
- **Random is a genuinely strong baseline for model-building.** Under a
  scaffold-disjoint test, i.i.d. labelling keeps the training distribution
  representative, so it generalises best. The "smart" policies concentrate
  labels on a biased slice of chemistry and pay for it at test time — a
  concrete instance of this portfolio's recurring theme: **distribution shift
  is where naive confidence breaks.**
- **If you must pick one policy, uncertainty sampling is the compromise.** It
  matches random's model quality to within ~0.03 AUROC while finding
  about 2.1× as many actives. Pure exploitation (greedy) buys still
  more hits, but only by accepting a measurably weaker model; UCB's exploration
  bonus did **not** rescue generalisation here — its model was the weakest of
  the four.
- **Actionable reading:** choose the acquisition policy from the campaign's
  actual goal. Building a predictor to deploy on novel chemistry → label
  broadly (random / uncertainty). Triaging a library to surface actives fast →
  exploit (greedy), and don't expect the by-product model to transfer.

## Reproduce

```
pip install -r requirements.txt
python scripts/run_all.py        # writes results/ and figures/
python scripts/03_summary.py     # prints the headline table
```

The full run used here is **10 seeds** up to **1,500** labels.
A fast pass is `AL_N_SEEDS=3 AL_MAX_LABELS=800 python scripts/run_all.py`.
CI reproduces the fast pass from the committed dataset on every push, then runs
the claim tests (`tests/test_claims.py`) against the committed full-run results.

## Caveats

- One target (hERG) and one featurisation (Morgan/RF); the *ordering* of
  strategies is the transferable finding, not the absolute numbers.
- A single pooled scaffold-split test (seed 0); the labelling pool is
  re-shuffled per seed, so the variation reported is over seed-sets, not over
  test sets.
- Labels are revealed from an existing dataset, not generated by new assays, so
  this simulates the *selection* decision, not assay noise or synthesis cost.

## Files

- `common.py` — featurisation, scaffold split, acquisition functions.
- `scripts/01_run_active_learning.py` — the experiment → `results/learning_curves.csv`.
- `scripts/02_plot.py` — the three figures.
- `scripts/03_summary.py` — headline table → `results/summary.csv`.
- `data/herg_chembl240_ic50.csv` — the committed dataset (real ChEMBL).
- `tests/test_claims.py` — range-based tests locking each headline claim.

## Licence

MIT — see [LICENSE](LICENSE).
