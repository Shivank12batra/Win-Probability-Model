# Goal-rate drift and draw under-prediction (pre-registered 2026-12-17)

Written during the end-to-end sanity sweep, before any code for the fix existed.

## What the sweep found

The champion (XT-champC: C on state+tuned, restricted xT frame, 5,189 test
matches) predicts about 3.7% too many goals on the test seasons:

| season | window pred / obs |
|---|---|
| training seasons (fold 2025 refit check) | 1.002 |
| validation season (fold 2025) | 1.019 |
| 2023 / 2024 / 2025 test | 1.034 / 1.032 / 1.043 |

It is spread over every rating-gap bucket and every phase, and is not
explained by stoppage windows (regular windows alone 1.03-1.07). Training fit
is exact, so it is drift: the window model never trains on the most recent
season (the validation season is used only for early stopping), and goal
rates conditional on the state have edged down (2025/26 regular-window rate
0.0135 goals per team-minute vs 0.0142-0.0145 before).

Too many goals means too few draws. The champion predicts draws at 24.4% vs
25.6% observed, the same in every phase and every season (2023 24.9 vs 26.4,
2024 24.1 vs 25.1, 2025 24.4 vs 25.3). Draw ECE 0.0122.

## Candidates

- **DR-refit:** after early stopping on the validation season, refit on
  train + validation with the tree count scaled by the data ratio. Uses the
  most recent season, the standard practice, no extra parameters.
- **DR-scale:** keep the model, multiply every predicted rate by
  (validation goals / predicted validation goals), one number per fold and
  seed.

Same restricted frame, folds 2023-2025, seeds 0-2, structure C, state+tuned.

## Decision rule

**Primary:** DR-refit vs XT-champC. Adopt if the pooled dRPS 95% CI is
entirely below 0 and class ECE rises by no more than 0.002.
**Secondary (cannot change the champion alone):** DR-scale vs champion,
DR-refit vs DR-scale, draw predicted vs observed, window pred/obs by season.

## Results

Log `logs/drift_experiments.log`, numbers `experiments/DR-compare/results.json`.
Code by a delegate, reviewed (101 tests pass).

| run | RPS | class ECE mean / draw | draw pred vs obs | window pred/obs |
|---|---|---|---|---|
| champion XT-champC | 0.14313 | 0.0111 / 0.0122 | 24.5% vs 25.6% | 1.037 |
| DR-refit | 0.14407 | 0.0193 / 0.0271 | 23.0% vs 25.6% | 1.018 |
| DR-scale | 0.14327 | 0.0105 / 0.0108 | 24.7% vs 25.6% | 1.006 |

**Primary: DR-refit vs champion +0.00094 [+0.00045, +0.00148], dECE +0.0083:
worse in every phase. Not adopted.** Secondary: DR-scale vs champion +0.00013
[+0.00008, +0.00019] (worse, mostly in mismatches), although its ECE is
slightly better; DR-refit vs DR-scale +0.00080 (refit worse).

**Why refit lost (diagnosed after the verdict, fold 2023 and 2025, seed 0):**
scaling the tree count by the data ratio (533 -> 801 trees) makes the model
sharper: the mean |log(home rate / away rate)| rises from 0.494 to 0.532,
which pushes draws down further. A refit with the *same* tree count is level
with the standard model (window deviance 0.37402 vs 0.37413 in 2023, 0.36364
vs 0.36373 in 2025), so the extra season adds almost nothing. Not a bug; the
tree-scaling rule was the wrong choice, and the gain available is tiny either
way. Not re-tested (that would be choosing on the test seasons).

**Reading:** the 3-4% goal over-prediction is real but correcting it does not
improve RPS, and the draw shortfall survives the correction (24.7% vs 25.6%),
so it is mainly structural: two independent Poisson goal counts under-produce
draws, the known reason for the Dixon-Coles low-score correction. The
champion stays. Candidate for a future pre-registered test: a draw /
low-score dependence adjustment fitted on the validation season.
