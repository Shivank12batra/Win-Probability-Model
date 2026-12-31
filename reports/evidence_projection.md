# In-match evidence inside the projection

## Why

xG and xT predict the next goal better, but neither improved the win/draw/loss
forecast (`reports/xt.md`). All of the damage was in the first 15 minutes, and
the cause is the projection, not the features.

To forecast the rest of a match, the frozen projection (B) used to keep every
in-match column at its start value. The trailing column ("own xT in the last
two windows") is 0 at kickoff. Kept at 0 for the whole simulated match, it
tells the model "nobody will create anything for 90 minutes", an input never
seen in training. The rates also started at 0.75x the league average at
kickoff, because the rate formula counted at least 5 minutes played.

## What changed (before any run below)

1. **Pace assumption.** From the start window on, each team keeps creating at
   its current shrunk per-minute rate. Running totals grow by rate x minutes,
   so every rate column stays at its start value. The trailing column is rebuilt
   for every future window: the part already played is the real value, the rest
   is rate x window length (expected added time for stoppage windows).
2. **The recursion (C) can now use evidence.** The values do not depend on the
   simulated score, so the backward induction stays exact. They do change with
   the start window, so C builds one table per start row instead of per match.
3. **Kickoff rates** are now exactly the league average (0 minutes played).
   The interaction products keep their old floor, so earlier runs are unchanged.
4. Also fixed: the sealed season is filtered while reading the file, and the
   WhoScored quality checks live in `src/wpm/features/whoscored_quality.py`
   for any future WhoScored feature.

Tests: `tests/test_evidence_projection.py`. These include a Monte Carlo check of
the recursion with an evidence-driven fake model, a check that B and C agree
when rates ignore the score, and the exact trailing values for a start window.

## Plan, fixed before running

Same frame as `reports/xt.md`: seasons 2020-2025 with WhoScored data (10,605
matches; 5,189 in the test seasons). Same folds (test 2023/2024/2025) and seeds
(0, 1, 2).

| Run | Structure | Features |
|---|---|---|
| EP-champC | C | state+tuned (regression check: must equal XT-champC) |
| EP-xt-B / EP-xt-C | B and C, one trained model | state+tuned+xt |
| EP-xg-B / EP-xg-C | B and C, one trained model | state+tuned+evidence |

**Primary question:** does EP-xt-C beat the champion (XT-champC, C on
state+tuned)? Adopt only if the pooled dRPS 95% CI is entirely below 0 and
class-wise ECE rises by no more than 0.002. This single comparison decides.

**Secondary (reported, cannot change the champion on their own):** EP-xg-C vs
champion; EP-xt-C vs EP-xg-C; EP-xt-B vs XT-xt and EP-xg-B vs XT-xg (does
the projection fix remove the kickoff damage?); by phase; by match tightness
(tertiles of the pre-match favourite's edge, as in `reports/xt.md`); kickoff
RPS.

## Results

Log: `logs/ep_experiments.log` (+ `logs/ep_experiments_part1.log`, the run was
restarted once after a server restart; finished runs were kept, not rerun).
Numbers: `experiments/EP-compare/results.json`. dRPS = candidate - baseline,
negative is better, 95% paired match-bootstrap CI. 5,189 test matches.

**Regression check:** EP-champC reproduces XT-champC (max |diff| 3.3e-16).

| run | pooled RPS | kickoff RPS |
|---|---|---|
| champion (XT-champC) | 0.14313 | 0.1996 |
| EP-xt-B | 0.14285 | 0.2007 |
| EP-xt-C | 0.14291 | 0.2008 |
| EP-xg-B | 0.14301 | 0.2004 |
| EP-xg-C | 0.14314 | 0.2011 |
| market (kickoff only) | | 0.1928 |

**Primary: EP-xt-C vs champion: -0.00022 [-0.00080, +0.00032], dECE
+0.0017. Not adopted; the champion stays.** By phase: 00-15 +0.00119
[+0.00037, +0.00199] (worse), 45-60 -0.00080 [-0.00161, -0.00006] (better),
other phases not significant, leaning better from 30'. By tightness: tight
-0.00027, medium -0.00079, mismatch +0.00040 (all CIs cross 0).

Secondary:

| comparison | dRPS [95% CI] | 00-15 |
|---|---|---|
| EP-xg-C vs champion | +0.00000 [-0.00058, +0.00058] | +0.00139 (worse) |
| EP-xt-C vs EP-xg-C | -0.00022 [-0.00074, +0.00029] | -0.00020 |
| EP-xt-B vs XT-xt (projection fix, xT) | **-0.00042 [-0.00054, -0.00031]** | -0.00165 |
| EP-xg-B vs XT-xg (projection fix, xG) | **-0.00010 [-0.00018, -0.00003]** | -0.00031 |
| EP-xt-C vs EP-xt-B | +0.00007 [-0.00000, +0.00014] | +0.00019 |

Reading: carrying the pace forward is a real fix (both frozen comparisons
clearly better, mostly early), but in-match evidence still loses to the
champion in the first 15 minutes and gains only a little afterwards. With
evidence features, recursion adds nothing over the frozen projection. The
early loss is explained in the EP2 section below.

## Follow-up EP2: shrink toward the team's expected pace (pre-registered 2026-12-16)

Written after seeing EP-xt results only (EP-xg still running), before any EP2 code exists.

**What we saw.** EP-xt-C is no better than the champion (pooled dRPS
-0.00022 [-0.00080, +0.00032]) and still worse in the first 15 minutes
(+0.00119 [+0.00037, +0.00199]). The projection fix itself works (EP-xt-B vs
XT-xt -0.00042 [-0.00054, -0.00031], largest gain in 00-15), but it does not
remove the early damage relative to the champion.

**Diagnosis.** At kickoff every team's evidence rate is the league average.
xT pace correlates with team strength (corr with tuned_rating_diff 0.36 at
window 4, 0.51 at window 16, 2022), so "a favourite creating at the league
average" reads as "the favourite is underperforming". At window 0 the xT
model's mean |P(home) - P(away)| for big favourites is 0.447 vs 0.529 for the
champion; the gap closes by about window 6.

**Change.** New alias columns (xT and xG unchanged otherwise) whose rate is
shrunk toward the team's *expected* per-minute pace instead of the league
average: `prior = exp(a + b * tuned_rating_diff + c * is_home)` for the team's
own creation and the opponent's value of the same formula for what it
concedes. a, b, c are fitted once with a Poisson GLM on full-match totals from
seasons 2020 and 2021 only (inside every fold's training data, so no fold sees
its own validation or test data) and stored in a file. At kickoff the rate is
exactly the prior; the projection carries the current shrunk rate forward as
before. Groups: `xtp` (xt-based) and `xgp` (xg-based), each
`*_for_rate, *_against_rate, *_window`.

**Runs (same frame, folds, seeds):** EP2-xtp-B / EP2-xtp-C
(state+tuned+xtp), EP2-xgp-B / EP2-xgp-C (state+tuned+xgp).

**Primary:** EP2-xtp-C vs XT-champC, same rule (CI entirely below 0, dECE <=
0.002). **Secondary:** EP2-xtp-C vs EP-xt-C (did the team prior help?); 00-15
phase vs champion (is the early damage gone?); EP2-xgp-C vs champion; EP2-xtp-C
vs EP2-xgp-C; by tightness. If EP2 fails the primary, the champion stays and
in-match evidence is closed for now.

### EP2 implementation note

Code by a delegate, reviewed. One fix before any run: the GLM in
`scripts/fit_evidence_prior.py` stopped at sklearn's default 100 iterations
because rating differences are in the hundreds (home coefficient -0.019
instead of -0.052); the rating input is now scaled for the solver and the
fit converges (mean implied xT pace 0.011094/min vs league 0.011111).
Fitted: xT log-rate = -4.5011 + 0.001240 x tuned_rating_diff - 0.0521 x
is_home; xG = -4.2514 + 0.001351 x trd - 0.0459 x is_home (2020-2021 only).

### EP2 results

Log: `logs/ep2_experiments.log`; numbers in `experiments/EP2-compare/results.json`.

| run | pooled RPS | kickoff RPS |
|---|---|---|
| champion (XT-champC) | 0.14313 | 0.1996 |
| EP2-xtp-B | 0.14265 | 0.1996 |
| EP2-xtp-C | 0.14268 | 0.1995 |
| EP2-xgp-B | 0.14300 | 0.1998 |
| EP2-xgp-C | 0.14300 | 0.1994 |

**Primary: EP2-xtp-C vs champion: -0.00046 [-0.00102, +0.00009], dECE
+0.0014. The CI crosses 0, so by the pre-registered rule it is not
adopted; the champion stays and in-match evidence is closed for now.**
By phase: 00-15 +0.00001 [-0.00067, +0.00061] (the early damage is gone),
45-60 -0.00086 [-0.00166, -0.00010]; every other phase leans better, none
significant. By tightness: tight -0.00021, medium -0.00086, mismatch -0.00030
(all CIs cross 0).

| secondary | dRPS [95% CI] |
|---|---|
| EP2-xtp-C vs EP-xt-C (team prior vs league prior) | **-0.00024 [-0.00037, -0.00010]**; 00-15 -0.00118, mismatch -0.00070 |
| EP2-xgp-C vs champion | -0.00014 [-0.00056, +0.00029] |
| EP2-xtp-C vs EP2-xgp-C (xT vs xG) | -0.00032 [-0.00082, +0.00013]; 30-45+ -0.00083 and 45-60 -0.00071, both significant |
| EP2-xtp-C vs EP2-xtp-B (recursive vs frozen) | +0.00003 [-0.00003, +0.00009] |

Reading: the diagnosis was right. Shrinking toward the team's expected pace
removes the kickoff damage completely and is clearly better than the league
prior, and xT is the better in-match indicator than xG in the middle third of
the match. The overall gain over the champion (about -0.0005, 0.3%) is the
largest any in-match feature set has shown, but it is not separable from
noise on 5,189 test matches. Not adopted. Natural re-test: once more seasons
of WhoScored data exist, re-run EP2-xtp-C vs champion unchanged (no further
tuning on these three test seasons). The frozen projection B is as good as C
for evidence models, so a future evidence model need not pay C's 10x cost.
