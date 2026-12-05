# Methodology

**Status:** draft v0.1 · **Last updated:** 2026-12-03
**Scope:** in-play win/draw/loss probabilities, top five European leagues,
2020/21 onward.

This is the single source of truth for the **problem framing, target, learner,
projection, splits, and evaluation**. Feature definitions live in
[`FEATURES.md`](FEATURES.md). This document records *why* the model is shaped
the way it is, and separates what has been agreed from what is still open.

> **Status labels**
> **Decided** — agreed, safe to build on.
> **Proposed** — recommended, awaiting explicit sign-off.
> **Open** — unresolved, must be settled by a backtest or a decision.

---

## 1. Problem statement

Supervised **regression on a count**.

For every match, every 5-minute window `w`, and each team:

```
X = state at the start of w     (only information available then)
y = goals scored by that team during w
```

One model, both teams stacked, with `is_home` and `league_id` as inputs.

We do **not** predict win/draw/loss directly. We predict a goal rate `λ`, then
convert two `λ` values into P(home win), P(draw), P(away win) by arithmetic.

### What λ is

`λ` is the **expected number of goals for one team in one 5-minute window**,
conditional on the state at the start of that window:

```
λ = E[goals in window | features]
```

It is a **rate, not a probability**. Three distinctions that matter:

- `λ = 0.15` does **not** mean a 15% chance of scoring. The chance of at least
  one goal is `1 − e^(−0.15) = 13.9%`.
- It is not the number of goals this particular window will produce. The window
  will produce 0, 1, 2, …; `λ` is the mean of the distribution it is drawn from.
- It is not xG. xG measures the quality of chances already taken; `λ` forecasts
  goals not yet scored. xG is one of the inputs that shifts `λ`.

Scale conversion: 18 five-minute windows per 90 minutes, so a per-90 rate is
`18 × λ`. The league-average 5-minute rate is about **0.075 per team**
(≈1.35 goals/90); `0.15` is a lively spell at roughly double the average.

The model produces `λ` by exponentiating a learned score:
`λ = exp(f(features))`. That guarantees `λ > 0`. The scoreline is one of the
features that shifts `λ` — a trailing team at 85' has a much higher `λ` than the
same team at 0–0 in the 10th minute.

**Status:** Decided. The final v1 feature list is locked in
[`FEATURES.md`](FEATURES.md) §3.0: 18 core features. All groups are trained
together from the start; state-only is a comparator, not a staged build. Market
odds are the only external benchmark; the pre-xG ratings are held out of v1.

---

## 2. Why regression, not classification

Classification throws away the scoreline's structure. "Home win" is the same
label whether the match finished 1–0 or 4–3. A count target keeps the margin,
the total, and the uncertainty.

| | Direct classifier | Our model |
|---|---|---|
| Target | Three labels | Goals in the window (0, 1, 2, …) |
| Likelihood | Bernoulli / categorical | **Poisson** |
| Link | logit / softmax | **log** |
| Output | Probabilities | Rate `λ` |
| W/D/L | Read off directly | Computed by convolution |

A direct 3-class LightGBM is kept as a **comparator**, not as the primary. The
literature (KDD 2019, Robberechts et al.) found direct classifiers calibrate
worse late in matches, which is exactly where a live model must be sharp.

**Status:** Decided.

---

## 3. Target: a fixed forward window

```
for every match, for every 5-minute window w:
    features = state at the start of w
    target   = goals scored during w
```

- Non-overlapping windows for training; sliding windows at inference.
- The horizon is the **actual final whistle**, including stoppage time, rounded
  up to the next boundary — not a fixed 90 minutes. The 200-match validation
  caught 11 matches with goals after minute 95 that a fixed horizon dropped.
- The final partial window is dropped from training (exposure < 5 minutes). At
  inference, `λ` is scaled by actual minutes remaining.

### Why not the ASA ratio target

ASA (and the blog that implemented it) trained on:

```
goals remaining ÷ intervals remaining
```

That is an average hazard over the whole remainder. It has three problems:

1. **The target's scale changes with time.** At minute 10 it is a smooth average
   over 80 minutes; at minute 89 it is goals in one interval divided by one.
   The model must learn that the same number means different things at different
   times.
2. **The denominator is unstable late.** Two intervals left means the target is
   0, 0.5, or 1 — enormous variance from a tiny denominator.
3. **Squared error is the wrong likelihood for a proportion.** A proportion near
   0.02 has tiny variance; near 0.5 it has large variance. Squared error assumes
   constant variance.

A fixed window removes the first two problems and a Poisson likelihood removes
the third: the question is identical at minute 5 and minute 85.

The 5-minute grid is a **training** resolution, not an inference loop. At
inference the model produces one rate for the next window and that rate is
scaled to the remaining minutes. In the frozen model the intervening blocks are
not simulated.

### Live cadence vs forecast horizon

The target horizon is **5 minutes**. The live loop may query every **2 minutes**
as fresh data arrives. Those are different things: each query predicts a
5-minute rate from the current state; the 2-minute cadence refreshes the inputs
and the displayed probability. A 2-minute *target* would require a separate
model trained on 2-minute windows.

### Decision

Implement **both targets** on identical data and compare RPS and ECE by phase.
If the ratio target wins, use it. This is an experiment, not a belief.

**Status:** Decided. The fixed 5-minute window is the primary target. The ASA
ratio target is retained as a comparator; a 10-minute window is an ablation.

---

## 4. Hazard dynamics: frozen vs recursive

This is the deepest methodological choice, and it is where we depart from ASA.

### What ASA does

ASA computes a scoring rate at minute `t`, then simulates the rest of the match
holding that rate **constant**. If a simulated goal changes the score at 75',
the rate is not recomputed. The model re-runs on the **real** match state each
minute, but never on the **simulated** state inside a forecast.

### The consequence

If the rate is truly fixed, the timing of goals is irrelevant: 20 coin flips at
a fixed probability produce the same distribution of total goals as drawing the
total in one go. Within a forecast, only the **total** number of goals matters.
The clock is decoration.

That is acceptable only if the scoring rate does not depend on the score. It
does. A team that concedes pushes forward; a team that scores sits deeper. Those
extra goals are *caused* by the goal, and a frozen model cannot generate them.

So ASA gets the **mean** right — the target is literally the realized average —
but the **joint distribution** wrong. Win probability depends on the joint
distribution: how many goals, by whom, in what order, and how the rate responds
after each one. Two futures can share an expected total and have different
P(win).

### What we do instead

Re-predict every 5-minute block, conditioned on the **simulated** score.

Two implementations are on the table:

| Mode | How | Cost | Risk |
|---|---|---|---|
| **Constant frozen** | `λ(now) × remaining / 5`, convolve once | Trivial | Ignores the time trend and state feedback |
| **Time-varying frozen** | Query each future block with the frozen state but the future minute; sum the rates; convolve once | 4–18 queries/match | Extrapolates the time effect |
| **Recursive** | Re-predict each block from the simulated score and xG | ~400 queries/match | Compounds model error |

"Frozen" freezes the **state**, not necessarily the rate. The simplest version
scales the current λ by the remaining minutes. The primary version queries the
model at each future block with the same score and xG but the future minute,
which captures the time trend (a trailing team pushes harder late) without
simulating goals. Neither updates the state after a goal.

For the recursive mode we do **not** need Monte Carlo. The state space is small
— 18 blocks × ~11 score differences — so the exact W/D/L can be computed by
backward induction:

```
for block from last to first:
    for each score difference:
        λ_home, λ_away = model(state at block, score difference)
        convolve with the value of the next block
```

That is exact, deterministic, and free of simulation noise.

### The honest risk

Recursion feeds model output back as input. If the conditional model is biased
at 1–1, every path that reaches 1–1 inherits the bias. A frozen rate is more
stable. This is a bias–variance trade, not a free win.

Mitigations, in order:

1. **Short horizon.** At most 18 blocks; usually far fewer late in a match.
2. **Calibration gate.** Roll the model forward deterministically on historical
   matches and check whether predicted goals over 60–90' match actual goals
   block by block. If calibration drifts, freeze.
3. **Shrinkage.** Let the state adjustment deviate from the frozen rate only
   where the data supports it.

### Decision

Primary projection: **time-varying frozen**. At a forecast minute, query the
model at each future 5-minute block with the current score and xG (state frozen)
but the future minute, sum the rates, and convolve once. This captures the time
trend without simulating goals.

Benchmark: **recursive**. Re-predict each block from the simulated score and xG,
and compare RPS and late-game ECE on identical data.

**Status:** Decided. Time-varying frozen is the primary. Recursive is the
benchmark; the backtest decides whether it earns the extra complexity.

---

## 5. Primary learner

**LightGBM with `objective="poisson"`.**

The model outputs `log λ`; LightGBM exponentiates internally, so `λ ≥ 0` by
construction. The loss is Poisson deviance:

```
loss = 2 · ( y · log(y / λ) − (y − λ) )
```

Starting hyperparameters (to be tuned on validation only):

| Parameter | Value |
|---|---|
| `num_leaves` | 31 |
| `learning_rate` | 0.03 |
| `min_data_in_leaf` | 200 |
| `feature_fraction` | 0.8 |
| `bagging_fraction` | 0.8 |
| Early stopping | Poisson deviance on validation |
| Seed | fixed and logged |

No sample weighting initially. Season-decay weighting is an ablation, not a
default. No monotonic constraints in v1.

**Status:** Decided. LightGBM Poisson is the primary learner; the comparator
matrix can still overturn it on results.

---

## 6. Comparators

Every model is evaluated on the same rows, same splits, same metrics.

| Model | What it proves |
|---|---|
| **Closing market** | The only external benchmark |
| **State-only Poisson** | Internal ablation: value of Elo and evidence |
| **Full Poisson GBM (v1)** | The candidate |
| **Direct 3-class LightGBM** | Is modelling goals better than classifying outcomes? |
| **ASA ratio target** | Is the fixed window better than the shrinking ratio? |
| **Frozen vs recursive projection** | Does state feedback improve late calibration? |
| **Kitchen-sink features** | Do the extra features earn their place? |
| **Bayesian time-varying Poisson** | Optional reference; heavier to fit |

The primary model does not use market odds or pre-xG ratings as features. The
market is the external benchmark; the pre-xG ratings are held out of v1.

### Direct classifier benchmark

- One row per `(match, window)`, home perspective.
- Features: the same state / prior / evidence set, plus the away team's mirrored
  values and the differences. The target is the final result (`H` / `D` / `A`).
- LightGBM multiclass, softmax, log loss.
- Same walk-forward splits and RPS/ECE by phase as the Poisson model.
- Expect it to be competitive early and worse late, especially around draws and
  late comebacks. If it wins, the Poisson structure is not earning its place.

The full model must beat state-only. If it does not, the xG and prior features
are not earning their place.

### Market prior

Closing decimal odds come from football-data.co.uk, preferring Pinnacle closing
(`PSCH/PSCD/PSCA`), then Bet365 closing, then the pre-closing and market-average
columns. The three inverse odds sum to more than one; the excess is the
bookmaker's overround. We de-vig with the **power method**: find `k` such that
`Σ (1/odds_i)^k = 1`, then normalise. This corrects the favourite-longshot bias
that proportional normalisation leaves behind.

The result is three probabilities that sum to one: `market_p_home`,
`market_p_draw`, `market_p_away`. They are a price, not the truth — which is
exactly why the model exists.

**Status:** Decided.

---

## 7. Splits: walk-forward only

Grouped by match. Never a random row split.

| Fold | Train | Validate | Test |
|---|---|---|---|
| 1 | 2020/21 – 2022/23 | 2023/24 | — |
| 2 | 2020/21 – 2023/24 | 2024/25 | — |
| 3 | 2020/21 – 2024/25 | 2024/25 (calibration slice) | **2025/26** |

- Hyperparameters chosen on folds 1–2 validation only.
- The reported number is fold 3 on 2025/26, which the model has never seen.
- Report **every season separately**, not just the average.

**Status:** Decided. Walk-forward with 2025/26 as the untouched holdout.

---

## 8. Evaluation

### Primary

**RPS** (ranked probability score), reported by 15-minute bucket:
0–15, 15–30, 30–45, 45–60, 60–75, 75–90, 90+.

### Secondary

- Brier score and log loss.
- **ECE** by bucket, plus reliability diagrams.
- **Poisson deviance** on `λ` — is the goal model itself calibrated?
- **PIT histogram** for `λ`.
- Calibration slope and intercept.
- **Dispersion check:** empirical variance ÷ mean of window goals. Poisson
  assumes 1.0; if it is materially above, consider a negative binomial.

### Slices

League, score state (level / 1-goal / 2+), red-card state, home/away, season
phase.

### Uncertainty

Cluster bootstrap by match for RPS differences, so a 0.003 improvement is not
mistaken for signal.

### Success criteria for v1

- Beats state-only on RPS in the 45–90' buckets by a clear margin.
- ECE < 0.03 overall, < 0.05 in the final 15 minutes.
- Kickoff probabilities within ±3–5 points of the closing market.
- Calibration curve close to the diagonal in every bucket.

**Status:** Decided.

---

## 9. Feature importance

Three methods, in order of trust:

1. **Grouped ablation** — remove a group, retrain, measure ΔRPS and ΔECE by
   phase. This is the decision tool; protocol in `FEATURES.md` §6.
2. **Permutation importance** — grouped, on validation, using RPS as the loss.
3. **SHAP** — global ranking and per-match "why 72%?" explanations.

Ignore LightGBM's built-in split/gain importance for decisions; it is biased
toward high-cardinality features.

Expected pattern to sanity-check: prior dominates 0–15, xG dominates 30–70,
score dominates 75+.

**Status:** Decided.

---

## 10. QA and leakage tests

These must fail loudly if broken.

**Leakage**

- Add a goal at minute 80; features at minute 60 must be unchanged.
- Add a red card at minute 70; features at minute 60 must be unchanged.
- Final aggregate stats must never enter a window row.
- `time_interval` never enters the feature set.

**Data**

- Window targets reconcile with the final score (currently 200/200 sample and
  380/380 league season).
- No duplicate `(match, team, window)`.
- xG coverage and shot counts within expected ranges.
- Penalty-shootout periods excluded for any cup competition.

**Model**

- Probabilities sum to 1; `λ ≥ 0`.
- Convolution matches a brute-force simulation.
- Leading team has higher P(win) than trailing at the same minute.
- Same seed, same metrics.
- Recursive projection: forward-rolled calibration does not drift.

**CI:** pytest + ruff on every change. No metric regression without an explicit
decision.

**Status:** Decided.

---

## 11. Competition scope

| Competition | v1 | Rationale |
|---|---|---|
| Premier League | ✅ | 90-minute league matches, full shot/xG coverage |
| La Liga | ✅ | same |
| Bundesliga | ✅ | same |
| Serie A | ✅ | same |
| Ligue 1 | ✅ | same |
| UCL / UEL league phase | v1.5 | 90 minutes, but needs cross-league priors and its own coverage check |
| UCL / UEL knockout | ❌ | Extra time, shootouts, different behaviour |
| Domestic cups | ❌ | Extra time, rotation, mismatched teams |
| Conference League | later | Lower priority |
| Women's / youth / lower divisions | out of scope | Different structure and data |

**Why knockout ties are excluded even with shootout filtering:** filtering
`period == "PenaltyShootout"` fixes the absurd xG (the 2021 UEL final returns
19.25 xG including 22 shootout kicks), but it does not fix the 120-minute
horizon, the changed label, or the different risk behaviour. Those need a
separate model.

**Why UCL needs "cross-league priors":** Elo built only from domestic matches
forms five disconnected islands, each anchored at 1500. A 1700 in the Bundesliga
is not comparable to a 1700 in the Premier League. Connecting them needs either
European matches in the Elo graph, league-strength offsets, or market odds for
cross-league games.

**Status:** Decided. Top five domestic leagues, league matches only, for v1.
UCL/UEL league phase is deferred to v1.5; knockout ties and cups are excluded.

---

## 12. Decision log

| Date | Decision | Status |
|---|---|---|
| 2026-11-26 | Fixed 5-minute forward window instead of ASA's ratio target | Decided |
| 2026-12-02 | Build both targets and let RPS/ECE decide, rather than argue | Decided |
| 2026-12-02 | ASA critique: frozen rate gets the mean right, joint distribution wrong | Decided |
| 2026-12-02 | Build frozen and recursive projections; backtest decides | Decided |
| 2026-12-03 | Poisson likelihood for window goals | Decided |
| 2026-12-03 | Domestic top five only for v1; UCL/UEL in v1.5 | Decided |
| 2026-12-03 | 2025/26 as untouched holdout | Decided |
| 2026-12-03 | LightGBM Poisson as primary model | Decided |
| 2026-12-03 | 5-minute window default; 10-minute is an ablation | Decided |
| 2026-12-03 | Time-varying frozen is primary; recursive is the benchmark | Decided |
| 2026-12-05 | Final v1 feature list locked at 18 core features | Decided |
| 2026-12-05 | Market odds are the only external benchmark; pre-xG is held out | Decided |
| 2026-12-05 | Train all groups together; state-only is a comparator only | Decided |
| 2026-12-05 | Live cadence 2 minutes; forecast horizon stays 5 minutes | Decided |
| — | No commits without explicit request | Decided (process) |

---

## 13. Open questions

1. Does a 10-minute window beat 5 minutes on RPS/ECE? Ablation only.
2. Poisson or negative binomial? Run the dispersion check first.
3. Does a Dixon-Coles correction materially improve draw calibration?
4. Does the recursive projection beat the time-varying frozen model on RPS and
   late-game ECE?
5. One global model, or per-league with partial pooling?
6. Does per-phase modelling beat interaction features?
7. How much does a stoppage-time estimate improve late-game ECE?
8. Is the market prior additive to Elo, or does it dominate it?
9. If ECE fails, is post-hoc calibration acceptable, or must the likelihood be
   fixed?

---

## 14. Appendix: Poisson properties

### Probability mass function

```
P(k) = e^(−λ) · λ^k / k!      k = 0, 1, 2, …
```

### Mean equals variance

The mean:

```
E[X] = Σ k·P(k)
     = Σ_{k≥1} k·e^(−λ)λ^k/k!
     = λe^(−λ) Σ_{k≥1} λ^(k−1)/(k−1)!     because k/k! = 1/(k−1)!
     = λe^(−λ) Σ_{j≥0} λ^j/j!              with j = k−1
     = λe^(−λ)·e^λ
     = λ
```

The variance, via the second factorial moment:

```
E[X(X−1)] = Σ_{k≥2} k(k−1)e^(−λ)λ^k/k!
          = λ²e^(−λ) Σ_{k≥2} λ^(k−2)/(k−2)!
          = λ²e^(−λ)·e^λ
          = λ²

Var(X) = E[X²] − (E[X])²
       = (E[X(X−1)] + E[X]) − λ²
       = λ² + λ − λ²
       = λ
```

So one parameter sets both the centre and the spread.

**Intuition.** Poisson is the limit of `Binomial(n, p)` as `n → ∞`, `p → 0`,
with `np = λ` fixed. The binomial mean is `np → λ`; the binomial variance is
`np(1−p) = λ(1−p) → λ`. The `(1−p)` correction vanishes because each trial has
a tiny success probability. That is why the variance collapses onto the mean.

### Additivity

If `X ~ Poisson(λ₁)` and `Y ~ Poisson(λ₂)` are independent, then
`X + Y ~ Poisson(λ₁ + λ₂)`:

```
P(X+Y=n) = Σ_{k=0}^n e^(−λ₁)λ₁^k/k! · e^(−λ₂)λ₂^(n−k)/(n−k)!
         = e^(−(λ₁+λ₂))/n! · Σ C(n,k) λ₁^k λ₂^(n−k)
         = e^(−(λ₁+λ₂)) (λ₁+λ₂)^n / n!
```

This is why λ can be summed across 5-minute blocks to get the rate for the
remaining match.

### The assumption to test

Additivity requires independence across blocks and a rate that does not depend
on the score. The frozen projection assumes both; the recursive projection does
not, which is why it cannot pre-sum the rates.

Poisson also assumes variance = mean. Compute the empirical dispersion index
`Var(goals) / Mean(goals)` on training windows. If it is materially above 1,
goals are overdispersed and a negative binomial is the fallback.

---

## References

- Robberechts, Van Haaren, Davis. *A Bayesian Approach to In-Game Win
  Probability in Soccer.* KDD 2019.
- American Soccer Analysis. *We have a new win probability model.* 2021.
- Sharma, A. *Win probability implementation* (blog, 2017/18 EPL).
- FotMob API payloads (shot maps, events, lineups).
