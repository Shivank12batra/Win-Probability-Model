# Feature specification

**Status:** draft v0.1 · **Last updated:** 2026-12-03
**Scope:** in-play win/draw/loss probabilities, top five European leagues.

This document is the single source of truth for what the model sees. Every
feature is listed with its definition, computation window, availability, and
whether it has earned its place yet. Nothing enters the production model
without passing the ablation protocol in §6.

---

## 1. Modelling contract

### 1.1 Target

We do **not** predict win/draw/loss directly. We predict how many goals each
team will score in a **fixed forward window**:

```
for every match, for every 5-minute window w:
    features  = state at the start of w   (only information available then)
    target    = goals scored by the team during w
```

The window is fixed so the target has the same scale at minute 3 and minute 87.
This is the key difference from the reference implementation, which used
`goals remaining ÷ intervals remaining` — a target whose scale shrinks as the
match progresses.

- One row per `(match, window, team)`.
- Two rows per window (home perspective, away perspective).
- Non-overlapping windows for training; sliding windows at inference.
- The horizon is the **actual final whistle** (including stoppage time), rounded
  up to the next window boundary — not a fixed 90 minutes. This was caught in the
  200-match validation sample: 11 matches had goals after minute 95 that a fixed
  horizon silently dropped.

### 1.2 Likelihood

Goals in a window are a small non-negative count, so the model is trained with a
**Poisson likelihood**:

```
loss = λ − y · log(λ)
```

where `λ` is the expected goals in the window. This guarantees non-negative
intensities and matches the variance structure of count data. Squared error
(the reference implementation's choice) does neither.

### 1.3 From intensities to outcomes

At live minute *t*:

```
λ_remaining = λ_window × (effective_minutes_left / window_minutes)
```

`effective_minutes_left` includes the stoppage-time estimate (§4.6). Home and
away remaining goals are then treated as Poisson variables and combined:

```
P(home win) = Σ_{h > a} P_H(h) · P_A(a)
P(draw)     = Σ_k        P_H(k) · P_A(k)
```

Exact, microseconds, no Monte Carlo. Two projection modes are under evaluation
(see [`METHODOLOGY.md`](METHODOLOGY.md) §4): a **frozen** rate projected across
the remainder, and a **recursive** rate re-predicted each block from the
simulated score. The recursive mode is still exact — backward induction over
(block, score difference), not sampling. Monte Carlo is reserved for uncertainty
in stoppage time and strength estimates.

### 1.4 Leakage rules

These are non-negotiable and are enforced in code review:

1. A feature at window *w* may only use events with `time <= w.start`.
2. Never use full-match aggregates (final xG, final shots, final momentum).
3. `time_interval` is excluded from features. The reference implementation found
   it leaked the target; we reproduce that decision.
4. Pre-match odds must be **closing** odds, captured before kickoff.
5. Cross-validation is grouped by match. No match appears in both train and
   validation.
6. Trailing-window features are computed backwards from `w.start`, never forward.

---

## 2. The reference implementation's features

From the source article (ASA methodology, 2017/18 Premier League):

| Feature | What it encodes | Decision | Notes |
|---|---|---|---|
| `score_differential` | Signed margin | **Keep** | Core state variable |
| `goals_scored` | Total goals so far | **Keep** | Proxies how open the game is |
| `player_differential` | Red-card-adjusted man advantage | **Keep, extend** | Add red-card timing |
| `own_yellow_cards` | Team's bookings | **Drop from v1** | Weak signal for goals; keep for stoppage-time model |
| `opposition_yellow_cards` | Opponent bookings | **Drop from v1** | Same |
| `is_home_team` | Home/away | **Keep** | Interacts with state |
| `avg_team_xt` | Rolling 4-match xT (strength) | **Replace** | Use Elo + xG ratings |
| `avg_opp_xt` | Rolling 4-match opponent xT | **Replace** | Same |
| `minutes_remaining` | Time left | **Keep** | Must include stoppage time |
| `time_interval` | 100-frame position | **Exclude** | Leakage, per author |
| `time_intervals_remaining` | Frames left | **Keep as exposure** | Not a model feature — used to scale λ |
| `running_xt_differential` | Cumulative in-match xT diff | **Replace** | Use xG diff + windowed xG |

The reference work used xT for team strength only because Elo was unavailable.
That is the weakest part of its setup and the easiest to improve.

---

## 3. Feature groups

### 3.0 Final v1 feature list

**Locked 2026-12-05.** The primary model uses **18 features**. Everything else
is an explicit ablation, a benchmark, or deferred. The model is trained with
the full set from the start; there is no staged state-then-evidence build.
State-only is a comparator, not the first production step.

**Market odds are the only external benchmark, not a model feature.** The
pre-xG ratings are built but deliberately held out of v1; they are a later
addition, not a benchmark. This keeps the primary model independent of the
market and measures what the in-play evidence adds on its own.

| # | Feature | Group | Why it is in |
|---|---|---|---|
| 1 | `minute` | state | Match phase |
| 2 | `score_diff` | state | The backbone: current margin |
| 3 | `total_goals` | state | How open the match has been |
| 4 | `is_home` | state | Home advantage |
| 5 | `red_diff` | state | Man advantage |
| 6 | `elo_diff` | prior | Pre-match strength margin |
| 7 | `elo_mean` | prior | Absolute strength level, affects total goals |
| 8 | `xg_for` | evidence | Cumulative in-match xG |
| 9 | `xg_against` | evidence | Cumulative xG conceded |
| 10 | `xg_window` | evidence | xG in the trailing 10 minutes |
| 11 | `shots_for` | evidence | Shot volume |
| 12 | `shots_against` | evidence | Shot volume conceded |
| 13 | `league_id` | context | League baseline |
| 14 | `score_diff × minutes_remaining` | interaction | A lead is worth more as time runs out |
| 15 | `elo_diff × fraction_elapsed` | interaction | The prior fades as evidence arrives |
| 16 | `red_diff × minutes_remaining` | interaction | A red card matters for as long as it is played |
| 17 | `(xg_for − xg_against) × fraction_elapsed` | interaction | In-match evidence takes over late |
| 18 | `is_home × score_diff` | interaction | Home teams behave differently with a lead |

`minutes_remaining` (including stoppage time) is an **exposure offset**, not a
standalone learned feature. It scales the 5-minute rate at inference and enters
the two interactions above.

**Time interactions are centered in the code.** The table writes
`score_diff × minutes_remaining`; the implementation uses
`score_diff × (minutes_remaining − 50)`. The same applies to `red_diff`,
`elo_diff` and `xg_diff`. Without centering, the interaction correlates with
the main feature at 0.88–0.98 and mostly rescales it. The uncentered form is
kept as a sensitivity check: it scored 0.1447 vs 0.1455 for the centered form
on the 2025/26 holdout, so the difference is small and the walk-forward must
decide.

**Elo is two features, not three.** `elo_diff` is the strength margin;
`elo_mean` is the absolute level, which affects total goals. The raw home/away
levels are not included separately because they are collinear with the pair.

**`score_diff` plus `total_goals`, not `goals_for`/`goals_against`.** The pair
fully determines the two goal counts, and it separates the margin from how open
the game is. `1–0` and `4–3` have the same margin but different totals. The
dataset keeps `goals_for`/`goals_against` for bookkeeping, not as model inputs.

**`xg_diff` is not a standalone feature.** `xg_for` and `xg_against` are the
raw evidence; their difference enters only through the interaction. This avoids
three collinear columns.

**Prior vs evidence is about time, not the metric.** Elo is a prior: it is
known before kickoff. `xg_for`, `xg_against` and `xg_window` are evidence: they
are built from this match. Goals work the same way — historical scoring is a
prior, the current score is state, the next five minutes are the target.

**Elo is the only prior in the core model.** The market and pre-xG ratings are
benchmarked separately. They are not fed to the primary model in v1, so the
in-play evidence has to stand on its own.

#### Cold start and shrinkage (deferred pre-xG)

The rolling xG ratings use **up to** the last 10 matches; they do not require
10. The estimate is shrunk toward a prior:

```
w = n / (n + k)                  k ≈ 3–5, tuned on validation
rating = w · observed + (1 − w) · prior
```

- `n` is the number of prior matches available, capped at 10.
- `prior` is the league mean, or the team's previous-season rating after
  regression.
- `n = 0` → the rating is the prior.
- `n = 3`, `k = 3` → 50% observed, 50% prior.
- `n = 10`, `k = 3` → 77% observed, 23% prior.

At a season boundary, regress each rating 25% toward the league mean, matching
the Elo treatment. Promoted teams start at the league mean. For 2020/21, where
no FotMob xG exists before the season, the team prior comes from 2019/20 goals
scaled to the league's xG level.

`pre_xg_matches` is exposed to the model so it can discount the rating when the
sample is small and lean on Elo and the market instead.

All priors and league means use only matches before the current kickoff. The
2020/21 prior uses 2019/20 goals; it never uses the season being predicted.
This section is retained for the later pre-xG benchmark; the v1 core does not
use these ratings.

#### Tested as ablations, not core

v1 tests only two:

- `time_since_last_goal`
- `half_time_score_diff`

A **kitchen-sink comparator** also runs with all of `red_minutes_elapsed`,
`subs_made_diff`, `xg_overperformance`, `elo_uncertainty`,
`matches_played_season`, `promoted`, `season_phase`, `yellow_diff` included.
If it beats the core, we revisit the list.

#### Benchmark and internal comparisons

**Benchmark:** market-only (closing odds). It is the external bar.

**Internal comparisons:** state-only (no Elo or evidence), kitchen sink (extra
features), direct classifier, ASA ratio target, frozen vs recursive.

**Holdout:** the pre-xG ratings are built but excluded from v1.

#### Deferred or excluded

| Feature | Why |
|---|---|
| Market odds (`market_p_*`) | External benchmark only |
| Pre-xG ratings (`pre_xg_*`) | Built but held out of v1 |
| `momentum_10` | Only from 2023; proprietary black box |
| `final_third_entries` | Needs WhoScored; v3 |
| Lineups / unavailable players | v2 |
| Possession, passes, corners | Whole-match only; would leak |

### G1 — Match state

| Feature | Definition | Window | Tier |
|---|---|---|---|
| `minute` | Elapsed match minute at window start | point | 1 |
| `period` | 1 or 2 | point | 1 |
| `score_diff` | Team goals − opponent goals | cumulative | 1 |
| `total_goals` | Goals in the match so far | cumulative | 1 |
| `is_home` | 1 if team is home | static | 1 |
| `time_since_last_goal` | Minutes since the most recent goal by either side | point | 2 |
| `half_time_score_diff` | Margin at half-time (null in first half) | point | 2 |
| `effective_minutes_left` | `(90 − minute) + expected_added_time` | point | 1 |

`effective_minutes_left` is an **exposure offset**, not a learned feature. It
scales the window rate into a remaining-match rate.

### G2 — Personnel and discipline

| Feature | Definition | Window | Tier |
|---|---|---|---|
| `red_diff` | Red cards for − against | cumulative | 1 |
| `red_minutes_elapsed` | Minutes since each red card, min over team | point | 2 |
| `subs_made_diff` | Substitutions used, for − against | cumulative | 2 |
| `yellow_diff` | Yellows for − against | cumulative | 3 |

### G3 — Pre-match strength (the prior)

| Feature | Definition | Window | Tier |
|---|---|---|---|
| `elo_diff` | `elo_home + home_advantage − elo_away` | pre-match | 1 |
| `elo_home`, `elo_away` | Raw ratings | pre-match | 1 |
| `elo_uncertainty` | Rating deviation or `1/sqrt(matches_played)` | pre-match | 2 |
| `market_p_home/draw/away` | Implied probabilities from closing odds, de-vigged | pre-match | 1 |
| `pre_xg_attack`, `pre_xg_defence` | Opponent-adjusted rolling xG ratings from prior matches only | pre-match | 2 |
| `matches_played_season` | Reliability of the strength estimate | pre-match | 2 |
| `promoted` | No top-five history this season | pre-match | 3 |

#### Running Elo, not a season-end dump

A season-end rating is unusable for live prediction: using it to score an
October match leaks the future. Elo is therefore produced as a **time series**,
and only the value as of kickoff is exposed to the model.

| Artefact | Granularity | Use |
|---|---|---|
| `elo_matches.csv` | one row per match | `elo_home_pre` / `elo_away_pre` (model input), post ratings for audit |
| `elo_timeline.csv` | one row per team per match | rating evolution, charts, debugging |
| `elo_current.csv` | latest snapshot | serving fallback, cold starts |

The pre-match rating of match *N* is exactly the post-match rating of that
team's previous match (tested). The three-way extension uses Davidson's draw
model, with `nu` fitted only on seasons before the evaluation window
(0.755 on 2000–2019).

### G4 — In-match evidence

| Feature | Definition | Window | Tier |
|---|---|---|---|
| `xg_for`, `xg_against` | Cumulative xG | cumulative | 1 |
| `xg_diff` | `xg_for − xg_against` | cumulative | 1 |
| `xg_window` | xG in the trailing 10 minutes | trailing 10 | 1 |
| `shots_for`, `shots_against` | Cumulative shot counts | cumulative | 1 |
| `xg_overperformance` | `goals − xG` | cumulative | 2 |
| `momentum_10` | Provider momentum score, trailing 10 | trailing 10 | 3 |
| `final_third_entries` | Attacking-third entries | cumulative | 3 |

xG already contains shot *quality*; shot counts add *volume*, which xG discards.
Both are kept pending ablation.

**Availability:** see [`FEATURE_AVAILABILITY.md`](FEATURE_AVAILABILITY.md). FotMob
provides every per-event feature above from 2020/21, but its aggregate stats are
match-level only. `momentum_10` exists only from 2023 and is a proprietary black
box; `xg_window` is the reproducible substitute.

### G5 — Context

| Feature | Definition | Tier |
|---|---|---|
| `league_id` | Categorical league effect | 1 |
| `season_phase` | Early / mid / late season | 3 |
| `rest_days` | Days since last competitive match | 3 (deferred) |
| `match_importance` | Table stakes at kickoff | 3 (deferred) |

### G6 — Engineered interactions

These are expected to matter more than most raw features:

| Feature | Rationale |
|---|---|
| `score_diff × effective_minutes_left` | The value of a lead grows non-linearly with time |
| `elo_diff × fraction_elapsed` | Strength matters early, fades as evidence accumulates |
| `red_diff × effective_minutes_left` | A red card matters more the longer it is played with |
| `xg_diff × fraction_elapsed` | In-match evidence should dominate late |
| `is_home × score_diff` | Home teams behave differently when leading/trailing |

After per-phase models, these interactions are the cheapest way to approximate
the time-varying coefficients used in the published Bayesian approach.

---

## 4. Availability and timing

| Feature group | Historical (training) | Live (inference) | Source |
|---|---|---|---|
| G1 state | ✅ from event feed | ✅ | FotMob / ESPN |
| G2 personnel | ✅ | ✅ | FotMob events |
| G3 prior | ✅ | ✅ (pre-kickoff) | football-data, Elo |
| G4 evidence | ✅ | ✅ | FotMob shot map / ESPN |
| G5 context | ✅ | ✅ | fixtures |
| G6 interactions | derived | derived | — |

Historical in-play data starts in **2020/21** for FotMob shot maps. Elo priors
can use results back to the 1990s.

---

## 5. Deliberately excluded

| Feature | Why excluded |
|---|---|
| Possession % | Mostly a consequence of the scoreline, not a cause |
| Yellow cards as strength | Weak proxy; kept only for stoppage time |
| Injury news | Unreliable, late, and expensive to maintain |
| Weather, crowd, referee (for goals) | Small effects, large state-space cost |
| Bench strength | Requires player ratings plus reliable lineups; v3 at best |
| `time_interval` | Leakage (confirmed by the reference author) |

Adding features is not free: each one fragments the state space and makes
calibration harder. The published Bayesian model deliberately keeps its feature
set compact for this reason.

---

## 6. Ablation protocol

Every group is a hypothesis, not a decision. Evaluate with walk-forward seasons
and group by match.

| ID | Group removed | Question | Decision rule |
|---|---|---|---|
| A1 | G3 Elo | Does Elo improve calibration early in matches? | Keep if ΔRPS < 0 and ΔECE < 0 for the 0–30' bucket |
| A2 | G3 market prior | Is the market prior additive to Elo? | Keep if it improves RPS without worsening ECE |
| A3 | G4 xG | Does in-match xG beat shots alone? | Keep the better of the two |
| A4 | G4 shots | Do shot counts add volume beyond xG? | Keep if ΔRPS < 0 |
| A5 | G4 windowed xG | Does momentum add beyond cumulative xG? | Keep if ΔRPS < 0 in the 45–75' bucket |
| A6 | G2 red timing | Does timing beat a simple count? | Keep if ΔECE < 0 |
| A7 | G6 interactions | Do interactions beat raw features? | Required: if not, revisit the model form |
| A8 | G2 yellows | Do yellows help at all? | Drop unless ΔRPS < 0 |

Metrics are always reported **by match phase**: 0–15, 15–30, 30–45, 45–60,
60–75, 75–90, 90+. A global average hides the only regime that matters.

---

## 7. Open questions

1. Should the model be one global model, or per-league with partial pooling?
2. Is a 5-minute window the right granularity, or 10 minutes for stability?
3. Does a Dixon-Coles correction materially improve draw calibration?
4. Does per-phase modelling beat interaction features?
5. How much does the stoppage-time estimate improve late-game ECE?
