# Reset plan (audit of 2026-12-08)

Why this exists: experiments were going in circles. Each new question got its
own evaluation, decisions were made on the test season, and no comparison had
an error bar. The audit also found two data bugs in the time axis. **Every model
result produced before this plan is contaminated** and is provisional until it
is re-run on the fixed data with the harness below.

---

## Status (2026-12-08, end of day)

- Steps 1–5 done on the development folds; results in `reports/experiments.md`,
  `reports/eda.md`, `reports/prior.md`, `reports/time_axis_fix.md`.
- Provisional champion: **C (recursive projection) on `state+tuned`** —
  RPS 0.14290 pooled over 2023–25; kickoff 0.1993 vs market 0.1926.
- Not yet touched: the sealed 2026/27 season; step 6 (live shadow mode).
- Open: draws are under-predicted by 1–2 points across most buckets; the prior
  still trails the market by ~0.007 RPS at kickoff.

---

## Findings

### F1. Horizon leak (data bug, critical)

`final_whistle()` sets each match's horizon from its **last goal/card**, and
`minutes_remaining = horizon - minute`. So the length of a match, which is only
known at full time, enters every row:

| horizon (min) | matches | goals after 90' per match |
|---|---|---|
| 95 | 9,411 | 0.14 |
| 100 | 1,206 | 0.51 |
| 105 | 106 | 0.83 |

- `minutes_remaining` feeds the time interactions **and** sets how many blocks
  the projection sums. A match that will have a late goal gets more projected
  time.
- A window from 95' onward exists only if something happened in it, so its goal
  rate is 0.155 against roughly 0.075 elsewhere.
- Measured on identical rows (minute < 90, state+prior, 2025/26): the leak makes
  RPS look **0.0010 better** overall (paired match-bootstrap 95% CI
  0.0006–0.0013), rising to **0.0025** at 75–90'. That is larger than the
  evidence-feature effect (0.0007) we spent several runs on.

### F2. First-half stoppage time is folded into the second half (data bug)

Event time is `minute + added`, so a goal at 45+2 gets t = 47 and lands in the
45–50 window. Its goal rate is **0.103**; its neighbours are about 0.07. About
2.6% of all goals are affected. Live, that goal is already on the scoreboard at
half-time, so the model learns an inflated early second-half rate that does not
exist at serving time. This is also why the "evidence helps at 45–60" detail
should not be trusted.

The fix is in the raw data. FotMob records the **announced** added time
(`minutesAddedInput` on `AddedTime` events, present in 398 of 400 sampled
matches) and shots carry `period`. Our parser currently drops both.

### F3. Evaluation process gaps

- **Selection on the test set.** All ablation verdicts used 2025/26, the test
  season. It is no longer a clean holdout.
- **No uncertainty.** Differences of 0.0007 RPS were treated as conclusive. No
  bootstrap and a single seed.
- **Top-label ECE hides draws.** Draw is rarely the argmax, so its calibration
  never shows up. Binned check: P(draw) 0.5–0.7 predicts 0.59 and observes 0.55.
- **Market compared at every minute.** The pre-match market against an in-play
  model is only a fair comparison at kickoff. The "0.1455 vs 0.1978" headline
  is meaningless.
- **One question, one level.** Window-level and outcome-level metrics must
  always be reported together.

### F4. Unused and missing pieces

- `pre_xg_attack` and `pre_xg_defence` are built and joined (0% missing) but have
  never been in a model.
- The pre-match prior is the weakest link. At 0–15' the model scores 0.2018
  against the market's 0.1977. That gap sits under every early-phase
  prediction.
- The frozen projection assumes rates stay fixed after a goal. Game-state
  effects (a team that is behind pushes) are ignored, which is the main point of
  an in-play model.
- Three scripts each carry their own copy of `project_lambda`, the training loop
  and the evaluation. Results are not saved in a comparable form.

---

## Plan (in order; do not skip ahead)

### Step 1 — Fix the time axis

1. Parse the announced added time for both halves, and the `Half` events.
2. Use a period-aware clock: an event with `minute <= 45` belongs to the first
   half whatever its added time. Windows run per period, plus a stoppage window
   for each half. New features: `period`, `in_stoppage`, `announced_added`.
3. Make window existence independent of the future. Rows run to the announced
   end, and later goals roll into the last window.
4. Write one `time_remaining(state)` function, shared by training and serving:
   expected stoppage before the announcement, announced stoppage after it.
5. Add a **truncation test**: cut a match's events at time t and rebuild. Every
   feature of every row starting at or before t must be unchanged. This single
   test would have caught F1 and F2.
6. Rebuild the windows from raw data and re-run the validation report.

### Step 2 — One evaluation harness, defined once

- **Folds:** walk-forward with test seasons 2023/24, 2024/25 and 2025/26 for
  development. **2026/27 is sealed** (507 matches so far) and is touched only to
  confirm the final champion.
- **Always three levels:**
  1. Window: Poisson deviance, and predicted vs observed goals by decile and
     phase.
  2. Outcome: RPS, log loss and Brier, plus per-class calibration including
     draws, by phase.
  3. Kickoff: model against closing market at minute 0 only.
- **Uncertainty:** a paired match-cluster bootstrap for every A-vs-B
  comparison, with 3 seeds.
- **Decision rule, fixed in advance:** adopt a change only if the pooled ΔRPS
  CI excludes 0 and calibration does not get worse. A tie goes to the simpler
  model.
- **Storage:** every run writes `experiments/<id>/` with its config, metrics and
  **predictions**, so any later comparison needs no retraining.
- One module (`wpm.model`) and one runner. The ad-hoc scripts have been deleted.
- **Feature hygiene, before the ladder runs:**
  - Every feature is from the row's team perspective. `elo_diff` is currently
    home-minus-away on both rows of a window; flip it on away rows.
  - Drop the hand-made interactions (`score_diff_x_minutes_left`,
    `red_diff_x_minutes_left`, `elo_diff_x_fraction`, `xg_diff_x_fraction`,
    `is_home_x_score_diff`) and `fraction_elapsed`. Trees learn interactions
    from the raw columns, and on the fixed grid each of these is a function of
    two columns the model already has.
  - Elo enters as one column, team-perspective `elo_diff` (home advantage
    included). `elo_mean` and the outcome probabilities are not used unless
    the ladder shows they help.
  - One clock column (`window_index`), plus `minutes_remaining` and
    `in_stoppage`. `minute` is dropped; on the fixed grid it carries no extra
    information.
- **Rules:** market odds never enter a model. No feature decision from gain
  importance; use the ladder, grouped ablation, or permutation importance on
  validation folds.

### Step 2b — EDA on the fixed data (training seasons only)

Run on 2020/21–2022/23 only, so the EDA doesn't steer choices using the
validation or test seasons. For a tree model, correlation and VIF matter much
less than whether the data is right and whether every feature is available live.
Checks, in order of value:

1. **Target sanity.** Goal rate per window index, with stoppage windows shown
   per minute of exposure. Any step or spike gets explained before training.
   (The v1 EDA had the 0.103 spike at 45–50 in view and nobody questioned it.)
2. **State response.** Goal rate by score difference × phase, by red-card state,
   by home/away. The trailing team should score more, and these curves are what
   the recursive projection relies on.
3. **Drift.** Goal rate and feature distributions by league × season,
   including the 2023/24 change to how added time is counted.
4. **Availability.** For each feature: available live from FotMob? Same
   definition at training and serving time? Missing how often?
5. **Redundancy.** Spearman correlations, |r| > 0.8 flagged. Used to read
   importance and keep interactions centred, not to drop features. Features
   are dropped through the ladder or ablation, never because of a correlation.

### Step 3 — Re-run the ladder on fixed data

state → +Elo → +evidence (rate form) → +league. Each earlier verdict is
confirmed or overturned here, using the fixed-window frozen projection (B below)
as the common structure.

### Step 4 — Structural comparison (same folds, same features, same harness)

| ID | Target | Goals model | Turning goals into W/D/L |
|---|---|---|---|
| A | **ASA / blog**: goals from now to full time | Poisson per team, with exposure = `time_remaining` | One Skellam convolution |
| B | Goals in the next 5-minute window (current) | Poisson LightGBM | **Frozen**: query each future window with the current state and the future clock, add up the rates, convolve once |
| C | Same model as B | Poisson LightGBM | **Recursive**: exact backward induction over (window, home goals, away goals); after every simulated goal the rates are recomputed for the new score |
| D | Final W/D/L directly | 3-class classifier | Softmax output, no projection |

Notes:
- B and C share one trained model; only the projection differs, so that
  comparison isolates the effect of game-state feedback.
- C is exact, with no Monte Carlo noise, as long as the features are functions
  of (clock, score, reds, prior). Score-driven features (score_diff,
  total_goals, goals_for/against, time_since_last_goal) are updated along each
  path. Evidence features (xG, shots) can't be rolled forward exactly, so C is
  first compared on the state+prior feature set. With evidence it falls back to
  holding evidence frozen, or to Monte Carlo.
- C's specific risk is bias compounding along paths. Gate: roll forward on
  validation matches and check predicted vs actual goals per window from
  60 to 90' (calibration must not drift).
- Report by phase. The expected pattern is that C beats B late in the match
  and after goals; if it doesn't, keep B.

The champion is the simplest of A–D that is not beaten under the decision rule.

### Step 5 — Improve the pre-match prior (evaluated at kickoff only, cheap)

Tune Elo (K, home advantage, goal margin, regression between seasons), add the
existing `pre_xg` ratings, and try pi-ratings or Dixon-Coles. Market odds are
still never a feature.

### Step 6 — Live (Phase 3), starting in shadow mode

A champion built on state and prior needs only score, clock, red cards,
announced added time and Elo. All of these are on FotMob live, so there is no
train/serve skew on an xG provider. Run it on the 2026/27 fixtures each week
and log predictions before building the full service.

### Deferred until after step 4

Hyperparameter tuning, SHAP, AGV, the narrator.
