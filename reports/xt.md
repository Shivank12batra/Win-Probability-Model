# Expected Threat (xT) vs expected goals (xG) as in-match indicators

## The short answer

- **As a raw signal, xT beats xG.** For predicting goals in the next five minutes, a team's xT so far tells you more than its xG so far, and once you know xT, xG adds nothing. Looking only at the last ten minutes, the two are about equal.
- **At half time, xT is at least as good as xG** at predicting second-half goals. The two together are better than either one alone.
- **In the full win-probability model, neither earns a place.** Adding xG, xT or both to the current model (game state + tuned Elo) does not improve match-outcome forecasts by a margin we can tell apart from noise. The adoption rule is not met for any comparison, so the model stays as it is: game state + tuned Elo with the recursive projection (C).
- **Why the good signal doesn't help the final forecast:** the frozen projection (B), the only one that can use these columns, holds the current xT/xG values fixed for the whole rest of the match. At kick-off the xT values are zero, and the model has never seen zero xT late in a game. Kick-off forecasts therefore get worse, which cancels the small gains later on. To use xT, the projection has to be changed, not the features (see "What would make it useful").

## What xT is

Picture the pitch cut into a 12 × 8 grid. Each square gets a number: the chance that a team holding the ball there scores within its next few actions. A square in the middle of the pitch is worth about 0.01 (a 1% chance). The square just in front of the opponent's goal is worth about 0.26. A pass or a run that moves the ball from one square to another is worth the difference: moving from a 0.02 square to a 0.11 square "creates" 0.09 xT. A backward pass gives a negative number.

xG only counts shots. xT also credits all the dangerous build-up that never ends in a shot. That's why it could be a better early sign of which team is on top.

We used **Karun Singh's published open xT grid** (`data/external/open_xt_12x8_v1.json`, fetched 2026-12-16 from https://karun.in/blog/data/open_xt_12x8_v1.json, his companion file to the blog post "Introducing Expected Threat (xT)"; sha256 `5d8e9aaa…a7f`). The grid is used exactly as published, so nothing in it was fitted to our matches. Orientation check: the largest value (0.2575) sits in the last column, in the two central rows, i.e. right in front of the opponent's goal. The grid is symmetric top-to-bottom and rises steadily toward goal (tested in `tests/test_xt.py`).

## What data and actions we used

- **Events:** the WhoScored match files we scraped (`data/raw/whoscored/`). Every pass, tackle, shot, etc. has a time and a location.
- **Pitch direction:** WhoScored draws each team's events as if that team always attacks toward x = 100. We checked rather than assumed it: in sampled matches, the median shot is at x ≈ 87 for the home team and for the away team, in the first half and in the second (`tests/test_xt.py`). So no flipping is needed.
- **Passes (version 1):** successful passes in open play. We left out throw-ins, corners, free kicks and goal kicks, because where those start is fixed by the restart, not earned in play.
- **Carries (version 2, included):** WhoScored doesn't record a player running with the ball, so we inferred it. When one team has two on-ball events in a row and the ball moved 3–60 m within 10 seconds in the same half, that move is a carry. These are the standard cut-offs from the open-source socceraction library. We checked that the inference is reliable: after a successful pass, the receiver's next action starts a median 2 m from where the pass ended, almost never more than 30 m (0.4%), and the event order never runs backwards in time. A typical match has 715 qualifying passes and 312 carries (both teams together).
- **Net and positive-only:** we kept both. Per team per match, the average net xT is about 1.0 (0.72 from passes, 0.28 from carries). Counting only forward-gaining moves, it's 1.47.

## Timing: no peeking at the future

Each feature for a five-minute window uses only events from earlier windows. That's the same rule as the existing xG columns:

- `xt_for`, `xt_against`: totals from kick-off up to the start of the window.
- `xt_for_rate`, `xt_against_rate`: the same totals per minute, pulled toward the league average with 15 minutes of pretend data, exactly as the xG rates are built (average 1.00 xT per team per 90, measured on 2020–21 only).
- `xt_window`: the team's own xT in the two previous windows.
- `xtpos_*`: the same, counting only positive moves.

Windows are assigned with the project's own clock code (`clock.event_window`). WhoScored's minute 0 is FotMob's minute 1; first-half minutes 45+ go to window 9 and second-half minutes 90+ go to window 19; extra time is dropped.

**A timing trap we found and fixed.** The goals we predict come from FotMob. We compared 8,403 goals in both feeds. FotMob's minute is WhoScored's minute + 1 for 96.7% of them, but for 1.3% FotMob is one minute later (nearly always when WhoScored's second is 50–59). When that happens at a window edge, the passes that set up a goal can land "before the window" while FotMob counts the goal inside it. That would quietly leak the build-up of the very goal being predicted, and it would favour xT. Without a fix, 78 matches had at least one such goal.

The fix: every WhoScored event is placed in windows as if it happened **60 seconds later**. That can only make xT staler, never fresher. After the fix, only 2 matches still had a goal that WhoScored places a window early. Those 2, plus 3 more where the two feeds disagree on the goals themselves, were dropped. For transparency we also built a version without the fix (`xtnolag`). It scores slightly better (see below), which is exactly what a small leak or a slightly fresher signal would look like. We don't use it.

## Coverage: which matches are in the comparison

| | matches |
|---|---|
| Model matches, seasons 2020–2025 | 10,728 |
| No WhoScored file | 54 |
| WhoScored file has missing stretches (a regular 5-min window with no events at all) | 64 |
| WhoScored goals disagree with FotMob after the timing fix (broken clock / missing goal events) | 5 |
| **Used** | **10,605 (98.9%)** |
| …of which in the test seasons 2023/24/25 | 5,189 (of 5,252; 63 dropped) |

The match-up between WhoScored and FotMob was verified. The two mapping files agree on every id. Final score and date agree for 100% of used matches. The 4.5% of team-name pairs that don't look alike are all spelling variants ("Atletico" / "Ath Madrid", "Athletic Club" / "Ath Bilbao", "WBA" / "West Brom"). The drop rules (score, goal timing, empty windows) were fixed before any model was run. Season 2026 was never opened.

**Every comparison below uses the same 10,605 matches**, including the baseline, so the numbers here are not directly comparable to `reports/experiments.md`, which uses all matches.

## Result 1: which is the better signal? (next-window goals)

Setup: the harness's LightGBM goal-rate model with state + tuned Elo, plus one extra set of columns. Same folds (train up to two seasons before, early-stop on the season before, test on 2023, 2024, 2025), seed 0. Score: Poisson deviance on 207,560 test rows (lower is better). The difference has a 95% interval from a match-level bootstrap. Values are in units of 0.0001; the baseline deviance is 0.36894.

| comparison | change | 95% interval | read as |
|---|---|---|---|
| xG set (xG rates + last-10-min xG) vs nothing | −3.8 | [−6.5, −1.3] | xG helps |
| Full evidence set (xG + shots) vs nothing | −6.7 | [−9.9, −3.6] | helps |
| **xT set vs nothing** | **−7.7** | [−11.2, −4.6] | xT helps more |
| **xT set vs xG set** | **−3.9** | [−6.9, −0.8] | **xT better** |
| xT + xG vs xG | −4.1 | [−6.6, −1.7] | xT adds to xG |
| xT + xG vs xT | −0.3 | [−1.7, +1.1] | xG adds nothing to xT |
| last-10-min xT vs last-10-min xG | +0.5 | [−1.8, +2.7] | tie |
| xT rates vs xG rates (whole match so far) | −4.7 | [−7.6, −1.7] | xT better |
| positive-only xT vs net xT | +0.7 | [−1.4, +2.8] | tie |
| passes-only xT vs passes + carries | +3.6 | [+1.5, +5.8] | carries help |
| no timing fix vs with fix (not used) | −1.8 | [−3.5, −0.2] | small leak or fresher signal |

By match phase, xT's edge over xG comes mostly from the second half: −7.9 at 45–60' and −10.1 at 60–75' (the 60–75' interval clears zero). Its edge in the opening 15 minutes is zero (+0.2), since nothing has happened yet.

Plain correlations with goals in the next window (Pearson, 2020–2025): xT so far 0.068 vs xG so far 0.047; last-10-min xT 0.044 vs xG 0.028; opponent's xT so far −0.037 vs opponent's xG −0.020. Against what state + tuned Elo leaves unexplained: xT rate 0.022 vs xG rate 0.012. xT and xG measure related but different things: they correlate 0.46 over ten minutes and 0.58 over a full match. (Spearman correlations with that leftover are meaningless here, because most windows have no goal, so they are not used.)

## Result 2: at half time

For each team at half time, how many goals will it score in the second half? Poisson regression on Elo, home/away and the half-time score, plus first-half xG and/or xT. Trained on 2020–22, tested on 2023–25 (10,378 team-halves). Lower deviance is better.

| model | test deviance | vs base |
|---|---|---|
| base | 1.0583 | |
| + first-half xG | 1.0525 | −0.0058 [−0.0087, −0.0030] |
| + first-half xT | 1.0503 | −0.0080 [−0.0114, −0.0048] |
| + both | 1.0485 | |

xT vs xG: −0.0022 [−0.0053, +0.0011]. xT is ahead, but we can't rule out a tie. Both vs xG alone: −0.0040 [−0.0064, −0.0018]; both vs xT alone: −0.0018 [−0.0034, −0.0003]. So at half time each adds something the other lacks. The first-half xT gap between the teams correlates 0.26 with the second-half goal difference; the first-half xG gap correlates 0.17.

## Result 3: the full win-probability model

Harness, frozen projection B (the recursive projection C can't use in-match evidence), 3 seeds, folds 2023/2024/2025, all on the same 10,605 matches. Score: ranked probability score (RPS) of home/draw/away at every window, lower is better. Comparisons use paired match-level bootstrap intervals. Adoption rule, fixed in advance: adopt only if the whole 95% interval of the RPS change is below 0 and class-wise calibration error (ECE) rises by no more than 0.002. Ties go to the simpler model.

| run | features | RPS | log loss | class ECE | kick-off RPS |
|---|---|---|---|---|---|
| XT-base | state+tuned | 0.14326 | 0.7693 | 0.0138 | 0.2000 |
| XT-xg | state+tuned+evidence (xG, shots) | 0.14311 | 0.7683 | 0.0140 | 0.2006 |
| XT-xt | state+tuned+xt | 0.14327 | 0.7687 | 0.0134 | 0.2046 |
| XT-both | state+tuned+evidence+xt | 0.14332 | 0.7688 | 0.0136 | 0.2047 |
| XT-champC | state+tuned, recursive (C) | 0.14313 | 0.7687 | 0.0111 | 0.1996 |

RPS changes (units of 0.0001; negative = candidate better):

| comparison | pooled | 95% interval | ECE change | verdict |
|---|---|---|---|---|
| xT vs base | +0.2 | [−5.6, +5.7] | −0.0004 | no clear difference |
| xG vs base | −1.5 | [−6.9, +3.9] | +0.0003 | no clear difference |
| xT vs xG | +1.6 | [−3.2, +6.4] | −0.0006 | no clear difference |
| both vs xG | +2.1 | [−1.1, +5.4] | −0.0004 | no clear difference |
| best (XT-xg) vs champion C | −0.2 | [−5.8, +5.2] | +0.0030 | no clear difference; worse calibration |

By phase:

| phase | xT vs base | xG vs base | xT vs xG | both vs xG |
|---|---|---|---|---|
| 00-15 | **+24.0** [+13.4, +34.0] | +9.4 [+1.8, +17.3] | +14.5 [+7.1, +21.5] | +18.1 [+11.8, +24.0] |
| 15-30 | −0.1 [−11.3, +10.9] | −2.1 [−12.1, +7.5] | +2.1 [−8.1, +12.3] | +2.7 [−4.6, +9.9] |
| 30-45+ | −6.4 [−15.6, +2.4] | −2.7 [−12.0, +6.4] | −3.7 [−12.2, +4.9] | −2.8 [−8.4, +2.8] |
| 45-60 | −6.7 [−14.8, +1.0] | −4.5 [−12.4, +3.1] | −2.2 [−9.7, +5.3] | −3.2 [−8.1, +1.4] |
| 60-75 | −5.3 [−11.1, +0.5] | −5.4 [−11.3, +0.5] | +0.2 [−5.0, +5.2] | −0.1 [−3.2, +3.0] |
| 75-90+ | −1.8 [−4.7, +1.0] | −2.6 [−5.5, +0.4] | +0.8 [−1.7, +3.2] | +0.4 [−1.1, +1.7] |

By how one-sided the match looked before kick-off (thirds of |prior home win − prior away win|; cut-offs 0.19 and 0.40; about 1,730 test matches each):

| comparison | tight | medium | mismatch |
|---|---|---|---|
| xT vs base | −1.6 [−10.6, +7.7], ECE +0.0026 | −7.2 [−17.2, +2.2], ECE +0.0008 | +9.2 [−0.6, +19.1], ECE +0.0013 |
| xG vs base | −1.5 [−10.3, +7.1], ECE +0.0034 | −2.7 [−12.7, +7.8], ECE +0.0020 | −0.2 [−9.4, +9.0], ECE −0.0000 |
| xT vs xG | −0.1 [−8.8, +8.4], ECE −0.0008 | −4.5 [−13.2, +3.7], ECE −0.0012 | **+9.4 [+1.3, +17.1]**, ECE +0.0013 |
| both vs xG | −1.6 [−7.6, +4.0], ECE +0.0001 | −3.4 [−8.9, +1.9], ECE −0.0010 | **+11.4 [+5.8, +16.8]**, ECE +0.0011 |
| XT-xg vs champion C | −1.0 [−9.8, +7.8], ECE +0.0072 | −2.1 [−12.0, +8.0], ECE +0.0042 | +2.3 [−7.0, +11.5], ECE +0.0012 |

In tight games, neither xT nor xG helps clearly; every interval contains zero. xT does slightly better than xG in medium games and clearly worse in mismatches. In mismatches the early-match problem explained next is largest, because a kick-off forecast that drifts toward a draw costs the most when one side is a strong favourite.

### Why the better signal doesn't produce better forecasts

The damage is all in the first 15 minutes (xT vs base +24.0, CI entirely above 0). At kick-off the xT forecast is worse (0.2046 vs 0.2000), with draws overstated (27.0% predicted vs 25.6% actual).

The cause is the frozen projection. To forecast the final result, B asks the model for each remaining window's scoring rate while holding every in-match column at its current value. At kick-off, "xT in the last ten minutes" is zero. In training, that column is zero only at kick-off: never later in a match (0.4% at window 1, ~0% after). So B asks "what's the scoring rate at minute 70 for a team that has done nothing for ten minutes?", a situation the model has never seen. It answers with a low rate for both teams, which pushes the forecast toward a draw. xG suffers the same way, but less, because ten minutes without a shot is common (31% of windows), so the model has learned what that means.

As a check added after seeing the results (not part of the pre-set rule), leaving out windows 0–2 gives: xT vs base −4.1 [−9.8, +1.4], xG vs base −3.4 [−9.1, +2.1], xT vs xG −0.7 [−5.7, +4.4]. Still no clear gain. The early-match problem is real, but even without it the effect on match-outcome forecasts is too small to detect with three test seasons.

## Verdict

1. **Is xT a better indicator than xG?** Yes, as a raw signal of who will score next: it beats xG on the same matches, and xG adds nothing once xT is known. Over a short ten-minute window they're level. At half time, xT is at least as good, and the two complement each other.
2. **Does either earn a place in the model?** No. Under the adoption rule, neither xT, nor xG, nor both improves on state + tuned Elo, and none beats the recursive champion (C). The best evidence model (XT-xg) ties C on RPS but is worse calibrated (+0.0030). **The champion stays: state + tuned Elo, recursive projection C.**

## What would make it useful (not done here)

The gain is in the signal and the loss is in the projection, so the next step is a projection that lets in-match evidence move with the clock. For example: roll xT/xG forward at their expected rate instead of freezing them, add xT columns to the recursive projection C with an expected-value update, or have the model predict goals-remaining directly (structure A) with xT as an input. Any of these needs its own pre-set comparison against C.

## Caveats

- Indicator results use one seed (harness runs use three). The intervals reflect match-to-match variation, not seed variation.
- The 60-second timing fix makes xT up to a minute staler than it would be live. The unfixed version does a little better (−1.8), so live xT, timed correctly, might be slightly stronger than measured here. Measuring that cleanly needs both feeds on one clock.
- Carries are inferred, not recorded. Throw-ins, corners and free kicks are left out.
- WhoScored data quality: 64 match files have gaps, and some have a broken clock (events bunched into first-half stoppage time). These were dropped by rule, but smaller glitches that don't empty a whole window stay in.
- The xT grid was built by its author from other (older) data. A grid fitted to these leagues might do a little better.

## Files

- `data/external/open_xt_12x8_v1.json` (+ `.SOURCE.md`): the grid and where it came from.
- `src/wpm/features/xt.py`: grid lookup, WhoScored clock → window, pass and carry valuation, window features.
- `scripts/build_xt.py` → `data/processed/xt_windows.parquet`, `xt_coverage.csv` (per-match mapping and checks), `xt_actions_summary.csv`.
- `src/wpm/harness/data.py`: new groups `xt`, `xtpos`, `xtpass`; xT merged in `load()` with a `has_xt` flag (NaN where WhoScored is missing).
- `scripts/xt_indicator.py` → `experiments/XT-indicator/results.json`.
- `scripts/run_xt_experiments.py` → `experiments/XT-base`, `XT-xg`, `XT-xt`, `XT-both`, `XT-champC`, `experiments/XT-compare/results.json`.
- `tests/test_xt.py`: grid orientation, clock and stoppage windows, timing-fix direction, pass and carry rules, the "only earlier windows" leak test (synthetic and on real files), the home/away mirror test, and the `load()` merge.
