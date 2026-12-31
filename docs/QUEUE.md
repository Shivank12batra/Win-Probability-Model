# Work queue (2026-12-23)

Found by an audit of the setup. "Auto" items start by themselves when the
running experiment ends; the rest need a decision or depend on the results.
Every test-season comparison follows the fixed adoption rule. The three test
seasons have now been used for dozens of comparisons, so tiny wins count as
provisional until the sealed 2026/27 season confirms them.

## Done (reports/tuning.md)

1. Tuned all three model families, twice. 2. Goal recency on the formula.
3. Averages. None clearly beats `GR-recency-C` (0.14282), which stays the best
model. Closest: `TU-glm-recency-C` (0.14258, about 40x faster), -0.00024
[-0.00049, +0.00002]. No model fixed the one-goal leads.

## How to judge it (user, 2026-12-24)

By match minute, not one pooled RPS: 30', half time and 60' matter most.
`scripts/checkpoint_report.py` scores each minute against a "score + clock"
baseline (what usually followed from this goal difference at this minute). Report
it with every comparison, and judge the live feed the same way.

## Next, in order

Items 4 and any softening of large xT gaps are on hold until discussed with the user.

4. **One-goal leads are overrated.** At 60' the champion gives the leader 73.1%,
   they win 69.9% (n=2,234, SE 1.0); too high in all three seasons and at every
   minute checked from 30' to 85'. From 70' leaders score 14% less than
   predicted; teams one down score 19% more in second-half stoppage time. The
   formula model has the same fault, worse (74.2%). Try: features for protecting
   / chasing a lead late, a draw correction, or a calibration layer fitted on the
   validation season.
   Diagnosis 2026-12-24 (replaces an earlier note that blamed a change between seasons):
   the fault is also there in-sample on 2020-22 (HT +0.039, 60' +0.023, SE 0.009), so it
   is mostly the model, with up to 2 points more in 2023-25. The recursion is arithmetically
   fine but adds up small rate errors that all lean one way while the lead stays at one
   goal, mostly after 75'. Causes, measured on 2020-22 only, formula without xT:
   (a) `ahead`/`behind` are straight lines per goal (they do vary with time), so a one-goal
   lead is not fitted: own one-ahead / one-behind terms per period cut the gap by about
   1.2 points; (b) added time after 90' is assumed equal for every score, but one-goal games
   get 12% more than assumed and 3+ goal games 32% less: 0.2-0.6 points.
   Both: HT 3.6 -> 2.1, 60' 2.2 -> 0.7, 75' 2.9 -> 1.5, RPS 0.14089 -> 0.14077 (in-sample).
5. **Better pre-match strength.** Largest gap to the market (kickoff RPS 0.1993
   vs 0.1926). Untried: rest days, line-ups / absences, squad value.
6. **More seasons.** The champion needs only goals, red cards and the clock, so
   seasons before 2020/21 can be added without xG or xT. The 2023 test season
   trains on two seasons only.
7. (Down-weighting old seasons was tried and did nothing; this is now low priority.) **Empty stadiums in 2020/21.** Home goal edge 0.15 a game vs 0.17-0.35 later.
   It is in every fold's training data and nothing tells the model. Test dropping
   or down-weighting it. (2024/25 was also low, 0.17, so this may be noise.)
8. **Updates inside a window.** Forecasts exist only at 5-minute marks; a goal at
   61' is not reflected until 65'. Live use needs updates at any minute.
9. **Probability floor**: 616 rows have a probability of exactly 0.
10. **Untested columns**: yellow cards, substitutions, minutes since the red card.
11. **Judge the flow outputs** (next goal, goals left, likely score); xT most
    likely earns its place there.

## Go-live conditions (independent review by Gemini 4 Neon, 2026-12-25: go with conditions)

No leakage or recursion bug found; RPS 0.14184 and the weights file reproduced. Needed before serving:
1. A licensed live feed. FotMob returned 403 to every request on 2026-12-25; do not work around it.
2. Tuned Elo (`scripts/prior_eval.py`, from season 2000), not `ratings/elo.py`, brought up to date; explicit
   team-name table with an error, never a 1500 default, for unknown names.
3. `models/formula_no_xt.json` while there is no live xT.
4. Recompute score, cards and goal ages from the full event list on every poll (VAR).
5. Clock: part-played windows, half time, and expected added time until the board goes up (a missing
   announcement currently counts as 0 minutes plus overrun).
6. No exact 0 probabilities.

## Last

12. Confirm the final model once on the sealed 2026/27 season.
13. Live shadow mode (deferred until the model is final).
