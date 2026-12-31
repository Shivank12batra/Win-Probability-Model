# LightGBM with every column of the main model

## Plan, fixed before any run (2026-12-25)

Question (user): does LightGBM beat the formula once it also has goal recency **and** xT?

- Same information as `LF-both-C`: window, strength gap, home, goal difference, total goals, red cards,
  both goal ages, `xt_for`, `xt_against`, `xt_recent` (relative to expected pace). No hand-made one-goal or
  time-interaction terms: trees can find those themselves. Same added-time table and recursion.
- `LX-default`: the old LightGBM settings. `LX-tuned`: best of the same 40 settings as in `reports/tuning.md`,
  picked per fold on the validation season's next-window deviance.
- One seed, and only forecasts made at 30', half time, 60' and 75': with xT every start row needs its own table, so
  all 20 windows with 3 seeds would take many hours.
- Compared with `LF-both-C` on the same rows, paired match bootstrap. LightGBM replaces the formula only if the 95% CI
  of dRPS over the four minutes is entirely below 0. Next-window deviance on all windows is reported too.

## Results: the formula stays

Diff = LightGBM minus formula, RPS over the four minutes (positive = LightGBM worse).

| run | formula | LightGBM | diff [95% CI] |
|---|---|---|---|
| LX-default, 2023-2025 | 0.13498 | 0.13550 | +0.00052 [+0.00023, +0.00080] |
| LX-tuned, 2023-2025 | 0.13498 | 0.13544 | +0.00045 [+0.00021, +0.00070] |

Both are worse at each of the four minutes and in each season (2025 alone: not significant), and overrate one-goal leaders by 0.5 points more.

Caveats: one seed; the tuning search loses its 10 settings with L2 = 100 to the known starting-rate flaw; the
formula's one-goal terms were designed after seeing errors in these test seasons.

**Independent check (Gemini 4 Neon, own code, next-window deviance only, flaw removed):** seven LightGBM variants, all
worse than the formula in the point estimate; with small trees the gap is not significant (best +0.00011 [-0.00009, +0.00032]). Trees
fitted on top of the formula find a small gain (-0.00007 [-0.00013, -0.00001]) that is entirely curvature in xT:
teams with xT more than double the expected pace score 0.77 of what the formula predicts. Adding `xt_for`^2 and
`xt_recent`^2 to the formula captures all of it. Not adopted; to be discussed with the user.

## WhoScored as the live source for score and cards (1,200 matches of 2023-2025)

Final score equals FotMob's in 1,199; the other page had only 22 events while showing 2-2, so live code must compare the page's
score with its events. 3,394 of 3,416 goals fall in the same window; the final red-card difference is the same in all 1,200.
