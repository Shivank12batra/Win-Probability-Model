# One-goal-lead fix

## Plan, fixed before any test-season run (2026-12-24)

Base: `FM-xt-C` (simple formula + goal recency + xT). Teams one goal up are given
3.6 / 4.4 / 4.1 points too much at 30' / half time / 60'. Causes found on the
2020-22 training seasons are in `docs/QUEUE.md`, item 4.

1. **Score shape.** `up1_*` and `down1_*`: a one-goal lead / deficit gets its own effect in
   0-45+, 45-70, 70-90 and second-half stoppage, on top of the per-goal lines.
2. **Added time.** Before the announcement the forecast assumes, per half: the
   previous season's *mean* stoppage x a factor for the goal gap (0, 1, 2, 3+), pooled over
   all earlier seasons (2020 uses itself). It was the previous season's median, same for every score.
   Once announced, the announced value is still used.

Runs (projection C, seed 0): `LF-shape-C`, `LF-time-C`, `LF-both-C`. The first two only show what each
part does; the decision is on `LF-both-C` vs `FM-xt-C`. Adopt if all hold:

- one-goal leaders' gap (said minus won) shrinks by at least 1 point at half time **and** 60', and shrinks at 30';
- level games: the favourite's gap at 30', half time and 60' stays within 1.96 SE of 0;
- not worse overall: upper end of the dRPS 95% CI below +0.0001, and dECE <= 0.

The fault was found on these same test seasons, so a pass is provisional until 2026/27.
