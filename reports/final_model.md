# Main model: simple formula + goal recency + xT

## Decision (2026-12-23, by the user)

The main model is the Poisson formula with goal recency **and xT**, on the 8
non-redundant match columns. xT is included by product decision, not because it
passed the adoption rule: the model should react to who is dominating. The runs below measure
what it does; they are not a gate. The rule's verdict is reported either way.

## xT terms (fixed before running)

All relative to the team's expected xT pace given strength and venue
(`evidence_prior.json`, fitted on 2020-2021), so 0 = "as expected":

- `xt_for`: own xT pace so far / expected - 1 (shrunk with 15 minutes of expected pace)
- `xt_against`: the same for what the opponent has created
- `xt_recent`: own xT in the last two windows vs expected
- `xt_for` and `xt_against` times match time

Matches without WhoScored data (123 of 10,728) get 0 for all of them, so the model
covers every match. When forecasting ahead each team keeps its current shrunk pace.

Runs (projection C, seed 0): `FM-base-C` (no xT) and `FM-xt-C` (with xT).

## Data bug found before the final run (2026-12-23)

228 of 2,219 red cards (10%) were shown to managers, bench players or players
already taken off, but were counted as the team losing a man. Rebuilding scores
and cards from the raw files with separate code found it; counting only people
on the pitch matches FotMob's own red-card totals in 1,606 of 1,607 matches.
Fixed in `ingest/fotmob.py` (`on_pitch`) and `features/windows.py`; data rebuilt.
Only `red_diff` and `red_minutes_elapsed` changed (117 matches, 1,226 rows). Teams wrongly
marked a man short scored 1.30 per 90, the same as full teams (1.28); teams really a man
short 0.70. **All experiments before `FM-*` used the old red cards.** `FM-lgb-C` reruns the old
LightGBM champion on the corrected data; `FM-base-oldreds-C` is the formula on the old data.

**Penalty fix (before any formula run on the corrected data).** The formula's
smoothing penalty (1e-5) was not negligible at per-minute rates: it squeezed the
window terms, leaving some windows up to 6% off in training. Now 1e-7 (max error
0.1%; 2024 validation deviance 0.368293 -> 0.368252). Earlier formula runs have the flaw, so
`FM-base-oldreds-C` vs `FM-base-C` measures both fixes together.

## Results (corrected data, 5,252 test matches)

| run | RPS | kickoff | 2023 / 2024 / 2025 | leaders at 60' (won 69.9%) |
|---|---|---|---|---|
| FM-lgb-C (old LightGBM) | 0.14289 | 0.1994 | 0.14155 / 0.14209 / 0.14505 | 73.1% |
| FM-base-C (formula + recency) | 0.14250 | 0.1988 | 0.14095 / 0.14161 / 0.14493 | 73.9% |
| **FM-xt-C (formula + recency + xT)** | **0.14205** | 0.1988 | 0.14047 / 0.14137 / 0.14432 | 74.0% |

| comparison | dRPS [95% CI] | dECE | rule |
|---|---|---|---|
| **xT added: FM-xt-C vs FM-base-C** | **-0.00045 [-0.00088, -0.00001]** | -0.0001 | **adopt** (narrowly) |
| FM-xt-C vs FM-lgb-C | -0.00084 [-0.00134, -0.00033] | +0.0005 | adopt |
| FM-base-C vs FM-lgb-C | -0.00040 [-0.00065, -0.00014] | +0.0006 | adopt |
| red card + penalty fixes: FM-base-C vs FM-base-oldreds-C | -0.00004 [-0.00011, +0.00002] | +0.0008 | no clear difference |
| red card fix alone: FM-lgb-C vs S-champ-C | -0.00001 [-0.00007, +0.00004] | +0.0001 | no clear difference |

- xT helps in all three seasons, most at 45-60' (-0.00076 [-0.00139, -0.00013]), and does no harm early.
- The signal is xT over the match so far. The last-two-windows term adds almost nothing (0.014).
- One-goal leaders are still overrated. Open.
- Weights fitted on 2020-2025: `models/formula_xt.json`.
- Live use now needs an event feed for xT; without it use `models/formula_no_xt.json` (`LF-noxt-C`, RPS 0.14228), refitted without xT. Do not just zero the xT terms: the red-card weights were learned alongside xT, and zeroing moved a probability by up to 6 points in the 2025 fold (found by an independent review, 2026-12-25).
