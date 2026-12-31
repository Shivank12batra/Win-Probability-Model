# Tuning the rate model

## Pre-registration (2026-12-23, written before any run)

Known beforehand: the untuned formula scored 0.14266 and an untuned 50/50
average with the champion scored 0.14269, -0.00021 [-0.00034, -0.00008] vs the
champion (looked at during the audit). So the blend here is a follow-up to
something already seen, not a fresh test.

- **Selection never sees a test season.** For each fold, every setting is trained
  on the fold's training seasons and scored by next-window Poisson deviance on
  its validation season. The best one is refitted and forecast on the test season.
  Each fold may pick different settings.
- LightGBM: the default plus 39 random settings over leaves, leaf size, L2,
  column / row sampling, and "monotone" (more strength never lowers the scoring
  rate, more own red cards never raises it), seed 0; pruned columns.
- Formula: penalty strength, 7 values. Forest: 8 settings.
- Final runs: projection C; LightGBM seeds 0/1/2, others seed 0.

Runs vs `S-champ-C`, usual adoption rule: `TU-lgb-C`, `TU-glm-C`, `TU-rf-C`,
`TU-blend-C` (plain average of the first two), `TU-glm-recency-C` (untuned
formula plus goal recency; also vs `GR-glm-C`).
Also reported for each: predicted vs actual wins for one-goal leaders at 60'.

## Results (first round)

| run | RPS | vs S-champ-C [95% CI] | vs GR-recency-C [95% CI] | one-goal leaders at 60' (won 69.9%) |
|---|---|---|---|---|
| S-champ-C | 0.14290 | | | 73.1% |
| GR-recency-C (current best by the rule) | 0.14282 | -0.00009 [-0.00015, -0.00003] | | 72.6% |
| TU-lgb-C | 0.14277 | -0.00013 [-0.00030, +0.00004] | -0.00004 [-0.00022, +0.00013] | 73.5% |
| TU-glm-C | 0.14266 | -0.00024 [-0.00050, +0.00002] | | 74.2% |
| TU-rf-C | 0.14324 | +0.00033 [+0.00010, +0.00056] | | 73.7% |
| TU-blend-C | 0.14268 | **-0.00023 [-0.00043, -0.00003]** | -0.00014 [-0.00034, +0.00007] | 73.8% |
| TU-glm-recency-C | 0.14258 | **-0.00033 [-0.00058, -0.00007]** | -0.00024 [-0.00049, +0.00002] | 73.8% |

Every fold picked tiny trees (4-6 leaves instead of 31). Nothing fixes the leads.

**Flaw found.** All 10 settings with L2 = 100 scored ~9.5 instead of ~0.36 and
stopped after one tree. With an exposure offset LightGBM does not start from the
average rate but from 1 goal per minute (true rate ~0.015), so every LightGBM
model so far spends its first trees just coming down. That handicaps strong
smoothing in the search and may affect the other settings too.

**Leads.** Against a formula fitted on 2020-2022, leaders by one score 0.89 / 0.89 / 0.79 of
expected at 65-90' in 2023 / 2024 / 2025 (1.01 / 0.98 / 0.92 in 2020 / 2021 / 2022;
SE about 0.054 a season), and teams one down score 1.12 / 1.07 / 1.06 over the whole match.
So part of the fault looks like the game changing after the training seasons.

## Round 2, pre-registered (2026-12-23, before any run)

- `TC-lgbdefault-C`: old settings and 9 columns, LightGBM started at the training
  average rate. Isolates the fix (vs `S-champ-C`).
- `TC-lgb-C`: same 40-setting search, repeated with the fixed start.
- `TC-glm-latest-C`: formula + goal recency, trained on training + validation
  seasons, so it sees the most recent football. No setting is tuned.
- `TC-glm-decay-C`: the same with older seasons counting less; half-life (none, 3,
  2 or 1 seasons) picked per fold on the validation season before refitting.
- `TC-blend-C`: plain average of `TC-lgb-C` and `TC-glm-latest-C`.

Baseline: `GR-recency-C`, usual adoption rule. If several pass, the simplest one
not clearly beaten by another is chosen. Leads at 60' are reported for all.

## Results (round 2)

| run | RPS | vs GR-recency-C [95% CI] | dECE | leaders at 60' (won 69.9%) |
|---|---|---|---|---|
| **GR-recency-C (stays)** | 0.14282 | | | 72.6% |
| TC-lgbdefault-C | 0.14319 | +0.00037 [+0.00025, +0.00050] | +0.0008 | 73.4% |
| TC-lgb-C | 0.14285 | +0.00003 [-0.00016, +0.00021] | +0.0001 | 73.5% |
| TC-glm-latest-C | 0.14266 | -0.00016 [-0.00041, +0.00011] | +0.0005 | 73.8% |
| TC-glm-decay-C | 0.14267 | -0.00014 [-0.00041, +0.00013] | +0.0005 | 73.8% |
| TC-blend-C | 0.14271 | -0.00011 [-0.00032, +0.00010] | +0.0001 | 73.7% |

- **The start fix did not help.** It rescued the broken strong-smoothing settings,
  but the search picked almost the same small trees, and forecasts got slightly
  worse (+0.00029 vs S-champ-C on old settings, +0.00007 vs TU-lgb-C tuned; both
  clear). Next-window validation deviance improved a little while match RPS did not.
  The option stays in the code, off.
- **Newer seasons did not help** (TC-glm-latest-C vs TU-glm-recency-C +0.00008
  [-0.00001, +0.00016]). Down-weighting older seasons did nothing.
- **Leads are not only a change in the game.** Leaders at 60' won 71.8% in
  2020-2022 too, still below the 73-74% the models give in 2023-2025.
- **Plateau.** Every sensible model lands between 0.1426 and 0.1429. Changing the
  model on the same inputs is exhausted; new information or fixing the lead
  error is what is left.
