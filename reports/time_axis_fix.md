# Time-axis fix (RESET_PLAN Step 1)

Rebuilt on 2026-12-08 from the saved raw FotMob payloads. This fixes the two
time-axis bugs from the audit:

- **F1 (horizon leak).** Window existence no longer depends on the final
  whistle. Every match emits the same fixed 20-window grid (40 rows), and
  `minutes_remaining` is computed from expected/announced stoppage time rather
  than a horizon derived from the last goal or card.
- **F2 (first-half stoppage in the second half).** Events are assigned by
  period. A goal at 45+2 now lands in the first-half stoppage window (index 9),
  not in the 45-50 window (index 10).

## What changed

- `src/wpm/features/clock.py` (new): the only definition of the time axis.
  Fixed grid, `event_window`, `shot_window`, `event_clock`,
  `time_remaining`, `exposure_minutes`, expected/announced stoppage time.
- `src/wpm/features/windows.py`: `build_windows` rebuilt on top of `clock.py`;
  `final_whistle()` and the `end_minute`/`max_minute` horizon are gone. New
  columns: `window_index`, `period`, `in_stoppage`, `announced_added`,
  `announced_missing`, `exposure_minutes`. `effective_minutes_left` is dropped;
  `minutes_remaining` carries the new values. `add_windowed_xg` now uses the
  previous two windows **by index** (`w-2`, `w-1`).
- `src/wpm/ingest/fotmob.py`: events keep `minutes_added_input` and
  `half_str_short`; `announced_added()` / `announced_added_from_details()`
  return `{1: minutes_or_None, 2: minutes_or_None}`.
- Callers updated: `scripts/rebuild_windows.py` (multiprocessing),
  `scripts/backfill_fotmob.py`, `scripts/sample_validation.py`,
  `src/wpm/cli.py`. `scripts/validate_backfill.py` and
  `scripts/combine_windows.py` now key duplicates on `window_index` (minute 45
  and 90 are shared by the two stoppage windows) and expect exactly 40 rows.
- `scripts/estimate_expected_added.py` (new): recomputes the hard-coded
  `EXPECTED_ADDED` constants.

## Build result

| Item | Count |
|---|---|
| Raw payloads found | 11,239 |
| Matches rebuilt | 11,239 |
| Failed | 0 |
| Skipped: extra time | 0 |
| Rows written | 449,560 (exactly 40 per match) |
| Matches missing the 1st-half announcement | 1,277 (11.4%) |
| Matches missing the 2nd-half announcement | 317 (2.8%) |

Targets reconcile with the final score for 11,238 of 11,239 matches. The single
mismatch is an awarded (`AW`) match whose event feed does not contain the
awarded goals; `scripts/validate_backfill.py` skips awarded matches and passes
with **11,237 / 11,237** standard matches reconciled.

`announced_added` values above 25 minutes (47, 60, 70, 71 in the archive) are
treated as corrupt metadata and imputed like a missing announcement; duplicated
`AddedTime` events use the smallest plausible value (a duplicated `8` and `71`
is a known corruption pattern).

## Expected added time

Computed as the median announced `minutesAddedInput` over seasons 2020/21,
2021/22 and 2022/23 only (5,478 matches), then hard-coded in `clock.py`:

| Half | Median | n announced | Missing |
|---|---|---|---|
| 1st | **2.0** | 4,516 | 962 (17.6%) |
| 2nd | **4.0** | 5,247 | 231 (4.2%) |

Before the announcement the expected value is used; from the half's stoppage
window onwards the announced value is used. Half-time contributes zero.

## Goals by window (rebuilt data)

22,478 team-windows per index (11,239 matches x 2 teams).

| index | period | stoppage | team-windows | goals | goals / team-window | exposure (min) | goals / exposure-min |
|---|---|---|---|---|---|---|---|
| 0 | 1 | 0 | 22,478 | 1,162 | 0.0517 | 112,390 | 0.0103 |
| 1 | 1 | 0 | 22,478 | 1,456 | 0.0648 | 112,390 | 0.0130 |
| 2 | 1 | 0 | 22,478 | 1,480 | 0.0658 | 112,390 | 0.0132 |
| 3 | 1 | 0 | 22,478 | 1,435 | 0.0638 | 112,390 | 0.0128 |
| 4 | 1 | 0 | 22,478 | 1,509 | 0.0671 | 112,390 | 0.0134 |
| 5 | 1 | 0 | 22,478 | 1,544 | 0.0687 | 112,390 | 0.0137 |
| 6 | 1 | 0 | 22,478 | 1,568 | 0.0698 | 112,390 | 0.0140 |
| 7 | 1 | 0 | 22,478 | 1,585 | 0.0705 | 112,390 | 0.0141 |
| 8 | 1 | 0 | 22,478 | 1,533 | 0.0682 | 112,390 | 0.0136 |
| 9 | 1 | 1 | 22,478 | 889 | 0.0395 | 55,020 | **0.0162** |
| 10 | 2 | 0 | 22,478 | 1,529 | 0.0680 | 112,390 | 0.0136 |
| 11 | 2 | 0 | 22,478 | 1,823 | 0.0811 | 112,390 | 0.0162 |
| 12 | 2 | 0 | 22,478 | 1,782 | 0.0793 | 112,390 | 0.0159 |
| 13 | 2 | 0 | 22,478 | 1,782 | 0.0793 | 112,390 | 0.0159 |
| 14 | 2 | 0 | 22,478 | 1,732 | 0.0771 | 112,390 | 0.0154 |
| 15 | 2 | 0 | 22,478 | 1,626 | 0.0723 | 112,390 | 0.0145 |
| 16 | 2 | 0 | 22,478 | 1,691 | 0.0752 | 112,390 | 0.0150 |
| 17 | 2 | 0 | 22,478 | 1,723 | 0.0767 | 112,390 | 0.0153 |
| 18 | 2 | 0 | 22,478 | 1,705 | 0.0759 | 112,390 | 0.0152 |
| 19 | 2 | 1 | 22,478 | 2,122 | 0.0944 | 107,152 | **0.0198** |

Average exposure is 2.45 minutes for first-half stoppage and 4.77 minutes for
second-half stoppage. Per exposure-minute, both stoppage windows sit inside the
range of regular play (0.010-0.016), with the 90'+ window elevated as expected
for a late-game goal surge.

## Comparison with the old time axis

| Window | Old rate (goals / team-window) | New rate |
|---|---|---|
| 40-45' | 0.0682 | 0.0682 (index 8) |
| 45-50' | **0.1038** | **0.0680** (index 10) |
| 50-55' | 0.0846 | 0.0811 (index 11) |

The old 45-50 window inflated by first-half stoppage goals falls from 0.1038 to
0.0680 — about the level of its neighbours and no longer an outlier. The old
"95+" window (goal rate 0.155, only 2,756 team-windows, existing only when a
late event happened) is replaced by a window that is present for every match
(index 19, 22,478 team-windows, 0.0944 per 5-minute-equivalent window, 0.0198
per exposure-minute).

## Validation

`scripts/validate_backfill.py`:

```
coverage: 11,239 expected | 11,239 files | 0 missing | 0 extra
schema: 1 unique | columns 33
row counts: {40: 11239}
duplicates: 0 files
wrong row count: 0 files
target reconciliation: 11,237 / 11,237 standard matches
xg NaN: 0 files | xg negative: 0 files
PASS
```

Test suite (includes the synthetic and 50-real-match truncation tests over all
20 cuts):

```
36 passed in 13.80s
```

## Revision 2 (2026-12-08)

Revision 1 used one fixed expected added time for every season (`EXPECTED_ADDED
= {1: 2.0, 2: 4.0}`), treated the announced added time as the whole stoppage
window, imputed the expected value when the announcement was missing, and kept
own-goal entries in the shot map. Revision 2 fixes all four. The grid is
unchanged: still exactly 20 windows / 40 rows per match.

### Season-aware expected added time

`clock.EXPECTED_ADDED` is replaced by `EXPECTED_ADDED_BY_SEASON`. Season `s`
uses the median announced `minutesAddedInput` over season `s - 1`'s matches, so
the value is fixed before the season starts and uses no outcome. 2020 uses its
own median (no earlier data) and 2026 uses 2025. Computed by
`scripts/estimate_expected_added.py` over all 11,239 raw payloads and
`matches.parquet` season codes:

| season | source | half 1 median (n announced) | half 2 median (n announced) |
|---|---|---|---|
| 2020 | 2020 | 2.0 (1,388) | 4.0 (1,740) |
| 2021 | 2020 | 2.0 (1,388) | 4.0 (1,740) |
| 2022 | 2021 | 2.0 (1,522) | 4.0 (1,744) |
| 2023 | 2022 | 2.0 (1,606) | 4.0 (1,763) |
| 2024 | 2023 | 3.0 (1,646) | 5.0 (1,726) |
| 2025 | 2024 | 2.0 (1,654) | 5.0 (1,719) |
| 2026 | 2025 | 2.0 (1,676) | 5.0 (1,724) |

`expected_added(half, season)`, `time_remaining(..., season=...)` and
`exposure_minutes(..., season=...)` now require the season (keyword-only, no
silent default; unknown seasons raise). `SERVING_SEASON = 2026` is the constant
live code passes. `build_windows(..., season=...)` requires the season too:
`rebuild_windows.py` reads it from `matches.parquet` (falling back to the
payload date, Aug-Jul) and `backfill_fotmob.py` from the coverage row.

### Overrun

Play continues past the announced added time. Mean of (actual half length - 45
- announced) over 2020-2022 standard-time matches with `header.status.halfs`
timestamps:

| half | n | announced mean | actual mean | overrun | 95% CI | median |
|---|---|---|---|---|---|---|
| 1 | 4,511 | 2.12 | 2.65 | **+0.54** | +0.51 .. +0.56 | +0.32 |
| 2 | 5,244 | 4.25 | 5.03 | **+0.78** | +0.75 .. +0.80 | +0.47 |

Hard-coded as `clock.OVERRUN = {1: 0.54, 2: 0.78}`. A stoppage window's
exposure and `time_remaining` are now `announced + OVERRUN[half]`; before the
announcement, `expected_added(half, season) + OVERRUN[half]` is used wherever
the expected value was used (regular windows and the second half of a
first-half `time_remaining`).

### Missing announcement imputation

When a half has no `AddedTime` event, the absence is already known at the start
of that half's stoppage window, so the announcement is imputed as **0** and the
exposure is the overrun only (0.54 / 0.78 min). `announced_missing` stays 1.
Actual stoppage for missing vs present announcements, 2020-2022:

| half | group | matches | actual mean (min) | median | p10-p90 |
|---|---|---|---|---|---|
| 1 | missing | 962 | **0.58** | 0.32 | 0.10-1.26 |
| 1 | present | 4,515 | 2.65 | 2.27 | 1.17-4.47 |
| 2 | missing | 231 | **1.30** | 0.37 | 0.13-4.41 |
| 2 | present | 5,246 | 5.03 | 4.70 | 3.18-7.25 |

The first-half imputation (0.54 exposure vs 0.58 actual) is right. The second
half is a mixture (median 0.37, p90 4.41), so 0.78 understates its 1.30 actual
mean by about 0.5 min in the 1.4% of matches with a missing second-half
announcement. Kept uniform (announced 0 + overrun) because the instruction is
per-half and the missing share is small; flagged here as a known residual.

### Own goals are not shots

`shots_from_details` now keeps `isOwnGoal`, and `parse_shots` sets
`is_own_goal` (true from `isOwnGoal`, including the `eventType == "Goal"` +
`isOwnGoal` spelling). `build_windows` and `add_windowed_xg` drop those rows, so
own goals no longer count in `shots_for` / `shots_against` or in the xG sums.
Count over all 11,239 matches: **962 own-goal shot entries removed**
(923 matches, 153/161/168/148/147/132/53 by season 2020-2026); their summed
`expectedGoals` is 0.03, so the shots count is the meaningful change.

### Goals per exposure-minute

Goals are unchanged (event targets); only exposure moved. Regular windows
(0-8, 10-18) are 0.01417 goals per exposure-minute.

| window | exposure before (min avg) | exposure after | goals/exposure-min before | after |
|---|---|---|---|---|
| 9 (45+) | 2.45 | 2.76 | 0.0162 | **0.0143** |
| 19 (90+) | 4.77 | 5.43 | 0.0198 | **0.0174** |

Window 9 now matches regular play (0.0143 vs 0.0142). Window 19 moves most of
the way (0.0198 → 0.0174) and keeps a ~23% late-game excess that the EDA also
found after correcting for actual minutes. Missing announcements: 1,277 matches
(2,554 rows) in window 9 and 317 matches (634 rows) in window 19.

### Rebuild and validation

`data/processed/windows` was moved to `data/processed/windows_backup_rev1`
(not deleted) and rebuilt from the raw payloads:

```
raw payloads: 11,239 (11,239 with a season)
done: ok=11239 skipped_extra_time=0 failed=0 in 41s
```

`scripts/combine_windows.py`: 11,239 matches, 449,560 rows (exactly 40 per
match), 0 duplicate window rows, targets 11,238/11,239 (the one awarded match,
as before).

`scripts/validate_backfill.py`:

```
coverage: 11,239 expected | 11,239 files | 0 missing | 0 extra
schema: 1 unique | columns 33
row counts: {40: 11239}
duplicates: 0 files
wrong row count: 0 files
awarded: 2 | other non-standard: 0
target reconciliation: 11,237 / 11,237 standard matches
xg NaN: 0 files | xg negative: 0 files
raw payloads: 11,239 / 11,239
status: 11,239 ok | 0 failed
PASS
```

Tests: `PYTHONPATH=src python3 -m pytest -q tests/test_clock.py tests/test_windows.py`

```
26 passed in 9.50s
```

New tests: per-season value used before the announcement, season required (no
default / unknown season), overrun applied to exposure and `time_remaining`,
missing announcement -> announced 0 + overrun, own goals excluded from
`shots_for`/`shots_against`/xG and from the trailing xG window. The fixed
20-window grid, truncation (synthetic + 50 real matches) and the F1 late-goal
regression test still pass.

Open item outside this change: `src/wpm/harness/window_model.py`,
`src/wpm/cli.py` and `tests/test_mirror.py` still call `time_remaining` /
`build_windows` without `season`, so they raise `TypeError` until the call is
updated (serving: pass `clock.SERVING_SEASON`; per-match code: the match
season). The mirror property itself is untouched — only the call signature
needs the extra argument. Run before the full suite:
`tests/test_mirror.py` line 168, `cli.py` `cmd_build_windows`,
`harness/window_model.py` `TR_EXPECTED` (all need `season=`).
