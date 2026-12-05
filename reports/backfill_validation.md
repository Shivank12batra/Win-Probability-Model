# Backfill validation

**Date:** 2026-12-04
**Scope:** FotMob, top five leagues, 2020/21 – 2026/27.
**Command:** `PYTHONPATH=src python3 scripts/validate_backfill.py`

## Result

**PASS** on structure. 11,239 matches downloaded, **11,235 usable** after four
exclusions.

## Coverage

| Check | Result |
|---|---|
| Matches with a FotMob ID | 11,239 |
| Window files | 11,239 |
| Missing files | 0 |
| Extra files | 0 |
| Schema | 29 columns, one schema |
| Duplicate `(match, window, team)` | 0 |
| Raw payloads | 11,239 |
| Goal reconciliation | 11,237 / 11,237 standard matches |
| Status failures | 0 |

## By league

| League | Matches | Share | Windows | Avg rows | Median xG | Median shots |
|---|---|---|---|---|---|---|
| La Liga | 2,397 | 21.3% | 91,932 | 38.35 | 2.33 | 22 |
| Premier League | 2,390 | 21.3% | 91,652 | 38.35 | 2.57 | 24 |
| Serie A | 2,387 | 21.2% | 91,186 | 38.20 | 2.42 | 24 |
| Ligue 1 | 2,147 | 19.1% | 82,018 | 38.20 | 2.54 | 23 |
| Bundesliga | 1,918 | 17.1% | 73,294 | 38.21 | 2.75 | 25 |
| **Total** | **11,239** | **100%** | **430,082** | **38.27** | **2.52** | **24** |

The distribution is structural, not sampling bias. The Bundesliga has 18 teams
(306 matches per season), and Ligue 1 dropped to 18 teams in 2023/24. The other
three leagues have 20 teams (380 matches per season).

## By season

| Season | Matches | Windows | Avg rows |
|---|---|---|---|
| 2020/21 | 1,826 | 69,566 | 38.10 |
| 2021/22 | 1,826 | 69,708 | 38.18 |
| 2022/23 | 1,826 | 69,824 | 38.24 |
| 2023/24 | 1,752 | 67,242 | 38.38 |
| 2024/25 | 1,752 | 67,154 | 38.33 |
| 2025/26 | 1,750 | 67,190 | 38.39 |
| 2026/27 (partial) | 507 | 19,398 | 38.26 |

## Row counts

| Rows per match | Matches | Horizon |
|---|---|---|
| 38 | 9,861 | 95 minutes |
| 40 | 1,261 | 100 minutes |
| 42 | 112 | 105 minutes |
| 44 | 5 | 110 minutes |

## Data quality

- No NaN in `score_diff`, `shots_for`, `xg_for`, `minutes_remaining`.
- 283,245 shots; **888 missing xG (0.31%)**, treated as zero.
- Median xG per match **2.52** (p10 1.40, p90 4.05).
- Median shots per match **24** (p10 17, p90 31).
- The very low xG matches were checked individually: 6–11 shots with xG values,
  so they are real low-chance games, not missing data.

## Exclusions

| Match | League | Season | Reason |
|---|---|---|---|
| 3361745 | Ligue 1 | 2020/21 | No shot map (0 shots, 0–0) |
| 4356379 | Ligue 1 | 2023/24 | No shot map (0 shots, 1–1) |
| 3428775 | Serie A | 2020/21 | Awarded win (0–0 on pitch, 3–0 awarded) |
| 4534664 | Bundesliga | 2024/25 | Awarded win (1–1 on pitch, 0–2 awarded) |

**Usable: 11,235 matches.**

## Reproduce

```bash
PYTHONPATH=src python3 scripts/validate_backfill.py
PYTHONPATH=src python3 scripts/rebuild_windows.py   # from saved raw, no network
```
