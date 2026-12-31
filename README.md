# Win Probability Model

Live, in-play win/draw/loss probabilities for the top five European football
leagues — built to be **calibrated**, not just plausible.

The model predicts each team's goal-scoring intensity for the rest of the match
and converts it into outcome probabilities. It is a rebuild of the ASA-inspired
approach in [this article](https://sharmaabhishekk.github.io/projects/win-probability-implementation),
with three structural changes:

1. **Fixed forward windows + Poisson likelihood** instead of regression on a
   shrinking ratio target.
2. **~11k matches** of shot-level xG from 2020/21 onward, not one season.
3. **Walk-forward evaluation** with RPS and ECE by match phase, not visual
   inspection.

## Status

Rebuilding after an audit. Everything trained before 2026-12-08 used a leaky
time axis and has been discarded. The data is fixed
([`reports/time_axis_fix.md`](reports/time_axis_fix.md)); the ordered plan is
[`docs/RESET_PLAN.md`](docs/RESET_PLAN.md). Feature availability on FotMob live
is in [`docs/FEATURE_AVAILABILITY.md`](docs/FEATURE_AVAILABILITY.md).

## Quickstart

```bash
python3 -m pip install -e .          # or: make install
export PYTHONPATH=src

# Results + odds + running Elo + market prior, 2000-2026 (46k matches)
python3 -m wpm.cli fd-build --start 2000 --end 2026

# Inspect one match: shots, events, live xG
python3 -m wpm.cli fotmob-match --id 4506349

# Build the 5-minute training windows for that match
python3 -m wpm.cli build-windows --id 4506349

# What is live right now
python3 -m wpm.cli fotmob-live
```

## Layout

```
src/wpm/
  config.py            leagues, paths, tuning constants
  ingest/              fotmob, football_data, http
  ratings/elo.py       match-level Elo with pre-match ratings
  features/clock.py    the fixed 20-window grid and time remaining
  features/windows.py  window-level training rows
  features/market.py   de-vigged closing odds (benchmark only, never a feature)
  eval/metrics.py      RPS, Brier, log loss, ECE
  cli.py               command line entry point
scripts/               backfill, rebuild, validation and dataset builders
data/                  gitignored; raw + processed data
```

## Data sources

FotMob (events, shot maps, xG, announced added time; also the live source),
football-data.co.uk (results, closing odds, Elo), REEP (cross-provider match
IDs), WhoScored (event data, not yet in a model).

Unofficial feeds are used for a personal/portfolio project with caching and
attribution. Raw provider data is not redistributed.
