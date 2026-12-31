#!/usr/bin/env python3
"""Estimate the expected / overrun stoppage time per half and season.

The live model needs a stoppage-time expectation before FotMob announces it.
Three quantities are estimated here and hard-coded in ``wpm.features.clock``:

1. **Per-season expected announced added time.** For season ``s`` the value is
   the median announced ``minutesAddedInput`` over season ``s - 1``'s matches,
   so it is fixed before the season starts and no outcome (goal, card) is used.
   Seasons 2020 and 2026 use their own and 2025's medians respectively, because
   no earlier/later data exists.
2. **Overrun** (``OVERRUN``): actual half length minus 45 minus the announced
   added time, averaged over 2020-2022 matches, per half. Actual half lengths
   come from ``header.status.halfs`` timestamps
   (``firstHalfStarted``/``firstHalfEnded``, ``secondHalfStarted``/
   ``secondHalfEnded``).
3. **Missing-announcement imputation check**: actual stoppage time when the
   half's ``AddedTime`` event is missing vs present (2020-2022), per half.

Usage:
  PYTHONPATH=src python3 scripts/estimate_expected_added.py
  PYTHONPATH=src python3 scripts/estimate_expected_added.py --workers 8
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "fotmob"
MATCHES = ROOT / "data" / "processed" / "matches.parquet"

# Overrun is estimated on the seasons the model was originally calibrated on.
OVERRUN_SEASONS = (2020, 2021, 2022)
# Missing-announcement check: same seasons as reports/eda.md section 2.
MISSING_SEASONS = (2020, 2021, 2022)
# Announced values above this are corrupt metadata; mirrors clock.MAX_PLAUSIBLE_ADDED.
MAX_PLAUSIBLE_ADDED = 25.0
# A half outside these bounds is a timestamp defect, not a football half.
MIN_HALF_MINUTES = 30.0
MAX_HALF_MINUTES = 75.0

HALF_KEYS = {
    1: ("firstHalfStarted", "firstHalfEnded"),
    2: ("secondHalfStarted", "secondHalfEnded"),
}


def _timestamp(value):
    """Parse a FotMob ``DD.MM.YYYY HH:MM:SS`` local timestamp, or ``None``."""
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return dt.datetime.strptime(text, "%d.%m.%Y %H:%M:%S")
    except ValueError:
        return None


def half_minutes(status):
    """Actual length of each half in minutes from the status timestamps."""
    halfs = (status or {}).get("halfs") or {}
    out = {1: None, 2: None}
    for half, (start_key, end_key) in HALF_KEYS.items():
        start = _timestamp(halfs.get(start_key))
        end = _timestamp(halfs.get(end_key))
        if start is None or end is None:
            continue
        minutes = (end - start).total_seconds() / 60.0
        if MIN_HALF_MINUTES <= minutes <= MAX_HALF_MINUTES:
            out[half] = minutes
    return out


def parse_payload(raw_path: str):
    """Return one row of announced/actual stoppage information for a payload."""
    path = Path(raw_path)
    match_id = int(path.parent.name)
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        details = json.load(handle)
    events = (
        (details.get("content", {}) or {}).get("matchFacts", {}).get("events", {}) or {}
    ).get("events", []) or []
    status = (details.get("header", {}) or {}).get("status", {}) or {}

    added = {1: None, 2: None}
    extra_time = False
    for event in events:
        kind = event.get("type")
        minute = event.get("time")
        if kind == "AddedTime":
            value = event.get("minutesAddedInput")
            try:
                value = float(value)
            except (TypeError, ValueError):
                value = None
            if value is not None and 0 < value <= MAX_PLAUSIBLE_ADDED:
                half = None
                if minute is not None and float(minute) == 45:
                    half = 1
                elif minute is not None and float(minute) == 90:
                    half = 2
                if half is not None:
                    if added[half] is None or value < added[half]:
                        added[half] = value
        if minute is not None and float(minute) > 90:
            extra_time = True
        label = str(event.get("halfStrShort") or "").upper()
        if label.startswith("ET"):
            extra_time = True

    minutes = half_minutes(status)
    reason = ((status.get("reason") or {}).get("short") or "").strip()
    actual = {
        half: (None if minutes[half] is None else minutes[half] - 45.0)
        for half in (1, 2)
    }
    return {
        "match_id": match_id,
        "added_1": added[1],
        "added_2": added[2],
        "actual_1": actual[1],
        "actual_2": actual[2],
        "extra_time": extra_time,
        "reason": reason,
        "started": bool(status.get("started")),
        "finished": bool(status.get("finished")),
    }


def season_from_date(value) -> int | None:
    """Season start year implied by a date (August-July)."""
    moment = pd.to_datetime(value, errors="coerce")
    if pd.isna(moment):
        return None
    return int(moment.year if moment.month >= 8 else moment.year - 1)


def season_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Median announced added time per season and half."""
    rows = []
    for season, group in frame.groupby("season"):
        row = {"season": int(season), "matches": len(group)}
        for half in (1, 2):
            values = pd.to_numeric(group[f"added_{half}"], errors="coerce").dropna()
            row[f"median_{half}"] = float(values.median()) if len(values) else np.nan
            row[f"n_{half}"] = int(len(values))
            row[f"missing_{half}"] = int(group[f"added_{half}"].isna().sum())
        rows.append(row)
    return pd.DataFrame(rows).sort_values("season").reset_index(drop=True)


def applied_table(table: pd.DataFrame) -> pd.DataFrame:
    """The value each season uses: season ``s`` uses season ``s - 1``."""
    medians = table.set_index("season")
    seasons = sorted(medians.index)
    rows = []
    for season in seasons:
        source = season - 1 if season > min(seasons) else season
        if source not in medians.index:
            source = season
        rows.append(
            {
                "season": season,
                "source": source,
                "half_1": float(medians.loc[source, "median_1"]),
                "half_2": float(medians.loc[source, "median_2"]),
                "n_1": int(medians.loc[source, "n_1"]),
                "n_2": int(medians.loc[source, "n_2"]),
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    matches = pd.read_parquet(MATCHES)[["match_id", "season", "date"]]
    matches["match_id"] = matches["match_id"].astype("int64")
    paths = [
        str(RAW / str(int(match_id)) / "details.json.gz")
        for match_id in matches["match_id"]
        if (RAW / str(int(match_id)) / "details.json.gz").exists()
    ]
    print(f"matches: {len(matches):,} | raw payloads: {len(paths):,}")

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(parse_payload, paths, chunksize=100))

    frame = pd.DataFrame(results)
    frame = frame.merge(matches, on="match_id", how="left")
    # A payload without a season in matches.parquet falls back to its date.
    fallback = frame["date"].map(season_from_date)
    frame["season"] = frame["season"].fillna(fallback).astype("Int64")
    frame = frame[~frame["extra_time"]].copy()

    print(f"extra-time payloads skipped: {int(pd.Series([r['extra_time'] for r in results]).sum())}")
    print(f"usable payloads: {len(frame):,}")

    table = season_table(frame)
    applied = applied_table(table)

    print("\nMedian announced added time per season (min):")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print("\nValue applied to each season (season s uses s-1, 2020 uses 2020):")
    print(applied.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    early = frame[frame["season"].isin(OVERRUN_SEASONS)].copy()
    standard = early[early["reason"].isin(["", "FT"])]
    print(
        f"\nOverrun sample: seasons {OVERRUN_SEASONS}, "
        f"{len(standard):,}/{len(early):,} standard-time payloads"
    )
    for half in (1, 2):
        known = standard[
            standard[f"added_{half}"].notna() & standard[f"actual_{half}"].notna()
        ]
        overrun = (
            pd.to_numeric(known[f"actual_{half}"], errors="coerce")
            - pd.to_numeric(known[f"added_{half}"], errors="coerce")
        )
        mean = overrun.mean()
        se = overrun.std(ddof=1) / np.sqrt(len(overrun))
        print(
            f"half {half}: n={len(overrun):,} | announced mean "
            f"{known[f'added_{half}'].mean():.2f} | actual mean "
            f"{known[f'actual_{half}'].mean():.2f} | overrun mean {mean:+.2f} "
            f"(95% {mean - 1.96 * se:+.2f} .. {mean + 1.96 * se:+.2f}) | "
            f"median {overrun.median():+.2f}"
        )

    print(
        f"\nMissing vs present announcements, seasons {MISSING_SEASONS} "
        "(actual stoppage = half length - 45):"
    )
    missing_frame = early[early["reason"].isin(["", "FT"])]
    for half in (1, 2):
        for label, subset in (
            ("missing", missing_frame[missing_frame[f"added_{half}"].isna()]),
            ("present", missing_frame[missing_frame[f"added_{half}"].notna()]),
        ):
            values = pd.to_numeric(subset[f"actual_{half}"], errors="coerce").dropna()
            if not len(values):
                continue
            print(
                f"half {half} {label:7s}: matches {len(subset):,} | with timestamps "
                f"{len(values):,} | actual mean {values.mean():.2f} | "
                f"median {values.median():.2f} | p10 {values.quantile(0.10):.2f} | "
                f"p90 {values.quantile(0.90):.2f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
