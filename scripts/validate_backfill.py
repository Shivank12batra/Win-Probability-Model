#!/usr/bin/env python3
"""Validate the FotMob backfill end to end.

Checks:
  1. every coverage match has a window file
  2. every file has the expected schema
  3. row counts are in the expected range
  4. no duplicate (match, window, team)
  5. target goals reconcile with the final score in the raw payload
  6. xG is finite and non-negative
  7. every match has a raw payload
  8. no failed rows in backfill_status.csv

Exit code 1 if any check fails.
"""

from __future__ import annotations

import gzip
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COVERAGE = ROOT / "data" / "processed" / "reep" / "coverage_matches.csv"
WINDOWS = ROOT / "data" / "processed" / "windows"
RAW = ROOT / "data" / "raw" / "fotmob"
STATUS = ROOT / "data" / "processed" / "backfill_status.csv"

REQUIRED = {
    "match_id",
    "league",
    "window_index",
    "window_start",
    "window_end",
    "team",
    "opponent",
    "is_home",
    "minute",
    "period",
    "in_stoppage",
    "announced_added",
    "announced_missing",
    "exposure_minutes",
    "minutes_remaining",
    "score_diff",
    "total_goals",
    "goals_for",
    "goals_against",
    "half_time_score_diff",
    "time_since_last_goal",
    "red_diff",
    "red_minutes_elapsed",
    "yellow_diff",
    "subs_made_diff",
    "xg_for",
    "xg_against",
    "xg_diff",
    "xg_overperformance",
    "shots_for",
    "shots_against",
    "target_goals",
    "xg_window",
}

EXPECTED_ROWS = 40  # 20 fixed windows x 2 teams


def main() -> int:
    coverage = pd.read_csv(COVERAGE)
    coverage = coverage[coverage["fotmob_id"].notna()].copy()
    coverage["fotmob_id"] = coverage["fotmob_id"].astype("int64")
    expected = set(coverage["fotmob_id"])
    files = {int(path.stem): path for path in WINDOWS.glob("*.csv")}

    missing = sorted(expected - set(files))
    extra = sorted(set(files) - expected)
    print(
        f"coverage: {len(expected):,} expected | {len(files):,} files | "
        f"{len(missing):,} missing | {len(extra):,} extra"
    )

    schemas: Counter = Counter()
    row_counts: Counter = Counter()
    duplicates: list[int] = []
    bad_row_counts: list[tuple] = []
    target_mismatch: list[tuple] = []
    raw_missing: list[int] = []
    xg_nan = 0
    xg_negative = 0
    reconciled = 0
    awarded = 0
    non_standard = 0
    checked = 0

    for mid, path in sorted(files.items()):
        frame = pd.read_csv(path)
        schemas[tuple(frame.columns)] += 1
        row_counts[len(frame)] += 1
        checked += 1

        if frame.duplicated(subset=["match_id", "window_index", "team"]).any():
            duplicates.append(mid)

        if len(frame) != EXPECTED_ROWS:
            bad_row_counts.append((mid, len(frame)))

        if frame[["xg_for", "xg_against"]].isna().any().any():
            xg_nan += 1
        if (frame[["xg_for", "xg_against"]] < 0).any().any():
            xg_negative += 1

        raw_path = RAW / str(mid) / "details.json.gz"
        if not raw_path.exists():
            raw_missing.append(mid)
            continue

        with gzip.open(raw_path, "rt", encoding="utf-8") as handle:
            details = json.load(handle)

        raw_status = details.get("header", {}).get("status", {}) or {}
        reason = (raw_status.get("reason", {}) or {}).get("short")
        if reason == "AW":
            awarded += 1
            continue
        if reason and reason != "FT":
            non_standard += 1
            continue

        teams = details.get("header", {}).get("teams", [])
        if len(teams) != 2:
            target_mismatch.append((mid, "team count", len(teams)))
            continue

        home_goals = int(teams[0].get("score") or 0)
        away_goals = int(teams[1].get("score") or 0)
        sums = frame.groupby("is_home")["target_goals"].sum()
        got_home = int(sums.get(True, 0))
        got_away = int(sums.get(False, 0))
        if got_home == home_goals and got_away == away_goals:
            reconciled += 1
        else:
            target_mismatch.append((mid, got_home, home_goals, got_away, away_goals))

        if checked % 2000 == 0:
            print(f"  checked {checked:,}")

    status = pd.read_csv(STATUS) if STATUS.exists() else pd.DataFrame()
    if not status.empty and "status" in status.columns:
        failed = status[status["status"] == "failed"]
        ok_rows = int((status["status"] == "ok").sum())
    else:
        failed = pd.DataFrame()
        ok_rows = 0

    schema_count = len(schemas)
    only_schema = next(iter(schemas)) if schema_count == 1 else ()
    print(f"schema: {schema_count} unique | columns {len(only_schema)}")
    print(f"row counts: {dict(sorted(row_counts.items()))}")
    print(f"duplicates: {len(duplicates):,} files")
    print(f"wrong row count: {len(bad_row_counts):,} files")
    print(f"awarded: {awarded:,} | other non-standard: {non_standard:,}")
    print(
        f"target reconciliation: {reconciled:,} / "
        f"{len(files) - awarded - non_standard:,} standard matches"
    )
    print(f"xg NaN: {xg_nan:,} files | xg negative: {xg_negative:,} files")
    print(f"raw payloads: {len(files) - len(raw_missing):,} / {len(files):,}")
    print(f"status: {ok_rows:,} ok | {len(failed):,} failed")

    ok = (
        not missing
        and not extra
        and schema_count == 1
        and set(only_schema) == REQUIRED
        and not duplicates
        and not bad_row_counts
        and not target_mismatch
        and xg_nan == 0
        and xg_negative == 0
        and not raw_missing
        and len(failed) == 0
    )
    print("PASS" if ok else "FAIL")
    if not ok:
        for label, values in [
            ("missing", missing[:5]),
            ("extra", extra[:5]),
            ("duplicates", duplicates[:5]),
            ("bad_row_counts", bad_row_counts[:5]),
            ("target_mismatch", target_mismatch[:5]),
            ("raw_missing", raw_missing[:5]),
        ]:
            if values:
                print(f"  {label}: {values}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
