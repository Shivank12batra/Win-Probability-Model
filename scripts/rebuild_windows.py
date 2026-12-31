#!/usr/bin/env python3
"""Rebuild every window CSV from the saved raw FotMob payloads.

No network calls. Use this after a change to the feature builder or the clock;
the raw ``details.json.gz`` files are the source of truth. The window grid is
fixed at 20 windows (40 rows) per match, so a rebuild is not affected by late
goals.

Matches whose payload contains extra-time periods are skipped and counted: the
model only covers 90-minute league matches.

Usage:
  PYTHONPATH=src python3 scripts/rebuild_windows.py
  PYTHONPATH=src python3 scripts/rebuild_windows.py --workers 8
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from wpm.features.clock import has_extra_time
from wpm.features.windows import add_windowed_xg, build_windows
from wpm.ingest.fotmob import FotMob

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "fotmob"
WINDOWS = ROOT / "data" / "processed" / "windows"
MATCHES = ROOT / "data" / "processed" / "matches.parquet"


def load_seasons() -> dict:
    """``match_id -> season`` for every built match (empty if not built yet)."""
    if not MATCHES.exists():
        return {}
    frame = pd.read_parquet(MATCHES)[["match_id", "season"]]
    return {
        int(match_id): int(season)
        for match_id, season in zip(frame["match_id"], frame["season"])
    }


def season_from_date(value) -> int:
    """Season start year implied by a date (August-July)."""
    moment = pd.to_datetime(value, errors="coerce")
    if pd.isna(moment):
        return 2020
    return int(moment.year if moment.month >= 8 else moment.year - 1)


def season_from_details(details: dict) -> int:
    """Season implied by the payload's kick-off time."""
    status = (details.get("header", {}) or {}).get("status", {}) or {}
    return season_from_date(status.get("utcTime"))


def rebuild_one(job: tuple) -> tuple:
    """Rebuild one match. ``job`` is ``(raw_path, season_or_None)``."""
    raw_path, season = job
    match_id = int(Path(raw_path).parent.name)
    try:
        with gzip.open(raw_path, "rt", encoding="utf-8") as handle:
            details = json.load(handle)

        client = FotMob()
        shots = client.shots_from_details(details)
        events = client.events_from_details(details)
        if has_extra_time(events, shots):
            (WINDOWS / f"{match_id}.csv").unlink(missing_ok=True)
            return match_id, "extra_time", ""

        meta = client.meta_from_details(details)
        if not meta["home_id"] or not meta["away_id"]:
            return match_id, "failed", "missing team ids"

        if season is None:
            season = season_from_details(details)
        announced = client.announced_added(events)
        windows = build_windows(
            home=meta["home"],
            away=meta["away"],
            home_id=meta["home_id"],
            away_id=meta["away_id"],
            events=events,
            shots=shots,
            window=5,
            league=meta["league"],
            match_id=match_id,
            announced_added=announced,
            season=int(season),
        )
        windows = add_windowed_xg(
            windows, shots, meta["home_id"], meta["away_id"], window=10
        )
        windows.to_csv(WINDOWS / f"{match_id}.csv", index=False)
        return match_id, "ok", ""
    except Exception as exc:  # pragma: no cover - data dependent
        return match_id, "failed", str(exc)[:300]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    WINDOWS.mkdir(parents=True, exist_ok=True)
    seasons = load_seasons()
    raw_files = sorted(str(path) for path in RAW.glob("*/details.json.gz"))
    jobs = [
        (path, seasons.get(int(Path(path).parent.name))) for path in raw_files
    ]
    print(
        f"raw payloads: {len(raw_files):,} "
        f"({sum(1 for _, s in jobs if s is not None):,} with a season)",
        flush=True,
    )

    started = time.time()
    counts = {"ok": 0, "failed": 0, "extra_time": 0}
    failures = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, (match_id, status, detail) in enumerate(
            pool.map(rebuild_one, jobs, chunksize=50), start=1
        ):
            counts[status] = counts.get(status, 0) + 1
            if status == "failed":
                failures.append((match_id, detail))
                print(f"FAIL {match_id}: {detail}", flush=True)
            if index % 1000 == 0:
                elapsed = time.time() - started
                print(
                    f"[{index}/{len(raw_files)}] ok={counts['ok']} "
                    f"extra_time={counts['extra_time']} failed={counts['failed']} "
                    f"({elapsed:.0f}s)",
                    flush=True,
                )

    print(
        f"done: ok={counts['ok']} skipped_extra_time={counts['extra_time']} "
        f"failed={counts['failed']} in {time.time() - started:.0f}s"
    )
    return 0 if counts["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
