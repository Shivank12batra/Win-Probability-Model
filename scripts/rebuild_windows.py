#!/usr/bin/env python3
"""Rebuild every window CSV from the saved raw FotMob payloads.

No network calls. Use this after a change to the feature builder or the
final-whistle logic; the raw ``details.json.gz`` files are the source of truth.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

from wpm.features.windows import add_windowed_xg, build_windows, final_whistle
from wpm.ingest.fotmob import FotMob

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "fotmob"
WINDOWS = ROOT / "data" / "processed" / "windows"


def main() -> int:
    client = FotMob()
    raw_files = sorted(RAW.glob("*/details.json.gz"))
    print(f"raw payloads: {len(raw_files):,}")

    ok = failed = 0
    for index, raw_path in enumerate(raw_files, start=1):
        match_id = int(raw_path.parent.name)
        try:
            with gzip.open(raw_path, "rt", encoding="utf-8") as handle:
                details = json.load(handle)

            meta = client.meta_from_details(details)
            shots = client.shots_from_details(details)
            events = client.events_from_details(details)
            if events.empty:
                raise RuntimeError("no events")

            windows = build_windows(
                home=meta["home"],
                away=meta["away"],
                home_id=meta["home_id"],
                away_id=meta["away_id"],
                events=events,
                shots=shots,
                window=5,
                end_minute=final_whistle(events),
                league=meta["league"],
                match_id=match_id,
            )
            if windows.empty:
                raise RuntimeError("no windows")
            windows = add_windowed_xg(
                windows, shots, meta["home_id"], meta["away_id"], window=10
            )
            windows.to_csv(WINDOWS / f"{match_id}.csv", index=False)
            ok += 1
        except Exception as exc:  # pragma: no cover - data dependent
            failed += 1
            print(f"FAIL {match_id}: {exc}", flush=True)

        if index % 1000 == 0:
            print(f"[{index}/{len(raw_files)}] ok={ok} failed={failed}", flush=True)

    print(f"done: ok={ok} failed={failed}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
