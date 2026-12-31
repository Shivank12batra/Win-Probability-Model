#!/usr/bin/env python3
"""Rebuild config/live/elo_end_2025.json from football-data.co.uk (E0, 2000/01 on).

    PYTHONPATH=src python3 scripts/build_live_ratings.py

Expects data/raw/football_data/E0_<year>.csv for 2000..2025.
"""
import csv
from datetime import datetime
from pathlib import Path

from wpm.live.ratings import BASE_FILE, Elo, Result

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "football_data"


def day(text: str) -> str:
    return datetime.strptime(text, "%d/%m/%Y" if len(text) == 10 else "%d/%m/%y").date().isoformat()


def season(year: int):
    with open(RAW / f"E0_{year}.csv", encoding="latin-1") as f:
        reader = csv.DictReader(f)
        reader.fieldnames = [n.replace("ï»¿", "") for n in reader.fieldnames]
        rows = [r for r in reader if r["FTHG"]]
    return [Result(year, day(r["Date"]), r["HomeTeam"], r["AwayTeam"], int(r["FTHG"]), int(r["FTAG"])) for r in rows]


if __name__ == "__main__":
    elo = Elo()
    for year in range(2000, 2026):
        rows = season(year)
        assert len(rows) == 380, (year, len(rows))
        elo.apply(rows)
    elo.save()
    print(BASE_FILE, {t: round(r) for t, r in sorted(elo.ratings.items(), key=lambda x: -x[1]) if elo.last_season[t] == 2025})
