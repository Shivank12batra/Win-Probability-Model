#!/usr/bin/env python3
"""Build the canonical match index: one row per FotMob match.

This is the table every later join uses. It records identity, status, whether
the match is usable, and the match-level totals derived from the window table.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COVERAGE = ROOT / "data" / "processed" / "reep" / "coverage_matches.csv"
WINDOWS = ROOT / "data" / "processed" / "windows"
RAW = ROOT / "data" / "raw" / "fotmob"
OUT = ROOT / "data" / "processed" / "matches.parquet"


def main() -> None:
    coverage = pd.read_csv(COVERAGE)
    coverage = coverage[coverage["fotmob_id"].notna()].copy()
    coverage["match_id"] = coverage["fotmob_id"].astype("int64")
    coverage = coverage[
        ["match_id", "league", "season", "date", "home", "away", "whoscored_id"]
    ]

    records = []
    for path in WINDOWS.glob("*.csv"):
        match_id = int(path.stem)
        frame = pd.read_csv(path)
        home = frame[frame["is_home"]]
        away = frame[~frame["is_home"]]
        records.append(
            {
                "match_id": match_id,
                "rows": len(frame),
                "goals_home": int(home["target_goals"].sum()),
                "goals_away": int(away["target_goals"].sum()),
                "xg_home": float(home["xg_for"].max()),
                "xg_away": float(away["xg_for"].max()),
                "shots_home": int(home["shots_for"].max()),
                "shots_away": int(away["shots_for"].max()),
            }
        )

    index = pd.DataFrame(records).merge(coverage, on="match_id", how="left")

    statuses = []
    for match_id in index["match_id"]:
        raw_path = RAW / str(match_id) / "details.json.gz"
        with gzip.open(raw_path, "rt", encoding="utf-8") as handle:
            details = json.load(handle)
        status = details.get("header", {}).get("status", {}) or {}
        teams = details.get("header", {}).get("teams", [])
        reason = (status.get("reason", {}) or {}).get("short")
        statuses.append(
            {
                "match_id": match_id,
                "status": reason or ("FT" if status.get("finished") else "UNK"),
                "home_id": teams[0].get("id") if len(teams) > 0 else None,
                "away_id": teams[1].get("id") if len(teams) > 1 else None,
            }
        )

    index = index.merge(pd.DataFrame(statuses), on="match_id", how="left")
    index["awarded"] = index["status"].eq("AW")
    index["has_whoscored"] = index["whoscored_id"].notna()
    index["xg_total"] = index["xg_home"] + index["xg_away"]
    index["shots_total"] = index["shots_home"] + index["shots_away"]
    index["usable"] = (~index["awarded"]) & (index["shots_total"] > 0)
    index = index.sort_values(["date", "league"]).reset_index(drop=True)
    index.to_parquet(OUT, index=False)

    print(f"matches: {len(index):,}")
    print(f"usable: {int(index['usable'].sum()):,}")
    print(f"awarded: {int(index['awarded'].sum()):,}")
    print(f"zero-shot: {int((index['shots_total'] == 0).sum()):,}")
    print(f"with WhoScored: {int(index['has_whoscored'].sum()):,}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
