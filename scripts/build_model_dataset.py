#!/usr/bin/env python3
"""Assemble the v1 modelling table.

Window rows + match metadata + Elo + market + pre-xG ratings + interactions.
Only usable matches are kept. The output is one row per (match, window, team).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MATCHES = ROOT / "data" / "processed" / "matches.parquet"
WINDOWS = ROOT / "data" / "processed" / "windows"
PRE_XG = ROOT / "data" / "processed" / "pre_xg.csv"
ELO = ROOT / "data" / "processed" / "football_data" / "elo_matches.csv"
MARKET = ROOT / "data" / "processed" / "football_data" / "matches.csv"
OUT = ROOT / "data" / "processed" / "model_dataset.parquet"


def main() -> None:
    matches = pd.read_parquet(MATCHES)
    matches["date"] = matches["date"].astype(str)
    matches["match_key"] = (
        matches["home"] + "|" + matches["away"] + "|" + matches["date"]
    )
    matches = matches[matches["usable"]].copy()
    match_info = matches[
        ["match_id", "match_key", "season", "league", "date", "home", "away"]
    ].rename(columns={"league": "league_name"})

    elo = pd.read_csv(ELO)
    elo["date"] = elo["date"].astype(str)
    elo["match_key"] = elo["home"] + "|" + elo["away"] + "|" + elo["date"]
    elo = elo[
        [
            "match_key",
            "elo_home_pre",
            "elo_away_pre",
            "elo_diff_pre",
            "elo_p_home",
            "elo_p_draw",
            "elo_p_away",
        ]
    ]

    market = pd.read_csv(MARKET)
    market["date"] = market["date"].astype(str)
    market["match_key"] = market["home"] + "|" + market["away"] + "|" + market["date"]
    market = market[
        ["match_key", "market_p_home", "market_p_draw", "market_p_away", "overround"]
    ]

    match_level = (
        match_info.merge(elo, on="match_key", how="left")
        .merge(market, on="match_key", how="left")
    )

    frames = [pd.read_csv(path) for path in WINDOWS.glob("*.csv")]
    windows = pd.concat(frames, ignore_index=True).drop(columns=["league"])

    frame = windows.merge(match_level, on="match_id", how="inner")
    frame = frame.merge(
        pd.read_csv(PRE_XG), on=["match_id", "is_home"], how="left"
    )

    frame["league_id"] = frame["league_name"].astype("category").cat.codes
    frame["fraction_elapsed"] = (frame["minute"] / 90).clip(0, 1)
    frame["score_diff_x_minutes_left"] = (
        frame["score_diff"] * frame["minutes_remaining"]
    )
    frame["elo_diff_x_fraction"] = frame["elo_diff_pre"] * frame["fraction_elapsed"]
    frame["red_diff_x_minutes_left"] = frame["red_diff"] * frame["minutes_remaining"]
    frame["xg_diff_x_fraction"] = frame["xg_diff"] * frame["fraction_elapsed"]
    frame["is_home_x_score_diff"] = frame["is_home"].astype(int) * frame["score_diff"]

    frame = frame.rename(
        columns={
            "elo_home_pre": "elo_home",
            "elo_away_pre": "elo_away",
            "elo_diff_pre": "elo_diff",
        }
    )

    frame.to_parquet(OUT, index=False)

    print(f"rows: {len(frame):,} | matches: {frame['match_id'].nunique():,}")
    print(f"seasons: {sorted(frame['season'].unique().tolist())}")
    print(f"wrote {OUT}")
    print()
    print("join completeness:")
    keys = [
        "elo_home",
        "elo_diff",
        "market_p_home",
        "market_p_draw",
        "market_p_away",
        "pre_xg_attack",
        "pre_xg_defence",
        "pre_xg_matches",
        "xg_for",
        "shots_for",
        "target_goals",
    ]
    print(frame[keys].isna().mean().round(4).to_string())


if __name__ == "__main__":
    main()
