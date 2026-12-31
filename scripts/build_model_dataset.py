#!/usr/bin/env python3
"""Assemble the v1 modelling table.

Window rows + match metadata + Elo + market + pre-xG ratings. Only usable
matches are kept. The output is one row per (match, window, team) and every
feature is expressed from the row's own team perspective, so the home and away
rows of a window are exact mirrors of each other.

``market_p_*`` and ``elo_p_*`` are match-level, home-perspective *benchmark*
columns, not features: they are kept so the harness can score the model against
the closing market and against Elo.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from wpm.harness.config import phase_of

ROOT = Path(__file__).resolve().parents[1]
MATCHES = ROOT / "data" / "processed" / "matches.parquet"
WINDOWS = ROOT / "data" / "processed" / "windows"
PRE_XG = ROOT / "data" / "processed" / "pre_xg.csv"
ELO = ROOT / "data" / "processed" / "football_data" / "elo_matches.csv"
MARKET = ROOT / "data" / "processed" / "football_data" / "matches.csv"
OUT = ROOT / "data" / "processed" / "model_dataset.parquet"


def add_team_perspective(frame: pd.DataFrame) -> pd.DataFrame:
    """Attach team-perspective Elo, final score, remaining goals and outcome.

    ``elo_diff_pre`` is home minus away (home advantage included), so the away
    row must flip its sign. ``elo_for`` / ``elo_against`` are the raw pre-match
    ratings without home advantage.

    Final goals come from the window targets: summing ``target_goals`` over the
    first 20 windows per team is that team's goals at full time.
    """
    frame = frame.copy()
    is_home = frame["is_home"].astype(bool)

    totals = (
        frame.groupby(["match_id", "is_home"])["target_goals"]
        .sum()
        .unstack("is_home")
        .rename(columns={True: "home_final", False: "away_final"})
    )
    home_final = frame["match_id"].map(totals["home_final"])
    away_final = frame["match_id"].map(totals["away_final"])

    frame["final_goals_for"] = np.where(is_home, home_final, away_final)
    frame["final_goals_against"] = np.where(is_home, away_final, home_final)
    frame["goals_remaining_for"] = frame["final_goals_for"] - frame["goals_for"]
    frame["goals_remaining_against"] = (
        frame["final_goals_against"] - frame["goals_against"]
    )
    frame["outcome"] = np.select(
        [home_final > away_final, home_final == away_final], [0, 1], default=2
    )
    frame["phase"] = frame["window_index"].map(phase_of)

    frame["elo_for"] = np.where(is_home, frame["elo_home_pre"], frame["elo_away_pre"])
    frame["elo_against"] = np.where(
        is_home, frame["elo_away_pre"], frame["elo_home_pre"]
    )
    frame["elo_diff"] = np.where(
        is_home, frame["elo_diff_pre"], -frame["elo_diff_pre"]
    )
    return frame.drop(columns=["elo_home_pre", "elo_away_pre", "elo_diff_pre"])


def final_score_mismatches(
    frame: pd.DataFrame, matches: pd.DataFrame
) -> Tuple[int, int]:
    """Compare the window-derived final score with ``matches.parquet``.

    Returns ``(mismatches, compared)`` over the home/away pairs present in both.
    """
    wide = (
        frame.drop_duplicates(["match_id", "is_home"])
        .pivot(index="match_id", columns="is_home", values="final_goals_for")
        .rename(columns={True: "model_home", False: "model_away"})
    )
    scores = (
        matches.drop_duplicates("match_id")
        .set_index("match_id")[["goals_home", "goals_away"]]
    )
    compared = wide.join(scores, how="inner")
    bad = (compared["model_home"] != compared["goals_home"]) | (
        compared["model_away"] != compared["goals_away"]
    )
    return int(bad.sum()), int(len(compared))


def main() -> None:
    matches = pd.read_parquet(MATCHES)
    matches["date"] = matches["date"].astype(str)
    matches["match_key"] = (
        matches["home"] + "|" + matches["away"] + "|" + matches["date"]
    )
    usable = matches[matches["usable"]].copy()
    match_info = usable[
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
    frame = add_team_perspective(frame)

    mismatches, compared = final_score_mismatches(frame, matches)
    frame.to_parquet(OUT, index=False)

    print(f"wrote {OUT}")
    print(f"rows: {len(frame):,} | matches: {frame['match_id'].nunique():,}")
    print("matches per season:")
    print(frame.groupby("season")["match_id"].nunique().to_string())
    print("NaN share:")
    print(
        frame[["elo_diff", "pre_xg_attack", "market_p_home"]]
        .isna()
        .mean()
        .round(4)
        .to_string()
    )
    print(
        f"final-score mismatches vs matches.parquet: {mismatches:,} of {compared:,}"
    )
    print()
    print("join completeness:")
    keys = [
        "elo_for",
        "elo_against",
        "elo_diff",
        "market_p_home",
        "market_p_draw",
        "market_p_away",
        "elo_p_home",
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
