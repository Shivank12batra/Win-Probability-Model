#!/usr/bin/env python3
"""Build pre-match rolling xG attack/defence ratings.

For every usable match, both teams get:

    pre_xg_attack   opponent-adjusted rolling xG created
    pre_xg_defence  opponent-adjusted rolling xG conceded
    pre_xg_matches  prior matches behind the estimate (0-10)

The estimate is shrunk toward the league mean, so a team with no history gets
the mean rather than a null. The opponent adjustment uses the opponent's
pre-match rating only, so there is no leakage.
"""

from __future__ import annotations

import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MATCHES = ROOT / "data" / "processed" / "matches.parquet"
RAW = ROOT / "data" / "raw" / "fotmob"
TEAM_MATCH = ROOT / "data" / "processed" / "team_match_xg.csv"
OUT = ROOT / "data" / "processed" / "pre_xg.csv"

WINDOW = 10
DECAY = 0.85
SHRINK_K = 3.0
LEAGUE_PRIOR = 1.35
CLIP = (0.3, 3.0)


def build_team_match() -> pd.DataFrame:
    matches = pd.read_parquet(MATCHES)
    matches = matches[matches["usable"]].copy()
    rows = []
    for row in matches.itertuples(index=False):
        raw_path = RAW / str(row.match_id) / "details.json.gz"
        with gzip.open(raw_path, "rt", encoding="utf-8") as handle:
            details = json.load(handle)
        teams = details["header"]["teams"]
        shots = details["content"].get("shotmap", {}).get("shots", []) or []
        home_id, away_id = teams[0]["id"], teams[1]["id"]
        xg_home = sum(
            float(shot.get("expectedGoals") or 0)
            for shot in shots
            if shot.get("teamId") == home_id
        )
        xg_away = sum(
            float(shot.get("expectedGoals") or 0)
            for shot in shots
            if shot.get("teamId") == away_id
        )
        common = {
            "match_id": row.match_id,
            "date": row.date,
            "season": row.season,
            "league": row.league,
        }
        rows.append(
            {
                **common,
                "team_id": home_id,
                "team": row.home,
                "opponent_id": away_id,
                "opponent": row.away,
                "is_home": True,
                "xg_for": xg_home,
                "xg_against": xg_away,
                "goals_for": row.goals_home,
                "goals_against": row.goals_away,
            }
        )
        rows.append(
            {
                **common,
                "team_id": away_id,
                "team": row.away,
                "opponent_id": home_id,
                "opponent": row.home,
                "is_home": False,
                "xg_for": xg_away,
                "xg_against": xg_home,
                "goals_for": row.goals_away,
                "goals_against": row.goals_home,
            }
        )
    return pd.DataFrame(rows)


def weighted_mean(values: list[float]) -> float:
    weights = np.array([DECAY**index for index in range(len(values))])
    return float(np.dot(values, weights) / weights.sum())


def build_ratings(team_match: pd.DataFrame) -> pd.DataFrame:
    output = []
    for league, frame in team_match.groupby("league"):
        frame = frame.sort_values(["date", "match_id"]).reset_index(drop=True)
        history: dict[int, list[tuple[float, float]]] = defaultdict(list)
        last_season: dict[int, int] = {}
        league_sum = 0.0
        league_count = 0

        for _, match in frame.groupby("match_id", sort=False):
            league_mean = league_sum / league_count if league_count else LEAGUE_PRIOR
            pre: dict[int, tuple[float, float, int]] = {}

            for row in match.itertuples(index=False):
                recent = history[row.team_id][-WINDOW:]
                count = len(recent)
                if count:
                    attack_obs = weighted_mean([item[0] for item in reversed(recent)])
                    defence_obs = weighted_mean([item[1] for item in reversed(recent)])
                    previous = last_season.get(row.team_id)
                    if previous is not None and row.season != previous:
                        attack_obs = 0.75 * attack_obs + 0.25 * league_mean
                        defence_obs = 0.75 * defence_obs + 0.25 * league_mean
                else:
                    attack_obs = defence_obs = league_mean
                weight = count / (count + SHRINK_K) if count else 0.0
                attack = weight * attack_obs + (1 - weight) * league_mean
                defence = weight * defence_obs + (1 - weight) * league_mean
                pre[row.team_id] = (attack, defence, count)

            for row in match.itertuples(index=False):
                attack, defence, count = pre[row.team_id]
                opp_attack, opp_defence, _ = pre[row.opponent_id]
                attack_adj = attack * (league_mean / max(opp_defence, 0.2))
                defence_adj = defence * (league_mean / max(opp_attack, 0.2))
                output.append(
                    {
                        "match_id": row.match_id,
                        "team_id": row.team_id,
                        "is_home": row.is_home,
                        "pre_xg_attack": round(float(np.clip(attack_adj, *CLIP)), 4),
                        "pre_xg_defence": round(float(np.clip(defence_adj, *CLIP)), 4),
                        "pre_xg_matches": count,
                    }
                )

            for row in match.itertuples(index=False):
                history[row.team_id].append((row.xg_for, row.xg_against))
                last_season[row.team_id] = row.season
                league_sum += row.xg_for
                league_count += 1

    return pd.DataFrame(output)


def main() -> None:
    if TEAM_MATCH.exists():
        team_match = pd.read_csv(TEAM_MATCH)
        print(f"loaded cached team-match rows: {len(team_match):,}")
    else:
        team_match = build_team_match()
        team_match.to_csv(TEAM_MATCH, index=False)
        print(f"team-match rows: {len(team_match):,}")

    ratings = build_ratings(team_match)
    ratings.to_csv(OUT, index=False)
    print(f"rating rows: {len(ratings):,}")
    print(f"cold starts (0 prior matches): {int((ratings['pre_xg_matches'] == 0).sum()):,}")
    print(f"wrote {TEAM_MATCH} and {OUT}")


if __name__ == "__main__":
    main()
