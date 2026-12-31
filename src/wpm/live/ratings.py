"""Team ratings used by the live model: the tuned Elo of scripts/prior_eval.py.

K 18, home advantage 70, goal-margin multiplier, no pull to the mean between
seasons, 1500 for a club that was not in the division the season before.
History starts in 2000/01, as in training.

``config/live/elo_end_2025.json`` holds the ratings at the end of 2025/26, so
serving only has to add the results of the current season.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, NamedTuple, Tuple

from ..ratings.elo import _goal_multiplier

ROOT = Path(__file__).resolve().parents[3]
CLUBS_FILE = ROOT / "config" / "live" / "clubs.json"
BASE_FILE = ROOT / "config" / "live" / "elo_end_2025.json"
K, HOME_ADVANTAGE, START = 18.0, 70.0, 1500.0


class Result(NamedTuple):
    season: int
    date: str
    home: str
    away: str
    home_goals: int
    away_goals: int


def clubs() -> Dict[str, dict]:
    return json.loads(CLUBS_FILE.read_text())


def club(name: str, source: str) -> str:
    """Our name for a club as spelled by ``source``. Unknown names stop the job."""
    for ours, row in clubs().items():
        if row[source] == name:
            return ours
    raise KeyError(f"{source} club name not in clubs.json: {name!r}")


class Elo:
    def __init__(self, ratings: Dict[str, float] = None, last_season: Dict[str, int] = None):
        self.ratings = dict(ratings or {})
        self.last_season = dict(last_season or {})

    def enter(self, team: str, season: int) -> None:
        last = self.last_season.get(team)
        if last != season:
            if last is None or season - last > 1:
                self.ratings[team] = START
            self.last_season[team] = season

    def diff(self, home: str, away: str) -> float:
        """Home minus away, home advantage included: the model's tuned_rating_diff."""
        return self.ratings[home] + HOME_ADVANTAGE - self.ratings[away]

    def apply(self, results: Iterable[Result]) -> "Elo":
        seen: set = set()
        for r in sorted(results, key=lambda r: (r.date, r.home)):
            key = (r.season, r.home, r.away)
            if key in seen:
                raise ValueError(f"match given twice: {key}")
            seen.add(key)
            for team in (r.home, r.away):
                self.enter(team, r.season)
            expected = 1.0 / (1.0 + 10 ** (-self.diff(r.home, r.away) / 400.0))
            actual = 1.0 if r.home_goals > r.away_goals else 0.5 if r.home_goals == r.away_goals else 0.0
            delta = K * _goal_multiplier(abs(r.home_goals - r.away_goals)) * (actual - expected)
            self.ratings[r.home] += delta
            self.ratings[r.away] -= delta
        return self

    def save(self, path: Path = BASE_FILE) -> None:
        teams = sorted(self.ratings, key=lambda t: -self.ratings[t])
        path.write_text(json.dumps({t: [self.ratings[t], self.last_season[t]] for t in teams}, indent=1))

    @classmethod
    def load(cls, path: Path = BASE_FILE) -> "Elo":
        raw = json.loads(path.read_text())
        return cls({t: v[0] for t, v in raw.items()}, {t: v[1] for t, v in raw.items()})


def current(results: Iterable[Result], season: int, teams: Iterable[str]) -> Elo:
    elo = Elo.load().apply(results)
    for team in teams:
        elo.enter(team, season)
    return elo
