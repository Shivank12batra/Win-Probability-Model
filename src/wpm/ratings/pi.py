"""Pi-ratings (Constantinou & Fenton, 2013).

Each team has a home rating and an away rating, both starting at 0 and expressed
in goals relative to an average opponent. ``lam`` is the learning rate for the
venue being played; ``gamma`` is the share of that change carried over to the
team's other venue. Only pre-match values are reported for each match.
"""

from __future__ import annotations

import math
from typing import Dict

import pandas as pd

BASE = 10.0
SCALE = 3.0


def expected_goal_difference(rating: float) -> float:
    """Goal difference a rating implies against an average (0-rated) opponent."""
    return math.copysign(BASE ** (abs(rating) / SCALE) - 1.0, rating)


def error_weight(error: float) -> float:
    """Diminishing weight psi(e) of an absolute goal-difference error."""
    return SCALE * math.log10(1.0 + abs(error))


def build_pi(matches: pd.DataFrame, lam: float = 0.035, gamma: float = 0.7) -> pd.DataFrame:
    """Return one row per match with pre-match pi-ratings.

    Required columns: ``date``, ``home``, ``away``, ``home_goals``,
    ``away_goals``. Rows come back in the input order (index preserved).
    ``pi_diff`` is the expected home goal difference (home advantage is carried
    by the separate home and away ratings).
    """
    ordered = matches.sort_values(["date", "home"], kind="stable")
    home_rating: Dict[str, float] = {}
    away_rating: Dict[str, float] = {}
    rows = []
    for home, away, hg, ag in zip(
        ordered["home"], ordered["away"], ordered["home_goals"], ordered["away_goals"]
    ):
        rh = home_rating.get(home, 0.0)
        ra = away_rating.get(away, 0.0)
        predicted = expected_goal_difference(rh) - expected_goal_difference(ra)
        rows.append((rh, ra, predicted))
        error = (hg - ag) - predicted
        if math.isnan(error) or error == 0.0:
            continue
        step = math.copysign(error_weight(error) * lam, error)
        home_rating[home] = rh + step
        away_rating[home] = away_rating.get(home, 0.0) + step * gamma
        away_rating[away] = ra - step
        home_rating[away] = home_rating.get(away, 0.0) - step * gamma
    out = pd.DataFrame(rows, columns=["pi_home_pre", "pi_away_pre", "pi_diff"], index=ordered.index)
    return out.loc[matches.index]
