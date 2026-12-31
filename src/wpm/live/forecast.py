"""Win / draw / loss from a live match state.

The offline model (wpm.harness.window_model) forecasts from the START of a
five-minute window. A live match is usually part-way through one, so here the
current window counts only for the minutes it has left, and the exact offline
recursion takes over from the next window. At a window start the two are the
same forecast (tests/test_live_forecast.py).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..features import clock
from ..harness import window_model as wm
from ..harness.data import GOAL_AGE_CAP, SHRINK_MINUTES
from ..harness.formula import _LENGTH, _TRAILING, Formula

ROOT = Path(__file__).resolve().parents[3]
MODEL_FILE = ROOT / "models" / "formula_xt.json"
MODEL_FILE_NO_XT = ROOT / "models" / "formula_no_xt.json"
PACE_FILE = ROOT / "config" / "model" / "evidence_prior.json"
SEASON = clock.SERVING_SEASON
# Announced added time can run out with play still going: always leave this much.
MIN_MINUTES_LEFT = 0.5
G, K = wm.GRID, GOAL_AGE_CAP


@dataclass
class State:
    """What is known at one moment. ``window`` 0-19; ``into`` = minutes played in it."""

    window: int
    into: float = 0.0
    # Window of every goal / sending-off so far, per side (home, away).
    goals: Tuple[List[int], List[int]] = field(default_factory=lambda: ([], []))
    reds: Tuple[int, int] = (0, 0)
    announced: Optional[float] = None  # added minutes of the current half, once shown
    # xT per window so far, per side: two arrays of 20. None = event feed missing.
    xt: Optional[Tuple[np.ndarray, np.ndarray]] = None

    @property
    def score(self) -> Tuple[int, int]:
        return len(self.goals[0]), len(self.goals[1])


@lru_cache(maxsize=2)
def load_model(with_xt: bool = True) -> Tuple[Formula, List[str]]:
    raw = json.loads((MODEL_FILE if with_xt else MODEL_FILE_NO_XT).read_text())
    model = Formula(one_goal=raw["one_goal"])
    model.intercept, model.window, model.weights = raw["intercept"], np.array(raw["window"]), raw["weights"]
    table = np.repeat(wm._EXPO[:, :, None], 4, axis=2)
    added = json.loads(MODEL_FILE.read_text())["added_time_by_goal_gap"]
    for i, season in enumerate(wm._SEASONS):
        table[i, clock.FIRST_HALF_STOPPAGE] = added[str(season)]["first_half"]
        table[i, clock.SECOND_HALF_STOPPAGE] = added[str(season)]["second_half"]
    wm.ADDED_TIME = table
    return model, raw["features"]


@lru_cache(maxsize=1)
def _pace() -> dict:
    return json.loads(PACE_FILE.read_text())["xt"]


def expected_pace(rating_diff: float, home: int) -> float:
    p = _pace()
    return float(np.exp(p["intercept"] + p["rating"] * rating_diff + p["home"] * home))


def minutes_left_in_window(s: State) -> float:
    if not clock.in_stoppage(s.window):
        return max(clock.WINDOW_MINUTES - s.into, 0.0)
    if s.announced is not None:
        length = s.announced + clock.OVERRUN[clock.window_period(s.window)]
    else:
        gap = min(abs(s.score[0] - s.score[1]), 3)
        length = wm.ADDED_TIME[wm._SEASONS.index(SEASON), s.window, gap]
    return max(length - s.into, MIN_MINUTES_LEFT)


def _ages(goal_windows: List[int], w: int) -> Tuple[int, int]:
    """(age now, age at the start of window w + 1 if nobody scores again)."""
    last = max(goal_windows, default=-99)
    if last >= w:
        return 1, 1
    age = min(w - last, GOAL_AGE_CAP)
    return age, min(age + 1, GOAL_AGE_CAP)


def _rows(s: State, rating_diff: float, w: int, xt_now: bool) -> List[pd.DataFrame]:
    """Home and away input rows: now (``xt_now``) or as expected when window ``w`` starts."""
    out = []
    left = minutes_left_in_window(s)
    regular = not clock.in_stoppage(s.window)
    played = clock.window_start_minute(s.window) + (min(s.into, 5.0) if regular else 0.0)
    for side in (0, 1):
        home = 1 - side
        diff = rating_diff if home else -rating_diff
        gf, ga = s.score[side], s.score[1 - side]
        row = dict(
            match_id=0, season=SEASON, window_index=w, is_home=home, goals_for=gf, goals_against=ga,
            score_diff=gf - ga, total_goals=gf + ga, red_diff=s.reds[side] - s.reds[1 - side],
            minutes_remaining=clock.time_remaining(w, None, season=SEASON), in_stoppage=clock.in_stoppage(w),
            exposure_minutes=left if xt_now else float(wm.expected_exposure([SEASON], [w])[0]),
            tuned_rating_diff=diff,
            own_goal_age=_ages(s.goals[side], s.window)[0], opp_goal_age=_ages(s.goals[1 - side], s.window)[0],
        )
        if s.xt is not None:
            for name, who, pace in (
                ("for", side, expected_pace(diff, home)),
                ("against", 1 - side, expected_pace(-diff, 1 - home)),
            ):
                per = np.asarray(s.xt[who], dtype=float)
                total = per[: s.window + 1].sum()
                rate = (total + SHRINK_MINUTES * pace) / (played + SHRINK_MINUTES)
                before = [per[s.window - k] if s.window >= k else 0.0 for k in (1, 2)]
                row[f"xtp_{name}_prior"], row[f"xtp_{name}_rate"] = pace, rate
                if xt_now:
                    # The older of the two trailing windows fades out as this one fills up.
                    done = min(s.into / _LENGTH[s.window], 1.0)
                    length = [_LENGTH[s.window - k] if s.window >= k else 0.0 for k in (1, 2)]
                    covered = length[0] + length[1] * (1 - done) + _LENGTH[s.window] * done
                    seen = before[0] + before[1] * (1 - done) + per[s.window]
                    row[f"xtp_{name}"] = total
                    row[f"xtp_{name}_last"] = before[0]
                    if name == "for":
                        row["xtp_window"] = seen - pace * (covered - _TRAILING[s.window])
                else:
                    last = per[s.window] + rate * left
                    row[f"xtp_{name}"] = total + rate * left
                    row[f"xtp_{name}_last"] = last
                    if name == "for":
                        row["xtp_window"] = before[0] + last
        out.append(pd.DataFrame([row]))
    return out


def _table(model, features, home: pd.DataFrame, away: pd.DataFrame, first: int) -> np.ndarray:
    """P(home, draw, away) at the start of window ``first`` for every extra
    (home goals, away goals, home goal age, away goal age)."""
    grid = np.indices((G, G, K, K)).reshape(4, -1)
    gh, ga = int(home["goals_for"].iloc[0]) + grid[0], int(home["goals_against"].iloc[0]) + grid[1]
    V = np.stack([gh > ga, gh == ga, gh < ga], axis=-1).astype(float).reshape(1, G, G, K, K, 3)
    if first >= clock.N_WINDOWS:
        return V
    n, windows = grid.shape[1], np.arange(first, clock.N_WINDOWS)
    w = np.repeat(windows, n)
    tile = lambda a: np.tile(a, len(windows))
    lam = []
    for rows, gf, gag, own, opp in ((home, gh, ga, 2, 3), (away, ga, gh, 3, 2)):
        q = wm._with_clock_and_score(rows.iloc[np.zeros(len(w), int)].reset_index(drop=True), w, tile(gf), tile(gag))
        q["own_goal_age"], q["opp_goal_age"] = tile(grid[own]) + 1, tile(grid[opp]) + 1
        lam.append(wm.predict(model, q, features).reshape(len(windows), 1, G, G, K, K))
    idx = np.indices((1, G, G, K, K))
    for i in range(len(windows) - 1, -1, -1):
        V = wm._step(V, lam[0][i], lam[1][i], *idx[1:])
    return V


def forecast(s: State, rating_diff: float) -> Dict[str, float]:
    """{"home", "draw", "away"} probabilities, and the expected final goals still to come."""
    model, features = load_model(s.xt is not None)
    now_h, now_a = _rows(s, rating_diff, s.window, True)
    lam_h, lam_a = (float(wm.predict(model, r, features)[0]) for r in (now_h, now_a))
    if s.window + 1 < clock.N_WINDOWS:
        next_h, next_a = _rows(s, rating_diff, s.window + 1, False)
    else:
        next_h, next_a = now_h, now_a
    V = _table(model, features, next_h, next_a, s.window + 1)[0]
    ph, pa = wm._pmf_matrix(np.array(lam_h)), wm._pmf_matrix(np.array(lam_a))
    age_h, age_a = _ages(s.goals[0], s.window)[1] - 1, _ages(s.goals[1], s.window)[1] - 1
    p = np.zeros(3)
    for i, x in enumerate(ph):
        for j, y in enumerate(pa):
            p += x * y * V[i, j, 0 if i else age_h, 0 if j else age_a]
    p /= p.sum()
    return dict(home=float(p[0]), draw=float(p[1]), away=float(p[2]))
