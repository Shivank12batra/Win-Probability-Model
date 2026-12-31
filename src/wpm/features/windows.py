"""Build the fixed-forward-window training set.

For every match we emit one row per (window, team), on the fixed 20-window
grid defined in :mod:`wpm.features.clock`:

    features known at the start of the window  ->  goals scored in the window

Window existence never depends on what happens later in the match: every match
emits exactly 20 windows x 2 teams = 40 rows. The target is a small count with a
stable scale, which is what the Poisson likelihood expects. At inference time
the same model predicts the next window and that rate is scaled by the expected
minutes remaining (``minutes_remaining``).
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from .clock import (
    N_WINDOWS,
    TRAILING_XG_WINDOWS,
    WINDOW_MINUTES,
    announced_added_from_events,
    announced_for_window,
    announced_missing,
    event_clock,
    event_window,
    exposure_minutes,
    in_stoppage,
    shot_window,
    time_remaining,
    window_period,
    window_start_clock,
    window_start_minute,
)

GOAL_TYPES = {"Goal", "OwnGoal", "Penalty"}
RED_CARD_TYPES = {"Red", "SecondYellow", "YellowRed"}


def _numeric(series: Optional[pd.Series], index: pd.Index) -> pd.Series:
    if series is None:
        return pd.Series(0.0, index=index, dtype=float)
    return pd.to_numeric(series, errors="coerce").fillna(0.0)


def _flag(series: Optional[pd.Series], index: pd.Index) -> pd.Series:
    """Boolean flag from a possibly-missing, possibly-string column."""
    if series is None:
        return pd.Series(False, index=index, dtype=bool)
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin({"true", "1", "1.0", "yes"})
    )


def parse_events(events: pd.DataFrame) -> pd.DataFrame:
    """Attach ``period`` (1/2), ``window`` and ``clock`` to an event frame."""
    events = events.copy()
    if "type" not in events.columns:
        events["type"] = None
    if "card" not in events.columns:
        events["card"] = None
    if "is_home" not in events.columns:
        events["is_home"] = None
    events = events.reset_index(drop=True)

    minute = _numeric(events.get("minute"), events.index)
    added = _numeric(events.get("added"), events.index)
    # Any event with minute <= 45 is first half whatever its added time.
    period = np.where(minute <= 45, 1, 2).astype(int)
    events["period"] = period
    events["window"] = [
        event_window(p, m, a) for p, m, a in zip(period, minute, added)
    ]
    events["clock"] = [
        event_clock(p, m, a) for p, m, a in zip(period, minute, added)
    ]
    return events


def parse_shots(shots: pd.DataFrame, home_id: int, away_id: int) -> pd.DataFrame:
    """Attach ``window``, ``xg``, ``is_own_goal`` and team flags to a shot frame.

    Own goals appear in the FotMob shot map attributed to the *conceding* team
    (``isOwnGoal`` is true on the raw shot, sometimes on an ``eventType``
    ``Goal`` entry). They are not shots by that team, so they are flagged here
    and dropped by the callers.
    """
    if shots is None:
        shots = pd.DataFrame()
    shots = shots.copy().reset_index(drop=True)
    if "teamId" not in shots.columns:
        shots["teamId"] = None
    if "expectedGoals" not in shots.columns:
        shots["expectedGoals"] = None
    if "period" not in shots.columns:
        shots["period"] = None

    minute = _numeric(shots.get("min"), shots.index)
    added = _numeric(shots.get("minAdded"), shots.index)
    shots["xg"] = _numeric(shots.get("expectedGoals"), shots.index).to_numpy()
    shots["window"] = [
        shot_window(p, m, a)
        for p, m, a in zip(shots["period"], minute, added)
    ]
    # ``isOwnGoal`` is the raw flag; a Goal entry marked ``isOwnGoal`` is the
    # same shot, so one flag covers both spellings.
    shots["is_own_goal"] = _flag(shots.get("isOwnGoal"), shots.index).to_numpy()
    shots["is_home_team"] = shots["teamId"] == home_id
    shots["is_away_team"] = shots["teamId"] == away_id
    return shots


def build_windows(
    home: str,
    away: str,
    home_id: int,
    away_id: int,
    events: pd.DataFrame,
    shots: pd.DataFrame,
    window: int = WINDOW_MINUTES,
    league: Optional[str] = None,
    match_id: Optional[int] = None,
    announced_added: Optional[Dict[int, Optional[float]]] = None,
    *,
    season: int,
) -> pd.DataFrame:
    """Return the window-level frame for one match (always 40 rows).

    ``announced_added`` maps half -> announced added minutes (or ``None``). When
    omitted it is derived from ``AddedTime`` events in ``events``. ``season`` is
    the season start year and is required: the expected added time used for
    ``minutes_remaining`` and the stoppage exposure is season-aware.
    """
    if window != WINDOW_MINUTES:
        raise ValueError("the window grid is fixed at five minutes")
    if announced_added is None:
        announced_added = announced_added_from_events(events)

    events = parse_events(events if events is not None else pd.DataFrame())
    shots = parse_shots(shots, home_id, away_id)
    # Own goals are not shots by the team they are attributed to (the
    # conceding team), so they must not count in shots_for/against or in xG.
    if len(shots) and "is_own_goal" in shots.columns:
        shots = shots[~shots["is_own_goal"].to_numpy()].reset_index(drop=True)

    event_win = events["window"].to_numpy()
    event_clock_values = events["clock"].to_numpy()
    is_goal = events["type"].isin(GOAL_TYPES).to_numpy()
    is_card = (events["type"] == "Card").to_numpy()
    # A manager or bench player sent off does not leave the team a man short.
    on_pitch = events["on_pitch"].ne(False).to_numpy() if "on_pitch" in events else np.ones(len(events), dtype=bool)
    is_red = is_card & on_pitch & events["card"].isin(RED_CARD_TYPES).to_numpy()
    is_yellow = is_card & (events["card"] == "Yellow").to_numpy()
    is_sub = (events["type"] == "Substitution").to_numpy()
    home_event = events["is_home"].eq(True).to_numpy()

    # First-half goals (including first-half stoppage) define the half-time
    # score; they are all known before the second half starts.
    first_half_goal = is_goal & (events["period"].to_numpy() == 1)
    half_home = int(np.sum(first_half_goal & home_event))
    half_away = int(np.sum(first_half_goal & ~home_event))
    half_diff_home = half_home - half_away

    shot_win = shots["window"].to_numpy() if len(shots) else np.array([], dtype=int)
    shot_xg = shots["xg"].to_numpy() if len(shots) else np.array([], dtype=float)
    shot_home = (
        shots["is_home_team"].to_numpy() if len(shots) else np.array([], dtype=bool)
    )
    shot_away = (
        shots["is_away_team"].to_numpy() if len(shots) else np.array([], dtype=bool)
    )

    xg_home_window = np.bincount(
        shot_win[shot_home], weights=shot_xg[shot_home], minlength=N_WINDOWS
    )
    xg_away_window = np.bincount(
        shot_win[shot_away], weights=shot_xg[shot_away], minlength=N_WINDOWS
    )
    shots_home_window = np.bincount(
        shot_win[shot_home], minlength=N_WINDOWS
    )
    shots_away_window = np.bincount(
        shot_win[shot_away], minlength=N_WINDOWS
    )

    rows = []
    for index in range(N_WINDOWS):
        before = event_win < index
        goals_before = is_goal & before
        score_home = int(np.sum(goals_before & home_event))
        score_away = int(np.sum(goals_before & ~home_event))
        target_home = int(np.sum(is_goal & (event_win == index) & home_event))
        target_away = int(np.sum(is_goal & (event_win == index) & ~home_event))

        red_home = int(np.sum(is_red & before & home_event))
        red_away = int(np.sum(is_red & before & ~home_event))
        yellow_home = int(np.sum(is_yellow & before & home_event))
        yellow_away = int(np.sum(is_yellow & before & ~home_event))
        subs_home = int(np.sum(is_sub & before & home_event))
        subs_away = int(np.sum(is_sub & before & ~home_event))

        red_clocks = event_clock_values[is_red & before]
        start_clock = window_start_clock(index)
        red_minutes_elapsed = (
            start_clock - float(np.min(red_clocks)) if red_clocks.size else float("nan")
        )

        goal_clocks = event_clock_values[goals_before]
        time_since_last_goal = (
            start_clock - float(np.max(goal_clocks)) if goal_clocks.size else start_clock
        )

        xg_home = float(np.sum(xg_home_window[:index]))
        xg_away = float(np.sum(xg_away_window[:index]))
        shots_home = int(np.sum(shots_home_window[:index]))
        shots_away = int(np.sum(shots_away_window[:index]))

        period = window_period(index)
        minute = window_start_minute(index)
        straddle = in_stoppage(index)
        announced = announced_for_window(index, announced_added)
        exposure = exposure_minutes(index, announced_added, season=season)
        missing = announced_missing(index, announced_added)
        remaining = time_remaining(index, announced, season=season)
        window_end = minute + exposure

        for is_home in (True, False):
            team = home if is_home else away
            opponent = away if is_home else home
            rows.append(
                {
                    "match_id": match_id,
                    "league": league,
                    "window_index": index,
                    "window_start": minute,
                    "window_end": window_end,
                    "team": team,
                    "opponent": opponent,
                    "is_home": is_home,
                    "minute": minute,
                    "period": period,
                    "in_stoppage": straddle,
                    "announced_added": announced if straddle else float("nan"),
                    "announced_missing": missing,
                    "exposure_minutes": exposure,
                    "minutes_remaining": remaining,
                    "score_diff": (score_home - score_away)
                    if is_home
                    else (score_away - score_home),
                    "total_goals": score_home + score_away,
                    "goals_for": score_home if is_home else score_away,
                    "goals_against": score_away if is_home else score_home,
                    "half_time_score_diff": (
                        (half_diff_home if is_home else -half_diff_home)
                        if period == 2
                        else float("nan")
                    ),
                    "time_since_last_goal": time_since_last_goal,
                    "red_diff": (red_home - red_away)
                    if is_home
                    else (red_away - red_home),
                    "red_minutes_elapsed": red_minutes_elapsed,
                    "yellow_diff": (yellow_home - yellow_away)
                    if is_home
                    else (yellow_away - yellow_home),
                    "subs_made_diff": (subs_home - subs_away)
                    if is_home
                    else (subs_away - subs_home),
                    "xg_for": round(xg_home if is_home else xg_away, 4),
                    "xg_against": round(xg_away if is_home else xg_home, 4),
                    "xg_diff": round(
                        (xg_home - xg_away) if is_home else (xg_away - xg_home), 4
                    ),
                    "xg_overperformance": round(
                        (score_home if is_home else score_away)
                        - (xg_home if is_home else xg_away),
                        4,
                    ),
                    "shots_for": shots_home if is_home else shots_away,
                    "shots_against": shots_away if is_home else shots_home,
                    "target_goals": target_home if is_home else target_away,
                }
            )
    return pd.DataFrame(rows)


def add_windowed_xg(
    frame: pd.DataFrame,
    shots: pd.DataFrame,
    home_id: int,
    away_id: int,
    window: int = 10,
) -> pd.DataFrame:
    """Attach trailing-window xG per team, computed strictly backwards.

    The trailing window is the previous two windows *by index* (``w-2`` and
    ``w-1``), not a raw ten-minute slice, so stoppage windows never pull in
    future play. ``window`` is kept for call-site compatibility and ignored.
    """
    frame = frame.copy()
    parsed = parse_shots(shots, home_id, away_id)
    if parsed.empty:
        frame["xg_window"] = 0.0
        return frame
    if "is_own_goal" in parsed.columns:
        parsed = parsed[~parsed["is_own_goal"].to_numpy()].reset_index(drop=True)
    if parsed.empty:
        frame["xg_window"] = 0.0
        return frame

    shot_win = parsed["window"].to_numpy()
    shot_xg = parsed["xg"].to_numpy()
    shot_home = parsed["is_home_team"].to_numpy()
    shot_away = parsed["is_away_team"].to_numpy()

    xg_home = np.bincount(
        shot_win[shot_home], weights=shot_xg[shot_home], minlength=N_WINDOWS
    )
    xg_away = np.bincount(
        shot_win[shot_away], weights=shot_xg[shot_away], minlength=N_WINDOWS
    )

    values = []
    for row in frame.itertuples(index=False):
        index = int(row.window_index)
        start = max(0, index - TRAILING_XG_WINDOWS)
        series = xg_home if row.is_home else xg_away
        values.append(float(np.sum(series[start:index])))
    frame["xg_window"] = values
    return frame
