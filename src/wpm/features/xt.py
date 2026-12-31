"""Expected Threat (xT) from WhoScored event data, on the project's window grid.

xT (Karun Singh) gives every zone of the pitch a value: the chance that a team
holding the ball there scores within its next few actions. A move that takes
the ball from zone A to zone B is worth ``xT(B) - xT(A)``. We use his open
12 x 8 grid (``data/external/open_xt_12x8_v1.json``) as published: it is fixed,
so nothing about it is fitted on our matches.

Coordinates. WhoScored stores ``x`` (pitch length) and ``y`` (pitch width) on a
0-100 scale, and every event is drawn from its own team's point of view: the
team attacks toward ``x = 100`` in both halves (checked from shot locations,
see reports/xt.md). The grid is a list of 8 rows (width) of 12 columns
(length) with the team attacking toward column 11, so a WhoScored point maps
directly onto it with no flipping.

Actions valued
--------------
* ``pass``: successful open-play passes with an end location. Set-piece
  passes (throw-ins, corners, direct and indirect free kicks, goal kicks) are
  left out: their start location is decided by the restart, not by play.
* ``carry``: the ball moved by a player between two of his team's on-ball
  events (receiving a pass and then passing, for example). WhoScored has no
  carry event, so a carry is inferred when two consecutive on-ball events
  belong to the same team, the first ends with the team in control, both are
  in the same half, the gap is at most 10 s and the ball moved 3-60 m. These
  are the socceraction defaults for inferring dribbles.

Timing. An action belongs to the window of the time it was completed (a pass
at its own time, a carry at the time of the event that ends it). WhoScored
reports ``minute`` as whole minutes elapsed (0 at kick-off), FotMob reports
the interval ``(m-1, m]`` as minute ``m``; :func:`whoscored_window` converts
and then calls :func:`wpm.features.clock.event_window`, so the stoppage rules
are the project's own. Extra time and shoot-outs (periods 3+) are dropped.

The targets (goals per window) come from FotMob, whose clock runs a few
seconds behind WhoScored's: on 8,403 goals FotMob's minute equals WhoScored's
minute + 1 in 96.7% of cases but is one minute later in 1.3% (almost all with
WhoScored second >= 50). Such a goal can sit in window ``w`` for FotMob while
its build-up sits in ``w - 1`` for WhoScored, which would leak the build-up of
the very goal being predicted. Every WhoScored event is therefore placed in
windows by its time plus :data:`LAG_SECONDS` (60 s): conservative, it only
ever makes the xT features staler, never fresher.

Features at window ``w`` use only actions in windows ``< w``, exactly like the
xG columns in :mod:`wpm.features.windows`.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd

from .clock import FIRST_HALF_END, FULL_TIME, N_WINDOWS, TRAILING_XG_WINDOWS, event_window

ROOT = Path(__file__).resolve().parents[3]
GRID_PATH = ROOT / "data" / "external" / "open_xt_12x8_v1.json"
GRID_SOURCE = "https://karun.in/blog/data/open_xt_12x8_v1.json"

PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0

SET_PIECE_QUALIFIERS = {
    "ThrowIn",
    "CornerTaken",
    "FreekickTaken",
    "IndirectFreekickTaken",
    "GoalKick",
}
SHOT_TYPES = {"Goal", "SavedShot", "MissedShots", "ShotOnPost"}

# WhoScored events are placed in windows by their time plus this lag (see the
# module docstring): guards against FotMob's clock running behind WhoScored's.
LAG_SECONDS = 60.0

# Carry inference (socceraction's dribble defaults).
CARRY_MIN_M = 3.0
CARRY_MAX_M = 60.0
CARRY_MAX_SECONDS = 10.0

# Events after which the team clearly controls the ball at (end) location.
CONTROL_END_TYPES = {"Pass", "BallRecovery", "TakeOn", "BallTouch", "Interception"}
# Events whose start location is where a carry ends.
CARRY_END_TYPES = {"Pass", "TakeOn", "BallTouch", "Dispossessed"} | SHOT_TYPES
# Events that do not touch the ball: ignored when looking for the previous
# on-ball event. Everything else (either team) is treated as an on-ball event
# and breaks a carry unless it is the same team's control/carry-end event.
NON_BALL_TYPES = {
    "Start",
    "End",
    "FormationSet",
    "FormationChange",
    "SubstitutionOff",
    "SubstitutionOn",
    "Card",
    "CornerAwarded",
    "OffsideGiven",
    "OffsideProvoked",
    "Deleted event",
    "DeletedEvent",
    "Goal mouth",
    "PenaltyFaced",
    "ShieldBallOpp",
    "CrossNotClaimed",
    "Unknown",
}


# ------------------------------------------------------------------ the grid
@lru_cache(maxsize=1)
def load_grid(path: Optional[str] = None) -> np.ndarray:
    """(8 rows = width, 12 columns = length) array, attacking toward column 11."""
    grid = np.asarray(json.loads(Path(path or GRID_PATH).read_text()), dtype=float)
    if grid.shape != (8, 12):
        raise ValueError(f"expected an 8 x 12 grid, got {grid.shape}")
    return grid


def xt_value(x, y, grid: Optional[np.ndarray] = None) -> np.ndarray:
    """xT of WhoScored points (0-100, team attacking toward x = 100)."""
    grid = load_grid() if grid is None else grid
    rows, cols = grid.shape
    x = np.clip(np.asarray(x, dtype=float), 0.0, 100.0)
    y = np.clip(np.asarray(y, dtype=float), 0.0, 100.0)
    col = np.minimum((x / 100.0 * cols).astype(int), cols - 1)
    row = np.minimum((y / 100.0 * rows).astype(int), rows - 1)
    return grid[row, col]


# ------------------------------------------------------------------- timing
def whoscored_window(period: int, minute: int, second: float = 0.0, lag_seconds: float = 0.0) -> Optional[int]:
    """Window index of a WhoScored event, or ``None`` outside periods 1-2.

    WhoScored minute ``m`` is the interval ``[m, m+1)`` of elapsed time, i.e.
    FotMob minute ``m + 1``. First-half minutes from 45 and second-half
    minutes from 90 are added time (FotMob ``45+k`` / ``90+k``). With
    ``lag_seconds`` the event is treated as happening that much later (it can
    only move to a later window, never across into the other half).
    """
    if period not in (1, 2):
        return None
    m = int((int(minute) * 60 + float(second or 0) + float(lag_seconds)) // 60)
    if period == 1:
        if m >= FIRST_HALF_END:
            return event_window(1, FIRST_HALF_END, m - FIRST_HALF_END + 1)
        return event_window(1, m + 1, 0)
    if m >= FULL_TIME:
        return event_window(2, FULL_TIME, m - FULL_TIME + 1)
    return event_window(2, max(m, FIRST_HALF_END) + 1, 0)


# --------------------------------------------------------------- the events
def events_frame(payload: dict) -> pd.DataFrame:
    """Flat, time-ordered frame of a WhoScored ``matchCentreData`` payload."""
    home_id = payload["home"]["teamId"]
    away_id = payload["away"]["teamId"]
    rows = []
    for order, e in enumerate(payload.get("events", [])):
        quals = {q["type"]["displayName"] for q in e.get("qualifiers", [])}
        rows.append(
            {
                "order": order,
                "period": int(e.get("period", {}).get("value", 0)),
                "minute": int(e.get("minute", 0) or 0),
                "second": float(e.get("second", 0) or 0),
                "team_id": e.get("teamId"),
                "type": e.get("type", {}).get("displayName"),
                "successful": e.get("outcomeType", {}).get("displayName") == "Successful",
                "x": float(e.get("x", np.nan)),
                "y": float(e.get("y", np.nan)),
                "end_x": float(e["endX"]) if "endX" in e else np.nan,
                "end_y": float(e["endY"]) if "endY" in e else np.nan,
                "set_piece": bool(quals & SET_PIECE_QUALIFIERS),
                "own_goal": "OwnGoal" in quals,
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame = frame[frame["team_id"].isin([home_id, away_id])]
    frame = frame.assign(is_home=(frame["team_id"] == home_id).astype(int))
    frame["t"] = frame["minute"] * 60.0 + frame["second"]
    # Stable sort: WhoScored's list order breaks ties within a second.
    frame = frame.sort_values(["period", "t", "order"], kind="mergesort").reset_index(drop=True)
    frame["window"] = [
        whoscored_window(p, m, sec, LAG_SECONDS) for p, m, sec in zip(frame["period"], frame["minute"], frame["second"])
    ]
    # Without the lag: used only for the timing check and a sensitivity test.
    frame["window_nolag"] = [whoscored_window(p, m) for p, m in zip(frame["period"], frame["minute"])]
    return frame


def pass_actions(ev: pd.DataFrame, grid: Optional[np.ndarray] = None) -> pd.DataFrame:
    """Successful open-play passes valued on the grid."""
    m = (
        (ev["type"] == "Pass")
        & ev["successful"]
        & ~ev["set_piece"]
        & ev["end_x"].notna()
        & ev["window"].notna()
    )
    p = ev[m]
    value = xt_value(p["end_x"], p["end_y"], grid) - xt_value(p["x"], p["y"], grid)
    return pd.DataFrame(
        {
            "is_home": p["is_home"].to_numpy(),
            "window": p["window"].to_numpy().astype(int),
            "window_nolag": p["window_nolag"].to_numpy().astype(int),
            "kind": "pass",
            "xt": value,
        }
    )


def carry_actions(ev: pd.DataFrame, grid: Optional[np.ndarray] = None) -> pd.DataFrame:
    """Carries inferred between consecutive same-team on-ball events."""
    on = ev[~ev["type"].isin(NON_BALL_TYPES) & ev["period"].isin([1, 2])].reset_index(drop=True)
    if len(on) < 2:
        return _empty_actions()
    prev, nxt = on.iloc[:-1].reset_index(drop=True), on.iloc[1:].reset_index(drop=True)
    prev_end_x = np.where(prev["type"] == "Pass", prev["end_x"], prev["x"])
    prev_end_y = np.where(prev["type"] == "Pass", prev["end_y"], prev["y"])
    dx = (nxt["x"].to_numpy() - prev_end_x) * PITCH_LENGTH_M / 100.0
    dy = (nxt["y"].to_numpy() - prev_end_y) * PITCH_WIDTH_M / 100.0
    dist = np.hypot(dx, dy)
    gap = nxt["t"].to_numpy() - prev["t"].to_numpy()
    ok = (
        (prev["team_id"].to_numpy() == nxt["team_id"].to_numpy())
        & (prev["period"].to_numpy() == nxt["period"].to_numpy())
        & prev["type"].isin(CONTROL_END_TYPES).to_numpy()
        & prev["successful"].to_numpy()
        & ~prev["set_piece"].to_numpy()
        & nxt["type"].isin(CARRY_END_TYPES).to_numpy()
        & ~nxt["set_piece"].to_numpy()
        & (gap >= 0)
        & (gap <= CARRY_MAX_SECONDS)
        & (dist >= CARRY_MIN_M)
        & (dist <= CARRY_MAX_M)
        & np.isfinite(prev_end_x)
        & nxt["window"].notna().to_numpy()
    )
    value = xt_value(nxt["x"].to_numpy()[ok], nxt["y"].to_numpy()[ok], grid) - xt_value(
        prev_end_x[ok], prev_end_y[ok], grid
    )
    return pd.DataFrame(
        {
            "is_home": nxt["is_home"].to_numpy()[ok],
            "window": nxt["window"].to_numpy()[ok].astype(int),
            "window_nolag": nxt["window_nolag"].to_numpy()[ok].astype(int),
            "kind": "carry",
            "xt": value,
            "length_m": dist[ok],
        }
    )


def _empty_actions() -> pd.DataFrame:
    return pd.DataFrame({"is_home": [], "window": [], "window_nolag": [], "kind": [], "xt": []})


def match_actions(payload: dict, grid: Optional[np.ndarray] = None) -> pd.DataFrame:
    ev = events_frame(payload)
    if ev.empty:
        return _empty_actions()
    return pd.concat([pass_actions(ev, grid), carry_actions(ev, grid)], ignore_index=True)


# ---------------------------------------------------------------- features
# name -> (action kinds, positive-only, window column)
VARIANTS: Dict[str, tuple] = {
    "xt": (("pass", "carry"), False, "window"),
    "xtpos": (("pass", "carry"), True, "window"),
    "xtpass": (("pass",), False, "window"),
    "xtpasspos": (("pass",), True, "window"),
    # Sensitivity only (never a model feature): no timing guard.
    "xtnolag": (("pass", "carry"), False, "window_nolag"),
}


def _per_window(actions: pd.DataFrame, is_home: int, kinds: Iterable[str], positive: bool, window_col: str = "window") -> np.ndarray:
    a = actions[(actions["is_home"] == is_home) & actions["kind"].isin(list(kinds))]
    v = a["xt"].to_numpy(dtype=float)
    if positive:
        v = np.clip(v, 0.0, None)
    return np.bincount(a[window_col].to_numpy(dtype=int), weights=v, minlength=N_WINDOWS)[:N_WINDOWS]


def window_features(actions: pd.DataFrame, match_id=None) -> pd.DataFrame:
    """40 rows (20 windows x home/away) of start-of-window xT features.

    For every variant ``v``: ``v_for`` / ``v_against`` are the totals over
    windows ``< w``, and ``v_window`` the row team's total in windows
    ``w-2, w-1`` (the same trailing rule as ``xg_window``).
    """
    per = {
        (name, side): _per_window(actions, side, kinds, positive, window_col)
        for name, (kinds, positive, window_col) in VARIANTS.items()
        for side in (1, 0)
    }
    rows = []
    for w in range(N_WINDOWS):
        start = max(0, w - TRAILING_XG_WINDOWS)
        for side in (1, 0):
            row = {"match_id": match_id, "window_index": w, "is_home": side}
            for name in VARIANTS:
                own, opp = per[(name, side)], per[(name, 1 - side)]
                row[f"{name}_for"] = float(own[:w].sum())
                row[f"{name}_against"] = float(opp[:w].sum())
                row[f"{name}_window"] = float(own[start:w].sum())
            rows.append(row)
    return pd.DataFrame(rows)


def goals_by_window(ev: pd.DataFrame, window_col: str = "window_nolag") -> np.ndarray:
    """(2, 20) goals per window for (away, home), own goals credited to the
    other team. Used only to check timing against FotMob, never as a feature."""
    out = np.zeros((2, N_WINDOWS), dtype=int)
    g = ev[(ev["type"] == "Goal") & ev[window_col].notna()]
    for side, own_goal, w in zip(g["is_home"], g["own_goal"], g[window_col]):
        scorer = (1 - side) if own_goal else side
        out[int(scorer), int(w)] += 1
    return out

