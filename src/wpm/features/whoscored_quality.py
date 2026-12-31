"""Data-quality checks for a WhoScored match file against its FotMob match.

Every feature built from WhoScored events must pass a match through
:func:`check_match` first and use only matches whose status is ``"ok"``.
The rules were fixed before any model was run (reports/xt.md):

- ``score_mismatch``: the final score disagrees (wrong match mapped).
- ``goal_timing``: after the timing guard (events shifted ``xt.LAG_SECONDS``
  later) a WhoScored goal still lands in an earlier window than FotMob's, or
  the goal counts differ (broken clock or missing events). An early goal
  would let its own build-up count as "before" the window being predicted.
- ``incomplete_events``: a regular window (0-8, 10-18) has no events at all
  (truncated file or a missing stretch of the match).

``truth`` is the FotMob side: ``date`` (YYYY-MM-DD), ``home``, ``away``,
``fg_h``/``fg_a`` (final goals) and ``gw_h``/``gw_a`` (goals per window, 20 each).
"""

from __future__ import annotations

import difflib
import re
import unicodedata

import numpy as np
import pandas as pd

from . import xt

STOPPAGE_WINDOWS = (9, 19)


def _norm(name: str) -> str:
    name = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    name = re.sub(r"\b(fc|cf|ac|as|sc|ss|us|afc|ssc|rc|sv|vfl|vfb|tsg|fsv|1\.|ogc|rcd|ud|cd|sd|ca|real|club)\b", " ", name)
    return re.sub(r"[^a-z0-9]", "", name)


def name_similarity(a: str, b: str) -> float:
    a, b = _norm(a), _norm(b)
    if not a or not b:
        return 0.0
    if a in b or b in a:
        return 1.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def goal_window_shift(ws: np.ndarray, fm: np.ndarray) -> str:
    """Per-goal comparison of WhoScored and FotMob goal windows.

    Returns '' when identical, 'count' when a team's goal count differs, else
    'early<k>'/'late<k>': k goals whose WhoScored window is earlier/later than
    FotMob's (k-th goal of a team matched to its k-th goal). Early goals are
    the leakage risk.
    """
    if (ws == fm).all():
        return ""
    early = late = 0
    for side in range(2):
        a = np.repeat(np.arange(len(ws[side])), ws[side])
        b = np.repeat(np.arange(len(fm[side])), fm[side])
        if len(a) != len(b):
            return "count"
        early += int((a < b).sum())
        late += int((a > b).sum())
    return "+".join(t for t in (f"early{early}" if early else "", f"late{late}" if late else "") if t)


def check_match(payload: dict, ev: pd.DataFrame, truth: dict) -> dict:
    """Diagnostics plus ``status`` ('ok' or the first rule that failed)."""
    ft = str(payload.get("ftScore") or payload.get("score") or "")
    try:
        ws_h, ws_a = [int(v) for v in ft.split(":")]
    except ValueError:
        ws_h = ws_a = -1
    rec = dict(
        ws_home=payload["home"].get("name"),
        ws_away=payload["away"].get("name"),
        ws_date=str(payload.get("startDate", ""))[:10],
        ws_score=f"{ws_h}-{ws_a}",
        fm_score=f"{truth['fg_h']}-{truth['fg_a']}",
        name_sim=min(
            name_similarity(payload["home"].get("name"), truth["home"]),
            name_similarity(payload["away"].get("name"), truth["away"]),
        ),
        date_ok=str(payload.get("startDate", ""))[:10] == truth["date"],
        score_ok=(ws_h == truth["fg_h"]) and (ws_a == truth["fg_a"]),
        max_period=int(payload.get("maxPeriod") or 0),
    )
    fm = np.vstack([truth["gw_a"], truth["gw_h"]])
    goals = xt.goals_by_window(ev, "window_nolag")
    lagged = xt.goals_by_window(ev, "window")
    rec["ws_goals"] = int(goals.sum())
    rec["goal_windows_equal"] = bool((goals == fm).all())
    rec["goal_window_shift"] = goal_window_shift(goals, fm)
    rec["goal_window_shift_lagged"] = goal_window_shift(lagged, fm)
    counts = ev["window_nolag"].dropna().astype(int).value_counts().reindex(range(20), fill_value=0)
    rec["min_regular_window_events"] = int(counts.drop(list(STOPPAGE_WINDOWS)).min())

    if not rec["score_ok"]:
        rec["status"] = "score_mismatch"
    elif rec["goal_window_shift_lagged"] == "count" or "early" in rec["goal_window_shift_lagged"]:
        rec["status"] = "goal_timing"
    elif rec["min_regular_window_events"] == 0:
        rec["status"] = "incomplete_events"
    else:
        rec["status"] = "ok"
    return rec
