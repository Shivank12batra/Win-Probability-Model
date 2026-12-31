"""The match clock: one definition of the time axis, shared by training and serving.

The window grid is fixed and independent of what happens in the match. Every
match always emits the same 20 windows (x 2 teams):

======  ==========  ====================================================
index   period      window
======  ==========  ====================================================
0-8     1           first-half regular play, starting 0', 5', ... 40'
9       1           first-half stoppage time
10-18   2           second-half regular play, starting 45', 50', ... 85'
19      2           second-half stoppage time
======  ==========  ====================================================

FotMob reports a goal in minute ``m`` as the interval ``(m-1, m]``. A regular
event therefore belongs to window ``ceil(m / 5) - 1`` of its half, clamped to
that half's nine regular windows (minute 0 lands in the first window). Any
event with announced added time, and any second-half event with minute > 90,
belongs to the half's stoppage window; the stoppage window absorbs everything
that happens after the announced added time.

Everything here is deterministic and uses only information available at the
start of the window it describes. In particular the match length is never
used: stoppage time is represented by its *announced* value, or a season-aware
expected value before the announcement, plus a fixed overrun.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

# Fixed grid.
WINDOW_MINUTES = 5
REGULAR_WINDOWS_PER_HALF = 9
FIRST_HALF_STOPPAGE = 9
SECOND_HALF_STOPPAGE = 19
N_WINDOWS = 20
FIRST_HALF_END = 45
FULL_TIME = 90
TRAILING_XG_WINDOWS = 2

# Season the live code serves. Live serving has no match row to read a season
# from, so it passes this constant to the functions below.
SERVING_SEASON = 2026

# Median announced added time per half, per season. Season ``s`` uses the
# median over season ``s - 1``'s matches, i.e. the value is fixed before the
# season starts and uses no outcome. 2020 uses its own median (no earlier
# data) and 2026 uses 2025 (2026 is not complete). Recomputed by
# ``scripts/estimate_expected_added.py`` (11,239 raw payloads; source =
# data/processed/matches.parquet ``season``); hard-coded here so training and
# live serving agree without a data dependency.
#
#   season  source  half 1 (n)      half 2 (n)
#   2020    2020    2.0 (1,388)     4.0 (1,740)
#   2021    2020    2.0 (1,388)     4.0 (1,740)
#   2022    2021    2.0 (1,522)     4.0 (1,744)
#   2023    2022    2.0 (1,606)     4.0 (1,763)
#   2024    2023    3.0 (1,646)     5.0 (1,726)
#   2025    2024    2.0 (1,654)     5.0 (1,719)
#   2026    2025    2.0 (1,676)     5.0 (1,724)
#
# Second-half announcements are common; first-half announcements are missing
# for roughly one match in six, which is why an expected value is needed.
EXPECTED_ADDED_BY_SEASON: Dict[int, Dict[int, float]] = {
    2020: {1: 2.0, 2: 4.0},
    2021: {1: 2.0, 2: 4.0},
    2022: {1: 2.0, 2: 4.0},
    2023: {1: 2.0, 2: 4.0},
    2024: {1: 3.0, 2: 5.0},
    2025: {1: 2.0, 2: 5.0},
    2026: {1: 2.0, 2: 5.0},
}

# Play continues past the announced added time. Mean actual stoppage minus
# announced, per half, over 2020-2022 standard-time matches with timestamps
# (``header.status.halfs``; n=4,511 first half, 5,244 second half).
# Recomputed by ``scripts/estimate_expected_added.py``.
OVERRUN: Dict[int, float] = {
    1: 0.54,
    2: 0.78,
}


# --------------------------------------------------------------------- windows
def window_period(window_index: int) -> int:
    """Period (1 or 2) of a window index."""
    return 1 if window_index <= FIRST_HALF_STOPPAGE else 2


def in_stoppage(window_index: int) -> int:
    """1 for a half's stoppage window, else 0."""
    return int(window_index in (FIRST_HALF_STOPPAGE, SECOND_HALF_STOPPAGE))


def window_start_minute(window_index: int) -> int:
    """Wall-clock minute at which a window starts (45' for 9, 90' for 19)."""
    if window_index <= FIRST_HALF_STOPPAGE:
        if window_index == FIRST_HALF_STOPPAGE:
            return FIRST_HALF_END
        return WINDOW_MINUTES * window_index
    if window_index == SECOND_HALF_STOPPAGE:
        return FULL_TIME
    return FIRST_HALF_END + WINDOW_MINUTES * (window_index - 10)


def window_start_clock(window_index: int) -> float:
    """Continuous clock at the start of a window, in minutes played.

    First-half stoppage starts at 45', the second half at 90'; regular windows
    start at their nominal minute.
    """
    return float(window_start_minute(window_index))


def event_window(period: int, minute: float, added: float = 0) -> int:
    """Window index for an event.

    ``period`` is 1 or 2, ``minute`` the FotMob minute and ``added`` the
    announced added minute (``overloadTime``). A first-half event is any event
    with ``minute <= 45`` whatever its added time; a shot's own ``period`` field
    is authoritative and should be passed through here.
    """
    minute = float(minute or 0)
    added = float(added or 0)
    if period == 1:
        stoppage = FIRST_HALF_STOPPAGE
        base = 0
        regular_end = FIRST_HALF_END
    else:
        stoppage = SECOND_HALF_STOPPAGE
        base = 10
        regular_end = FULL_TIME

    if added > 0:
        return stoppage
    if minute > regular_end:
        # A second-half event after 90' without an added minute still belongs
        # to the second-half stoppage window.
        return stoppage

    relative = max(0.0, minute - (0 if period == 1 else FIRST_HALF_END))
    index = int(math.ceil(relative / WINDOW_MINUTES)) - 1
    return base + max(0, min(REGULAR_WINDOWS_PER_HALF - 1, index))


def shot_window(period: object, minute: float, added: float = 0) -> int:
    """Window index for a shot, using its ``period`` field when available."""
    if isinstance(period, str):
        label = period.strip().lower()
        half = 1 if label.startswith("first") else 2 if label.startswith("second") else None
        if half is None:
            half = 1 if float(minute or 0) <= FIRST_HALF_END else 2
        return event_window(half, minute, added)
    if period is not None and not (isinstance(period, float) and math.isnan(period)):
        try:
            return event_window(1 if int(period) == 1 else 2, minute, added)
        except (TypeError, ValueError):
            pass
    half = 1 if float(minute or 0) <= FIRST_HALF_END else 2
    return event_window(half, minute, added)


def event_clock(period: int, minute: float, added: float = 0) -> float:
    """Continuous clock used for duration features.

    First-half events are capped at 45' and ignore added time; second-half
    events are ``minute + added``. This is approximate on purpose: it keeps
    stoppage time contained inside its half and never uses future information.
    """
    minute = float(minute or 0)
    added = float(added or 0)
    if period == 1:
        return min(minute, float(FIRST_HALF_END))
    return minute + added


# --------------------------------------------------------------- stoppage time
def expected_added(half: int, season: int) -> float:
    """Expected announced added minutes for a half, before the announcement.

    ``season`` is the season start year (2020 means 2020/21) and is required:
    the expectation is season-aware and derived from the previous season, so a
    silent default would quietly use the wrong value for older matches.
    """
    half = int(half)
    try:
        row = EXPECTED_ADDED_BY_SEASON[int(season)]
    except KeyError:
        raise ValueError(
            f"no expected added time for season {season!r}; known seasons: "
            f"{sorted(EXPECTED_ADDED_BY_SEASON)}"
        ) from None
    return float(row[half])


def expected_stoppage(half: int, season: int) -> float:
    """Expected minutes of stoppage: the expectation plus the overrun."""
    return expected_added(half, season) + float(OVERRUN.get(int(half), 0.0))


# Announced stoppage above this many minutes is treated as corrupt metadata:
# values like 47, 60, 70 and 71 appear a handful of times in the archive and
# would otherwise create absurd 70-minute "stoppage" windows. Genuine long
# stoppages (up to 21 minutes in this data) are kept.
MAX_PLAUSIBLE_ADDED = 25.0


def announced_added_from_events(events) -> Dict[int, Optional[float]]:
    """Announced added minutes per half from parsed ``AddedTime`` events.

    Returns ``{1: minutes_or_None, 2: minutes_or_None}``. The first entry comes
    from the event at minute 45, the second from the event at minute 90. This is
    the only place that knows how the announcement is stored, so the training
    builder and live serving cannot disagree.

    Implausible values (above :data:`MAX_PLAUSIBLE_ADDED`) are discarded and
    treated as missing. When the feed repeats the event, the smallest plausible
    value wins (a duplicated ``8`` and ``71`` is a known corruption pattern).
    """
    import pandas as pd

    out: Dict[int, Optional[float]] = {1: None, 2: None}
    if events is None or len(events) == 0:
        return out
    columns = getattr(events, "columns", [])
    if "type" not in columns or "minutes_added_input" not in columns:
        return out
    added = events[events["type"] == "AddedTime"]
    if added.empty:
        return out
    minutes = pd.to_numeric(added.get("minute"), errors="coerce")
    values = pd.to_numeric(added["minutes_added_input"], errors="coerce")
    for half, marker in ((1, 45), (2, 90)):
        subset = values[minutes == marker].dropna()
        subset = subset[(subset > 0) & (subset <= MAX_PLAUSIBLE_ADDED)]
        if not subset.empty:
            out[half] = float(subset.min())
    return out


def announced_for_window(
    window_index: int, announced: Optional[Dict[int, Optional[float]]]
) -> Optional[float]:
    """The announced added time of the window's half, if the window is its
    stoppage window and the value is known."""
    if not in_stoppage(window_index) or not announced:
        return None
    value = announced.get(window_period(window_index))
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(value):
        return None
    return value


def exposure_minutes(
    window_index: int,
    announced: Optional[Dict[int, Optional[float]]] = None,
    *,
    season: int,
) -> float:
    """Minutes of play represented by a window.

    Regular windows are five minutes. A stoppage window is the announced added
    time plus the overrun (:data:`OVERRUN`), because play continues past the
    announcement. When FotMob published no announcement, the absence is known
    at the start of that stoppage window and the half is imputed as announced
    ``0`` (the EDA shows such halves have almost no stoppage), leaving the
    overrun as the only exposure. ``announced_missing`` flags that case.
    """
    if not in_stoppage(window_index):
        return float(WINDOW_MINUTES)
    half = window_period(window_index)
    overrun = float(OVERRUN.get(half, 0.0))
    value = announced_for_window(window_index, announced)
    return (float(value) if value is not None else 0.0) + overrun


def announced_missing(
    window_index: int, announced: Optional[Dict[int, Optional[float]]] = None
) -> int:
    """1 when a stoppage window's announced added time was missing."""
    if not in_stoppage(window_index):
        return 0
    return int(announced_for_window(window_index, announced) is None)


def time_remaining(
    window_index: int,
    announced_added_current_half: Optional[float] = None,
    *,
    season: int,
) -> float:
    """Expected minutes of play left from the start of a window.

    Before a half's announcement its season-aware expected added time plus the
    overrun is used; from that half's stoppage window onwards the announced
    value plus the overrun is used (announced ``0`` when the announcement is
    missing). Half-time contributes zero. In the first half the whole second
    half is included.
    """
    half = window_period(window_index)
    announced = None
    if announced_added_current_half is not None:
        try:
            value = float(announced_added_current_half)
        except (TypeError, ValueError):
            value = None
        if value is not None and not math.isnan(value):
            announced = value

    overrun = float(OVERRUN.get(half, 0.0))
    if half == 1:
        if window_index == FIRST_HALF_STOPPAGE:
            first_left = (announced if announced is not None else 0.0) + overrun
        else:
            first_left = float(
                FIRST_HALF_END - window_start_minute(window_index)
            ) + expected_stoppage(1, season)
        # The second half has not started, so its expectation applies.
        return first_left + float(FIRST_HALF_END) + expected_stoppage(2, season)

    if window_index == SECOND_HALF_STOPPAGE:
        return (announced if announced is not None else 0.0) + overrun
    return float(FULL_TIME - window_start_minute(window_index)) + expected_stoppage(
        2, season
    )


# --------------------------------------------------------------- extra time
def has_extra_time(events=None, shots=None) -> bool:
    """Detect a match that went to extra time from parsed events/shots.

    League matches never have extra time. Any shot period other than
    FirstHalf/SecondHalf, any shot or event minute > 90, or an ET marker on a
    ``Half`` event means the payload is not a plain 90-minute match.
    """
    if shots is not None and len(shots):
        if "period" in shots.columns:
            periods = {
                str(value).strip().lower()
                for value in shots["period"].dropna().unique()
            }
            if periods - {"firsthalf", "secondhalf"}:
                return True
        if "min" in shots.columns:
            minutes = _numeric(shots["min"])
            if (minutes > FULL_TIME).any():
                return True
    if events is not None and len(events):
        if "minute" in events.columns:
            minutes = _numeric(events["minute"])
            if (minutes > FULL_TIME).any():
                return True
        if "half_str_short" in events.columns:
            labels = {str(value).upper() for value in events["half_str_short"].dropna()}
            if any(label.startswith("ET") for label in labels):
                return True
    return False


def _numeric(values):
    import pandas as pd

    return pd.to_numeric(values, errors="coerce").fillna(0.0)
