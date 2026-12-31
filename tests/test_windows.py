import glob
import gzip
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wpm.features.clock import event_window, shot_window
from wpm.features.windows import add_windowed_xg, build_windows
from wpm.ingest.fotmob import FotMob

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "fotmob"


def _events():
    return pd.DataFrame(
        [
            {"type": "Goal", "minute": 12, "added": 0, "is_home": True, "card": None},
            {"type": "Card", "minute": 30, "added": 0, "is_home": True, "card": "Red"},
            {"type": "Goal", "minute": 67, "added": 0, "is_home": False, "card": None},
            {"type": "Goal", "minute": 45, "added": 2, "is_home": True, "card": None},
            {"type": "AddedTime", "minute": 45, "added": None, "is_home": None,
             "card": None, "minutes_added_input": 3},
            {"type": "AddedTime", "minute": 90, "added": None, "is_home": None,
             "card": None, "minutes_added_input": 5},
            {"type": "Goal", "minute": 90, "added": 3, "is_home": False, "card": None},
        ]
    )


def _shots():
    return pd.DataFrame(
        [
            {"teamId": 1, "min": 5, "minAdded": 0, "expectedGoals": 0.1, "period": "FirstHalf"},
            {"teamId": 2, "min": 20, "minAdded": 0, "expectedGoals": 0.3, "period": "FirstHalf"},
            {"teamId": 1, "min": 66, "minAdded": 0, "expectedGoals": 0.5, "period": "SecondHalf"},
            {"teamId": 2, "min": 45, "minAdded": 2, "expectedGoals": 0.2, "period": "FirstHalf"},
        ]
    )


ANNOUNCED = {1: 3.0, 2: 5.0}
SEASON = 2026
OVERRUN = {1: 0.54, 2: 0.78}


def _frame(events=None, shots=None, announced=ANNOUNCED):
    frame = build_windows(
        "Home", "Away", 1, 2,
        _events() if events is None else events,
        _shots() if shots is None else shots,
        announced_added=announced,
        season=SEASON,
    )
    return add_windowed_xg(frame, _shots() if shots is None else shots, 1, 2)


def test_row_count_is_fixed_at_forty():
    frame = _frame()
    assert len(frame) == 40  # 20 windows x 2 teams
    assert set(frame["team"]) == {"Home", "Away"}
    assert sorted(frame["window_index"].unique()) == list(range(20))
    assert (frame.groupby("window_index").size() == 2).all()


def test_window_metadata():
    frame = _frame()
    home = frame[frame["is_home"]].set_index("window_index")
    assert home.loc[9, "minute"] == 45
    assert home.loc[9, "period"] == 1
    assert home.loc[9, "in_stoppage"] == 1
    assert home.loc[9, "announced_added"] == 3.0
    assert home.loc[10, "minute"] == 45
    assert home.loc[10, "period"] == 2
    assert home.loc[10, "in_stoppage"] == 0
    assert np.isnan(home.loc[10, "announced_added"])
    assert home.loc[19, "minute"] == 90
    assert home.loc[19, "announced_added"] == 5.0
    assert home.loc[0, "exposure_minutes"] == 5
    assert home.loc[9, "exposure_minutes"] == 3.0 + OVERRUN[1]
    assert home.loc[19, "exposure_minutes"] == 5.0 + OVERRUN[2]
    assert home.loc[9, "announced_missing"] == 0


def test_announced_missing_is_imputed():
    frame = _frame(announced={1: None, 2: None})
    home = frame[frame["is_home"]].set_index("window_index")
    assert home.loc[9, "announced_added"] != home.loc[9, "announced_added"]  # NaN
    assert home.loc[9, "announced_missing"] == 1
    # The absence is known at the stoppage window: announced 0 + the overrun.
    assert home.loc[9, "exposure_minutes"] == OVERRUN[1]
    assert home.loc[19, "exposure_minutes"] == OVERRUN[2]
    assert home.loc[19, "minutes_remaining"] == OVERRUN[2]


def test_minutes_remaining_uses_the_match_season():
    def remaining(season):
        frame = build_windows(
            "Home", "Away", 1, 2, _events(), _shots(),
            announced_added=ANNOUNCED, season=season,
        )
        home = frame[frame["is_home"]].set_index("window_index")
        return home["minutes_remaining"]

    # 2024 uses the 2023 median (3.0 first half), 2026 uses 2025 (2.0).
    assert remaining(2024).loc[8] == pytest.approx(
        5 + 3.0 + OVERRUN[1] + 45 + 5.0 + OVERRUN[2]
    )
    assert remaining(2026).loc[8] == pytest.approx(
        5 + 2.0 + OVERRUN[1] + 45 + 5.0 + OVERRUN[2]
    )
    assert remaining(2024).loc[0] > remaining(2026).loc[0]
    # Both seasons share the 5.0 second-half expectation.
    assert remaining(2024).loc[18] == remaining(2026).loc[18] == pytest.approx(
        5 + 5.0 + OVERRUN[2]
    )


def test_own_goals_are_not_shots():
    own_goal = pd.DataFrame(
        [
            {"teamId": 2, "min": 20, "minAdded": 0, "expectedGoals": 0.4,
             "period": "FirstHalf", "eventType": "Goal", "isOwnGoal": True},
            {"teamId": 1, "min": 30, "minAdded": 0, "expectedGoals": 0.2,
             "period": "FirstHalf", "eventType": "Goal", "isOwnGoal": True},
        ]
    )
    shots = pd.concat([_shots(), own_goal], ignore_index=True)
    frame = _frame(shots=shots)
    home = frame[frame["is_home"]].set_index("window_index")
    away = frame[~frame["is_home"]].set_index("window_index")
    # Home has two real shots (5', 0.1 and 66', 0.5); the 30' own goal is
    # attributed to the away team (the conceding side) and is not a home shot,
    # so 25-30' shows one shot instead of two.
    assert home.loc[5, "shots_for"] == 1
    assert home.loc[19, "shots_for"] == 2
    assert away.loc[19, "shots_for"] == 2  # 20' and 45+2
    assert abs(home.loc[19, "xg_for"] - 0.6) < 1e-9
    assert abs(away.loc[19, "xg_for"] - 0.5) < 1e-9
    assert home.loc[19, "shots_against"] == 2
    assert abs(home.loc[19, "xg_against"] - 0.5) < 1e-9
    # The trailing xG window excludes own goals too: index 8-9 has only the
    # away 45+2 shot.
    assert abs(home.loc[10, "xg_window"] - 0.0) < 1e-9
    assert abs(away.loc[10, "xg_window"] - 0.2) < 1e-9


def test_first_half_stoppage_goal_stays_in_window_nine():
    frame = _frame()
    home = frame[frame["is_home"]].set_index("window_index")
    # The 45+2 goal is first-half stoppage: target 9, not the 45-50 window.
    assert home.loc[9, "target_goals"] == 1
    assert home.loc[10, "target_goals"] == 0
    # It is on the scoreboard for every second-half row.
    assert home.loc[10, "score_diff"] == 2
    assert home.loc[10, "half_time_score_diff"] == 2


def test_score_state_is_backward_looking():
    frame = _frame()
    home = frame[(frame["team"] == "Home") & (frame["window_index"] == 3)].iloc[0]
    # 0-15' has the 12' goal; the 45+2 and 90+3 goals must not be visible.
    assert home["score_diff"] == 1
    assert home["total_goals"] == 1
    away = frame[(frame["team"] == "Away") & (frame["window_index"] == 3)].iloc[0]
    assert away["score_diff"] == -1


def test_target_only_counts_goals_in_window():
    frame = _frame()
    home = frame[frame["is_home"]].set_index("window_index")
    assert home.loc[2, "target_goals"] == 1  # 12'
    away = frame[~frame["is_home"]].set_index("window_index")
    assert away.loc[14, "target_goals"] == 1  # 67'
    assert away.loc[19, "target_goals"] == 1  # 90+3'


def test_red_card_is_cumulative():
    frame = _frame()
    home = frame[frame["is_home"]].set_index("window_index")
    assert home.loc[5, "red_diff"] == 0  # window starting 25'
    assert home.loc[6, "red_diff"] == 1  # window starting 30'
    assert home.loc[6, "red_minutes_elapsed"] == 0


def test_xg_uses_only_past_shots():
    frame = _frame()
    row = frame[(frame["team"] == "Home") & (frame["window_index"] == 2)].iloc[0]
    assert abs(row["xg_for"] - 0.1) < 1e-9
    assert row["xg_against"] == 0.0
    # The 45+2 shot is not visible at 45', but is in the half-time score window.
    second = frame[(frame["team"] == "Away") & (frame["window_index"] == 10)].iloc[0]
    assert abs(second["xg_for"] - 0.5) < 1e-9


def test_windowed_xg_uses_previous_two_window_indices():
    frame = _frame()
    home = frame[frame["is_home"]].set_index("window_index")
    assert home.loc[2, "xg_window"] == 0.1  # index 0 (5'), not 1
    assert home.loc[3, "xg_window"] == 0.0  # index 0 dropped from the trailing pair
    assert home.loc[16, "xg_window"] == 0.5  # index 14 (66') inside w-2..w-1
    assert home.loc[14, "xg_window"] == 0.0  # the shot in this window is not a feature


def test_f1_regression_late_goal_does_not_change_window_existence():
    no_goals = _events().iloc[0:0].copy()
    late = pd.concat(
        [
            no_goals,
            pd.DataFrame(
                [{"type": "Goal", "minute": 90, "added": 9, "is_home": True, "card": None}]
            ),
        ],
        ignore_index=True,
    )
    frame_a = _frame(events=no_goals)
    frame_b = _frame(events=late)
    assert len(frame_a) == len(frame_b) == 40
    assert (
        frame_a[frame_a["is_home"]]["window_index"].tolist()
        == frame_b[frame_b["is_home"]]["window_index"].tolist()
    )
    # The late goal is a target in window 19 only; the two frames must agree on
    # every window before it.
    assert frame_b[(frame_b["is_home"]) & (frame_b["window_index"] == 19)][
        "target_goals"
    ].iloc[0] == 1
    assert frame_a[(frame_a["is_home"]) & (frame_a["window_index"] == 19)][
        "target_goals"
    ].iloc[0] == 0


def _known_at(events, shots, k):
    """Filter raw events/shots to those belonging to windows before ``k``."""
    events = events.copy()
    minute = pd.to_numeric(events.get("minute"), errors="coerce").fillna(0.0)
    added = pd.to_numeric(events.get("added"), errors="coerce").fillna(0.0)
    periods = np.where(minute <= 45, 1, 2)
    keep = [
        event_window(period, m, a) < k
        for period, m, a in zip(periods, minute, added)
    ]
    shots = shots.copy()
    if not shots.empty:
        smin = pd.to_numeric(shots.get("min"), errors="coerce").fillna(0.0)
        sadd = pd.to_numeric(shots.get("minAdded"), errors="coerce").fillna(0.0)
        periods = shots.get("period")
        keep_shots = [
            shot_window(p, m, a) < k for p, m, a in zip(periods, smin, sadd)
        ]
        shots = shots[keep_shots]
    return events[keep], shots


def _announced_at(announced, k):
    return {
        1: announced.get(1) if k >= 9 else None,
        2: announced.get(2) if k >= 19 else None,
    }


def _assert_no_leak(events, shots, announced):
    full = _frame(events=events, shots=shots, announced=announced)
    columns = [c for c in full.columns if c != "target_goals"]
    for k in range(20):
        known_events, known_shots = _known_at(events, shots, k)
        truncated = _frame(
            events=known_events, shots=known_shots,
            announced=_announced_at(announced, k),
        )
        key = ["window_index", "is_home"]
        expected = (
            full[full["window_index"] <= k][columns]
            .sort_values(key)
            .reset_index(drop=True)
        )
        actual = (
            truncated[truncated["window_index"] <= k][columns]
            .sort_values(key)
            .reset_index(drop=True)
        )
        pd.testing.assert_frame_equal(
            expected, actual, check_dtype=False, check_like=False
        )


def test_truncation_synthetic():
    _assert_no_leak(_events(), _shots(), ANNOUNCED)


def _real_payloads(limit=50):
    files = sorted(glob.glob(str(RAW / "*" / "details.json.gz")))
    if not files:
        pytest.skip("no raw FotMob payloads available")
    random.Random(42).shuffle(files)
    return files[:limit]


def test_truncation_real_matches():
    client = FotMob()
    checked = 0
    for path in _real_payloads(50):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            details = json.load(handle)
        events = client.events_from_details(details)
        shots = client.shots_from_details(details)
        if events.empty:
            continue
        announced = client.announced_added(events)
        _assert_no_leak(events, shots, announced)
        checked += 1
    assert checked > 0
