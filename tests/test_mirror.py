"""The mirror test: one window is one moment seen from both sides.

The two rows of a (match, window) are the same instant from opposite
perspectives, so every team-relative column must flip sign or swap with its
counterpart, and every match-level column must be identical. If this fails, a
feature is leaking the home/away orientation into the model.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wpm.features.windows import add_windowed_xg, build_windows

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "processed" / "model_dataset.parquet"
TOL = 1e-6

# (own column, opponent-facing column): own == opponent row's counterpart.
OPPOSITE = [
    ("goals_for", "goals_against"),
    ("xg_for", "xg_against"),
    ("shots_for", "shots_against"),
    ("elo_for", "elo_against"),
    ("final_goals_for", "final_goals_against"),
    ("goals_remaining_for", "goals_remaining_against"),
]

# Team-relative features: exact negatives.
NEGATED = [
    "score_diff",
    "red_diff",
    "yellow_diff",
    "subs_made_diff",
    "xg_diff",
    "elo_diff",
]

# Match-level columns: identical on both rows.
SHARED = ["total_goals", "window_index", "minutes_remaining", "outcome", "phase"]


def _split(frame: pd.DataFrame, keys):
    home = frame[frame["is_home"]].set_index(keys).sort_index()
    away = frame[~frame["is_home"]].set_index(keys).sort_index()
    assert home.index.equals(away.index), "home and away rows cover different windows"
    return home, away


def _numeric(series: pd.Series) -> np.ndarray:
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)


def _nan_pairs(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.isnan(a) & np.isnan(b)


def _assert_negatives(home: pd.DataFrame, away: pd.DataFrame, column: str) -> None:
    a, b = _numeric(home[column]), _numeric(away[column])
    both_nan = _nan_pairs(a, b)
    bad = ~both_nan & ~(np.abs(a + b) <= TOL)
    assert not bad.any(), (
        f"{column}: {int(bad.sum())} of {len(a):,} windows are not exact negatives"
    )


def _assert_equal(home: pd.DataFrame, away: pd.DataFrame, column: str) -> None:
    left, right = home[column], away[column]
    if pd.api.types.is_numeric_dtype(left) and pd.api.types.is_numeric_dtype(right):
        a, b = _numeric(left), _numeric(right)
        bad = ~_nan_pairs(a, b) & ~(np.abs(a - b) <= TOL)
    else:
        a, b = left.to_numpy(), right.to_numpy()
        same = (a == b) | (left.isna().to_numpy() & right.isna().to_numpy())
        bad = ~same
    assert not bad.any(), (
        f"{column}: {int(bad.sum())} of {len(left):,} windows differ between rows"
    )


def _assert_cross(
    home: pd.DataFrame, away: pd.DataFrame, own: str, other: str
) -> None:
    a, b = _numeric(home[own]), _numeric(away[other])
    bad = ~_nan_pairs(a, b) & ~(np.abs(a - b) <= TOL)
    assert not bad.any(), (
        f"{own} != the other row's {other} in {int(bad.sum())} of {len(a):,} windows"
    )


def _assert_mirror(frame: pd.DataFrame, keys) -> None:
    columns = set(frame.columns)
    checked_negated = [c for c in NEGATED if c in columns]
    checked_opposite = [pair for pair in OPPOSITE if pair[0] in columns]
    checked_shared = [c for c in SHARED if c in columns]
    assert "score_diff" in checked_negated
    assert ("goals_for", "goals_against") in checked_opposite

    home, away = _split(frame, keys)
    for column in checked_negated:
        _assert_negatives(home, away, column)
    for own, other in checked_opposite:
        _assert_cross(home, away, own, other)
    for column in checked_shared:
        # Keys such as window_index are folded into the index by ``_split``;
        # the index-equality check there proves both rows carry the same value.
        if column in home.columns:
            _assert_equal(home, away, column)


def test_mirror_real_dataset():
    if not DATASET.exists():
        pytest.skip(f"{DATASET} has not been built")
    frame = pd.read_parquet(DATASET)
    assert not frame.empty

    keys = ["match_id", "window_index"]
    sizes = frame.groupby(keys).size()
    assert (sizes == 2).all(), (
        f"{int((sizes != 2).sum())} windows do not have exactly 2 rows"
    )
    home_rows = frame.groupby(keys)["is_home"].sum()
    assert (home_rows == 1).all(), (
        f"{int((home_rows != 1).sum())} windows are not one home + one away row"
    )

    required = set(NEGATED) | {c for pair in OPPOSITE for c in pair} | set(SHARED)
    missing = required - set(frame.columns)
    assert not missing, f"model_dataset.parquet is missing columns: {sorted(missing)}"

    _assert_mirror(frame, keys)

    home, _ = _split(frame, keys)
    goals_for = _numeric(home["final_goals_for"])
    goals_against = _numeric(home["final_goals_against"])
    expected = np.where(
        goals_for > goals_against, 0, np.where(goals_for == goals_against, 1, 2)
    )
    outcome = _numeric(home["outcome"])
    bad = outcome != expected
    assert not bad.any(), (
        f"outcome disagrees with the final score in {int(bad.sum())} home rows"
    )


def _synthetic_frame() -> pd.DataFrame:
    events = pd.DataFrame(
        [
            {"type": "Goal", "minute": 12, "added": 0, "is_home": True, "card": None},
            {"type": "Card", "minute": 30, "added": 0, "is_home": True, "card": "Red"},
            {"type": "Card", "minute": 33, "added": 0, "is_home": False, "card": "Yellow"},
            {"type": "Substitution", "minute": 60, "added": 0, "is_home": False, "card": None},
            {"type": "Goal", "minute": 67, "added": 0, "is_home": False, "card": None},
            {"type": "Goal", "minute": 45, "added": 2, "is_home": True, "card": None},
            {"type": "Goal", "minute": 90, "added": 3, "is_home": False, "card": None},
        ]
    )
    shots = pd.DataFrame(
        [
            {"teamId": 1, "min": 5, "minAdded": 0, "expectedGoals": 0.1, "period": "FirstHalf"},
            {"teamId": 2, "min": 20, "minAdded": 0, "expectedGoals": 0.3, "period": "FirstHalf"},
            {"teamId": 1, "min": 66, "minAdded": 0, "expectedGoals": 0.5, "period": "SecondHalf"},
            {"teamId": 2, "min": 45, "minAdded": 2, "expectedGoals": 0.2, "period": "FirstHalf"},
        ]
    )
    frame = build_windows(
        "Home", "Away", 1, 2, events, shots, announced_added={1: 3.0, 2: 5.0}, season=2022
    )
    return add_windowed_xg(frame, shots, 1, 2)


def test_mirror_synthetic_window_frame():
    frame = _synthetic_frame()
    assert len(frame) == 40
    assert (frame.groupby("window_index").size() == 2).all()
    # Every window row pair is one home and one away row.
    assert (frame.groupby("window_index")["is_home"].sum() == 1).all()
    _assert_mirror(frame, ["window_index"])
