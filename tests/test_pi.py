import math

import pandas as pd
import pytest

from wpm.ratings.pi import build_pi, error_weight, expected_goal_difference


def frame(rows):
    return pd.DataFrame(rows, columns=["date", "home", "away", "home_goals", "away_goals"])


def test_expected_goal_difference_is_odd_and_zero_at_zero():
    assert expected_goal_difference(0.0) == 0.0
    assert expected_goal_difference(3.0) == pytest.approx(9.0)
    assert expected_goal_difference(-3.0) == pytest.approx(-9.0)


def test_error_weight_diminishes():
    assert error_weight(0) == 0
    assert error_weight(2) - error_weight(1) < error_weight(1) - error_weight(0)


def test_update_matches_hand_calculation():
    lam, gamma = 0.1, 0.5
    out = build_pi(
        frame([("2020-01-01", "A", "B", 3, 0), ("2020-01-08", "A", "B", 1, 1),
               ("2020-01-15", "B", "A", 0, 0)]),
        lam, gamma,
    )
    step = 3 * math.log10(4) * lam
    assert out.pi_diff.iloc[0] == 0
    assert out.pi_home_pre.iloc[1] == pytest.approx(step)
    assert out.pi_away_pre.iloc[1] == pytest.approx(-step)
    # the second match moves ratings too; check the cross-venue carry-over
    predicted = 2 * expected_goal_difference(step)
    second = -3 * math.log10(1 + predicted) * lam
    assert out.pi_home_pre.iloc[2] == pytest.approx(-step * gamma - second * gamma)
    assert out.pi_away_pre.iloc[2] == pytest.approx(step * gamma + second * gamma)


def test_ratings_are_causal():
    rows = [("2020-01-01", "A", "B", 2, 0), ("2020-01-08", "B", "A", 1, 0),
            ("2020-01-15", "A", "B", 0, 0)]
    base = build_pi(frame(rows))
    changed = build_pi(frame(rows[:2] + [("2020-01-15", "A", "B", 9, 0)]))
    pd.testing.assert_frame_equal(base, changed)


def test_input_order_is_preserved():
    rows = [("2020-01-08", "A", "B", 0, 0), ("2020-01-01", "A", "B", 2, 0)]
    out = build_pi(frame(rows))
    assert out.pi_diff.iloc[1] == 0
    assert out.pi_diff.iloc[0] > 0
