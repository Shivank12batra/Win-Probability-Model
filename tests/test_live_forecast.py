import numpy as np
import pandas as pd
import pytest

from wpm.features import clock
from wpm.harness import window_model as wm
from wpm.harness.formula import _LENGTH
from wpm.live.forecast import State, _rows, expected_pace, forecast, load_model

RNG = np.random.default_rng(1)
XT = tuple(RNG.uniform(-0.01, 0.12, (2, 20)))


def upto(w):
    return tuple(np.where(np.arange(20) < w, x, 0.0) for x in XT)


@pytest.mark.parametrize("w", [0, 1, 4, 9, 10, 14, 18, 19])
@pytest.mark.parametrize("xt", [True, False])
def test_at_a_window_start_it_is_the_offline_forecast(w, xt):
    goals = ([g for g in (0, 7) if g < w], [g for g in (8, 13) if g < w])
    s = State(w, 0.0, goals, (0, int(w > 12)), 6.0 if clock.in_stoppage(w) else None, upto(w) if xt else None)
    model, features = load_model(xt)
    rows = pd.concat(_rows(s, 120.0, w, True), ignore_index=True)
    want = wm.project_recursive(model, rows, features).iloc[0]
    got = forecast(s, 120.0)
    # In added time the live path projects xT over the announced minutes, the
    # offline one over the expected minutes: a difference of about 0.0001.
    tolerance = 5e-4 if clock.in_stoppage(w) else 1e-9
    assert [got["home"], got["draw"], got["away"]] == pytest.approx([want.p_home, want.p_draw, want.p_away], abs=tolerance)


def test_no_jump_between_windows():
    pace = [expected_pace(50, 1), expected_pace(-50, 0)]
    for w in (3, 8, 12, 17):
        per = [np.where(np.arange(20) <= w, p * _LENGTH, 0.0) for p in pace]
        end = forecast(State(w, 4.999, ([1], []), xt=tuple(per)), 50.0)
        start = forecast(State(w + 1, 0.0, ([1], []), xt=tuple(per)), 50.0)
        assert end["home"] == pytest.approx(start["home"], abs=0.012)


def test_a_lead_grows_as_time_runs_out_and_reds_hurt():
    p = [forecast(State(w, i, ([2], [])), 0.0)["home"] for w, i in ((5, 0), (5, 3), (12, 0), (17, 4), (19, 1))]
    assert p == sorted(p)
    even = forecast(State(8, 1.0), 0.0)
    down = forecast(State(8, 1.0, reds=(1, 0)), 0.0)
    assert down["home"] < even["home"] - 0.1


def test_added_time_never_runs_out_before_the_whistle():
    p = forecast(State(19, 14.0, ([3], []), announced=5.0), 0.0)
    assert 0.9 < p["home"] < 1.0


def test_backup_without_xt_is_close_when_xt_is_as_expected():
    for w, goals in ((0, ([], [])), (10, ([], [4])), (16, ([2, 11], [9]))):
        per = tuple(np.where(np.arange(20) < w, expected_pace(d, h) * _LENGTH, 0.0) for d, h in ((90, 1), (-90, 0)))
        a, b = forecast(State(w, 0, goals, xt=per), 90.0), forecast(State(w, 0, goals), 90.0)
        assert abs(a["home"] - b["home"]) < 0.015
