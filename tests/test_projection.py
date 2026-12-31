"""Projection correctness with a fake rate model whose truth is known."""

import numpy as np
import pandas as pd

from wpm.features import clock
from wpm.harness import window_model
from wpm.harness.data import add_derived

FEATURES = ["window_index", "minutes_remaining", "in_stoppage", "is_home", "score_diff", "goals_for", "goals_against", "red_diff"]


class FakeModel:
    """Rate per window = base * (1 + push * [team is behind])."""

    best_iteration_ = None

    def __init__(self, push: float):
        self.push = push

    def rate(self, is_home, score_diff, window_index):
        base = np.where(is_home == 1, 0.08, 0.065)
        stoppage = np.isin(window_index, [9, 19])
        base = np.where(stoppage, base * 0.6, base)
        return base * (1 + self.push * (score_diff < 0))

    def predict(self, X, num_iteration=None):
        return self.rate(X["is_home"].to_numpy(), X["score_diff"].to_numpy(), X["window_index"].to_numpy())


def _match(match_id, goals):
    """goals: list of (window_index, is_home)."""
    rows = []
    for w in range(20):
        h = sum(1 for gw, ih in goals if gw < w and ih)
        a = sum(1 for gw, ih in goals if gw < w and not ih)
        for is_home in (1, 0):
            gf, ga = (h, a) if is_home else (a, h)
            rows.append(
                {
                    "match_id": match_id,
                    "window_index": w,
                    "is_home": is_home,
                    "season": 2022,
                    "minutes_remaining": window_model.expected_time_remaining([2022], [w])[0],
                    "in_stoppage": clock.in_stoppage(w),
                    "goals_for": gf,
                    "goals_against": ga,
                    "score_diff": gf - ga,
                    "total_goals": gf + ga,
                    "red_diff": 0,
                }
            )
    return pd.DataFrame(rows)


def _test_frame():
    frame = pd.concat([_match(1, [(3, True), (12, False)]), _match(2, []), _match(3, [(1, False), (2, False)])])
    return add_derived(frame).reset_index(drop=True)


def _monte_carlo(model, w0, h0, a0, n=200_000, seed=0):
    rng = np.random.default_rng(seed)
    h = np.full(n, h0)
    a = np.full(n, a0)
    for w in range(w0, 20):
        lh = model.rate(np.ones(n, int), h - a, np.full(n, w))
        la = model.rate(np.zeros(n, int), a - h, np.full(n, w))
        h = h + rng.poisson(lh)
        a = a + rng.poisson(la)
    return np.array([(h > a).mean(), (h == a).mean(), (h < a).mean()])


def test_recursive_equals_frozen_when_rates_ignore_score():
    model = FakeModel(push=0.0)
    frame = _test_frame()
    b = window_model.project_frozen(model, frame, FEATURES)
    c = window_model.project_recursive(model, frame, FEATURES)
    assert np.abs(b[["p_home", "p_draw", "p_away"]].to_numpy() - c[["p_home", "p_draw", "p_away"]].to_numpy()).max() < 2e-3


def test_recursive_matches_monte_carlo_with_game_state_feedback():
    model = FakeModel(push=0.6)
    frame = _test_frame()
    c = window_model.project_recursive(model, frame, FEATURES).set_index(["match_id", "window_index"])
    for match_id, w0 in [(1, 0), (1, 10), (3, 5), (2, 15)]:
        home = frame[(frame.match_id == match_id) & (frame.window_index == w0) & (frame.is_home == 1)].iloc[0]
        truth = _monte_carlo(model, w0, home.goals_for, home.goals_against)
        got = c.loc[(match_id, w0), ["p_home", "p_draw", "p_away"]].to_numpy()
        assert np.abs(got - truth).max() < 4e-3, (match_id, w0, got, truth)


def test_frozen_differs_from_truth_when_rates_depend_on_score():
    """Sanity: with strong feedback the frozen projection is measurably off."""
    model = FakeModel(push=1.5)
    frame = _test_frame()
    b = window_model.project_frozen(model, frame, FEATURES).set_index(["match_id", "window_index"])
    truth = _monte_carlo(model, 0, 0, 0)
    got = b.loc[(2, 0), ["p_home", "p_draw", "p_away"]].to_numpy()
    assert np.abs(got - truth).max() > 0.01
