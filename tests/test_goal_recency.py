import numpy as np
import pandas as pd
import pytest

from wpm.features import clock
from wpm.harness import window_model as wm
from wpm.harness.data import add_goal_ages, features_for
from wpm.harness.prune import prune


def make_match(goals_h, goals_a, match_id=1):
    """goals_*: {window: goals}."""
    rows = []
    for w in range(20):
        h = sum(g for k, g in goals_h.items() if k < w)
        a = sum(g for k, g in goals_a.items() if k < w)
        for is_home in (1, 0):
            gf, ga = (h, a) if is_home else (a, h)
            own = goals_h if is_home else goals_a
            rows.append(dict(
                match_id=match_id, season=2023, window_index=w, is_home=is_home, goals_for=gf, goals_against=ga,
                score_diff=gf - ga, total_goals=gf + ga, red_diff=0, tuned_rating_diff=60.0 if is_home else -60.0,
                minutes_remaining=clock.time_remaining(w, None, season=2023), in_stoppage=clock.in_stoppage(w),
                exposure_minutes=wm.expected_exposure(np.array([2023]), np.array([w]))[0], target_goals=own.get(w, 0),
            ))
    return add_goal_ages(pd.DataFrame(rows))


class Fake:
    """Goals per window; optionally depends on both goal ages."""

    def __init__(self, use_age):
        self.use_age = use_age

    def predict(self, X, num_iteration=None):
        r = 0.08 + 0.0002 * X["tuned_rating_diff"] - 0.01 * np.clip(X["score_diff"], -2, 2)
        if self.use_age:
            r = r + 0.12 * (X["own_goal_age"] == 1) + 0.05 * (X["opp_goal_age"] == 2)
        return r.to_numpy()


FEATURES = features_for("state+tuned+recency")


def test_ages_use_earlier_windows_only_and_mirror():
    m = make_match({3: 1}, {5: 2})
    home = m[m.is_home == 1].set_index("window_index")
    away = m[m.is_home == 0].set_index("window_index")
    assert home.own_goal_age.tolist()[:9] == [4, 4, 4, 4, 1, 2, 3, 4, 4]
    assert home.opp_goal_age.tolist()[:10] == [4, 4, 4, 4, 4, 4, 1, 2, 3, 4]
    assert (home.own_goal_age == away.opp_goal_age).all() and (home.opp_goal_age == away.own_goal_age).all()


def test_matches_plain_recursion_when_the_model_ignores_ages():
    test = pd.concat([make_match({3: 1, 9: 1}, {5: 2}), make_match({}, {17: 1}, 2)], ignore_index=True)
    with_age = wm.project_recursive(Fake(False), test, FEATURES)
    plain = wm.project_recursive(Fake(False), test, features_for("state+tuned"))
    pd.testing.assert_frame_equal(with_age, plain, atol=1e-12)


@pytest.mark.parametrize("start", [0, 14, 19])
def test_matches_simulation_when_rates_depend_on_ages(start):
    test = make_match({12: 1}, {13: 1})
    p = wm.project_recursive(Fake(True), test, FEATURES).set_index("window_index").loc[start]
    rng, n = np.random.default_rng(0), 200_000
    row = test[(test.window_index == start) & (test.is_home == 1)].iloc[0]
    gh, ga = np.full(n, row.goals_for), np.full(n, row.goals_against)
    ah, aa = np.full(n, row.own_goal_age), np.full(n, row.opp_goal_age)
    for _ in range(start, 20):
        def rate(rating, diff, own, opp):
            return Fake(True).predict(pd.DataFrame(dict(tuned_rating_diff=rating, score_diff=diff, own_goal_age=own, opp_goal_age=opp)))
        sh = rng.poisson(rate(60.0, gh - ga, ah, aa))
        sa = rng.poisson(rate(-60.0, ga - gh, aa, ah))
        gh, ga = gh + sh, ga + sa
        ah = np.where(sh > 0, 1, np.minimum(ah + 1, 4))
        aa = np.where(sa > 0, 1, np.minimum(aa + 1, 4))
    assert abs(p.p_home - (gh > ga).mean()) < 0.005
    assert abs(p.p_draw - (gh == ga).mean()) < 0.005


def test_prune_drops_exact_copies_and_sums():
    rng = np.random.default_rng(0)
    a, b, c = rng.normal(size=(3, 5000))
    frame = pd.DataFrame(dict(a=a, copy=2 * a, b=b, total=a + b, c=c, flag=0))
    frame["step"] = rng.integers(0, 10, 5000)
    frame["flag"] = (frame["step"] == 9).astype(int)
    frame["exposure_minutes"] = 5.0
    frame["target_goals"] = rng.poisson(np.exp(-2 + 0.5 * a + 0.3 * b))
    kept, dropped = prune(frame, ["a", "copy", "b", "total", "c", "step", "flag"])
    assert len({"a", "copy"} & set(kept)) <= 1 and len({"a", "copy", "b", "total"} & set(kept)) == 2
    assert "c" in kept and "step" in kept and "flag" in dropped


def test_missing_evidence_does_not_stop_a_model_that_ignores_it():
    test = make_match({3: 1}, {})
    clean = wm.project_recursive(Fake(False), test, features_for("state+tuned"))
    nan = test.assign(xt_for=np.nan, xt_for_rate=np.nan, xt_for_last=np.nan, xt_window=np.nan)
    pd.testing.assert_frame_equal(wm.project_recursive(Fake(False), nan, features_for("state+tuned")), clean)
