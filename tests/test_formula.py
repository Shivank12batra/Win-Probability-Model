import numpy as np
import pandas as pd

from test_goal_recency import make_match
from wpm.harness import formula, window_model as wm
from wpm.harness.data import features_for


def with_xt(frame, pace_for=0.02, pace_against=0.01):
    home = frame.is_home == 1
    f, a = np.where(home, pace_for, pace_against), np.where(home, pace_against, pace_for)
    out = frame.assign(has_xt=1, xtp_for_prior=0.011, xtp_against_prior=0.011, xtp_for_rate=f, xtp_against_rate=a)
    start = 5.0 * out.window_index
    return out.assign(xtp_for=f * start, xtp_against=a * start, xtp_for_last=5 * f, xtp_against_last=5 * a, xtp_window=10 * f)


def model(**xt):
    m = formula.Formula()
    m.intercept, m.window = -4.2, np.zeros(20)
    m.weights = dict(r=0.3, level=-0.05, own_goal_age_1=-0.1, opp_goal_age_1=-0.2, **xt)
    return m


def test_xt_recursion_equals_plain_recursion_with_the_same_constant_rate():
    test = with_xt(make_match({3: 1}, {12: 1}))
    got = wm.project_recursive(model(xt_for=0.4), test, features_for(formula.SPEC_XT))
    # A constant xT edge is the same as shifting strength: r * 0.3 + 0.4 * (pace / prior - 1).
    shift = 0.4 * (test.xtp_for_rate / 0.011 - 1) / 0.3 * 200
    plain = wm.project_recursive(model(), test.assign(tuned_rating_diff=test.tuned_rating_diff + shift), features_for(formula.SPEC))
    pd.testing.assert_frame_equal(got[:4], plain[:4], atol=1e-9)
    # After a goal the shared table has one goal less headroom before scores are
    # capped, so the two agree only up to that cap.
    pd.testing.assert_frame_equal(got, plain, atol=1e-4, rtol=0)


def test_dominating_team_gains():
    level = make_match({}, {}).assign(tuned_rating_diff=0.0)
    p = wm.project_recursive(model(xt_for=0.4), with_xt(level), features_for(formula.SPEC_XT))
    assert (p.p_home > p.p_away).all()


def test_missing_xt_is_neutral():
    test = with_xt(make_match({}, {}))
    gap = test.assign(has_xt=0, **{c: np.nan for c in ("xtp_for", "xtp_against", "xtp_for_rate", "xtp_against_rate", "xtp_window", "xtp_for_last", "xtp_against_last")})
    terms = formula.design(formula.neutral_missing_xt(gap)[features_for(formula.SPEC_XT)])
    assert np.allclose(terms[[c for c in terms if c.startswith("xt_")]], 0)


def test_fit_reproduces_goals_in_every_window():
    rng = np.random.default_rng(0)
    frame = pd.concat([make_match({}, {}, k) for k in range(400)], ignore_index=True)
    true = 0.015 * frame.exposure_minutes * np.where(frame.window_index == 19, 1.6, 1.0)
    frame["target_goals"] = rng.poisson(true)
    frame["red_diff"] = rng.integers(-1, 2, len(frame))
    frame["score_diff"], frame["goals_for"] = rng.integers(-2, 3, len(frame)), 2
    frame["own_goal_age"], frame["opp_goal_age"] = rng.integers(1, 5, (2, len(frame)))
    frame["tuned_rating_diff"] = rng.normal(0, 200, len(frame))
    lam = wm.predict(formula.fit(frame, None, features_for(formula.SPEC)), frame, features_for(formula.SPEC))
    ratio = pd.Series(lam).groupby(frame.window_index).sum() / frame.groupby("window_index").target_goals.sum()
    assert (ratio - 1).abs().max() < 0.01


def test_one_goal_terms_only_touch_one_goal_gaps():
    f = pd.concat([make_match({}, {}).assign(score_diff=d, goals_for=max(d, 0)) for d in (-2, -1, 0, 1, 2)], ignore_index=True)
    plain, extra = formula.design(f), formula.design(f, one_goal=True)
    pd.testing.assert_frame_equal(plain, extra[plain.columns])
    new = extra.drop(columns=plain.columns)
    assert list(new.sum(axis=1)) == list((f.score_diff.abs() == 1) * 1.0)
    late = f.window_index == 19
    assert (new.loc[late & (f.score_diff == 1), "up1_3"] == 1).all() and (new.loc[~late, ["up1_3", "down1_3"]] == 0).all().all()


def test_added_time_uses_only_earlier_seasons_and_the_goal_gap(monkeypatch):
    def season(s, minutes_level, minutes_gap):
        f = pd.concat([make_match({}, {}, 10 * s + d).assign(season=s, score_diff=d) for d in (0, 1)], ignore_index=True)
        stop = f.window_index.isin([9, 19])
        f.loc[stop, "exposure_minutes"] = np.where(f.score_diff[stop] == 0, minutes_level, minutes_gap)
        return f

    a, b, c = season(2020, 4.0, 6.0), season(2021, 8.0, 12.0), season(2022, 90.0, 90.0)
    table = wm.added_time_table(pd.concat([a, b, c]))
    s = wm._SEASONS.index(2022)
    assert np.allclose(table[s, 19, :2], [8.0, 12.0])  # 2022's own 90 minutes never enter
    assert np.allclose(table[s, 0], 5.0)
    # Longer added time at one goal down gives the trailing team more chances.
    match = make_match({3: 1}, {}).assign(season=2022, tuned_rating_diff=0.0)
    row = lambda p: p[(p.window_index == 16)].p_home.iloc[0]
    monkeypatch.setattr(wm, "ADDED_TIME", np.repeat(table[:, :, :1], 4, axis=2))
    short = row(wm.project_recursive(model(), match, features_for(formula.SPEC)))
    monkeypatch.setattr(wm, "ADDED_TIME", table)
    assert row(wm.project_recursive(model(), match, features_for(formula.SPEC))) < short
