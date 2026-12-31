import numpy as np
import pandas as pd
import pytest

from wpm.harness import window_model
from wpm.harness.run import run

FEATURES = ["window_index", "is_home", "score_diff", "elo_diff"]


def _synthetic(rng, n, rate_scale=1.0):
    window_index = rng.integers(0, 20, size=n)
    is_home = rng.integers(0, 2, size=n)
    score_diff = rng.integers(-2, 3, size=n)
    elo_diff = rng.normal(0.0, 1.0, size=n)
    exposure_minutes = np.where(window_index % 5 == 4, 7.0, 5.0)
    log_rate = (
        -2.2 + 0.35 * is_home - 0.12 * score_diff + 0.02 * window_index + 0.15 * elo_diff
        + rng.normal(0.0, 0.5, size=n)
    )
    lam = np.exp(log_rate) * exposure_minutes * rate_scale
    target_goals = rng.poisson(lam)
    return pd.DataFrame(
        {
            "window_index": window_index,
            "is_home": is_home,
            "score_diff": score_diff,
            "elo_diff": elo_diff,
            "exposure_minutes": exposure_minutes,
            "target_goals": target_goals,
        }
    )


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    train = _synthetic(rng, 4000)
    valid = _synthetic(rng, 2000, rate_scale=0.8)
    model = window_model.fit(train, valid, FEATURES, seed=0)
    return train, valid, model


def test_predict_unchanged_between_missing_and_zero_log_scale(data):
    _, valid, model = data
    baseline = window_model.predict(model, valid, FEATURES)
    model.wpm_log_scale = 0.0
    try:
        scaled = window_model.predict(model, valid, FEATURES)
    finally:
        del model.wpm_log_scale
    np.testing.assert_array_equal(baseline, scaled)


def test_fit_scale_matches_validation_goal_total(data):
    _, valid, model = data
    assert not hasattr(model, "wpm_log_scale")
    scale = window_model.fit_scale(model, valid, FEATURES)
    model.wpm_log_scale = scale
    try:
        pred = window_model.predict(model, valid, FEATURES).sum()
    finally:
        del model.wpm_log_scale
    target = valid["target_goals"].sum()
    assert np.isclose(pred, target, rtol=1e-9)


def test_refit_full_uses_scaled_tree_count_and_all_trees(data):
    train, valid, model = data
    best = int(model.best_iteration_)
    assert best > 0
    n_estimators = max(1, round(best * (len(train) + len(valid)) / len(train)))
    refit = window_model.refit_full(train, valid, FEATURES, seed=0, best_iteration=best)
    assert refit.booster_.num_trees() == n_estimators
    full = window_model.predict(refit, valid, FEATURES)
    raw = refit.predict(valid[FEATURES], raw_score=True)
    off = np.log(np.clip(valid["exposure_minutes"].to_numpy(dtype=float), 0.1, None))
    np.testing.assert_allclose(full, np.exp(raw + off), rtol=1e-12)
    assert np.isfinite(full).all() and (full > 0).all()


def test_run_rejects_unknown_fit_mode_before_loading_data():
    with pytest.raises(ValueError, match="fit_mode"):
        run("bad", ["C"], "state+tuned", frame=pd.DataFrame(), fit_mode="nope")


def test_start_at_average_survives_strong_smoothing(monkeypatch):
    """With an offset LightGBM starts from 1 goal a minute; strong L2 then never gets down."""
    import numpy as np
    import pandas as pd
    from wpm.harness import window_model as wm

    rng = np.random.default_rng(0)
    x = rng.normal(size=40_000)
    frame = pd.DataFrame(dict(x=x, exposure_minutes=5.0, target_goals=rng.poisson(5 * 0.015 * np.exp(0.3 * x))))
    train, valid = frame[:30_000], frame[30_000:]
    monkeypatch.setattr(wm, "LGB_PARAMS", {**wm.LGB_PARAMS, "reg_lambda": 100.0, "min_child_samples": 1000})
    monkeypatch.setattr(wm, "START_AT_AVERAGE", True)
    lam = wm.predict(wm.fit(train, valid, ["x"], 0), valid, ["x"])
    assert abs(lam.sum() / valid.target_goals.sum() - 1) < 0.15
    assert np.corrcoef(lam, valid.x)[0, 1] > 0.8
