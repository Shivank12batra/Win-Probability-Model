"""Tests for the direct structures, on fully synthetic window data.

The generator emits one row per (match, window, team) on the fixed 20-window
grid. Goals arrive independently per window at a home rate of 0.075 and an away
rate of 0.06, shifted by a random team-strength feature, so the synthetic truth
for "total goals still to come at kickoff" is known by construction.
"""

import numpy as np
import pandas as pd
import pytest

from wpm.harness import structures_direct

# Strength shifts the scoring rates, so the goals model may use it. The
# classifier leaves it out: with this little data it is mostly outcome noise and
# splitting on it fragments the sparse late-game cells.
REMAINING_FEATURES = ["goal_diff", "strength", "window_index"]
CLASSIFIER_FEATURES = ["goal_diff", "window_index"]

# Small and quick. Low capacity keeps early stopping from stopping on noise.
FAST_PARAMS = {
    "learning_rate": 0.04,
    "num_leaves": 7,
    "min_child_samples": 100,
    "subsample": 0.9,
    "subsample_freq": 1,
    "colsample_bytree": 0.9,
    "reg_lambda": 1.0,
    "n_estimators": 500,
    "verbose": -1,
    "n_jobs": 2,
}

N_MATCHES = 400
N_WINDOWS = 20
TRAIN_MATCHES = 240
VALID_MATCHES = 60


@pytest.fixture(scope="module")
def fast_lightgbm():
    saved = structures_direct.LGB_PARAMS, structures_direct.EARLY_STOPPING_ROUNDS
    structures_direct.LGB_PARAMS = FAST_PARAMS
    structures_direct.EARLY_STOPPING_ROUNDS = 15
    yield
    structures_direct.LGB_PARAMS, structures_direct.EARLY_STOPPING_ROUNDS = saved


def _synthetic_matches(n_matches=N_MATCHES, seed=7):
    rng = np.random.default_rng(seed)
    n = n_matches
    home_strength = rng.normal(size=n)
    away_strength = rng.normal(size=n)
    home_rate = 0.075 * np.exp(0.25 * home_strength)
    away_rate = 0.06 * np.exp(0.25 * away_strength)

    home_goals = rng.poisson(home_rate[:, None], size=(n, N_WINDOWS))
    away_goals = rng.poisson(away_rate[:, None], size=(n, N_WINDOWS))

    home_cum = np.cumsum(home_goals, axis=1)
    away_cum = np.cumsum(away_goals, axis=1)
    home_before = np.concatenate([np.zeros((n, 1), dtype=int), home_cum[:, :-1]], axis=1)
    away_before = np.concatenate([np.zeros((n, 1), dtype=int), away_cum[:, :-1]], axis=1)
    home_remaining = np.cumsum(home_goals[:, ::-1], axis=1)[:, ::-1]
    away_remaining = np.cumsum(away_goals[:, ::-1], axis=1)[:, ::-1]

    total_home = home_cum[:, -1]
    total_away = away_cum[:, -1]
    outcome = np.where(total_home > total_away, 0, np.where(total_home == total_away, 1, 2))

    match_id = np.repeat(np.arange(n), N_WINDOWS)
    window_index = np.tile(np.arange(N_WINDOWS), n)
    minutes_remaining = np.tile((N_WINDOWS - 1 - np.arange(N_WINDOWS)) * 5 + 4, n)
    match_outcome = np.repeat(outcome, N_WINDOWS)

    base = {
        "match_id": match_id,
        "window_index": window_index,
        "minutes_remaining": minutes_remaining,
        "outcome": match_outcome,
    }
    home = pd.DataFrame(
        {
            **base,
            "is_home": True,
            "goals_for": home_before.ravel(),
            "goals_against": away_before.ravel(),
            "target_goals": home_goals.ravel(),
            "goals_remaining_for": home_remaining.ravel(),
            "goals_remaining_against": away_remaining.ravel(),
            "strength": np.repeat(home_strength, N_WINDOWS),
        }
    )
    away = pd.DataFrame(
        {
            **base,
            "is_home": False,
            "goals_for": away_before.ravel(),
            "goals_against": home_before.ravel(),
            "target_goals": away_goals.ravel(),
            "goals_remaining_for": away_remaining.ravel(),
            "goals_remaining_against": home_remaining.ravel(),
            "strength": np.repeat(away_strength, N_WINDOWS),
        }
    )
    data = pd.concat([home, away], ignore_index=True)
    data["goal_diff"] = data["goals_for"] - data["goals_against"]
    return data.sort_values(
        ["match_id", "window_index", "is_home"], ascending=[True, True, False]
    ).reset_index(drop=True)


def _split(data):
    train = data[data["match_id"] < TRAIN_MATCHES].reset_index(drop=True)
    valid = data[
        (data["match_id"] >= TRAIN_MATCHES)
        & (data["match_id"] < TRAIN_MATCHES + VALID_MATCHES)
    ].reset_index(drop=True)
    test = data[data["match_id"] >= TRAIN_MATCHES + VALID_MATCHES].reset_index(drop=True)
    return train, valid, test


@pytest.fixture(scope="module")
def splits():
    return _split(_synthetic_matches())


@pytest.fixture(scope="module")
def outputs(fast_lightgbm, splits):
    train, valid, test = splits
    remaining = structures_direct.fit_predict_remaining(
        train, valid, test, REMAINING_FEATURES, seed=0
    )
    classifier = structures_direct.fit_predict_classifier(
        train, valid, test, CLASSIFIER_FEATURES, seed=0
    )
    model = structures_direct.fit_remaining(train, valid, REMAINING_FEATURES, seed=0)
    means = structures_direct.predict_remaining_means(model, test, REMAINING_FEATURES)
    return {
        "remaining": remaining,
        "classifier": classifier,
        "means": means,
        "test": test,
    }


@pytest.mark.parametrize("structure", ["remaining", "classifier"])
def test_output_keys_and_probabilities(outputs, structure):
    out = outputs[structure]
    test = outputs["test"]
    expected = test[["match_id", "window_index"]].drop_duplicates()

    assert list(out.columns) == ["match_id", "window_index", "p_home", "p_draw", "p_away"]
    assert len(out) == len(expected) == 100 * N_WINDOWS

    merged = out.merge(expected, on=["match_id", "window_index"], how="outer", indicator=True)
    assert (merged["_merge"] == "both").all()

    keys = list(zip(out["match_id"], out["window_index"]))
    assert keys == sorted(keys)

    probs = out[["p_home", "p_draw", "p_away"]].to_numpy()
    assert np.isfinite(probs).all()
    assert (probs >= 0).all() and (probs <= 1).all()
    assert np.allclose(probs.sum(axis=1), 1.0)


@pytest.mark.parametrize("structure", ["remaining", "classifier"])
def test_two_goal_home_lead_late_is_near_certain(outputs, structure):
    out = outputs[structure]
    test = outputs["test"]
    home = test[test["is_home"]]
    lead = home[(home["window_index"] == 19) & (home["goals_for"] - home["goals_against"] == 2)]
    assert len(lead) >= 3

    rows = out.merge(lead[["match_id", "window_index"]], on=["match_id", "window_index"])
    assert len(rows) == len(lead)
    assert (rows["p_home"] > 0.9).all(), rows[["match_id", "window_index", "p_home"]]


def test_remaining_kickoff_total_close_to_truth(outputs):
    test = outputs["test"]
    frame = test[["match_id", "window_index", "is_home"]].copy()
    frame["lam"] = outputs["means"]
    kickoff = frame[frame["window_index"] == 0].pivot(
        index="match_id", columns="is_home", values="lam"
    )
    predicted_total = kickoff[True].mean() + kickoff[False].mean()

    first = test[(test["window_index"] == 0) & test["is_home"]]
    truth = (first["goals_remaining_for"] + first["goals_remaining_against"]).mean()

    assert abs(predicted_total - truth) / truth < 0.25, (predicted_total, truth)


@pytest.mark.parametrize(
    "func,features,leaked",
    [
        (structures_direct.fit_predict_remaining, REMAINING_FEATURES, "target_goals"),
        (
            structures_direct.fit_predict_remaining,
            REMAINING_FEATURES,
            "goals_remaining_for",
        ),
        (
            structures_direct.fit_predict_remaining,
            REMAINING_FEATURES,
            "goals_remaining_against",
        ),
        (structures_direct.fit_predict_remaining, REMAINING_FEATURES, "outcome"),
        (structures_direct.fit_predict_classifier, CLASSIFIER_FEATURES, "outcome"),
        (
            structures_direct.fit_predict_classifier,
            CLASSIFIER_FEATURES,
            "final_goals_home",
        ),
    ],
)
def test_target_leakage_in_features_raises(splits, func, features, leaked):
    train, valid, test = splits
    with pytest.raises(ValueError, match="target"):
        func(train, valid, test, features + [leaked], seed=0)
