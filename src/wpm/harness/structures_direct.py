"""The two "direct" structures compared by the harness.

Both take the same inputs and return the same table: one home-perspective
P(home win, draw, away win) per (match_id, window_index) of the test frame.

``fit_predict_remaining``
    The "ASA/blog" structure. One Poisson regression over every team row,
    predicting the goals that team scores from the start of the window to full
    time (``goals_remaining_for``). ``log(minutes_remaining)`` enters as an
    exposure offset, so the model learns a rate per minute; the expected
    remaining goals are the raw score exponentiated and scaled by the exposure.
    The two teams' expectations and the current score are then turned into
    outcome probabilities by the shared independent-Poisson model.

``fit_predict_classifier``
    One multiclass classifier over home rows only (so every feature is already
    home-perspective), predicting the three-way ``outcome`` directly.
"""

from __future__ import annotations

from typing import List

import lightgbm as lgb
import numpy as np
import pandas as pd

from .config import EARLY_STOPPING_ROUNDS, LGB_PARAMS
from .outcome import outcome_probs_from_poisson

__all__ = [
    "fit_predict_classifier",
    "fit_predict_remaining",
    "fit_remaining",
    "predict_remaining_means",
]

# Columns that are outcomes or are derived from the future. Using any of them as
# a feature would leak the target; the structures refuse to run.
TARGET_COLUMNS = frozenset(
    {"target_goals", "goals_remaining_for", "goals_remaining_against", "outcome"}
)
TARGET_PREFIXES = ("final_goals_",)


def _check_no_target_leakage(features: List[str]) -> None:
    leaked = sorted(
        feature
        for feature in features
        if feature in TARGET_COLUMNS or feature.startswith(TARGET_PREFIXES)
    )
    if leaked:
        raise ValueError(f"target column(s) used as features: {', '.join(leaked)}")


def _as_is_home(frame: pd.DataFrame) -> np.ndarray:
    return frame["is_home"].to_numpy(dtype=bool)


def _probability_table(
    match_id: np.ndarray, window_index: np.ndarray, probs: np.ndarray
) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "match_id": np.asarray(match_id),
            "window_index": np.asarray(window_index),
            "p_home": probs[:, 0],
            "p_draw": probs[:, 1],
            "p_away": probs[:, 2],
        }
    )
    return out.sort_values(["match_id", "window_index"]).reset_index(drop=True)


def fit_remaining(
    train: pd.DataFrame, valid: pd.DataFrame, features: List[str], seed: int = 0
) -> lgb.LGBMRegressor:
    """Fit the remaining-goals Poisson regression with a minutes exposure offset."""
    _check_no_target_leakage(features)
    model = lgb.LGBMRegressor(objective="poisson", random_state=seed, **LGB_PARAMS)
    model.fit(
        train[features],
        train["goals_remaining_for"],
        init_score=np.log(train["minutes_remaining"].to_numpy(dtype=float)),
        eval_set=[(valid[features], valid["goals_remaining_for"])],
        eval_init_score=[np.log(valid["minutes_remaining"].to_numpy(dtype=float))],
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
    )
    return model


def predict_remaining_means(
    model: lgb.LGBMRegressor, frame: pd.DataFrame, features: List[str]
) -> np.ndarray:
    """Expected goals remaining from the window start to full time, per row."""
    raw = model.predict(frame[features], raw_score=True)
    return np.exp(raw + np.log(frame["minutes_remaining"].to_numpy(dtype=float)))


def fit_predict_remaining(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    test: pd.DataFrame,
    features: List[str],
    seed: int,
) -> pd.DataFrame:
    """The ASA/blog structure: Poisson remaining goals -> Poisson outcome model."""
    model = fit_remaining(train, valid, features, seed=seed)
    lam = predict_remaining_means(model, test, features)

    scored = test[["match_id", "window_index", "is_home", "goals_for", "goals_against"]].copy()
    scored["lam"] = lam
    is_home = _as_is_home(scored)
    home = scored[is_home]
    away = scored[~is_home][["match_id", "window_index", "lam"]].rename(
        columns={"lam": "lam_away"}
    )
    paired = home.merge(
        away, on=["match_id", "window_index"], how="inner", validate="one_to_one"
    ).rename(columns={"lam": "lam_home"})

    expected = scored[["match_id", "window_index"]].drop_duplicates().shape[0]
    if len(paired) != expected:
        raise ValueError(
            "test frame must hold exactly one home and one away row per "
            "(match_id, window_index)"
        )

    probs = outcome_probs_from_poisson(
        paired["lam_home"].to_numpy(dtype=float),
        paired["lam_away"].to_numpy(dtype=float),
        paired["goals_for"].to_numpy(dtype=int),
        paired["goals_against"].to_numpy(dtype=int),
    )
    return _probability_table(paired["match_id"], paired["window_index"], probs)


def fit_predict_classifier(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    test: pd.DataFrame,
    features: List[str],
    seed: int,
) -> pd.DataFrame:
    """The direct classifier: three-way outcome from home-perspective rows."""
    _check_no_target_leakage(features)
    train_home = train[_as_is_home(train)].reset_index(drop=True)
    valid_home = valid[_as_is_home(valid)].reset_index(drop=True)
    test_home = test[_as_is_home(test)].reset_index(drop=True)
    if test_home[["match_id", "window_index"]].duplicated().any():
        raise ValueError(
            "test frame must hold at most one home row per (match_id, window_index)"
        )

    model = lgb.LGBMClassifier(
        objective="multiclass", num_class=3, random_state=seed, **LGB_PARAMS
    )
    model.fit(
        train_home[features],
        train_home["outcome"].astype(int),
        eval_set=[(valid_home[features], valid_home["outcome"].astype(int))],
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
    )

    proba = model.predict_proba(test_home[features])
    classes = np.asarray(model.classes_, dtype=int)
    ordered = np.zeros((len(test_home), 3), dtype=float)
    ordered[:, classes] = proba
    return _probability_table(test_home["match_id"], test_home["window_index"], ordered)
