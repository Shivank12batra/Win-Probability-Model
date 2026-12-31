"""The main model: a Poisson formula for goals per minute (reports/final_model.md)."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ..features import clock
from .data import RECENCY_COLUMNS

SPEC = "pruned+recency"
SPEC_XT = SPEC + "+xtpace"
# Minutes covered by the trailing two windows at the start of each window
# (a stoppage window counts as 3).
_LENGTH = np.array([3.0 if clock.in_stoppage(w) else float(clock.WINDOW_MINUTES) for w in range(clock.N_WINDOWS)])
_TRAILING = np.array([_LENGTH[max(w - 2, 0) : w].sum() for w in range(clock.N_WINDOWS)])


# Periods in which a one-goal lead / deficit has its own effect (reports/lead_fix.md).
_PERIOD = np.digitize(np.arange(clock.N_WINDOWS), [10, 15, clock.SECOND_HALF_STOPPAGE])


def design(x: pd.DataFrame, one_goal: bool = False) -> pd.DataFrame:
    """Every term of the formula. xT terms appear only if ``x`` has the xT columns.

    ``ahead`` and ``behind`` are straight lines per goal. ``one_goal`` adds a
    separate effect for a gap of exactly one goal, per period of the match."""
    w = x["window_index"].to_numpy().astype(int)
    t = w / 19
    r = np.clip(x["tuned_rating_diff"].to_numpy() / 200, -3, 3)
    diff = x["score_diff"].to_numpy()
    s = np.clip(diff, -3, 3)
    red = np.clip(x["red_diff"].to_numpy(), -2, 2)
    home = x["is_home"].to_numpy()
    behind, ahead = np.minimum(s, 0), np.maximum(s, 0)
    terms = dict(
        window=w, r=r, r2=r**2, r3=r**3, home=home, behind=behind, ahead=ahead, level=(s == 0) * 1.0,
        down_a_man=np.maximum(red, 0), up_a_man=np.maximum(-red, 0), red_t=red * t,
        total=np.minimum(2 * x["goals_for"].to_numpy() - diff, 6),
        behind_t=behind * t, ahead_t=ahead * t, r_t=r * t, r_s=r * s, r_red=r * red, home_s=home * s, home_t=home * t,
    )
    if one_goal:
        for p in range(4):
            here = _PERIOD[w] == p
            terms[f"up1_{p}"], terms[f"down1_{p}"] = ((diff == 1) & here) * 1.0, ((diff == -1) & here) * 1.0
    for c in RECENCY_COLUMNS:
        for k in (1, 2, 3):
            terms[f"{c}_{k}"] = (x[c].to_numpy() == k) * 1.0
    if "xtp_for_rate" in x:
        own, opp = x["xtp_for_prior"].to_numpy(), x["xtp_against_prior"].to_numpy()
        xt_for = np.clip(x["xtp_for_rate"].to_numpy() / own - 1, -1, 3)
        xt_against = np.clip(x["xtp_against_rate"].to_numpy() / opp - 1, -1, 3)
        terms.update(
            xt_for=xt_for, xt_against=xt_against, xt_for_t=xt_for * t, xt_against_t=xt_against * t,
            xt_recent=np.clip((x["xtp_window"].to_numpy() / own - _TRAILING[w]) / 10, -1.5, 3),
        )
    return pd.DataFrame(terms)


def neutral_missing_xt(frame: pd.DataFrame) -> pd.DataFrame:
    """Matches without xT play at the expected pace, so every xT term is 0.

    Other in-match evidence columns are removed: the formula never reads them
    and their gaps would stop the projection.
    """
    drop = [c for c in frame if c.startswith(("xg", "shots_", "xt")) and not c.startswith("xtp_")]
    out = frame.drop(columns=drop)
    gap = (out["has_xt"] == 0).to_numpy()
    w = out["window_index"].to_numpy().astype(int)
    start = np.array([clock.window_start_minute(k) for k in range(clock.N_WINDOWS)], dtype=float)[w]
    last = np.where(w > 0, _LENGTH[np.maximum(w - 1, 0)], 0.0)
    for side in ("for", "against"):
        pace = out[f"xtp_{side}_prior"].to_numpy()
        for column, value in ((f"xtp_{side}", pace * start), (f"xtp_{side}_rate", pace), (f"xtp_{side}_last", pace * last)):
            if column in out:
                out[column] = np.where(gap, value, out[column].to_numpy())
    out["xtp_window"] = np.where(gap, out["xtp_for_prior"].to_numpy() * _TRAILING[w], out["xtp_window"].to_numpy())
    assert not out[[c for c in out if c.startswith("xtp_")]].isna().any().any()
    return out


class Formula:
    best_iteration_ = 0

    def __init__(self, one_goal: bool = False):
        self.one_goal = one_goal

    def fit(self, train: pd.DataFrame, features) -> "Formula":
        x, minutes = design(train[features], self.one_goal), train["exposure_minutes"].clip(lower=0.1).to_numpy()
        pre = ColumnTransformer([("w", OneHotEncoder(drop="first"), ["window"])], remainder=StandardScaler())
        # Practically no penalty. Rates are ~0.015 a minute, so even 1e-5 squeezed
        # the window terms and left some windows 6% off in training.
        pipe = make_pipeline(pre, PoissonRegressor(alpha=1e-7, solver="newton-cholesky", max_iter=200, tol=1e-10))
        pipe.fit(x, train["target_goals"] / minutes, poissonregressor__sample_weight=minutes)
        scaler, coef = pre.named_transformers_["remainder"], pipe[-1].coef_
        plain = [c for c in x if c != "window"]
        k = clock.N_WINDOWS - 1
        slope = coef[k:] / scaler.scale_
        self.weights: Dict[str, float] = dict(zip(plain, slope.tolist()))
        self.window = np.concatenate([[0.0], coef[:k]])
        self.intercept = float(pipe[-1].intercept_ - (slope * scaler.mean_).sum())
        return self

    def rate_per_minute(self, x: pd.DataFrame) -> np.ndarray:
        terms = design(x, self.one_goal)
        z = self.intercept + self.window[terms["window"].to_numpy()]
        return np.exp(z + sum(v * terms[c].to_numpy() for c, v in self.weights.items()))

    def to_dict(self) -> dict:
        return {"one_goal": self.one_goal, "intercept": self.intercept, "window": self.window.tolist(), "weights": self.weights}


def fit(train, valid, features, seed=0) -> Formula:
    return Formula().fit(train, features)


def fit_one_goal(train, valid, features, seed=0) -> Formula:
    return Formula(one_goal=True).fit(train, features)
