"""Load the modelling table and define feature sets.

Every feature is from the row team's perspective (enforced by tests/test_mirror.py).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from ..features import clock
from .config import SEALED_SEASON

ROOT = Path(__file__).resolve().parents[3]
DATASET = ROOT / "data" / "processed" / "model_dataset.parquet"
PRIOR = ROOT / "data" / "processed" / "prior_features.parquet"
# Expected Threat from WhoScored events (scripts/build_xt.py, reports/xt.md).
# Matches without WhoScored data have NaN here; restrict the frame with
# ``has_xt`` before using an xT group rather than imputing.
XT = ROOT / "data" / "processed" / "xt_windows.parquet"
XT_PREFIXES = ("xt", "xtpos", "xtpass", "xtpasspos")
# Team-prior coefficients for the EP2 evidence aliases (reports/evidence_projection.md).
EVIDENCE_PRIOR_FILE = ROOT / "data" / "processed" / "evidence_prior.json"
PRIOR_ALIASES = {"xtp": "xt", "xgp": "xg"}  # alias base -> source base

# Columns that are outcomes, never features.
TARGETS = {
    "target_goals",
    "goals_remaining_for",
    "goals_remaining_against",
    "final_goals_for",
    "final_goals_against",
    "outcome",
}

# Columns the projection rewrites when it moves to a hypothetical future window
# or score. Everything else in a feature set is held at its start-row value.
CLOCK_COLUMNS = ("window_index", "minutes_remaining", "in_stoppage")
SCORE_COLUMNS = ("score_diff", "goals_for", "goals_against", "total_goals")

FEATURE_GROUPS: Dict[str, List[str]] = {
    "state": [
        "window_index",
        "minutes_remaining",
        "in_stoppage",
        "is_home",
        "score_diff",
        "goals_for",
        "goals_against",
        "red_diff",
    ],
    # What wpm.harness.prune keeps of state+tuned on 2020-2021.
    "pruned": ["window_index", "is_home", "score_diff", "goals_for", "red_diff", "tuned_rating_diff"],
    "elo": ["elo_diff"],
    # Tuned Elo from reports/prior.md (per-league home advantage), team perspective.
    "tuned": ["tuned_rating_diff"],
    # Dixon-Coles expected goals per side (varies in total goals, unlike Elo).
    "dc": ["dc_xg_for", "dc_xg_against"],
    "evidence": [
        "xg_for_rate",
        "xg_against_rate",
        "shots_for_rate",
        "shots_against_rate",
        "xg_window",
    ],
    "league": ["league_id"],
    # Windows since each side last scored, 1..GOAL_AGE_CAP (cap = longer ago or
    # never). Part of the recursion's state (reports/goal_recency.md).
    "recency": ["own_goal_age", "opp_goal_age"],
    # Expected Threat (Karun Singh's open 12x8 grid): open-play passes + inferred
    # carries, net (can be negative), same timing as the xG evidence columns.
    "xt": ["xt_for_rate", "xt_against_rate", "xt_window"],
    # The same with only positive moves counted.
    "xtpos": ["xtpos_for_rate", "xtpos_against_rate", "xtpos_window"],
    # Passes only (net), for the indicator comparison.
    "xtpass": ["xtpass_for_rate", "xtpass_against_rate", "xtpass_window"],
    # EP2 aliases: evidence rates shrunk toward the team's expected pace
    # (reports/evidence_projection.md, "Follow-up EP2").
    "xtp": ["xtp_for_rate", "xtp_against_rate", "xtp_window"],
    # The same plus the expected pace itself, for models that use the ratio.
    "xtpace": ["xtp_for_rate", "xtp_against_rate", "xtp_window", "xtp_for_prior", "xtp_against_prior"],
    "xgp": ["xgp_for_rate", "xgp_against_rate", "xgp_window"],
    # The hand-made products from v1, kept only to test that trees don't need them.
    "interactions": [
        "score_diff_x_minutes_left",
        "red_diff_x_minutes_left",
        "elo_diff_x_fraction",
        "xg_diff_x_fraction",
        "is_home_x_score_diff",
    ],
    # The same products without the xG one, so the test carries no in-match evidence.
    "istate": [
        "score_diff_x_minutes_left",
        "red_diff_x_minutes_left",
        "elo_diff_x_fraction",
        "is_home_x_score_diff",
    ],
}

GOAL_AGE_CAP = 4
RECENCY_COLUMNS = ("own_goal_age", "opp_goal_age")

# Groups whose values do not change when the score changes inside a forecast.
# The recursive projection (C) is exact only for these plus state.
STATIC_GROUPS = {"elo", "tuned", "dc", "league"}
# Products of state and static columns; recomputed after every simulated goal.
DERIVED_STATE_GROUPS = {"istate"}
# In-match evidence groups. Their columns change from one start window to the
# next but not with the simulated score: the projections carry each team's
# current (shrunk) pace forward (see window_model._project_evidence), and the
# recursive projection builds one table per start row instead of per match.
EVIDENCE_GROUPS = {"evidence", "xt", "xtpos", "xtpass", "xtp", "xgp", "xtpace"}
# Trailing columns (own value in windows w-2 and w-1) and the running total
# they are differences of. ``<total>_last`` holds the own value in window w-1.
TRAILING_SOURCES = {
    "xg_window": "xg_for",
    "xt_window": "xt_for",
    "xtpos_window": "xtpos_for",
    "xtpass_window": "xtpass_for",
    "xtpasspos_window": "xtpasspos_for",
    "xtp_window": "xtp_for",
    "xgp_window": "xgp_for",
}


def features_for(spec: str) -> List[str]:
    """``"state+elo+evidence"`` -> ordered, de-duplicated column list."""
    out: List[str] = []
    for group in spec.split("+"):
        group = group.strip()
        if group not in FEATURE_GROUPS:
            raise KeyError(f"unknown feature group {group!r}")
        for column in FEATURE_GROUPS[group]:
            if column not in out:
                out.append(column)
    leaked = TARGETS.intersection(out)
    if leaked:
        raise ValueError(f"target columns in features: {sorted(leaked)}")
    return out


SHRINK_MINUTES = 15.0
# Per-team league averages (about 1.3 xG and 12.5 shots per 90 minutes).
EVIDENCE_AVERAGE_PER_MINUTE = {
    "xg_for": 1.3 / 90,
    "xg_against": 1.3 / 90,
    "shots_for": 12.5 / 90,
    "shots_against": 12.5 / 90,
}
# xT per team per 90 minutes: the mean per-team total at the start of window 19
# over 2020-2021 (inside every fold's training data; same definition gives
# 1.29 for xG, matching the 1.3 above). See reports/xt.md.
XT_AVERAGE_PER_MINUTE = {
    "xt": 1.00 / 90,
    "xtpos": 1.47 / 90,
    "xtpass": 0.72 / 90,
    "xtpasspos": 1.08 / 90,
}
for _name, _avg in XT_AVERAGE_PER_MINUTE.items():
    EVIDENCE_AVERAGE_PER_MINUTE[f"{_name}_for"] = _avg
    EVIDENCE_AVERAGE_PER_MINUTE[f"{_name}_against"] = _avg
# Every running total the evidence projection grows: the league-shrunk ones
# plus the EP2 alias totals (shrunk toward each team's expected pace).
EVIDENCE_TOTALS = list(EVIDENCE_AVERAGE_PER_MINUTE) + [
    f"{_alias}_{_side}" for _alias in PRIOR_ALIASES for _side in ("for", "against")
]


_WINDOW_START = np.array([clock.window_start_minute(w) for w in range(clock.N_WINDOWS)], dtype=float)


def elapsed_minutes(window_index) -> np.ndarray:
    """Minutes played at the start of a window (0 at kickoff)."""
    return _WINDOW_START[np.asarray(window_index).astype(int)]


def _elapsed_minutes(window_index: pd.Series) -> np.ndarray:
    # Floored at 5 for the v1 interaction products only (their scale is fixed
    # by the experiments already run); evidence rates use elapsed_minutes.
    return np.maximum(elapsed_minutes(window_index), 5.0)


def add_derived(frame: pd.DataFrame) -> pd.DataFrame:
    """Columns computed from the table: evidence rates and the v1 interactions.

    Must be re-applied after the projection rewrites clock or score columns.
    """
    frame = frame.copy()
    # Evidence rates are shrunk toward a league-average rate with SHRINK_MINUTES
    # of pseudo-data, so a single early shot does not produce an extreme rate.
    # At kickoff (0 minutes played) the rate is exactly the league average.
    played = elapsed_minutes(frame["window_index"])
    for column, average in EVIDENCE_AVERAGE_PER_MINUTE.items():
        if column in frame:
            frame[f"{column}_rate"] = (frame[column] + SHRINK_MINUTES * average) / (played + SHRINK_MINUTES)
    # EP2 aliases: shrink toward the team's expected per-minute pace instead.
    # At kickoff (0 minutes played) the rate is exactly the prior.
    for alias in PRIOR_ALIASES:
        for side in ("for", "against"):
            total = f"{alias}_{side}"
            if total in frame and f"{total}_prior" in frame:
                frame[f"{total}_rate"] = (frame[total] + SHRINK_MINUTES * frame[f"{total}_prior"]) / (played + SHRINK_MINUTES)
    elapsed = _elapsed_minutes(frame["window_index"])
    fraction = np.clip(elapsed / 90.0, 0, 1)
    centred_left = frame["minutes_remaining"] - 50.0
    frame["score_diff_x_minutes_left"] = frame["score_diff"] * centred_left
    frame["red_diff_x_minutes_left"] = frame["red_diff"] * centred_left
    if "elo_diff" in frame:
        frame["elo_diff_x_fraction"] = frame["elo_diff"] * (fraction - 0.5)
    if "xg_diff" in frame:
        frame["xg_diff_x_fraction"] = frame["xg_diff"] * (fraction - 0.5)
    frame["is_home_x_score_diff"] = frame["is_home"].astype(int) * frame["score_diff"]
    return frame


def add_goal_ages(frame: pd.DataFrame) -> pd.DataFrame:
    """Windows since each side last scored, from goals in earlier windows only."""
    goals = frame.pivot(index=["match_id", "is_home"], columns="window_index", values="target_goals")
    assert goals.shape[1] == clock.N_WINDOWS and not goals.isna().any().any()
    scored = goals.to_numpy() > 0
    ages = np.full(scored.shape, GOAL_AGE_CAP)
    for w in range(1, clock.N_WINDOWS):
        ages[:, w] = np.where(scored[:, w - 1], 1, np.minimum(ages[:, w - 1] + 1, GOAL_AGE_CAP))
    long = pd.DataFrame(ages, index=goals.index, columns=goals.columns).stack()
    own = pd.MultiIndex.from_arrays([frame["match_id"], frame["is_home"], frame["window_index"]])
    opp = pd.MultiIndex.from_arrays([frame["match_id"], 1 - frame["is_home"], frame["window_index"]])
    return frame.assign(own_goal_age=long.reindex(own).to_numpy(), opp_goal_age=long.reindex(opp).to_numpy())


def load(seasons: List[int] | None = None) -> pd.DataFrame:
    # Filter while reading, so sealed-season rows never reach memory.
    if seasons is not None:
        if SEALED_SEASON in seasons:
            raise ValueError("the sealed season cannot be loaded for development")
        frame = pd.read_parquet(DATASET, filters=[("season", "in", list(seasons))])
    else:
        frame = pd.read_parquet(DATASET, filters=[("season", "!=", SEALED_SEASON)])
    assert not (frame["season"] == SEALED_SEASON).any()
    frame["is_home"] = frame["is_home"].astype(int)
    if PRIOR.exists():
        prior = pd.read_parquet(PRIOR)
        cols = ["match_id", "rating_diff"] + [c for c in ("dc_xg_home", "dc_xg_away") if c in prior]
        frame = frame.merge(prior[cols], on="match_id", how="left")
        home = frame["is_home"] == 1
        frame["tuned_rating_diff"] = np.where(home, frame["rating_diff"], -frame["rating_diff"])
        if "dc_xg_home" in frame:
            frame["dc_xg_for"] = np.where(home, frame["dc_xg_home"], frame["dc_xg_away"])
            frame["dc_xg_against"] = np.where(home, frame["dc_xg_away"], frame["dc_xg_home"])
        frame = frame.drop(columns=[c for c in ("rating_diff", "dc_xg_home", "dc_xg_away") if c in frame])
    if XT.exists():
        xt = pd.read_parquet(XT)
        cols = [c for c in xt.columns if c.rsplit("_", 1)[0] in XT_PREFIXES]
        xt = xt[["match_id", "window_index", "is_home"] + cols].assign(has_xt=1)
        xt["is_home"] = xt["is_home"].astype(int)
        frame = frame.merge(xt, on=["match_id", "window_index", "is_home"], how="left", validate="one_to_one")
        frame["has_xt"] = frame["has_xt"].fillna(0).astype(int)
    if EVIDENCE_PRIOR_FILE.exists() and "tuned_rating_diff" in frame:
        prior_params = json.loads(EVIDENCE_PRIOR_FILE.read_text())
        for alias, src in PRIOR_ALIASES.items():
            if f"{src}_for" not in frame:
                continue
            frame[f"{alias}_for"] = frame[f"{src}_for"]
            frame[f"{alias}_against"] = frame[f"{src}_against"]
            p = prior_params[src]
            trd = frame["tuned_rating_diff"].to_numpy(dtype=float)
            home = frame["is_home"].to_numpy(dtype=float)
            for_prior = np.exp(p["intercept"] + p["rating"] * trd + p["home"] * home)
            against_prior = np.exp(p["intercept"] + p["rating"] * (-trd) + p["home"] * (1.0 - home))
            missing = np.isnan(trd)
            for_prior[missing] = EVIDENCE_AVERAGE_PER_MINUTE[f"{src}_for"]
            against_prior[missing] = EVIDENCE_AVERAGE_PER_MINUTE[f"{src}_against"]
            frame[f"{alias}_for_prior"] = for_prior
            frame[f"{alias}_against_prior"] = against_prior
            if f"{src}_window" in frame:
                frame[f"{alias}_window"] = frame[f"{src}_window"]
    frame = frame.sort_values(["match_id", "is_home", "window_index"]).reset_index(drop=True)
    for total in TRAILING_SOURCES.values():
        if total in frame:
            prev = frame.groupby(["match_id", "is_home"], sort=False)[total].shift(1)
            frame[f"{total}_last"] = (frame[total] - prev).fillna(0.0)
    if "target_goals" in frame:
        frame = add_goal_ages(frame)
    frame = add_derived(frame)
    return frame.sort_values(["match_id", "window_index", "is_home"]).reset_index(drop=True)
