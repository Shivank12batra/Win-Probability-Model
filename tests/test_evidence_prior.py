"""EP2: evidence rates shrunk toward the team's expected pace (xtp / xgp aliases)."""

import json

import numpy as np
import pandas as pd
import pytest

from wpm.features import clock
from wpm.harness import data, window_model
from wpm.harness.data import EVIDENCE_AVERAGE_PER_MINUTE, EVIDENCE_PRIOR_FILE, SHRINK_MINUTES, add_derived

STATE = ["window_index", "minutes_remaining", "in_stoppage", "is_home", "score_diff", "goals_for", "goals_against", "red_diff"]
XTP = STATE + ["xtp_for_rate", "xtp_against_rate", "xtp_window"]
SEASON = 2022


def _match(match_id, goals, per_window, trd):
    """per_window: {is_home: 20 values} used for xtp_for, xg_for and windows."""
    rows = []
    for w in range(20):
        h = sum(1 for gw, ih in goals if gw < w and ih)
        a = sum(1 for gw, ih in goals if gw < w and not ih)
        for is_home in (1, 0):
            own = np.asarray(per_window[is_home])
            opp = np.asarray(per_window[1 - is_home])
            gf, ga = (h, a) if is_home else (a, h)
            # Mirror the load() prior formulas: own rating_diff and opponent's.
            own_trd = trd if is_home else -trd
            opp_trd = -own_trd
            for_prior = 0.015 * np.exp(0.35 * own_trd + 0.1 * is_home)
            against_prior = 0.015 * np.exp(0.35 * opp_trd + 0.1 * (1 - is_home))
            rows.append(
                {
                    "match_id": match_id,
                    "window_index": w,
                    "is_home": is_home,
                    "season": SEASON,
                    "minutes_remaining": window_model.expected_time_remaining([SEASON], [w])[0],
                    "in_stoppage": clock.in_stoppage(w),
                    "goals_for": gf,
                    "goals_against": ga,
                    "score_diff": gf - ga,
                    "total_goals": gf + ga,
                    "red_diff": 0,
                    "xg_for": own[:w].sum(),
                    "xg_against": opp[:w].sum(),
                    "xg_window": own[max(0, w - 2):w].sum(),
                    "xg_for_last": own[w - 1] if w > 0 else 0.0,
                    "xtp_for": own[:w].sum(),
                    "xtp_against": opp[:w].sum(),
                    "xtp_window": own[max(0, w - 2):w].sum(),
                    "xtp_for_last": own[w - 1] if w > 0 else 0.0,
                    "xtp_for_prior": for_prior,
                    "xtp_against_prior": against_prior,
                }
            )
    return pd.DataFrame(rows)


def _frame():
    rng = np.random.default_rng(1)
    parts = []
    for mid, goals, trd in [(1, [(3, True), (12, False)], 0.4), (2, [], 0.0), (3, [(1, False), (2, False)], -0.3)]:
        rates = {1: rng.gamma(0.5, 0.15, 20), 0: rng.gamma(0.5, 0.12, 20)}
        parts.append(_match(mid, goals, rates, trd))
    return add_derived(pd.concat(parts)).reset_index(drop=True)


class XTPModel:
    """Rate = base x (1 + k * trailing xtp) x (1 + push * [behind])."""

    best_iteration_ = None

    def __init__(self, k=1.5, push=0.0):
        self.k, self.push = k, push

    def predict(self, X, num_iteration=None):
        base = np.where(X["is_home"].to_numpy() == 1, 0.08, 0.065)
        base = np.where(np.isin(X["window_index"].to_numpy(), [9, 19]), base * 0.6, base)
        return base * (1 + self.k * X["xtp_window"].to_numpy()) * (1 + self.push * (X["score_diff"].to_numpy() < 0))


def test_kickoff_rate_equals_prior_exactly():
    frame = add_derived(pd.DataFrame({
        "window_index": [0, 0], "minutes_remaining": [95.0, 95.0], "score_diff": [0, 0], "red_diff": [0, 0],
        "is_home": [1, 0], "xg_for": [0.0, 0.0],
        "xtp_for": [0.0, 0.0], "xtp_against": [0.0, 0.0],
        "xtp_for_prior": [0.021, 0.013], "xtp_against_prior": [0.011, 0.019],
    }))
    assert (frame["xtp_for_rate"].to_numpy() == frame["xtp_for_prior"].to_numpy()).all()
    assert (frame["xtp_against_rate"].to_numpy() == frame["xtp_against_prior"].to_numpy()).all()


def test_load_builds_alias_columns_and_mirrors_priors(tmp_path, monkeypatch):
    a, b, c = -4.0, 0.5, 0.2
    rows = []
    for mid, rating_diff in [(1, 1.0), (2, 0.0)]:
        for w in (0, 1):
            for is_home in (1, 0):
                rows.append({
                    "match_id": mid, "season": SEASON, "window_index": w, "is_home": is_home,
                    "minutes_remaining": 95.0 - 5 * w, "score_diff": 0, "red_diff": 0,
                    "xg_for": 0.1 * w, "xg_against": 0.05 * w, "xg_window": 0.05 * w,
                })
    dataset = tmp_path / "dataset.parquet"
    pd.DataFrame(rows).to_parquet(dataset, index=False)
    prior = tmp_path / "prior.parquet"
    pd.DataFrame({"match_id": [1, 2], "rating_diff": [1.0, 0.0]}).to_parquet(prior, index=False)
    xt = tmp_path / "xt.parquet"
    pd.DataFrame({
        "match_id": [1, 1, 2, 2] * 2,
        "window_index": [0, 0, 0, 0, 1, 1, 1, 1],
        "is_home": [1, 0, 1, 0] * 2,
        "xt_for": [0.0, 0.0, 0.0, 0.0, 0.2, 0.1, 0.1, 0.05],
        "xt_against": [0.0, 0.0, 0.0, 0.0, 0.1, 0.2, 0.05, 0.1],
        "xt_window": [0.0, 0.0, 0.0, 0.0, 0.1, 0.05, 0.05, 0.025],
    }).to_parquet(xt, index=False)
    params = tmp_path / "evidence_prior.json"
    params.write_text(json.dumps({
        "fit_seasons": [2020, 2021],
        "xt": {"intercept": a, "rating": b, "home": c, "n": 10},
        "xg": {"intercept": a, "rating": b, "home": c, "n": 10},
    }))
    monkeypatch.setattr(data, "DATASET", dataset)
    monkeypatch.setattr(data, "PRIOR", prior)
    monkeypatch.setattr(data, "XT", xt)
    monkeypatch.setattr(data, "EVIDENCE_PRIOR_FILE", params)
    frame = data.load([SEASON])

    assert (frame["xtp_for"].to_numpy() == frame["xt_for"].to_numpy()).all()
    assert (frame["xgp_for"].to_numpy() == frame["xg_for"].to_numpy()).all()
    assert frame["xtp_window"].equals(frame["xt_window"])
    assert frame["xgp_window"].equals(frame["xg_window"])
    # Stronger team has higher for-prior and lower against-prior.
    home1 = frame[(frame.match_id == 1) & (frame.is_home == 1) & (frame.window_index == 0)].iloc[0]
    home2 = frame[(frame.match_id == 2) & (frame.is_home == 1) & (frame.window_index == 0)].iloc[0]
    assert home1["xtp_for_prior"] > home2["xtp_for_prior"]
    assert home1["xtp_against_prior"] < home2["xtp_against_prior"]
    # Home row's against-prior is the away row's for-prior in the same match.
    for mid in (1, 2):
        home = frame[(frame.match_id == mid) & (frame.is_home == 1) & (frame.window_index == 0)].iloc[0]
        away = frame[(frame.match_id == mid) & (frame.is_home == 0) & (frame.window_index == 0)].iloc[0]
        assert home["xtp_against_prior"] == pytest.approx(away["xtp_for_prior"], rel=1e-12)
        assert away["xtp_against_prior"] == pytest.approx(home["xtp_for_prior"], rel=1e-12)
    # Missing tuned_rating_diff falls back to the league average.
    partial = tmp_path / "partial_prior.parquet"
    pd.DataFrame({"match_id": [1], "rating_diff": [1.0]}).to_parquet(partial, index=False)
    monkeypatch.setattr(data, "PRIOR", partial)
    no_prior = data.load([SEASON])
    missing = no_prior[no_prior["match_id"] == 2]
    assert np.allclose(missing["xtp_for_prior"], EVIDENCE_AVERAGE_PER_MINUTE["xt_for"])
    assert np.allclose(missing["xtp_against_prior"], EVIDENCE_AVERAGE_PER_MINUTE["xt_against"])
    # Without the json file no alias columns are added.
    monkeypatch.setattr(data, "EVIDENCE_PRIOR_FILE", tmp_path / "missing.json")
    monkeypatch.setattr(data, "PRIOR", prior)
    plain = data.load([SEASON])
    assert not any(col.startswith(("xtp_", "xgp_")) for col in plain.columns)


@pytest.mark.skipif(not data.DATASET.exists(), reason="needs the training table")
def test_priors_on_real_data():
    if not EVIDENCE_PRIOR_FILE.exists():
        pytest.skip("evidence_prior.json has not been fitted")
    frame = data.load([SEASON])
    assert {"xtp_for_prior", "xtp_against_prior", "xtp_window", "xtp_for_rate"} <= set(frame.columns)
    assert frame["xtp_window"].equals(frame["xt_window"])
    assert frame["xgp_window"].equals(frame["xg_window"])
    # The fitted rating coefficient is positive, so a stronger team has a higher
    # for-prior and a lower against-prior.
    params = json.loads(EVIDENCE_PRIOR_FILE.read_text())
    assert params["xt"]["rating"] > 0 and params["xg"]["rating"] > 0
    sub = frame[frame["window_index"] == 0].drop_duplicates("match_id", keep="first")
    hi = sub[sub["tuned_rating_diff"] > 0]
    lo = sub[sub["tuned_rating_diff"] < 0]
    assert (hi["xtp_for_prior"].mean() > lo["xtp_for_prior"].mean())
    assert (hi["xtp_against_prior"].mean() < lo["xtp_against_prior"].mean())
    # Home row's against-prior is the away row's for-prior in the same match.
    match_ids = frame["match_id"].drop_duplicates().iloc[:20]
    few = frame[frame["match_id"].isin(match_ids) & (frame["has_xt"] == 1) & (frame["window_index"] == 0)]
    home = few[few["is_home"] == 1].set_index("match_id").sort_index()
    away = few[few["is_home"] == 0].set_index("match_id").sort_index()
    assert len(home) > 0 and (home.index == away.index).all()
    assert np.allclose(home["xtp_against_prior"], away["xtp_for_prior"])
    assert np.allclose(away["xtp_against_prior"], home["xtp_for_prior"])


def test_projection_holds_pace_and_grows_xtp_total():
    frame = _frame()
    row = frame[(frame.match_id == 1) & (frame.window_index == 4) & (frame.is_home == 1)]
    targets = np.array([4, 5, 6, 10, 19])
    out = window_model._with_clock_and_score(row.iloc[[0] * len(targets)].reset_index(drop=True), targets)
    r = row["xtp_for_rate"].iloc[0]
    expo = window_model.expected_exposure(np.full(20, SEASON), np.arange(20))
    gained = data.elapsed_minutes(targets) - data.elapsed_minutes(4)

    assert np.allclose(out["xtp_for_rate"], r)
    assert np.allclose(out["xtp_against_rate"], row["xtp_against_rate"].iloc[0])
    assert np.allclose(out["xtp_for"], row["xtp_for"].iloc[0] + r * gained)
    expected_window = [
        row["xtp_window"].iloc[0],
        row["xtp_for_last"].iloc[0] + r * expo[4],
        r * (expo[4] + expo[5]),
        r * (expo[8] + expo[9]),
        r * (expo[17] + expo[18]),
    ]
    assert np.allclose(out["xtp_window"], expected_window)
    recomputed = (out["xtp_for"] + SHRINK_MINUTES * out["xtp_for_prior"]) / (
        data.elapsed_minutes(out["window_index"]) + SHRINK_MINUTES
    )
    assert np.allclose(recomputed, r)


def test_recursive_equals_frozen_with_xtp_when_rates_ignore_score():
    model = XTPModel(k=1.5, push=0.0)
    frame = _frame()
    b = window_model.project_frozen(model, frame, XTP)
    c = window_model.project_recursive(model, frame, XTP)
    cols = ["p_home", "p_draw", "p_away"]
    assert np.abs(b[cols].to_numpy() - c[cols].to_numpy()).max() < 2e-3
    assert c.attrs["fallback_rows"] == 0


def test_recursive_supports_ep2_groups():
    assert window_model.recursive_supported(["state", "tuned", "xtp"])
    assert window_model.recursive_supported(["state", "tuned", "xgp"])
    assert window_model.dynamic_features(data.features_for("state+tuned+xtp"))


def test_existing_columns_unchanged_by_aliases():
    frame = _frame()
    base_cols = ["window_index", "minutes_remaining", "score_diff", "red_diff", "is_home",
                 "xg_for", "xg_against", "xg_window", "xt_for", "xt_against", "xt_window"]
    for c in base_cols:
        if c not in frame:
            frame[c] = 0.0
    with_alias = add_derived(frame)
    without = add_derived(frame.drop(columns=[c for c in frame.columns if c.startswith("xtp_")]))
    for col in ("xt_for_rate", "xg_for_rate", "xg_against_rate"):
        assert (with_alias[col].to_numpy() == without[col].to_numpy()).all()


def test_prior_file_records_fit_seasons():
    if not EVIDENCE_PRIOR_FILE.exists():
        pytest.skip("evidence_prior.json has not been fitted")
    params = json.loads(EVIDENCE_PRIOR_FILE.read_text())
    assert params["fit_seasons"] == [2020, 2021]
    for base in ("xt", "xg"):
        assert {"intercept", "rating", "home", "n"} <= set(params[base])
