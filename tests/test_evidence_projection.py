"""In-match evidence in the projections, the kickoff rate fix, the sealed-season
read filter and the shared WhoScored checks."""

import numpy as np
import pandas as pd
import pytest

from wpm.features import clock, whoscored_quality
from wpm.harness import data, window_model
from wpm.harness.data import EVIDENCE_AVERAGE_PER_MINUTE, SHRINK_MINUTES, add_derived

STATE = ["window_index", "minutes_remaining", "in_stoppage", "is_home", "score_diff", "goals_for", "goals_against", "red_diff"]
EVIDENCE = STATE + ["xg_for_rate", "xg_against_rate", "xg_window"]
SEASON = 2022


def _match(match_id, goals, xg_per_window):
    """goals: (window, is_home); xg_per_window: {is_home: 20 per-window values}."""
    rows = []
    for w in range(20):
        h = sum(1 for gw, ih in goals if gw < w and ih)
        a = sum(1 for gw, ih in goals if gw < w and not ih)
        for is_home in (1, 0):
            own, opp = np.asarray(xg_per_window[is_home]), np.asarray(xg_per_window[1 - is_home])
            gf, ga = (h, a) if is_home else (a, h)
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
                }
            )
    return pd.DataFrame(rows)


def _frame():
    rng = np.random.default_rng(1)
    parts = []
    for mid, goals in [(1, [(3, True), (12, False)]), (2, []), (3, [(1, False), (2, False)])]:
        xg = {1: rng.gamma(0.5, 0.15, 20), 0: rng.gamma(0.5, 0.12, 20)}
        parts.append(_match(mid, goals, xg))
    return add_derived(pd.concat(parts)).reset_index(drop=True)


class EvidenceModel:
    """Rate = base x (1 + k * trailing own xG) x (1 + push * [behind])."""

    best_iteration_ = None

    def __init__(self, k=1.5, push=0.0):
        self.k, self.push = k, push

    def rate(self, is_home, score_diff, window_index, xg_window):
        base = np.where(is_home == 1, 0.08, 0.065)
        base = np.where(np.isin(window_index, [9, 19]), base * 0.6, base)
        return base * (1 + self.k * xg_window) * (1 + self.push * (score_diff < 0))

    def predict(self, X, num_iteration=None):
        return self.rate(X["is_home"].to_numpy(), X["score_diff"].to_numpy(), X["window_index"].to_numpy(), X["xg_window"].to_numpy())


# ------------------------------------------------------------ kickoff rate fix
def test_kickoff_rate_is_league_average():
    frame = add_derived(pd.DataFrame({
        "window_index": [0, 0], "minutes_remaining": [95.0, 95.0], "score_diff": [0, 0], "red_diff": [0, 0],
        "is_home": [1, 0], "xg_for": [0.0, 0.0], "shots_for": [0.0, 0.0],
    }))
    assert np.allclose(frame["xg_for_rate"], EVIDENCE_AVERAGE_PER_MINUTE["xg_for"])
    assert np.allclose(frame["shots_for_rate"], EVIDENCE_AVERAGE_PER_MINUTE["shots_for"])


# --------------------------------------------------------- evidence projection
def test_projection_holds_pace_and_rebuilds_trailing_window():
    frame = _frame()
    row = frame[(frame.match_id == 1) & (frame.window_index == 4) & (frame.is_home == 1)]
    targets = np.array([4, 5, 6, 10, 19])
    out = window_model._with_clock_and_score(row.iloc[[0] * len(targets)].reset_index(drop=True), targets)
    r = row["xg_for_rate"].iloc[0]
    expo = window_model.expected_exposure(np.full(20, SEASON), np.arange(20))

    assert np.allclose(out["xg_for_rate"], r)
    assert np.allclose(out["xg_against_rate"], row["xg_against_rate"].iloc[0])
    expected = [
        row["xg_window"].iloc[0],                   # the start window keeps what was observed
        row["xg_for_last"].iloc[0] + r * expo[4],   # actual window 3 + projected window 4
        r * (expo[4] + expo[5]),
        r * (expo[8] + expo[9]),                    # includes expected first-half stoppage
        r * (expo[17] + expo[18]),
    ]
    assert np.allclose(out["xg_window"], expected)
    # Running totals grow at the same pace, so recomputing the rate gives r again.
    recomputed = (out["xg_for"] + SHRINK_MINUTES * EVIDENCE_AVERAGE_PER_MINUTE["xg_for"]) / (
        data.elapsed_minutes(out["window_index"]) + SHRINK_MINUTES
    )
    assert np.allclose(recomputed, r)


def test_kickoff_projection_is_a_normal_match_not_an_empty_one():
    frame = _frame()
    row = frame[(frame.window_index == 0) & (frame.is_home == 1)].iloc[[0] * 3].reset_index(drop=True)
    out = window_model._with_clock_and_score(row, np.array([2, 5, 15]))
    avg = EVIDENCE_AVERAGE_PER_MINUTE["xg_for"]
    assert np.allclose(out["xg_window"], avg * 10.0)  # two regular 5-minute windows at league pace


def test_projection_needs_last_window_column():
    frame = _frame().drop(columns=["xg_for_last"])
    with pytest.raises(KeyError):
        window_model._with_clock_and_score(frame.iloc[[5]].reset_index(drop=True), np.array([8]))


def test_recursive_supports_evidence_groups():
    assert window_model.recursive_supported(["state", "tuned", "evidence"])
    assert window_model.recursive_supported(["state", "tuned", "xt"])
    assert not window_model.recursive_supported(["state", "interactions"])


def test_recursive_equals_frozen_with_evidence_when_rates_ignore_score():
    model = EvidenceModel(k=1.5, push=0.0)
    frame = _frame()
    b = window_model.project_frozen(model, frame, EVIDENCE)
    c = window_model.project_recursive(model, frame, EVIDENCE)
    cols = ["p_home", "p_draw", "p_away"]
    assert np.abs(b[cols].to_numpy() - c[cols].to_numpy()).max() < 2e-3
    assert c.attrs["fallback_rows"] == 0


def _monte_carlo(model, frame, match_id, w0, n=200_000, seed=0):
    """Simulate from (match, w0) with the evidence carried at the start pace."""
    rng = np.random.default_rng(seed)
    start = {s: frame[(frame.match_id == match_id) & (frame.window_index == w0) & (frame.is_home == s)].iloc[0] for s in (1, 0)}
    expo = window_model.expected_exposure(np.full(20, SEASON), np.arange(20))

    def trailing(s, w):
        if w == w0:
            return start[s]["xg_window"]
        r = start[s]["xg_for_rate"]
        part = lambda k: r * expo[k] if k >= w0 else (start[s]["xg_for_last"] if k == w0 - 1 else 0.0)  # noqa: E731
        return part(w - 2) + part(w - 1)

    h = np.full(n, int(start[1]["goals_for"]))
    a = np.full(n, int(start[1]["goals_against"]))
    for w in range(w0, 20):
        lh = model.rate(np.ones(n, int), h - a, np.full(n, w), np.full(n, trailing(1, w)))
        la = model.rate(np.zeros(n, int), a - h, np.full(n, w), np.full(n, trailing(0, w)))
        h, a = h + rng.poisson(lh), a + rng.poisson(la)
    return np.array([(h > a).mean(), (h == a).mean(), (h < a).mean()])


def test_recursive_with_evidence_matches_monte_carlo():
    model = EvidenceModel(k=1.5, push=0.6)
    frame = _frame()
    c = window_model.project_recursive(model, frame, EVIDENCE).set_index(["match_id", "window_index"])
    for match_id, w0 in [(1, 0), (1, 7), (3, 5), (2, 12)]:
        truth = _monte_carlo(model, frame, match_id, w0)
        got = c.loc[(match_id, w0), ["p_home", "p_draw", "p_away"]].to_numpy()
        assert np.abs(got - truth).max() < 4e-3, (match_id, w0, got, truth)


def test_static_feature_sets_still_share_one_table_per_match():
    """Without evidence the recursion keeps the per-(match, red_diff) grouping."""
    assert not window_model.dynamic_features(STATE + ["tuned_rating_diff"])
    assert window_model.dynamic_features(EVIDENCE)


# ----------------------------------------------------- sealed season on read
def test_load_never_reads_sealed_season(tmp_path, monkeypatch):
    rows = pd.DataFrame({"match_id": [1, 1, 2, 2], "season": [2025, 2025, data.SEALED_SEASON, data.SEALED_SEASON],
                         "window_index": [0, 0, 0, 0], "is_home": [1, 0, 1, 0], "minutes_remaining": [95.0] * 4,
                         "score_diff": [0] * 4, "red_diff": [0] * 4})
    path = tmp_path / "ds.parquet"
    rows.to_parquet(path, index=False)
    monkeypatch.setattr(data, "DATASET", path)
    monkeypatch.setattr(data, "PRIOR", tmp_path / "missing.parquet")
    monkeypatch.setattr(data, "XT", tmp_path / "missing2.parquet")
    seen = []
    real = pd.read_parquet

    def spy(p, *args, **kwargs):
        seen.append(kwargs.get("filters"))
        return real(p, *args, **kwargs)

    monkeypatch.setattr(data.pd, "read_parquet", spy)
    frame = data.load()
    assert set(frame["season"]) == {2025}
    assert seen and seen[0] is not None
    with pytest.raises(ValueError):
        data.load([2025, data.SEALED_SEASON])


# --------------------------------------------------------- WhoScored checks
def test_goal_window_shift():
    fm = np.zeros((2, 20), int)
    fm[1, 5] = 1
    same = fm.copy()
    early = np.zeros((2, 20), int)
    early[1, 4] = 1
    late = np.zeros((2, 20), int)
    late[1, 6] = 1
    assert whoscored_quality.goal_window_shift(same, fm) == ""
    assert whoscored_quality.goal_window_shift(early, fm) == "early1"
    assert whoscored_quality.goal_window_shift(late, fm) == "late1"
    assert whoscored_quality.goal_window_shift(np.zeros((2, 20), int), fm) == "count"


def _payload(score="1 : 0"):
    return {"ftScore": score, "home": {"name": "Lens"}, "away": {"name": "Toulouse"}, "startDate": "2026-04-17T19:00:00"}


def _events(goal_window, empty_window=None):
    windows = [w for w in range(20) if w != empty_window]
    ev = pd.DataFrame({"type": "Pass", "is_home": 1, "own_goal": False, "window": windows, "window_nolag": windows})
    goal = pd.DataFrame({"type": ["Goal"], "is_home": [1], "own_goal": [False], "window": [goal_window], "window_nolag": [goal_window]})
    return pd.concat([ev, goal], ignore_index=True)


def _truth():
    gw_h = np.zeros(20, int)
    gw_h[5] = 1
    return {"date": "2026-04-17", "home": "RC Lens", "away": "Toulouse FC", "fg_h": 1, "fg_a": 0, "gw_h": gw_h, "gw_a": np.zeros(20, int)}


def test_check_match_statuses():
    assert whoscored_quality.check_match(_payload(), _events(5), _truth())["status"] == "ok"
    assert whoscored_quality.check_match(_payload("2 : 0"), _events(5), _truth())["status"] == "score_mismatch"
    assert whoscored_quality.check_match(_payload(), _events(4), _truth())["status"] == "goal_timing"
    assert whoscored_quality.check_match(_payload(), _events(5, empty_window=12), _truth())["status"] == "incomplete_events"
    rec = whoscored_quality.check_match(_payload(), _events(5), _truth())
    assert rec["name_sim"] == 1.0 and rec["date_ok"]
