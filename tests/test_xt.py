"""Expected Threat features: grid orientation, timing, leakage and mirror."""

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wpm.features import clock, xt

ROOT = Path(__file__).resolve().parents[1]
XT_TABLE = ROOT / "data" / "processed" / "xt_windows.parquet"
COVERAGE = ROOT / "data" / "processed" / "xt_coverage.csv"
RAW = ROOT / "data" / "raw" / "whoscored"
HOME, AWAY = 10, 20
# Every variant on the guarded clock (``xtnolag`` is a sensitivity column on
# WhoScored's raw clock, so cutting events by the guarded clock cannot
# reproduce it; it is never a model feature).
GUARDED_COLUMNS = [
    f"{name}_{part}" for name, spec in xt.VARIANTS.items() if spec[2] == "window" for part in ("for", "against", "window")
]


# ------------------------------------------------------------------ helpers
def _event(team, minute, second=0, period=1, kind="Pass", x=50.0, y=50.0, end=None, ok=True, quals=()):
    e = {
        "teamId": team,
        "minute": minute,
        "second": second,
        "period": {"value": period},
        "type": {"displayName": kind},
        "outcomeType": {"displayName": "Successful" if ok else "Unsuccessful"},
        "x": x,
        "y": y,
        "qualifiers": [{"type": {"displayName": q}} for q in quals],
    }
    if end is not None:
        e["endX"], e["endY"] = end
    return e


def _payload(events):
    return {"home": {"teamId": HOME, "name": "H"}, "away": {"teamId": AWAY, "name": "A"}, "events": events}


def _features(events):
    return xt.window_features(xt.match_actions(_payload(events)), match_id=1)


def _random_events(seed=0, n=400):
    rng = np.random.default_rng(seed)
    events = []
    for _ in range(n):
        period = int(rng.integers(1, 3))
        minute = int(rng.integers(0, 49)) if period == 1 else int(rng.integers(45, 97))
        events.append(
            _event(
                int(rng.choice([HOME, AWAY])),
                minute,
                int(rng.integers(0, 60)),
                period,
                x=float(rng.uniform(0, 100)),
                y=float(rng.uniform(0, 100)),
                end=(float(rng.uniform(0, 100)), float(rng.uniform(0, 100))),
            )
        )
    return events


# --------------------------------------------------------------- the grid
def test_grid_orientation():
    grid = xt.load_grid()
    assert grid.shape == (8, 12)
    row, col = np.unravel_index(grid.argmax(), grid.shape)
    assert col == 11 and row in (3, 4), "highest threat must be central, at the opponent's goal"
    # Symmetric across the pitch width, and rising toward the attacking end
    # along the central lane.
    assert np.allclose(grid, grid[::-1])
    assert (np.diff(grid[3, 4:]) > 0).all()
    assert xt.xt_value(95, 50) > xt.xt_value(50, 50) > xt.xt_value(5, 50)
    # Wide positions near the goal line are worth less than central ones.
    assert xt.xt_value(95, 50) > xt.xt_value(95, 2)


def test_xt_value_cells_and_bounds():
    grid = xt.load_grid()
    assert xt.xt_value(0, 0) == grid[0, 0]
    assert xt.xt_value(100, 100) == grid[7, 11]
    assert xt.xt_value(99.9, 50) == grid[4, 11]
    assert xt.xt_value(-5, 120) == grid[7, 0]  # clipped into the pitch


def test_whoscored_shots_attack_toward_x_100():
    """Both teams' shots, in both halves, are taken at high x."""
    files = sorted(RAW.glob("*.json.gz"))[:20] if RAW.exists() else []
    if not files:
        pytest.skip("no WhoScored files")
    xs = {}
    for f in files:
        d = json.load(gzip.open(f))
        hid = d["home"]["teamId"]
        for e in d["events"]:
            if e["type"]["displayName"] in xt.SHOT_TYPES and e["period"]["value"] in (1, 2):
                if any(q["type"]["displayName"] == "OwnGoal" for q in e.get("qualifiers", [])):
                    continue
                xs.setdefault((e["teamId"] == hid, e["period"]["value"]), []).append(e["x"])
    assert len(xs) == 4
    for key, values in xs.items():
        assert np.median(values) > 75, key


# ----------------------------------------------------------------- timing
def test_whoscored_window_matches_project_clock():
    # WhoScored minute m is FotMob minute m + 1.
    for m in range(0, 45):
        assert xt.whoscored_window(1, m) == clock.event_window(1, m + 1, 0)
    for m in range(45, 90):
        assert xt.whoscored_window(2, m) == clock.event_window(2, m + 1, 0)
    assert [xt.whoscored_window(1, m) for m in (0, 4, 5, 9, 10, 44)] == [0, 0, 1, 1, 2, 8]
    assert [xt.whoscored_window(2, m) for m in (45, 49, 50, 89)] == [10, 10, 11, 18]


def test_stoppage_minutes_go_to_stoppage_windows():
    for m in (45, 46, 47, 50, 55):
        assert xt.whoscored_window(1, m) == clock.FIRST_HALF_STOPPAGE
    for m in (90, 91, 95, 100):
        assert xt.whoscored_window(2, m) == clock.SECOND_HALF_STOPPAGE
    # Extra time, shoot-outs, pre/post-match markers are dropped.
    for period in (0, 3, 4, 5, 14, 16):
        assert xt.whoscored_window(period, 100) is None


def test_lag_only_moves_events_later_within_the_half():
    for period, minutes in ((1, range(0, 50)), (2, range(45, 97))):
        for m in minutes:
            for sec in (0, 30, 59):
                plain = xt.whoscored_window(period, m, sec)
                lagged = xt.whoscored_window(period, m, sec, xt.LAG_SECONDS)
                assert lagged >= plain
                assert clock.window_period(lagged) == period
    # 4:59 is in window 0 but the guard moves it to window 1; 44:30 to stoppage.
    assert xt.whoscored_window(1, 4, 59, 60) == 1
    assert xt.whoscored_window(1, 44, 30, 60) == clock.FIRST_HALF_STOPPAGE
    assert xt.whoscored_window(2, 89, 10, 60) == clock.SECOND_HALF_STOPPAGE
    assert xt.whoscored_window(1, 3, 0, 60) == 0


def test_stoppage_events_are_valued_in_stoppage_window():
    pass_fh = _event(HOME, 46, 10, 1, x=50, y=50, end=(95, 50))  # 45+2
    pass_sh = _event(AWAY, 92, 0, 2, x=50, y=50, end=(95, 50))  # 90+3
    acts = xt.match_actions(_payload([pass_fh, pass_sh]))
    assert sorted(acts["window"]) == [9, 19]
    f = xt.window_features(acts, 1).set_index(["window_index", "is_home"])
    gain = xt.xt_value(95, 50) - xt.xt_value(50, 50)
    assert f.loc[(9, 1), "xt_for"] == 0.0
    assert f.loc[(10, 1), "xt_for"] == pytest.approx(gain)
    assert f.loc[(19, 0), "xt_for"] == 0.0


# -------------------------------------------------------------- actions
def test_pass_filter():
    events = [
        _event(HOME, 10, 0, x=40, y=50, end=(80, 50)),
        _event(HOME, 11, 0, x=40, y=50, end=(80, 50), ok=False),
        _event(HOME, 12, 0, x=40, y=0, end=(80, 50), quals=("ThrowIn",)),
        _event(HOME, 13, 0, x=99, y=0, end=(90, 50), quals=("CornerTaken",)),
        _event(HOME, 14, 0, x=40, y=50, end=(80, 50), quals=("FreekickTaken",)),
    ]
    p = xt.pass_actions(xt.events_frame(_payload(events)))
    assert len(p) == 1
    assert p["xt"].iloc[0] == pytest.approx(xt.xt_value(80, 50) - xt.xt_value(40, 50))


def test_carry_inference():
    # Pass ends at (40, 50); the receiver passes from (70, 50) 4 s later: a carry.
    base = [_event(HOME, 10, 0, x=20, y=50, end=(40, 50)), _event(HOME, 10, 4, x=70, y=50, end=(75, 50))]
    c = xt.carry_actions(xt.events_frame(_payload(base)))
    assert len(c) == 1
    assert c["xt"].iloc[0] == pytest.approx(xt.xt_value(70, 50) - xt.xt_value(40, 50))
    assert c["length_m"].iloc[0] == pytest.approx(30 * 1.05)
    # Too slow, too short, interrupted by the opponent, or across halves: no carry.
    slow = [base[0], _event(HOME, 10, 20, x=70, y=50, end=(75, 50))]
    short = [base[0], _event(HOME, 10, 4, x=41, y=50, end=(75, 50))]
    broken = [base[0], _event(AWAY, 10, 2, kind="Tackle", x=40, y=50), base[1]]
    halves = [_event(HOME, 44, 50, 1, x=20, y=50, end=(40, 50)), _event(HOME, 45, 2, 2, x=70, y=50, end=(75, 50))]
    lost = [_event(HOME, 10, 0, x=20, y=50, end=(40, 50), ok=False), base[1]]
    for events in (slow, short, broken, halves, lost):
        assert len(xt.carry_actions(xt.events_frame(_payload(events)))) == 0
    # A card or substitution in between does not break the carry.
    admin = [base[0], _event(AWAY, 10, 2, kind="Card"), base[1]]
    assert len(xt.carry_actions(xt.events_frame(_payload(admin)))) == 1


# ------------------------------------------------------------- leakage
def test_features_use_only_earlier_windows():
    """Changing or deleting every action at or after window w leaves the
    features of window w untouched; changing an earlier action changes them."""
    events = _random_events()
    full = _features(events).set_index(["window_index", "is_home"]).sort_index()
    cols = GUARDED_COLUMNS
    for w in range(clock.N_WINDOWS):
        kept = [e for e in events if xt.whoscored_window(e["period"]["value"], e["minute"], e["second"], xt.LAG_SECONDS) < w]
        trunc = _features(kept).set_index(["window_index", "is_home"]).sort_index()
        # Carries need the next event: an action just before the cut keeps the
        # same values as long as the carry it closes is also before the cut,
        # which holds because a carry is timed by its closing event.
        assert np.allclose(full.loc[w, cols].to_numpy(), trunc.loc[w, cols].to_numpy()), w


def test_features_arithmetic():
    gain = xt.xt_value(95, 50) - xt.xt_value(50, 50)
    loss = xt.xt_value(10, 50) - xt.xt_value(50, 50)
    events = [
        _event(HOME, 2, 0, x=50, y=50, end=(95, 50)),  # window 0 (+lag: 0)
        _event(HOME, 12, 0, x=50, y=50, end=(10, 50)),  # window 2
        _event(AWAY, 30, 0, x=50, y=50, end=(95, 50)),  # window 6
    ]
    f = _features(events).set_index(["window_index", "is_home"])
    assert f.loc[(0, 1), "xt_for"] == 0.0
    assert f.loc[(1, 1), "xt_for"] == pytest.approx(gain)
    assert f.loc[(3, 1), "xt_for"] == pytest.approx(gain + loss)
    assert f.loc[(3, 1), "xtpos_for"] == pytest.approx(gain)
    # Trailing window = windows w-2 and w-1 only.
    assert f.loc[(2, 1), "xt_window"] == pytest.approx(gain)
    assert f.loc[(3, 1), "xt_window"] == pytest.approx(loss)
    assert f.loc[(4, 1), "xt_window"] == pytest.approx(loss)
    assert f.loc[(5, 1), "xt_window"] == 0.0
    assert f.loc[(7, 0), "xt_for"] == pytest.approx(gain)
    assert f.loc[(7, 1), "xt_against"] == pytest.approx(gain)


# ---------------------------------------------------------------- mirror
def _assert_mirror(frame):
    h = frame[frame["is_home"] == 1].set_index(["match_id", "window_index"]).sort_index()
    a = frame[frame["is_home"] == 0].set_index(["match_id", "window_index"]).sort_index()
    assert h.index.equals(a.index)
    for name in xt.VARIANTS:
        assert np.allclose(h[f"{name}_for"], a[f"{name}_against"])
        assert np.allclose(h[f"{name}_against"], a[f"{name}_for"])


def test_mirror_synthetic():
    frame = _features(_random_events(seed=3))
    assert len(frame) == 40
    _assert_mirror(frame)


def test_mirror_real_table():
    if not XT_TABLE.exists():
        pytest.skip("xt_windows.parquet has not been built")
    frame = pd.read_parquet(XT_TABLE)
    assert (frame.groupby("match_id").size() == 40).all()
    _assert_mirror(frame)


def test_real_truncation_and_no_sealed_season():
    """On real files: rebuilding from events before window w reproduces the
    stored features at w; and no 2026 match is in the table."""
    if not (XT_TABLE.exists() and COVERAGE.exists()):
        pytest.skip("xT table has not been built")
    cov = pd.read_csv(COVERAGE)
    assert cov["season"].max() <= 2025
    stored = pd.read_parquet(XT_TABLE)
    ok = cov[cov["status"] == "ok"].head(3)
    for match_id, ws_id in zip(ok["match_id"], ok["whoscored_id"]):
        payload = json.load(gzip.open(RAW / f"{int(ws_id)}.json.gz"))
        s = stored[stored["match_id"] == match_id].set_index(["window_index", "is_home"]).sort_index()
        for w in (3, 10, 15, 19):
            cut = dict(payload)
            cut["events"] = [
                e
                for e in payload["events"]
                if e.get("period", {}).get("value") in (1, 2)
                and xt.whoscored_window(e["period"]["value"], e.get("minute", 0), e.get("second", 0) or 0, xt.LAG_SECONDS) < w
            ]
            f = xt.window_features(xt.match_actions(cut), match_id).set_index(["window_index", "is_home"]).sort_index()
            cols = GUARDED_COLUMNS
            assert np.allclose(f.loc[w, cols].to_numpy(dtype=float), s.loc[w, cols].to_numpy(dtype=float)), (match_id, w)


def test_load_merges_xt_without_touching_other_columns():
    from wpm.harness import data

    if not (data.DATASET.exists() and XT_TABLE.exists()):
        pytest.skip("tables have not been built")
    frame = data.load([2021])
    raw = pd.read_parquet(data.DATASET)
    raw = raw[raw["season"] == 2021].sort_values(["match_id", "window_index", "is_home"]).reset_index(drop=True)
    assert len(frame) == len(raw)
    # Existing columns are untouched by the merge.
    for col in ("target_goals", "xg_for", "xg_window", "score_diff"):
        assert np.allclose(frame[col].to_numpy(dtype=float), raw[col].to_numpy(dtype=float))
    assert set(data.features_for("state+tuned+evidence+xt")) >= set(data.FEATURE_GROUPS["xt"])
    covered = frame[frame["has_xt"] == 1]
    assert covered["match_id"].nunique() > 0.95 * frame["match_id"].nunique()
    assert covered[data.FEATURE_GROUPS["xt"] + data.FEATURE_GROUPS["xtpos"]].notna().all().all()
    assert frame.loc[frame["has_xt"] == 0, "xt_for_rate"].isna().all()
    # Rate mirror: home xt_for_rate == away xt_against_rate.
    h = covered[covered["is_home"] == 1].set_index(["match_id", "window_index"]).sort_index()
    a = covered[covered["is_home"] == 0].set_index(["match_id", "window_index"]).sort_index()
    assert np.allclose(h["xt_for_rate"], a["xt_against_rate"])
    assert np.allclose(h["xtpos_against_rate"], a["xtpos_for_rate"])
