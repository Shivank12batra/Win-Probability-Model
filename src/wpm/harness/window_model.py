"""The 5-minute window rate model and its two projections.

B (frozen): from a start window, query every remaining window with the start
state held fixed (only the clock moves), add up the rates, convolve once.

C (recursive): exact backward induction over (window, home goals, away goals).
After every hypothetical goal the rates are re-queried for the new score, so
game-state feedback (the trailing team pushing) is part of the forecast.

Both share one trained model, so B vs C isolates the projection.

In-match evidence (xG, shots, xT) is projected the same way in both: each team
keeps creating at its current shrunk pace. That keeps every ``*_rate`` column
at its start value and rebuilds the trailing ``*_window`` columns window by
window (see _project_evidence). Holding the trailing columns at their start
values instead would forecast e.g. "no xT for the rest of the match" from
kickoff, an input the model never saw in training.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import poisson

from ..features import clock
from .config import EARLY_STOPPING_ROUNDS, LGB_PARAMS
from .data import (
    DERIVED_STATE_GROUPS,
    EVIDENCE_GROUPS,
    EVIDENCE_TOTALS,
    FEATURE_GROUPS,
    GOAL_AGE_CAP,
    RECENCY_COLUMNS,
    STATIC_GROUPS,
    TRAILING_SOURCES,
    add_derived,
    elapsed_minutes,
)
from .outcome import outcome_probs_from_poisson

# time_remaining for a window whose announcement is not yet known, per season
# (the expected added time is season-specific; see clock.EXPECTED_ADDED_BY_SEASON).
_SEASONS = sorted(clock.EXPECTED_ADDED_BY_SEASON)
_TR = np.array([[clock.time_remaining(w, None, season=s) for w in range(clock.N_WINDOWS)] for s in _SEASONS])


_EXPO = np.array(
    [
        [clock.expected_stoppage(clock.window_period(w), s) if clock.in_stoppage(w) else float(clock.WINDOW_MINUTES) for w in range(clock.N_WINDOWS)]
        for s in _SEASONS
    ]
)

# The window model predicts goals per minute: log(exposure_minutes) is an
# offset, so a longer stoppage window means proportionally more expected goals
# even beyond the stoppage lengths seen in training (added time grew from 2023/24).
USE_EXPOSURE_OFFSET = True


def expected_time_remaining(season: np.ndarray, window_index: np.ndarray) -> np.ndarray:
    row = np.searchsorted(_SEASONS, np.asarray(season).astype(int))
    return _TR[row, np.asarray(window_index).astype(int)]


def expected_exposure(season: np.ndarray, window_index: np.ndarray) -> np.ndarray:
    row = np.searchsorted(_SEASONS, np.asarray(season).astype(int))
    return _EXPO[row, np.asarray(window_index).astype(int)]


# Expected stoppage minutes by (season, window, goal gap 0/1/2/3+), or None for
# the old value that ignores the score (reports/lead_fix.md).
ADDED_TIME = None


def added_time_table(frame: pd.DataFrame) -> np.ndarray:
    """Season ``s`` uses the mean of season ``s - 1`` times a factor per goal gap
    pooled over all seasons before ``s``. The first season uses itself."""
    out = np.repeat(_EXPO[:, :, None], 4, axis=2)
    seasons = sorted(frame["season"].unique())
    for w in (clock.FIRST_HALF_STOPPAGE, clock.SECOND_HALF_STOPPAGE):
        rows = frame[frame["window_index"] == w]
        rows = rows.assign(gap=rows["score_diff"].abs().clip(upper=3).astype(int))
        level = rows.groupby("season")["exposure_minutes"].mean()
        rows = rows.assign(ratio=rows["exposure_minutes"] / rows["season"].map(level))
        for i, s in enumerate(_SEASONS):
            before = [k for k in seasons if k < s] or seasons[:1]
            factor = rows[rows["season"].isin(before)].groupby("gap")["ratio"].mean().reindex(range(4)).fillna(1.0)
            out[i, w] = level[before[-1]] * factor.to_numpy()
    return out


def _offset(frame: pd.DataFrame):
    if not USE_EXPOSURE_OFFSET:
        return None
    return np.log(np.clip(frame["exposure_minutes"].to_numpy(dtype=float), 0.1, None))
IN_STOPPAGE = np.array([clock.in_stoppage(w) for w in range(clock.N_WINDOWS)])

GRID = 6  # extra goals per team tracked by the recursion (top state absorbs)
MAX_GOALS_PER_WINDOW = 3  # tail mass of more goals in one window folds into 3


# With an offset LightGBM starts from 1 goal per minute, not from the average
# rate, and spends its first trees coming down. True starts it at the training
# average. Off by default so earlier experiments stay reproducible
# (reports/tuning.md).
START_AT_AVERAGE = False


def fit(train: pd.DataFrame, valid: pd.DataFrame, features: List[str], seed: int) -> lgb.LGBMRegressor:
    model = lgb.LGBMRegressor(objective="poisson", random_state=seed, **LGB_PARAMS)
    off_t, off_v = _offset(train), _offset(valid)
    if START_AT_AVERAGE:
        model.wpm_log_scale = float(np.log(train["target_goals"].sum() / np.exp(off_t).sum()))
        off_t, off_v = off_t + model.wpm_log_scale, off_v + model.wpm_log_scale
    model.fit(
        train[features],
        train["target_goals"],
        init_score=off_t,
        eval_set=[(valid[features], valid["target_goals"])],
        eval_init_score=None if off_v is None else [off_v],
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
    )
    return model


def _num_iteration(model):
    best = getattr(model, "best_iteration_", None)
    if isinstance(best, (int, np.integer)) and not isinstance(best, bool) and best > 0:
        return int(best)
    return None


def predict(model, frame: pd.DataFrame, features: List[str]) -> np.ndarray:
    if hasattr(model, "rate_per_minute"):  # non-LightGBM families
        return model.rate_per_minute(frame[features]) * np.exp(_offset(frame))
    off = _offset(frame) if "exposure_minutes" in frame else None
    log_scale = getattr(model, "wpm_log_scale", 0.0)
    ni = _num_iteration(model)
    if off is None or not hasattr(model, "booster_"):
        return model.predict(frame[features], num_iteration=ni) * np.exp(log_scale)
    raw = model.predict(frame[features], num_iteration=ni, raw_score=True)
    return np.exp(raw + log_scale + off)


def refit_full(train: pd.DataFrame, valid: pd.DataFrame, features: List[str], seed: int, best_iteration: int) -> lgb.LGBMRegressor:
    """Refit on train+valid, scaling the number of trees to the larger frame."""
    train_valid = pd.concat([train, valid], ignore_index=True)
    n_estimators = max(1, round(best_iteration * len(train_valid) / len(train)))
    model = lgb.LGBMRegressor(
        objective="poisson",
        random_state=seed,
        **{**LGB_PARAMS, "n_estimators": n_estimators},
    )
    model.fit(
        train_valid[features],
        train_valid["target_goals"],
        init_score=_offset(train_valid),
    )
    return model


def fit_scale(model, valid: pd.DataFrame, features: List[str]) -> float:
    """Log factor that rescales predictions to match total validation goals."""
    assert not hasattr(model, "wpm_log_scale"), "model already has a log scale"
    return float(np.log(valid["target_goals"].sum() / predict(model, valid, features).sum()))


def _with_clock_and_score(base: pd.DataFrame, windows: np.ndarray, gf=None, ga=None) -> pd.DataFrame:
    """Rewrite clock (and optionally score) columns, then refresh derived columns
    that depend on them. Evidence rates stay at their start-row values."""
    out = base.copy()
    start = out["window_index"].to_numpy().astype(int)
    windows = np.asarray(windows).astype(int)
    _project_evidence(out, start, windows)
    out["window_index"] = windows
    out["minutes_remaining"] = expected_time_remaining(out["season"].to_numpy(), windows)
    out["exposure_minutes"] = expected_exposure(out["season"].to_numpy(), windows)
    out["in_stoppage"] = IN_STOPPAGE[windows]
    if gf is None:  # no goals simulated: every goal simply gets older
        for c in RECENCY_COLUMNS:
            if c in out:
                out[c] = np.minimum(out[c].to_numpy() + windows - start, GOAL_AGE_CAP)
    if gf is not None:
        out["goals_for"] = gf
        out["goals_against"] = ga
        out["score_diff"] = gf - ga
        out["total_goals"] = gf + ga
    if ADDED_TIME is not None:
        row = np.searchsorted(_SEASONS, out["season"].to_numpy().astype(int))
        gap = np.minimum(np.abs(out["score_diff"].to_numpy().astype(int)), 3)
        out["exposure_minutes"] = ADDED_TIME[row, windows, gap]
    keep = [c for c in out.columns if c.endswith("_rate")]
    held = out[keep].copy()
    out = add_derived(out)
    out[keep] = held
    return out


def _project_evidence(out: pd.DataFrame, start: np.ndarray, windows: np.ndarray) -> None:
    """Carry in-match evidence from each row's start window to ``windows``.

    Pace assumption: from the start of window ``start`` on, each team keeps
    creating at its current shrunk per-minute rate r. Running totals grow by
    r x minutes, which leaves every rate at r (held exactly by the caller), and
    the trailing two-window sums become: actual own value of window start-1
    (``<total>_last``) for the part already played, r x exposure for the rest.
    Rows with ``windows == start`` keep their observed values.
    """
    if not len(out):
        return
    later = windows > start
    season = out["season"].to_numpy()
    gained = elapsed_minutes(windows) - elapsed_minutes(start)
    for total in EVIDENCE_TOTALS:
        rate = f"{total}_rate"
        if total in out and rate in out:
            out[total] = out[total].to_numpy() + np.where(later, out[rate].to_numpy() * gained, 0.0)
    if "xg_diff" in out and "xg_for" in out and "xg_against" in out:
        out["xg_diff"] = out["xg_for"] - out["xg_against"]
    for col, total in TRAILING_SOURCES.items():
        rate, last = f"{total}_rate", f"{total}_last"
        if col not in out or rate not in out:
            continue
        if last not in out:
            raise KeyError(f"{last} is needed to project {col}; load the frame with data.load()")
        r = out[rate].to_numpy()
        parts = []
        for back in (2, 1):
            k = windows - back
            projected = r * expected_exposure(season, np.clip(k, 0, clock.N_WINDOWS - 1))
            value = np.where(k >= start, projected, np.where(k == start - 1, out[last].to_numpy(), np.nan))
            parts.append(value)
        trailing = parts[0] + parts[1]
        if np.isnan(trailing[later]).any():
            raise AssertionError("trailing window reaches before start-1")
        out[col] = np.where(later, trailing, out[col].to_numpy())


_ALWAYS = (
    "match_id", "season", "window_index", "minutes_remaining", "exposure_minutes", "in_stoppage",
    "is_home", "score_diff", "goals_for", "goals_against", "total_goals", "red_diff",
    "elo_diff", "xg_diff",
)


def _slim(frame: pd.DataFrame, features: List[str]) -> pd.DataFrame:
    """Only the columns a projection reads, so replicating rows stays cheap.

    Evidence columns are kept only for models that use them: they are missing
    for some matches, which must not stop a model that never reads them."""
    needs_evidence = dynamic_features(features) or "xg_diff_x_fraction" in features
    evidence = [] if not needs_evidence else [
        c for c in frame.columns
        if c in EVIDENCE_TOTALS or c.endswith("_rate") or c.endswith("_last") or c.endswith("_prior") or c in TRAILING_SOURCES
    ]
    keep = list(dict.fromkeys([c for c in _ALWAYS if c in frame] + evidence + list(features)))
    return frame[keep]


def dynamic_features(features: List[str]) -> bool:
    """True when a feature set has in-match evidence columns."""
    evidence = {c for g in EVIDENCE_GROUPS for c in FEATURE_GROUPS.get(g, [])}
    return bool(evidence.intersection(features))


def _pairs(test: pd.DataFrame, features: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    test = _slim(test, features)
    home = test[test["is_home"] == 1].sort_values(["match_id", "window_index"]).reset_index(drop=True)
    away = test[test["is_home"] == 0].sort_values(["match_id", "window_index"]).reset_index(drop=True)
    assert (home["match_id"].to_numpy() == away["match_id"].to_numpy()).all()
    assert (home["window_index"].to_numpy() == away["window_index"].to_numpy()).all()
    return home, away


# ------------------------------------------------------------------- frozen (B)
def _frozen_total(model, rows: pd.DataFrame, own_rate: np.ndarray, features: List[str]) -> np.ndarray:
    """Own-window rate + frozen-state rates for every later window."""
    w0 = rows["window_index"].to_numpy().astype(int)
    counts = 19 - w0
    total = own_rate.astype(float).copy()
    if counts.sum() == 0:
        return total
    owner = np.repeat(np.arange(len(rows)), counts)
    offsets = np.concatenate([np.arange(1, c + 1) for c in counts])
    future = _with_clock_and_score(
        rows.iloc[owner].reset_index(drop=True), (w0[owner] + offsets).astype(int)
    )
    rates = predict(model, future, features)
    np.add.at(total, owner, rates)
    return total


def project_frozen(model, test: pd.DataFrame, features: List[str]) -> pd.DataFrame:
    home, away = _pairs(test, features)
    lam_h_row = predict(model, home, features)
    lam_a_row = predict(model, away, features)
    lam_h = _frozen_total(model, home, lam_h_row, features)
    lam_a = _frozen_total(model, away, lam_a_row, features)
    probs = outcome_probs_from_poisson(lam_h, lam_a, home["goals_for"], home["goals_against"])
    return _frame(home, probs)


# ---------------------------------------------------------------- recursive (C)
def recursive_supported(spec_groups: List[str]) -> bool:
    return all(
        g in ("state", "recency", "pruned") or g in STATIC_GROUPS or g in DERIVED_STATE_GROUPS or g in EVIDENCE_GROUPS
        for g in spec_groups
    )


def _pmf_matrix(lam: np.ndarray) -> np.ndarray:
    """(..., MAX+1) Poisson pmf with the tail folded into the last bucket."""
    k = np.arange(MAX_GOALS_PER_WINDOW + 1)
    pmf = poisson.pmf(k, lam[..., None])
    pmf[..., -1] = 1.0 - pmf[..., :-1].sum(axis=-1)
    return np.clip(pmf, 0.0, 1.0)


def _shift(values: np.ndarray, i: int, axis: int) -> np.ndarray:
    """values[..., min(x + i, GRID-1), ...] along ``axis`` (top state absorbs)."""
    if i == 0:
        return values
    idx = np.minimum(np.arange(GRID) + i, GRID - 1)
    return np.take(values, idx, axis=axis)


def project_recursive(model, test: pd.DataFrame, features: List[str], batch: int = 400) -> pd.DataFrame:
    if set(RECENCY_COLUMNS).intersection(features):
        return _project_recursive_recency(model, test, features)
    home, away = _pairs(test, features)
    lam_h_row = predict(model, home, features)
    lam_a_row = predict(model, away, features)

    # A group shares every static feature: (match, red_diff). Its table covers
    # windows from its first start window to 19, scores base..base+GRID-1.
    # Evidence columns differ at every start window, so with them each start
    # row gets its own table.
    home = home.copy()
    if dynamic_features(features):
        home["_g"] = np.arange(len(home))
        batch = min(batch, 150)
    else:
        home["_g"] = home.groupby(["match_id", "red_diff"], sort=False).ngroup()
    first_pos = home.groupby("_g", sort=False).head(1).index.to_numpy()

    values = np.full((len(home), 3), np.nan)
    for start in range(0, len(first_pos), batch):
        pos = first_pos[start : start + batch]
        first_home = home.loc[pos]
        V = _backward(model, first_home, away.loc[pos], features)  # (n, 21, G, G, 3)
        _fill_values(values, home, first_home["_g"].to_numpy(), first_home, V, lam_h_row, lam_a_row)

    # Start points the table cannot serve (score left the grid): frozen fallback.
    missing = np.isnan(values[:, 0])
    if missing.any():
        lam_h = _frozen_total(model, home[missing], lam_h_row[missing], features)
        lam_a = _frozen_total(model, away[missing], lam_a_row[missing], features)
        values[missing] = outcome_probs_from_poisson(
            lam_h, lam_a, home.loc[missing, "goals_for"], home.loc[missing, "goals_against"]
        )
    values = values / values.sum(axis=1, keepdims=True)
    out = _frame(home, values)
    out.attrs["fallback_rows"] = int(missing.sum())
    return out


def _backward(model, first_home: pd.DataFrame, first_away: pd.DataFrame, features: List[str]) -> np.ndarray:
    n = len(first_home)
    wf = first_home["window_index"].to_numpy().astype(int)
    hb = first_home["goals_for"].to_numpy().astype(int)
    ab = first_home["goals_against"].to_numpy().astype(int)

    # Query every (group, window >= wf, hi, ai) for both teams.
    counts = (20 - wf) * GRID * GRID
    owner = np.repeat(np.arange(n), counts)
    local = np.concatenate([np.arange(c) for c in counts])
    w = wf[owner] + local // (GRID * GRID)
    hi = (local // GRID) % GRID
    ai = local % GRID
    gh = hb[owner] + hi
    ga = ab[owner] + ai

    home_q = _with_clock_and_score(first_home.iloc[owner].reset_index(drop=True), w, gh, ga)
    away_q = _with_clock_and_score(first_away.iloc[owner].reset_index(drop=True), w, ga, gh)
    lam_h = np.zeros((n, 20, GRID, GRID))
    lam_a = np.zeros((n, 20, GRID, GRID))
    lam_h[owner, w, hi, ai] = predict(model, home_q, features)
    lam_a[owner, w, hi, ai] = predict(model, away_q, features)

    # Terminal values: outcome of the final score.
    diff = (hb[:, None, None] + np.arange(GRID)[None, :, None]) - (ab[:, None, None] + np.arange(GRID)[None, None, :])
    V = np.zeros((n, 21, GRID, GRID, 3))
    V[:, 20, :, :, 0] = diff > 0
    V[:, 20, :, :, 1] = diff == 0
    V[:, 20, :, :, 2] = diff < 0
    for win in range(19, -1, -1):
        ph = _pmf_matrix(lam_h[:, win])  # (n, G, G, M)
        pa = _pmf_matrix(lam_a[:, win])
        nxt = V[:, win + 1]
        acc = np.zeros_like(nxt)
        for i in range(MAX_GOALS_PER_WINDOW + 1):
            shifted_h = _shift(nxt, i, axis=1)
            for j in range(MAX_GOALS_PER_WINDOW + 1):
                weight = (ph[..., i] * pa[..., j])[..., None]
                acc += weight * _shift(shifted_h, j, axis=2)
        V[:, win] = acc
    return V


def _fill_values(values, home, gids, sub_first, V, lam_h_row, lam_a_row) -> None:
    pos_in_batch = {g: k for k, g in enumerate(gids)}
    mask = home["_g"].isin(gids).to_numpy()
    idx = np.where(mask)[0]
    k = home["_g"].to_numpy()[idx]
    k = np.array([pos_in_batch[g] for g in k])
    w0 = home["window_index"].to_numpy()[idx].astype(int)
    hi = home["goals_for"].to_numpy()[idx].astype(int) - sub_first["goals_for"].to_numpy()[k].astype(int)
    ai = home["goals_against"].to_numpy()[idx].astype(int) - sub_first["goals_against"].to_numpy()[k].astype(int)
    inside = (hi >= 0) & (hi < GRID - 1) & (ai >= 0) & (ai < GRID - 1)

    # Stoppage start windows know the announced added time; the table assumed
    # the expected value. Use the start row's own rate for that window and the
    # table from the next window on. Window 19 reduces to the frozen formula.
    for r, kk, w, h, a, ok in zip(idx, k, w0, hi, ai, inside):
        if not ok:
            continue
        if w in (clock.FIRST_HALF_STOPPAGE, clock.SECOND_HALF_STOPPAGE):
            ph = _pmf_matrix(np.array(lam_h_row[r]))
            pa = _pmf_matrix(np.array(lam_a_row[r]))
            nxt = V[kk, w + 1]
            acc = np.zeros(3)
            for i in range(MAX_GOALS_PER_WINDOW + 1):
                for j in range(MAX_GOALS_PER_WINDOW + 1):
                    acc += ph[i] * pa[j] * nxt[min(h + i, GRID - 1), min(a + j, GRID - 1)]
            values[r] = acc
        else:
            values[r] = V[kk, w, h, a]


# ------------------------------------------- recursive (C) with goal recency
def _step(V: np.ndarray, lam_h: np.ndarray, lam_a: np.ndarray, hi, ai, oh, oa) -> np.ndarray:
    """One window of the recursion. ``V`` is (n, G, G, K, K, 3): the value at the
    start of the next window. The rates and the state arrays (score offsets
    ``hi, ai`` and zero-based goal ages ``oh, oa``) share a shape (n, ...).
    """
    n = np.arange(len(V)).reshape((-1,) + (1,) * (lam_h.ndim - 1))
    ph, pa = _pmf_matrix(lam_h), _pmf_matrix(lam_a)
    older_h, older_a = np.minimum(oh + 1, GOAL_AGE_CAP - 1), np.minimum(oa + 1, GOAL_AGE_CAP - 1)
    acc = np.zeros(lam_h.shape + (3,))
    for i in range(MAX_GOALS_PER_WINDOW + 1):
        for j in range(MAX_GOALS_PER_WINDOW + 1):
            nxt = V[
                n,
                np.minimum(hi + i, GRID - 1),
                np.minimum(ai + j, GRID - 1),
                0 if i else older_h,
                0 if j else older_a,
            ]
            acc += (ph[..., i] * pa[..., j])[..., None] * nxt
    return acc


def _project_recursive_recency(model, test: pd.DataFrame, features: List[str], batch: int = 100) -> pd.DataFrame:
    """The recursion with each side's goal age added to its state."""
    home, away = _pairs(test, features)
    own, opp = RECENCY_COLUMNS
    lam_h_row, lam_a_row = predict(model, home, features), predict(model, away, features)
    if dynamic_features(features):  # evidence differs at every start row: one table each
        gid = np.arange(len(home))
    else:
        gid = home.groupby(["match_id", "red_diff"], sort=False).ngroup().to_numpy()
    first_pos = home.groupby(gid, sort=False).head(1).index.to_numpy()
    gf, ga = home["goals_for"].to_numpy().astype(int), home["goals_against"].to_numpy().astype(int)
    w0 = home["window_index"].to_numpy().astype(int)
    age_h, age_a = home[own].to_numpy().astype(int) - 1, home[opp].to_numpy().astype(int) - 1
    K = GOAL_AGE_CAP
    grid = np.indices((GRID, GRID, K, K)).reshape(4, -1)
    size = grid.shape[1]
    values = np.full((len(home), 3), np.nan)

    for start in range(0, len(first_pos), batch):
        pos = first_pos[start : start + batch]
        n = len(pos)
        member = np.flatnonzero((gid >= gid[pos[0]]) & (gid <= gid[pos[-1]]))
        k = gid[member] - gid[pos[0]]
        hi, ai = gf[member] - gf[pos][k], ga[member] - ga[pos][k]
        inside = (hi >= 0) & (hi < GRID - 1) & (ai >= 0) & (ai < GRID - 1)
        diff = (gf[pos] - ga[pos])[:, None] + grid[0] - grid[1]
        V = np.stack([diff > 0, diff == 0, diff < 0], axis=-1).astype(float).reshape(n, GRID, GRID, K, K, 3)
        for w in range(clock.N_WINDOWS - 1, w0[pos].min() - 1, -1):
            here = (w0[member] == w) & inside
            stoppage = w in (clock.FIRST_HALF_STOPPAGE, clock.SECOND_HALF_STOPPAGE)
            if stoppage and here.any():
                # The start row knows the announced added time; use its own rate.
                m, kk = member[here], k[here]
                values[m] = _step(V[kk], lam_h_row[m], lam_a_row[m], hi[here], ai[here], age_h[m], age_a[m])
            live = np.flatnonzero(w0[pos] <= w)
            who = np.repeat(live, size)
            h, a, oh, oa = np.tile(grid, len(live))
            gh, gaw = gf[pos][who] + h, ga[pos][who] + a
            ws = np.full(len(who), w)
            q_h = _with_clock_and_score(home.loc[pos[who]].reset_index(drop=True), ws, gh, gaw)
            q_a = _with_clock_and_score(away.loc[pos[who]].reset_index(drop=True), ws, gaw, gh)
            q_h[own], q_h[opp] = oh + 1, oa + 1
            q_a[own], q_a[opp] = oa + 1, oh + 1
            shape = (len(live), GRID, GRID, K, K)
            idx = np.indices(shape)
            new = _step(
                V[live], predict(model, q_h, features).reshape(shape), predict(model, q_a, features).reshape(shape), *idx[1:]
            )
            V = V.copy()
            V[live] = new
            if not stoppage and here.any():
                m = member[here]
                values[m] = V[k[here], hi[here], ai[here], age_h[m], age_a[m]]

    missing = np.isnan(values[:, 0])
    if missing.any():
        lam_h = _frozen_total(model, home[missing], lam_h_row[missing], features)
        lam_a = _frozen_total(model, away[missing], lam_a_row[missing], features)
        values[missing] = outcome_probs_from_poisson(lam_h, lam_a, home.loc[missing, "goals_for"], home.loc[missing, "goals_against"])
    values = values / values.sum(axis=1, keepdims=True)
    out = _frame(home, values)
    out.attrs["fallback_rows"] = int(missing.sum())
    return out


def _frame(home: pd.DataFrame, probs: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "match_id": home["match_id"].to_numpy(),
            "window_index": home["window_index"].to_numpy(),
            "p_home": probs[:, 0],
            "p_draw": probs[:, 1],
            "p_away": probs[:, 2],
        }
    )
