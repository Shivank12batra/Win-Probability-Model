"""The three evaluation levels, reported together for every run, plus the
paired match-level bootstrap used for every A-vs-B comparison."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from ..eval.metrics import brier_score, log_loss, ranked_probability_score
from .config import PHASES, phase_of

PROB = ["p_home", "p_draw", "p_away"]
CLASSES = ["home", "draw", "away"]

# Decision rule, fixed before any run: adopt B over A only if the pooled
# dRPS 95% CI is entirely below 0 AND mean class-wise ECE does not rise by more
# than this. Otherwise keep the simpler model.
ECE_TOLERANCE = 0.002
BOOTSTRAP_RESAMPLES = 2000


def classwise_ece(probs: np.ndarray, outcomes: np.ndarray, bins: int = 10) -> Dict[str, float]:
    """Per-class calibration error (equal-width bins), so draws are visible."""
    out = {}
    edges = np.linspace(0, 1, bins + 1)
    for k, name in enumerate(CLASSES):
        p = probs[:, k]
        y = (outcomes == k).astype(float)
        which = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
        err = 0.0
        for b in range(bins):
            m = which == b
            if m.any():
                err += m.mean() * abs(y[m].mean() - p[m].mean())
        out[name] = float(err)
    out["mean"] = float(np.mean([out[c] for c in CLASSES]))
    return out


def outcome_level(pred: pd.DataFrame) -> Dict:
    """``pred`` has match_id, window_index, p_home/draw/away and outcome."""
    probs = pred[PROB].to_numpy()
    y = pred["outcome"].to_numpy().astype(int)
    pred = pred.assign(
        rps=ranked_probability_score(probs, y),
        ll=log_loss(probs, y),
        brier=brier_score(probs, y),
        phase=pred["window_index"].map(phase_of),
    )

    def summary(frame: pd.DataFrame) -> Dict:
        p = frame[PROB].to_numpy()
        o = frame["outcome"].to_numpy().astype(int)
        return {
            "n": int(len(frame)),
            "rps": float(frame["rps"].mean()),
            "log_loss": float(frame["ll"].mean()),
            "brier": float(frame["brier"].mean()),
            "ece": classwise_ece(p, o),
        }

    return {
        "pooled": summary(pred),
        "by_phase": {name: summary(pred[pred["phase"] == name]) for name in PHASES},
    }


def draw_reliability(pred: pd.DataFrame, bins=(0, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.7, 1.0)) -> pd.DataFrame:
    cut = pd.cut(pred["p_draw"], bins=list(bins), include_lowest=True)
    return (
        pred.assign(is_draw=(pred["outcome"] == 1).astype(float), bucket=cut)
        .groupby("bucket", observed=True)
        .agg(n=("is_draw", "size"), predicted=("p_draw", "mean"), observed=("is_draw", "mean"))
        .reset_index()
    )


def window_level(win: pd.DataFrame) -> Dict:
    """``win`` has window_index, lam (predicted goals) and target_goals per team row."""
    lam = np.clip(win["lam"].to_numpy(), 1e-9, None)
    y = win["target_goals"].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(y > 0, y * np.log(y / lam), 0.0)
    deviance = 2 * (term - (y - lam))
    win = win.assign(dev=deviance, phase=win["window_index"].map(phase_of))
    deciles = pd.qcut(win["lam"], 10, labels=False, duplicates="drop")
    by_decile = win.groupby(deciles).agg(pred=("lam", "mean"), obs=("target_goals", "mean"))
    return {
        "poisson_deviance": float(deviance.mean()),
        "pred_over_obs": float(lam.sum() / max(y.sum(), 1)),
        "by_phase": {
            name: {
                "deviance": float(g["dev"].mean()),
                "pred": float(g["lam"].mean()),
                "obs": float(g["target_goals"].mean()),
            }
            for name, g in win.groupby("phase")
        },
        "by_decile": by_decile.round(5).to_dict(orient="index"),
    }


def kickoff_level(pred: pd.DataFrame, market: pd.DataFrame) -> Dict:
    """Model at window 0 vs the closing market, on matches that have odds."""
    k = pred[pred["window_index"] == 0].merge(market, on="match_id", how="inner").dropna(
        subset=["market_p_home", "market_p_draw", "market_p_away"]
    )
    y = k["outcome"].to_numpy().astype(int)
    model = k[PROB].to_numpy()
    mkt = k[["market_p_home", "market_p_draw", "market_p_away"]].to_numpy()
    mkt = mkt / mkt.sum(axis=1, keepdims=True)
    return {
        "n": int(len(k)),
        "model_rps": float(ranked_probability_score(model, y).mean()),
        "market_rps": float(ranked_probability_score(mkt, y).mean()),
        "model_log_loss": float(log_loss(model, y).mean()),
        "market_log_loss": float(log_loss(mkt, y).mean()),
    }


def paired_bootstrap(a: pd.DataFrame, b: pd.DataFrame, seed: int = 0) -> Dict:
    """dRPS = RPS(b) - RPS(a) on identical (match, window) rows; negative means
    b is better. Matches are resampled as clusters."""
    keys = ["match_id", "window_index"]
    m = a[keys + PROB + ["outcome"]].merge(b[keys + PROB], on=keys, suffixes=("_a", "_b"))
    y = m["outcome"].to_numpy().astype(int)
    pa = m[[f"{c}_a" for c in PROB]].to_numpy()
    pb = m[[f"{c}_b" for c in PROB]].to_numpy()
    m["d"] = ranked_probability_score(pb, y) - ranked_probability_score(pa, y)
    m["phase"] = m["window_index"].map(phase_of)

    rng = np.random.default_rng(seed)
    matches = m["match_id"].unique()
    index = {mid: i for i, mid in enumerate(matches)}
    m["mi"] = m["match_id"].map(index)
    draws = rng.integers(0, len(matches), size=(BOOTSTRAP_RESAMPLES, len(matches)))
    weights = np.zeros((BOOTSTRAP_RESAMPLES, len(matches)))
    for r in range(BOOTSTRAP_RESAMPLES):
        weights[r] = np.bincount(draws[r], minlength=len(matches))

    def interval(frame: pd.DataFrame) -> Dict:
        sums = np.bincount(frame["mi"], weights=frame["d"], minlength=len(matches))
        counts = np.bincount(frame["mi"], minlength=len(matches))
        boot = (weights @ sums) / np.maximum(weights @ counts, 1)
        return {
            "d_rps": float(frame["d"].mean()),
            "lo": float(np.percentile(boot, 2.5)),
            "hi": float(np.percentile(boot, 97.5)),
            "n_matches": int(frame["match_id"].nunique()),
        }

    return {
        "pooled": interval(m),
        "by_phase": {name: interval(m[m["phase"] == name]) for name in PHASES},
    }
