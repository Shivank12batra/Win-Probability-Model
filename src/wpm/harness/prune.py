"""Automatic redundancy pruning: keep a column only if the kept ones don't already say it."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

MAX_SPEARMAN = 0.9
MAX_R2 = 0.9  # same as a variance inflation factor of 10


def _determines(frame: pd.DataFrame, by: str, column: str) -> bool:
    """True if ``by`` fixes ``column``. Only few-valued columns can qualify: a
    near-unique one (a rating) "fixes" everything by giving each match its own value."""
    return frame[by].nunique() <= 50 and frame.groupby(by)[column].nunique().max() == 1


def _reason(frame: pd.DataFrame, column: str, kept: List[str]) -> str | None:
    x = frame[column].to_numpy(dtype=float)
    for k in kept:
        if _determines(frame, k, column):
            return f"fully determined by {k}"
        r = frame[[column, k]].corr("spearman").iloc[0, 1]
        if abs(r) > MAX_SPEARMAN:
            return f"Spearman {r:+.2f} with {k}"
    if kept:
        A = np.column_stack([np.ones(len(x)), frame[kept].to_numpy(dtype=float)])
        residual = x - A @ np.linalg.lstsq(A, x, rcond=None)[0]
        r2 = 1 - residual.var() / x.var()
        if r2 > MAX_R2:
            return f"{100 * r2:.0f}% explained by {', '.join(kept)}"
    return None


def prune(frame: pd.DataFrame, features: List[str]) -> Tuple[List[str], Dict[str, str]]:
    """Strongest link with goals per minute first; returns (kept, dropped -> reason).

    Pass training seasons only. Kept columns come back in their original order.
    """
    weight = frame["exposure_minutes"].to_numpy(dtype=float)
    rate = frame["target_goals"].to_numpy() / weight

    def link(c: str) -> float:
        x = frame[c].to_numpy(dtype=float)
        cov = np.cov(x, rate, aweights=weight)
        return abs(cov[0, 1]) / np.sqrt(cov[0, 0] * cov[1, 1])

    kept: List[str] = []
    dropped: Dict[str, str] = {}
    for column in sorted(features, key=link, reverse=True):
        reason = _reason(frame, column, kept)
        if reason:
            dropped[column] = reason
        else:
            kept.append(column)
    # A weaker column kept later can still fully determine an earlier one.
    for column in list(kept):
        for other in kept:
            if other != column and _determines(frame, other, column):
                dropped[column] = f"fully determined by {other}"
                kept.remove(column)
                break
    return [f for f in features if f in kept], dropped
