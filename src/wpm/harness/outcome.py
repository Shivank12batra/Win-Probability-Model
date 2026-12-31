"""Turn remaining-goal expectations into home/draw/away probabilities."""

from __future__ import annotations

import numpy as np
from scipy.stats import poisson

MAX_GOALS = 15


def outcome_probs_from_poisson(
    lam_home: np.ndarray,
    lam_away: np.ndarray,
    score_home: np.ndarray,
    score_away: np.ndarray,
    max_goals: int = MAX_GOALS,
) -> np.ndarray:
    """P(home win, draw, away win) given the current score and independent
    Poisson remaining goals with means ``lam_home`` and ``lam_away``.

    Returns an (n, 3) array whose rows sum to 1 (tail mass beyond
    ``max_goals`` is renormalised away).
    """
    lam_home = np.asarray(lam_home, dtype=float)
    lam_away = np.asarray(lam_away, dtype=float)
    diff0 = np.asarray(score_home, dtype=int) - np.asarray(score_away, dtype=int)
    goals = np.arange(max_goals + 1)
    ph = poisson.pmf(goals[None, :], lam_home[:, None])  # (n, G)
    pa = poisson.pmf(goals[None, :], lam_away[:, None])
    joint = ph[:, :, None] * pa[:, None, :]  # (n, G, G)
    margin = goals[:, None] - goals[None, :]  # home_rem - away_rem
    final = diff0[:, None, None] + margin[None, :, :]
    p_home = (joint * (final > 0)).sum(axis=(1, 2))
    p_draw = (joint * (final == 0)).sum(axis=(1, 2))
    p_away = (joint * (final < 0)).sum(axis=(1, 2))
    out = np.stack([p_home, p_draw, p_away], axis=1)
    return out / out.sum(axis=1, keepdims=True)
