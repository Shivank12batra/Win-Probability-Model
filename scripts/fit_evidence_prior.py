#!/usr/bin/env python3
"""Fit the EP2 team-prior Poisson GLM on full-match totals (reports/evidence_projection.md).

    PYTHONPATH=src python3 scripts/fit_evidence_prior.py

Reads seasons 2020 and 2021 only (inside every fold's training data) and writes
data/processed/evidence_prior.json.
"""

from __future__ import annotations

import json

import numpy as np
from sklearn.linear_model import PoissonRegressor

from wpm.harness import data
from wpm.harness.data import EVIDENCE_AVERAGE_PER_MINUTE, EVIDENCE_PRIOR_FILE


def main() -> None:
    frame = data.load(seasons=[2020, 2021])
    exposure = float(data.elapsed_minutes(np.array([19]))[0])
    assert exposure == 90.0, exposure
    rows = frame[frame["window_index"] == 19]
    out = {"fit_seasons": [2020, 2021]}
    for base in ("xt", "xg"):
        sub = rows[rows["has_xt"] == 1] if base == "xt" else rows
        sub = sub.dropna(subset=["tuned_rating_diff"])
        y = np.clip(sub[f"{base}_for"].to_numpy(dtype=float), 0.0, None) / exposure
        X = np.column_stack([sub["tuned_rating_diff"].to_numpy(dtype=float), sub["is_home"].to_numpy(dtype=float)])
        # Rating differences are in the hundreds: scale them for the solver
        # (the default 100 iterations stop short otherwise), then unscale.
        scale = float(X[:, 0].std())
        model = PoissonRegressor(alpha=0.0, max_iter=5000, tol=1e-10)
        model.fit(np.column_stack([X[:, 0] / scale, X[:, 1]]), y)
        a = float(model.intercept_)
        b, c = float(model.coef_[0]) / scale, float(model.coef_[1])
        out[base] = {"intercept": a, "rating": b, "home": c, "n": int(len(sub))}

        rate0 = 90.0 * np.exp(a + c)  # home team, tuned_rating_diff = 0
        mean_implied = float(np.mean(np.exp(a + b * X[:, 0] + c * X[:, 1])))
        avg = EVIDENCE_AVERAGE_PER_MINUTE[f"{base}_for"]
        print(f"{base}: intercept={a:.6f} rating={b:.6f} home={c:.6f} n={len(sub)}")
        print(f"  implied home per-90 at rating_diff 0: {rate0:.4f}")
        print(f"  mean implied per-minute {mean_implied:.6f} vs league average {avg:.6f}")

    EVIDENCE_PRIOR_FILE.parent.mkdir(parents=True, exist_ok=True)
    EVIDENCE_PRIOR_FILE.write_text(json.dumps(out, indent=2))
    print(f"wrote {EVIDENCE_PRIOR_FILE}")


if __name__ == "__main__":
    main()
