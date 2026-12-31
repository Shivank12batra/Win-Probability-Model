#!/usr/bin/env python3
"""TU: tune the rate model on validation seasons only (reports/tuning.md).

    PYTHONPATH=src python3 scripts/run_tuning_experiments.py           # run missing, then compare
    PYTHONPATH=src python3 scripts/run_tuning_experiments.py --report  # compare only
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from run_goal_recency_experiments import RateModel, fit_glm, glm_design
from wpm.harness import metrics, window_model
from wpm.harness.config import LGB_PARAMS, TEST_SEASONS, fold
from wpm.harness.data import RECENCY_COLUMNS, features_for, load
from wpm.harness.run import EXPERIMENTS, compare, load_predictions, run

BASE = "S-champ-C"
OUT = EXPERIMENTS / "TU-tuning"
MONOTONE = {"tuned_rating_diff": 1, "red_diff": -1}


def lgb_settings(n: int = 40) -> list:
    rng = np.random.default_rng(0)
    out = [{}]
    while len(out) < n:
        out.append(dict(
            num_leaves=int(rng.choice([4, 6, 8, 15, 31, 63])), min_child_samples=int(rng.choice([100, 200, 500, 1000, 2000, 4000])),
            reg_lambda=float(rng.choice([0.0, 1.0, 10.0, 100.0])), colsample_bytree=float(rng.choice([0.5, 0.67, 0.8, 1.0])),
            subsample=float(rng.choice([0.5, 0.8, 1.0])), monotone=bool(rng.integers(2)),
        ))
    return out


def fit_lgb(train, valid, features, seed, setting):
    params = {**LGB_PARAMS, **{k: v for k, v in setting.items() if k != "monotone"}}
    if setting.get("monotone"):
        params["monotone_constraints"] = [MONOTONE.get(f, 0) for f in features]
    original = window_model.LGB_PARAMS
    window_model.LGB_PARAMS = params
    try:
        return default_fit(train, valid, features, seed)
    finally:
        window_model.LGB_PARAMS = original


def fit_glm_alpha(train, valid, features, seed, setting):
    pre = ColumnTransformer([("w", OneHotEncoder(drop="first"), ["window"])], remainder=StandardScaler())
    est = make_pipeline(pre, PoissonRegressor(alpha=setting["alpha"], max_iter=2000))
    return RateModel(est, glm_design).fit(train, features, weight_args=["poissonregressor__sample_weight"])


def fit_rf(train, valid, features, seed, setting):
    est = RandomForestRegressor(n_estimators=200, criterion="poisson", max_samples=0.8, n_jobs=6, random_state=seed, **setting)
    return RateModel(est).fit(train, features, weight_args=["sample_weight"])


def fit_glm_recency(train, valid, features, seed, half_life=None):
    """The untuned formula plus one term per goal age and side."""
    def design(x):
        ages = {f"{c}_{k}": (x[c].to_numpy() == k) * 1.0 for c in RECENCY_COLUMNS for k in (1, 2, 3)}
        return glm_design(x).assign(**ages)

    pre = ColumnTransformer([("w", OneHotEncoder(drop="first"), ["window"])], remainder=StandardScaler())
    est = make_pipeline(pre, PoissonRegressor(alpha=1e-5, max_iter=2000))
    model = RateModel(est, design)
    if half_life is None:
        return model.fit(train, features, weight_args=["poissonregressor__sample_weight"])
    minutes = train["exposure_minutes"].clip(lower=0.1).to_numpy()
    weight = minutes * 0.5 ** ((train["season"].max() - train["season"]).to_numpy() / half_life)
    est.fit(design(train[features]), train["target_goals"] / minutes, poissonregressor__sample_weight=weight)
    return model


default_fit = window_model.fit
FAMILIES = {
    "lgb": (fit_lgb, "pruned", lgb_settings(), None),
    "glm": (fit_glm_alpha, "state+tuned", [dict(alpha=a) for a in (1e-5, 0.0, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2)], [0]),
    "rf": (fit_rf, "state+tuned", [dict(min_samples_leaf=m, max_features=f) for m in (200, 500, 1000, 3000) for f in (0.5, 0.9)], [0]),
}


def deviance(y: np.ndarray, lam: np.ndarray) -> float:
    return float(np.mean(2 * (np.where(y > 0, y * np.log(np.maximum(y, 1) / lam), 0) - (y - lam))))


def tune(family: str, frame: pd.DataFrame, name: str | None = None) -> dict:
    """Best setting per test season, from that fold's validation season."""
    path = OUT / f"{name or family}.json"
    if path.exists():
        return {int(k): v for k, v in json.loads(path.read_text()).items()}
    fit, spec, settings, _ = FAMILIES[family]
    features, best = features_for(spec), {}
    for season in TEST_SEASONS:
        f = fold(season)
        train, valid = frame[frame["season"].isin(f["train"])], frame[frame["season"].isin(f["valid"])]
        y, scores = valid["target_goals"].to_numpy(), []
        for s in settings:
            scores.append(deviance(y, window_model.predict(fit(train, valid, features, 0, s), valid, features)))
        i = int(np.argmin(scores))
        best[season] = dict(setting=settings[i], deviance=scores[i], default=scores[0], all=scores)
        print(f"[tune {family}] {season}: {settings[i]} valid {scores[i]:.5f} (default {scores[0]:.5f})", flush=True)
    OUT.mkdir(exist_ok=True)
    path.write_text(json.dumps(best, indent=2))
    return best


def blend(a: str, b: str, out: str, frame: pd.DataFrame) -> None:
    keys = ["match_id", "window_index", "season", "outcome"]
    m = load_predictions(a).merge(load_predictions(b), on=keys, suffixes=("", "_b"), validate="one_to_one")
    assert len(m) == len(load_predictions(a))
    for c in metrics.PROB:
        m[c] = (m[c] + m[f"{c}_b"]) / 2
    pred = m[keys + list(metrics.PROB)]
    market = frame.loc[frame["is_home"] == 1, ["match_id", "market_p_home", "market_p_draw", "market_p_away"]].drop_duplicates("match_id")
    path = EXPERIMENTS / out
    path.mkdir()
    pred.to_parquet(path / "predictions.parquet", index=False)
    (path / "config.json").write_text(json.dumps({"id": out, "blend": [a, b]}, indent=2))
    (path / "metrics.json").write_text(json.dumps({"outcome": metrics.outcome_level(pred), "kickoff": metrics.kickoff_level(pred, market)}, indent=2, default=float))


def leaders(exp_id: str, frame: pd.DataFrame, window: int = 13) -> tuple:
    """Mean predicted and actual win rate of teams one goal up at 60'."""
    h = frame.loc[(frame["is_home"] == 1) & (frame["window_index"] == window) & (frame["score_diff"].abs() == 1), ["match_id", "score_diff"]]
    p = load_predictions(exp_id)
    p = p[p["window_index"] == window].merge(h, on="match_id")
    up = p["score_diff"] == 1
    return float(np.where(up, p["p_home"], p["p_away"]).mean()), float(np.where(up, p["outcome"] == 0, p["outcome"] == 2).mean())


def report(frame: pd.DataFrame) -> None:
    out = {}
    pairs = [(BASE, e) for e in ("TU-lgb-C", "TU-glm-C", "TU-rf-C", "TU-blend-C", "TU-glm-recency-C")] + [("GR-glm-C", "TU-glm-recency-C"), ("GR-pruned-C", "TU-lgb-C")]
    for a, b in pairs:
        if not (EXPERIMENTS / b / "metrics.json").exists():
            continue
        r, m = compare(a, b), json.loads((EXPERIMENTS / b / "metrics.json").read_text())
        r["leaders_60"] = leaders(b, frame)
        out[f"{b} vs {a}"] = r
        p = r["pooled"]
        print(f"\n{b} vs {a}: RPS {m['outcome']['pooled']['rps']:.5f} kickoff {m['kickoff']['model_rps']:.4f} dRPS {p['d_rps']:+.5f} [{p['lo']:+.5f}, {p['hi']:+.5f}] dECE {r['d_ece']:+.4f} -> {r['verdict']}")
        print(f"  one-goal leaders at 60': predicted {r['leaders_60'][0]:.3f}, won {r['leaders_60'][1]:.3f}")
    OUT.mkdir(exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(out, indent=2, default=float))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="store_true")
    frame = load()
    if not parser.parse_args().report:
        for family, (fit, spec, _, seeds) in FAMILIES.items():
            if (EXPERIMENTS / f"TU-{family}-C" / "metrics.json").exists():
                continue
            best = tune(family, frame)
            # run() fits fold by fold; the validation season tells us which fold this is.
            window_model.fit = lambda tr, va, fe, seed, fit=fit, best=best: fit(tr, va, fe, seed, best[int(va["season"].iloc[0]) + 1]["setting"])
            run(f"TU-{family}-C", ["C"], spec, seeds=seeds, frame=frame)
            window_model.fit = default_fit
        if not (EXPERIMENTS / "TU-blend-C").exists():
            blend("TU-lgb-C", "TU-glm-C", "TU-blend-C", frame)
        if not (EXPERIMENTS / "TU-glm-recency-C" / "metrics.json").exists():
            window_model.fit = fit_glm_recency
            run("TU-glm-recency-C", ["C"], "state+tuned+recency", seeds=[0], frame=frame)
            window_model.fit = default_fit
    report(frame)


if __name__ == "__main__":
    main()
