#!/usr/bin/env python3
"""GR: goal recency, automatic pruning and other model families (reports/goal_recency.md).

    PYTHONPATH=src python3 scripts/run_goal_recency_experiments.py           # run missing, then compare
    PYTHONPATH=src python3 scripts/run_goal_recency_experiments.py --report  # compare only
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

from wpm.harness import metrics, window_model
from wpm.harness.config import TEST_SEASONS
from wpm.harness.data import features_for, load
from wpm.harness.prune import prune
from wpm.harness.run import EXPERIMENTS, compare, run

BASE = "S-champ-C"


class RateModel:
    """A regressor of goals per minute, weighted by minutes (= Poisson with an exposure offset)."""

    best_iteration_ = 0

    def __init__(self, estimator, design=lambda x: x):
        self.estimator, self.design = estimator, design

    def fit(self, train, features, **kwargs):
        minutes = train["exposure_minutes"].clip(lower=0.1).to_numpy()
        self.estimator.fit(self.design(train[features]), train["target_goals"] / minutes, **{k: minutes for k in kwargs["weight_args"]})
        return self

    def rate_per_minute(self, x):
        return self.estimator.predict(self.design(x))


def glm_design(x: pd.DataFrame) -> pd.DataFrame:
    """Hand-made terms: the curves and combinations a tree would find by itself."""
    t = x["window_index"].to_numpy() / 19
    r = np.clip(x["tuned_rating_diff"].to_numpy() / 200, -3, 3)
    s = np.clip(x["score_diff"].to_numpy(), -3, 3)
    red = np.clip(x["red_diff"].to_numpy(), -2, 2)
    home = x["is_home"].to_numpy()
    behind, ahead = np.minimum(s, 0), np.maximum(s, 0)
    return pd.DataFrame(dict(
        window=x["window_index"].to_numpy(), r=r, r2=r**2, r3=r**3, home=home, behind=behind, ahead=ahead, level=(s == 0) * 1.0,
        down_a_man=np.maximum(red, 0), up_a_man=np.maximum(-red, 0), red_t=red * t, total=np.minimum(x["goals_for"] + x["goals_against"], 6).to_numpy(),
        behind_t=behind * t, ahead_t=ahead * t, r_t=r * t, r_s=r * s, r_red=r * red, home_s=home * s, home_t=home * t,
    ))


def fit_glm(train, valid, features, seed):
    pre = ColumnTransformer([("w", OneHotEncoder(drop="first"), ["window"])], remainder=StandardScaler())
    est = make_pipeline(pre, PoissonRegressor(alpha=1e-5, max_iter=2000))
    return RateModel(est, glm_design).fit(train, features, weight_args=["poissonregressor__sample_weight"])


def fit_rf(train, valid, features, seed):
    est = RandomForestRegressor(n_estimators=200, criterion="poisson", min_samples_leaf=200, max_features=0.5, max_samples=0.8, n_jobs=6, random_state=seed)
    return RateModel(est).fit(train, features, weight_args=["sample_weight"])


RUNS = [
    ("GR-champ-C", "state+tuned", None, None),  # must reproduce S-champ-C exactly
    ("GR-glm-C", "state+tuned", fit_glm, [0]),
    ("GR-pruned-C", "pruned", None, None),
    ("GR-rf-C", "state+tuned", fit_rf, [0]),
    ("GR-recency-C", "state+tuned+recency", None, None),
    ("GR-pruned-recency-C", "pruned+recency", None, None),
]


def run_by_season(exp_id: str, spec: str, frame: pd.DataFrame, seeds=None) -> None:
    """Same result as run(), saved season by season so a stopped run can resume."""
    parts = [EXPERIMENTS / "GR-parts" / f"{exp_id}-{s}" for s in TEST_SEASONS]
    for season, part in zip(TEST_SEASONS, parts):
        if not (part / "window_preds.parquet").exists():
            run(f"GR-parts/{part.name}", ["C"], spec, seeds=seeds, folds=[season], frame=frame)
    pred, win = (pd.concat([pd.read_parquet(p / f"{f}.parquet") for p in parts], ignore_index=True) for f in ("predictions", "window_preds"))
    market = frame.loc[frame["is_home"] == 1, ["match_id", "market_p_home", "market_p_draw", "market_p_away"]].drop_duplicates("match_id")
    result = {"outcome": metrics.outcome_level(pred), "kickoff": metrics.kickoff_level(pred, market), "window": metrics.window_level(win)}
    configs = [json.loads((p / "config.json").read_text()) for p in parts]
    path = EXPERIMENTS / exp_id
    path.mkdir()
    (path / "config.json").write_text(json.dumps({**configs[0], "id": exp_id, "folds": list(TEST_SEASONS), "seconds": sum(c["seconds"] for c in configs), "best_iterations": {"window": sum((c["best_iterations"]["window"] for c in configs), [])}}, indent=2))
    pred.to_parquet(path / "predictions.parquet", index=False)
    win.to_parquet(path / "window_preds.parquet", index=False)
    (path / "metrics.json").write_text(json.dumps(result, indent=2, default=float))


def deviance_gap(candidate: str, n_boot: int = 2000) -> dict:
    """Next-window goal deviance vs the champion, match bootstrap."""
    keys = ["match_id", "window_index", "is_home"]
    a, b = (pd.read_parquet(EXPERIMENTS / e / "window_preds.parquet") for e in (BASE, candidate))
    m = a.merge(b[keys + ["lam"]], on=keys, suffixes=("_a", "_b"), validate="one_to_one")
    assert len(m) == len(a) == len(b)
    y = m["target_goals"].to_numpy()

    def dev(lam):
        return 2 * (np.where(y > 0, y * np.log(np.maximum(y, 1) / lam), 0) - (y - lam))

    per = pd.DataFrame(dict(match_id=m["match_id"], a=dev(m["lam_a"]), b=dev(m["lam_b"]))).groupby("match_id").mean()
    d = (per["b"] - per["a"]).to_numpy()
    rng = np.random.default_rng(0)
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(base=per["a"].mean(), candidate=per["b"].mean(), diff=d.mean(), lo=lo, hi=hi)


def report() -> None:
    out = {}
    for exp_id, *_ in RUNS:
        if not (EXPERIMENTS / exp_id / "metrics.json").exists():
            continue
        r = compare(BASE, exp_id)
        r["deviance"] = deviance_gap(exp_id)
        m = json.loads((EXPERIMENTS / exp_id / "metrics.json").read_text())
        r["rps"], r["kickoff"] = m["outcome"]["pooled"]["rps"], m["kickoff"]["model_rps"]
        if exp_id == "GR-pruned-C":
            r["not_worse"] = bool(r["pooled"]["hi"] < 0.0002 and r["d_ece"] <= 0.002)
        out[exp_id] = r
        p, d = r["pooled"], r["deviance"]
        print(f"\n{exp_id}: RPS {r['rps']:.5f} kickoff {r['kickoff']:.4f}  dRPS {p['d_rps']:+.5f} [{p['lo']:+.5f}, {p['hi']:+.5f}] dECE {r['d_ece']:+.4f} -> {r['verdict']} {r.get('not_worse', '')}")
        print(f"  next-window deviance {d['base']:.5f} -> {d['candidate']:.5f}: {d['diff']:+.5f} [{d['lo']:+.5f}, {d['hi']:+.5f}]")
        for ph, q in r["by_phase"].items():
            print(f"    {ph:>7}: {q['d_rps']:+.5f} [{q['lo']:+.5f}, {q['hi']:+.5f}]")
    if (EXPERIMENTS / "GR-pruned-recency-C" / "metrics.json").exists():
        r = compare("GR-recency-C", "GR-pruned-recency-C")
        r["not_worse"] = bool(r["pooled"]["hi"] < 0.0002 and r["d_ece"] <= 0.002)
        out["GR-pruned-recency-C vs GR-recency-C"] = r
        p = r["pooled"]
        print(f"\npruned+recency vs recency: dRPS {p['d_rps']:+.5f} [{p['lo']:+.5f}, {p['hi']:+.5f}] dECE {r['d_ece']:+.4f} not worse: {r['not_worse']}")
    path = EXPERIMENTS / "GR-compare"
    path.mkdir(exist_ok=True)
    (path / "results.json").write_text(json.dumps(out, indent=2, default=float))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="store_true")
    if not parser.parse_args().report:
        frame = load()
        kept, dropped = prune(frame[frame["season"].isin([2020, 2021])], features_for("state+tuned"))
        assert kept == features_for("pruned"), (kept, dropped)
        print("pruned:", dropped, flush=True)
        lightgbm_fit = window_model.fit
        for exp_id, spec, fit, seeds in RUNS:
            if (EXPERIMENTS / exp_id).exists():
                print(f"{exp_id} exists, skipped", flush=True)
                continue
            window_model.fit = fit or lightgbm_fit
            if "recency" in spec:
                run_by_season(exp_id, spec, frame)
                continue
            run(exp_id, ["C"], spec, seeds=seeds, frame=frame)
        window_model.fit = lightgbm_fit
    report()


if __name__ == "__main__":
    main()
