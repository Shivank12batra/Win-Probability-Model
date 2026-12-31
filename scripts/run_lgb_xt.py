#!/usr/bin/env python3
"""LX: LightGBM with all the main model's information (reports/lgb_xt.md).

    PYTHONPATH=src:scripts python3 scripts/run_lgb_xt.py default|tuned|report
"""

from __future__ import annotations

import json
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from run_tuning_experiments import deviance, lgb_settings
from wpm.harness import formula, window_model
from wpm.harness.config import EARLY_STOPPING_ROUNDS, LGB_PARAMS, TEST_SEASONS, fold
from wpm.harness.data import features_for, load
from wpm.harness.run import EXPERIMENTS

FEATURES = features_for(formula.SPEC_XT)
MINUTES = {6: "30", 10: "HT", 13: "60", 16: "75"}
COLUMNS = ["window", "r", "home", "s", "red", "total", "own_age", "opp_age", "xt_for", "xt_against", "xt_recent"]
MONOTONE = {"r": 1, "red": -1}
P = ["p_home", "p_draw", "p_away"]
KEYS = ["match_id", "window_index"]


def inputs(x: pd.DataFrame) -> np.ndarray:
    t = formula.design(x)
    return np.column_stack([
        t["window"], t["r"], t["home"], x["score_diff"], x["red_diff"], t["total"],
        x["own_goal_age"], x["opp_goal_age"], t["xt_for"], t["xt_against"], t["xt_recent"],
    ]).astype(float)


class Trees:
    def __init__(self, setting: dict):
        self.params = {**LGB_PARAMS, **{k: v for k, v in setting.items() if k != "monotone"}}
        if setting.get("monotone"):
            self.params["monotone_constraints"] = [MONOTONE.get(c, 0) for c in COLUMNS]

    def fit(self, train, valid):
        off = [np.log(f["exposure_minutes"].clip(lower=0.1).to_numpy()) for f in (train, valid)]
        self.model = lgb.LGBMRegressor(objective="poisson", random_state=0, **self.params)
        self.model.fit(inputs(train), train["target_goals"], init_score=off[0], eval_set=[(inputs(valid), valid["target_goals"])],
                       eval_init_score=[off[1]], callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)])
        self.best_iteration_ = int(self.model.best_iteration_)
        return self

    def rate_per_minute(self, x):
        return np.exp(self.model.booster_.predict(inputs(x), raw_score=True, num_iteration=self.best_iteration_))


def split(frame, season):
    f = fold(season)
    return [frame[frame["season"].isin(f[k])] for k in ("train", "valid", "test")]


def rps(d, suffix=""):
    y = np.eye(3)[d["outcome"].to_numpy().astype(int)]
    q = d[[c + suffix for c in P]].to_numpy()
    return ((q.cumsum(1) - y.cumsum(1))[:, :2] ** 2).sum(1) / 2


def build(kind: str, frame: pd.DataFrame) -> None:
    path = EXPERIMENTS / f"LX-{kind}"
    path.mkdir(exist_ok=True)
    for season in TEST_SEASONS:
        out = path / f"{season}.parquet"
        if out.exists():
            continue
        t0 = time.time()
        train, valid, test = split(frame, season)
        setting, info = {}, {}
        if kind == "tuned":
            y = valid["target_goals"].to_numpy()
            scores = [deviance(y, window_model.predict(Trees(s).fit(train, valid), valid, FEATURES)) for s in lgb_settings()]
            setting = lgb_settings()[int(np.argmin(scores))]
            info = dict(valid=min(scores), default=scores[0])
        model = Trees(setting).fit(train, valid)
        lam = window_model.predict(model, test, FEATURES)
        test[KEYS + ["is_home", "season", "target_goals"]].assign(lam=lam).to_parquet(path / f"window_{season}.parquet", index=False)
        (path / f"{season}.json").write_text(json.dumps(dict(setting=setting, trees=model.best_iteration_, **info), indent=2))
        print(f"[LX-{kind}] {season} {setting} trees {model.best_iteration_} {info} fitted ({time.time() - t0:.0f}s)", flush=True)
        window_model.project_recursive(model, test[test["window_index"].isin(MINUTES)], FEATURES).to_parquet(out, index=False)
        print(f"[LX-{kind}] {season} projected ({time.time() - t0:.0f}s)", flush=True)


def report(frame: pd.DataFrame) -> None:
    rng = np.random.default_rng(0)
    base = pd.read_parquet(EXPERIMENTS / "LF-both-C" / "predictions.parquet")
    base_w = pd.read_parquet(EXPERIMENTS / "LF-both-C" / "window_preds.parquet")
    score = frame.loc[frame["is_home"] == 1, KEYS + ["score_diff"]]
    for kind in ("default", "tuned"):
        path = EXPERIMENTS / f"LX-{kind}"
        done = [s for s in TEST_SEASONS if (path / f"{s}.parquet").exists()]
        if not done:
            continue
        m = pd.concat([pd.read_parquet(path / f"{s}.parquet") for s in done]).merge(base, on=KEYS, suffixes=("_x", "")).merge(score, on=KEYS)
        assert len(m) == len(MINUTES) * base.loc[base["season"].isin(done), "match_id"].nunique()
        m["a"], m["b"] = rps(m), rps(m, "_x")

        def ci(g):
            d = (g["b"] - g["a"]).groupby(g["match_id"]).mean().to_numpy()
            boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
            return f"formula {g['a'].mean():.5f} LightGBM {g['b'].mean():.5f} diff {d.mean():+.5f} [{np.percentile(boot, 2.5):+.5f}, {np.percentile(boot, 97.5):+.5f}]"

        print(f"\nLX-{kind} seasons {done}\n  all four: {ci(m)}")
        for s in done:
            print(f"  {s}: {ci(m[m['season'] == s])}")
        for w, name in MINUTES.items():
            g = m[m["window_index"] == w]
            lead = g[g["score_diff"].abs() == 1]
            up = lead["score_diff"] > 0
            won = np.where(up, lead["outcome"] == 0, lead["outcome"] == 2).mean()
            said = [np.where(up, lead["p_home" + x], lead["p_away" + x]).mean() for x in ("", "_x")]
            print(f"  {name:>3}: {ci(g)} | one-goal leaders won {won:.3f}, formula {said[0]:.3f}, LightGBM {said[1]:.3f}")
        w = pd.concat([pd.read_parquet(path / f"window_{s}.parquet") for s in done]).merge(base_w, on=KEYS + ["is_home"], suffixes=("", "_f"))
        y = w["target_goals"].to_numpy()
        print(f"  next-window deviance: formula {deviance(y, w['lam_f'].to_numpy()):.5f} LightGBM {deviance(y, w['lam'].to_numpy()):.5f}")


def main(kind: str) -> None:
    frame = formula.neutral_missing_xt(load())
    window_model.ADDED_TIME = window_model.added_time_table(frame)
    if kind == "check":  # projecting only some minutes must equal the saved full run
        train, valid, test = split(frame, 2023)
        some = test[test["window_index"].isin(MINUTES) & test["match_id"].isin(test["match_id"].unique()[:100])]
        p = window_model.project_recursive(formula.fit_one_goal(train, valid, FEATURES), some, FEATURES)
        b = p.merge(pd.read_parquet(EXPERIMENTS / "LF-both-C" / "predictions.parquet"), on=KEYS, suffixes=("_x", ""))
        print("max difference to LF-both-C:", np.abs(b[P].to_numpy() - b[[c + "_x" for c in P]].to_numpy()).max(), len(b))
    elif kind == "report":
        report(frame)
    else:
        build(kind, frame)


if __name__ == "__main__":
    main(sys.argv[1])
