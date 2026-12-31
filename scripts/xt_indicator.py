#!/usr/bin/env python3
"""Indicator-level comparison of xT and xG on the same matches.

    PYTHONPATH=src python3 scripts/xt_indicator.py [--seed 0]

1. Next-window goals: LightGBM Poisson window models (the harness model,
   exposure offset, harness folds) with state+tuned plus one extra column set;
   test Poisson deviance pooled over the three test seasons, paired
   match-cluster bootstrap of the deviance difference.
2. Simple correlations of each column with next-window goals and with the
   residual of the state+tuned model.
3. Half time (window 10): does first-half xT or xG better predict
   second-half goals? Poisson GLM, train 2020-2022, test 2023-2025.

Writes experiments/XT-indicator/results.json. Season 2026 is never loaded.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import StandardScaler

from wpm.harness import window_model
from wpm.harness.config import PHASES, TEST_SEASONS, fold, phase_of
from wpm.harness.data import EVIDENCE_AVERAGE_PER_MINUTE, SHRINK_MINUTES, XT, _elapsed_minutes, features_for, load
from wpm.harness.run import EXPERIMENTS

OUT = EXPERIMENTS / "XT-indicator"
BASE = features_for("state+tuned")
SETS = {
    "none": [],
    "xg": ["xg_for_rate", "xg_against_rate", "xg_window"],
    "evidence": features_for("evidence"),
    "xt": features_for("xt"),
    "xg+xt": ["xg_for_rate", "xg_against_rate", "xg_window"] + features_for("xt"),
    "xg_window": ["xg_window"],
    "xt_window": ["xt_window"],
    "xg_rates": ["xg_for_rate", "xg_against_rate"],
    "xt_rates": ["xt_for_rate", "xt_against_rate"],
    "xtpos": features_for("xtpos"),
    "xtpass": features_for("xtpass"),
    "xtnolag (leaky, sensitivity)": ["xtnolag_for_rate", "xtnolag_against_rate", "xtnolag_window"],
}
PAIRS = [
    ("none", "xg"),
    ("none", "evidence"),
    ("none", "xt"),
    ("xg", "xt"),
    ("xg", "xg+xt"),
    ("xt", "xg+xt"),
    ("none", "xg_window"),
    ("none", "xt_window"),
    ("xg_window", "xt_window"),
    ("xg_rates", "xt_rates"),
    ("xt", "xtpos"),
    ("xt", "xtpass"),
    ("xt", "xtnolag (leaky, sensitivity)"),
]
RESAMPLES = 2000


def restricted_frame() -> pd.DataFrame:
    frame = load(list(range(2020, 2026)))
    frame = frame[frame["has_xt"] == 1].copy()
    # Sensitivity columns without the timing guard (not loaded by load()).
    raw = pd.read_parquet(XT, columns=["match_id", "window_index", "is_home", "xtnolag_for", "xtnolag_against", "xtnolag_window"])
    frame = frame.merge(raw, on=["match_id", "window_index", "is_home"], how="left", validate="one_to_one")
    elapsed = _elapsed_minutes(frame["window_index"])
    avg = EVIDENCE_AVERAGE_PER_MINUTE["xt_for"]
    for side in ("for", "against"):
        frame[f"xtnolag_{side}_rate"] = (frame[f"xtnolag_{side}"] + SHRINK_MINUTES * avg) / (elapsed + SHRINK_MINUTES)
    return frame.sort_values(["match_id", "window_index", "is_home"]).reset_index(drop=True)


def deviance(y: np.ndarray, lam: np.ndarray) -> np.ndarray:
    lam = np.clip(lam, 1e-9, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(y > 0, y * np.log(y / lam), 0.0)
    return 2 * (term - (y - lam))


def cluster_boot(match_ids: np.ndarray, d: np.ndarray, seed: int = 0) -> dict:
    codes, uniq = pd.factorize(match_ids)
    sums = np.bincount(codes, weights=d)
    counts = np.bincount(codes)
    rng = np.random.default_rng(seed)
    boot = np.empty(RESAMPLES)
    for r in range(RESAMPLES):
        w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        boot[r] = (w @ sums) / (w @ counts)
    return {"diff": float(d.mean()), "lo": float(np.percentile(boot, 2.5)), "hi": float(np.percentile(boot, 97.5)), "n_matches": int(len(uniq))}


def window_models(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    preds = []
    for test_season in TEST_SEASONS:
        f = fold(test_season)
        train = frame[frame["season"].isin(f["train"])]
        valid = frame[frame["season"].isin(f["valid"])]
        test = frame[frame["season"].isin(f["test"])]
        out = test[["match_id", "window_index", "is_home", "season", "target_goals"]].copy()
        for name, cols in SETS.items():
            t0 = time.time()
            feats = BASE + cols
            model = window_model.fit(train, valid, feats, seed)
            out[f"lam:{name}"] = window_model.predict(model, test, feats)
            print(f"fold {test_season} {name}: {model.best_iteration_} trees, {time.time() - t0:.0f}s", flush=True)
        preds.append(out)
    return pd.concat(preds, ignore_index=True)


def summarise_windows(p: pd.DataFrame) -> dict:
    y = p["target_goals"].to_numpy()
    dev = {name: deviance(y, p[f"lam:{name}"].to_numpy()) for name in SETS}
    phase = p["window_index"].map(phase_of).to_numpy()
    res = {"n_rows": int(len(p)), "mean_deviance": {k: float(v.mean()) for k, v in dev.items()}, "pairs": {}}
    for a, b in PAIRS:
        d = dev[b] - dev[a]
        entry = {"pooled": cluster_boot(p["match_id"].to_numpy(), d)}
        entry["by_phase"] = {ph: cluster_boot(p["match_id"].to_numpy()[phase == ph], d[phase == ph]) for ph in PHASES}
        res["pairs"][f"{b} vs {a}"] = entry
    return res


def correlations(frame: pd.DataFrame, p: pd.DataFrame) -> dict:
    cols = ["xg_window", "xt_window", "xtpos_window", "xg_for_rate", "xt_for_rate", "xtpos_for_rate", "xg_against_rate", "xt_against_rate"]
    test = frame.merge(p[["match_id", "window_index", "is_home", "lam:none"]], on=["match_id", "window_index", "is_home"])
    resid = test["target_goals"] - test["lam:none"]
    out = {"n_rows_all": int(len(frame)), "n_rows_test": int(len(test)), "with_goals": {}, "with_residual_of_state_tuned": {}}
    for c in cols:
        out["with_goals"][c] = {
            "pearson": float(frame[c].corr(frame["target_goals"])),
            "spearman": float(frame[c].corr(frame["target_goals"], method="spearman")),
        }
        out["with_residual_of_state_tuned"][c] = {
            "pearson": float(test[c].corr(resid)),
            "spearman": float(test[c].corr(resid, method="spearman")),
        }
    out["xg_window_vs_xt_window"] = float(frame["xg_window"].corr(frame["xt_window"]))
    out["xg_for_rate_vs_xt_for_rate"] = float(frame["xg_for_rate"].corr(frame["xt_for_rate"]))
    out["xg_for_vs_xt_for_full_match"] = float(
        frame[frame["window_index"] == 19]["xg_for"].corr(frame[frame["window_index"] == 19]["xt_for"])
    )
    return out


def half_time(frame: pd.DataFrame) -> dict:
    ht = frame[frame["window_index"] == 10].copy()
    ht["y"] = ht["goals_remaining_for"]
    ht["xg_diff_ht"] = ht["xg_for"] - ht["xg_against"]
    ht["xt_diff_ht"] = ht["xt_for"] - ht["xt_against"]
    base = ["tuned_rating_diff", "is_home", "score_diff"]
    specs = {
        "base": base,
        "xg": base + ["xg_for", "xg_against"],
        "xt": base + ["xt_for", "xt_against"],
        "xtpos": base + ["xtpos_for", "xtpos_against"],
        "xg+xt": base + ["xg_for", "xg_against", "xt_for", "xt_against"],
    }
    train = ht[ht["season"].between(2020, 2022)]
    test = ht[ht["season"].between(2023, 2025)]
    dev = {}
    coefs = {}
    for name, cols in specs.items():
        sc = StandardScaler().fit(train[cols])
        glm = PoissonRegressor(alpha=0.0, max_iter=1000).fit(sc.transform(train[cols]), train["y"])
        lam = glm.predict(sc.transform(test[cols]))
        dev[name] = deviance(test["y"].to_numpy(), lam)
        coefs[name] = dict(zip(cols, map(float, glm.coef_)))
    out = {
        "n_train_rows": int(len(train)),
        "n_test_rows": int(len(test)),
        "mean_deviance": {k: float(v.mean()) for k, v in dev.items()},
        "coefficients_per_sd": coefs,
        "pairs": {},
        "correlations": {},
    }
    mid = test["match_id"].to_numpy()
    for a, b in [("base", "xg"), ("base", "xt"), ("xg", "xt"), ("xg", "xg+xt"), ("xt", "xg+xt"), ("xt", "xtpos")]:
        out["pairs"][f"{b} vs {a}"] = cluster_boot(mid, dev[b] - dev[a])
    home = ht[ht["is_home"] == 1]
    sh_diff = home["goals_remaining_for"] - home["goals_remaining_against"]
    for c in ("xg_diff_ht", "xt_diff_ht"):
        out["correlations"][f"{c} vs second-half goal diff"] = float(home[c].corr(sh_diff))
    for c in ("xg_for", "xt_for", "xtpos_for"):
        out["correlations"][f"{c} (1st half) vs own 2nd-half goals"] = float(ht[c].corr(ht["y"]))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    frame = restricted_frame()
    print(f"restricted frame: {frame['match_id'].nunique()} matches, {len(frame):,} rows", flush=True)
    half = half_time(frame)
    print(json.dumps(half["mean_deviance"], indent=1), flush=True)
    p = window_models(frame, args.seed)
    p.to_parquet(OUT / "window_preds.parquet", index=False)
    result = {
        "seed": args.seed,
        "base_features": BASE,
        "sets": SETS,
        "window": summarise_windows(p),
        "correlations": correlations(frame, p),
        "half_time": half,
    }
    (OUT / "results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result["window"]["mean_deviance"], indent=1))


if __name__ == "__main__":
    main()
