"""Run one experiment: structure(s) x feature set x folds x seeds, then store
config, metrics and predictions under experiments/<id>/."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import metrics, window_model
from .config import LGB_PARAMS, SEEDS, TEST_SEASONS, fold
from .data import ROOT, features_for, load

EXPERIMENTS = ROOT / "experiments"
STRUCTURES = ("A", "B", "C", "D")


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:  # pragma: no cover
        return "unknown"


def run(
    exp_id: str,
    structures: List[str],
    feature_spec: str,
    seeds: Optional[List[int]] = None,
    folds: Optional[List[int]] = None,
    frame: Optional[pd.DataFrame] = None,
    fit_mode: str = "standard",
) -> Dict[str, Path]:
    if fit_mode not in ("standard", "refit", "scale"):
        raise ValueError(f"unknown fit_mode: {fit_mode!r}")
    seeds = list(seeds or SEEDS)
    folds = list(folds or TEST_SEASONS)
    features = features_for(feature_spec)
    groups = feature_spec.split("+")
    for s in structures:
        if s not in STRUCTURES:
            raise ValueError(s)
    if "C" in structures and not window_model.recursive_supported(groups):
        raise ValueError(f"recursive projection is not exact for {feature_spec}")

    data = frame if frame is not None else load()
    preds: Dict[str, List[pd.DataFrame]] = {s: [] for s in structures}
    windows: List[pd.DataFrame] = []
    per_seed: Dict[str, Dict[int, Dict[int, float]]] = {s: {} for s in structures}
    best_iter: Dict[str, list] = {}
    log_scales: List[float] = []
    started = time.time()

    for test_season in folds:
        f = fold(test_season)
        train = data[data["season"].isin(f["train"])]
        valid = data[data["season"].isin(f["valid"])]
        test = data[data["season"].isin(f["test"])]
        home_test = test[test["is_home"] == 1].sort_values(["match_id", "window_index"])
        seed_probs: Dict[str, List[np.ndarray]] = {s: [] for s in structures}
        seed_lam = []
        for seed in seeds:
            if {"B", "C"} & set(structures):
                model = window_model.fit(train, valid, features, seed)
                best_iter.setdefault("window", []).append(int(model.best_iteration_))
                if fit_mode == "refit":
                    model = window_model.refit_full(train, valid, features, seed, int(model.best_iteration_))
                elif fit_mode == "scale":
                    model.wpm_log_scale = window_model.fit_scale(model, valid, features)
                    log_scales.append(float(model.wpm_log_scale))
                seed_lam.append(window_model.predict(model, test, features))
                if "B" in structures:
                    seed_probs["B"].append(_aligned(window_model.project_frozen(model, test, features), home_test))
                if "C" in structures:
                    seed_probs["C"].append(_aligned(window_model.project_recursive(model, test, features), home_test))
            if "A" in structures:
                from .structures_direct import fit_predict_remaining

                seed_probs["A"].append(_aligned(fit_predict_remaining(train, valid, test, features, seed), home_test))
            if "D" in structures:
                from .structures_direct import fit_predict_classifier

                seed_probs["D"].append(_aligned(fit_predict_classifier(train, valid, test, features, seed), home_test))
            print(f"[{exp_id}] fold {test_season} seed {seed} done ({time.time() - started:.0f}s)", flush=True)

        base = home_test[["match_id", "window_index", "season", "outcome"]].reset_index(drop=True)
        for s in structures:
            for seed, p in zip(seeds, seed_probs[s]):
                y = base["outcome"].to_numpy().astype(int)
                rps = metrics.ranked_probability_score(p, y).mean()
                per_seed[s].setdefault(seed, {})[test_season] = float(rps)
            mean = np.mean(seed_probs[s], axis=0)
            preds[s].append(base.assign(p_home=mean[:, 0], p_draw=mean[:, 1], p_away=mean[:, 2]))
        if seed_lam:
            windows.append(
                test[["match_id", "window_index", "is_home", "season", "target_goals"]]
                .reset_index(drop=True)
                .assign(lam=np.mean(seed_lam, axis=0))
            )

    market = (
        data[data["is_home"] == 1][["match_id", "market_p_home", "market_p_draw", "market_p_away"]]
        .drop_duplicates("match_id")
    )
    written = {}
    for s in structures:
        out_id = exp_id if len(structures) == 1 else f"{exp_id}-{s}"
        pred = pd.concat(preds[s], ignore_index=True)
        result = {
            "outcome": metrics.outcome_level(pred),
            "kickoff": metrics.kickoff_level(pred, market),
            "per_fold_rps": {
                int(season): float(metrics.ranked_probability_score(g[metrics.PROB].to_numpy(), g["outcome"].to_numpy().astype(int)).mean())
                for season, g in pred.groupby("season")
            },
            "per_seed_rps": {str(k): v for k, v in per_seed[s].items()},
            "draw_reliability": metrics.draw_reliability(pred).astype({"bucket": str}).to_dict(orient="records"),
        }
        if windows and s in ("B", "C"):
            result["window"] = metrics.window_level(pd.concat(windows, ignore_index=True))
        config = {
            "id": out_id,
            "structure": s,
            "features": feature_spec,
            "feature_columns": features,
            "seeds": seeds,
            "folds": folds,
            "git": _git_sha(),
            "lgb_params": LGB_PARAMS,
            "window_exposure_offset": window_model.USE_EXPOSURE_OFFSET,
            "best_iterations": best_iter,
            "fit_mode": fit_mode,
            "seconds": round(time.time() - started),
        }
        if fit_mode == "scale":
            config["log_scales"] = log_scales
        path = EXPERIMENTS / out_id
        path.mkdir(parents=True, exist_ok=True)
        (path / "config.json").write_text(json.dumps(config, indent=2))
        (path / "metrics.json").write_text(json.dumps(result, indent=2, default=float))
        pred.to_parquet(path / "predictions.parquet", index=False)
        if windows and s in ("B", "C"):
            pd.concat(windows, ignore_index=True).to_parquet(path / "window_preds.parquet", index=False)
        written[s] = path
        print(f"[{out_id}] RPS {result['outcome']['pooled']['rps']:.5f}  kickoff {result['kickoff']['model_rps']:.4f} vs market {result['kickoff']['market_rps']:.4f}")
    return written


def _aligned(pred: pd.DataFrame, home_test: pd.DataFrame) -> np.ndarray:
    keys = home_test[["match_id", "window_index"]].reset_index(drop=True)
    merged = keys.merge(pred, on=["match_id", "window_index"], how="left")
    if merged[metrics.PROB].isna().any().any():
        raise ValueError("structure returned predictions that do not cover the test rows")
    return merged[metrics.PROB].to_numpy()


def load_predictions(exp_id: str) -> pd.DataFrame:
    return pd.read_parquet(EXPERIMENTS / exp_id / "predictions.parquet")


def compare(a: str, b: str) -> Dict:
    """Paired bootstrap of b against a, with the fixed decision rule applied."""
    pa, pb = load_predictions(a), load_predictions(b)
    boot = metrics.paired_bootstrap(pa, pb)
    ma = json.loads((EXPERIMENTS / a / "metrics.json").read_text())
    mb = json.loads((EXPERIMENTS / b / "metrics.json").read_text())
    d_ece = mb["outcome"]["pooled"]["ece"]["mean"] - ma["outcome"]["pooled"]["ece"]["mean"]
    better = boot["pooled"]["hi"] < 0 and d_ece <= metrics.ECE_TOLERANCE
    worse = boot["pooled"]["lo"] > 0
    boot["d_ece"] = d_ece
    boot["verdict"] = f"adopt {b}" if better else (f"keep {a} ({b} worse)" if worse else f"keep {a} (no clear difference)")
    return boot
