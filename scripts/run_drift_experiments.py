#!/usr/bin/env python3
"""DR: two fit modes for the window model (refit on train+valid, or rescale on validation).

    PYTHONPATH=src python3 scripts/run_drift_experiments.py           # run missing, then compare
    PYTHONPATH=src python3 scripts/run_drift_experiments.py --report  # compare only

Same restricted frame, folds and seeds as scripts/run_xt_experiments.py.
Existing experiment folders are never overwritten.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from run_xt_experiments import TIGHTNESS, restricted_frame, subset_compare, tightness
from wpm.harness.run import EXPERIMENTS, compare, load_predictions, run

RUNS = [
    ("DR-refit", ["C"], "state+tuned", "refit"),
    ("DR-scale", ["C"], "state+tuned", "scale"),
]
PRIMARY = ("XT-champC", "DR-refit", "PRIMARY: refit on train+valid vs champion")
SECONDARY = [
    ("XT-champC", "DR-scale", "rate rescaled on validation vs champion"),
    ("DR-scale", "DR-refit", "refit vs rescale"),
]
REPORT_IDS = ("XT-champC", "DR-refit", "DR-scale")


def _run_summary(exp_id: str) -> dict:
    path = EXPERIMENTS / exp_id
    m = json.loads((path / "metrics.json").read_text())
    pred = load_predictions(exp_id)
    win = pd.read_parquet(path / "window_preds.parquet")
    pooled_ece = m["outcome"]["pooled"]["ece"]
    per_season = {
        int(season): float(g["lam"].sum() / max(g["target_goals"].sum(), 1))
        for season, g in win.groupby("season")
    }
    return {
        "rps": m["outcome"]["pooled"]["rps"],
        "ece": {k: pooled_ece[k] for k in ("home", "draw", "away", "mean")},
        "mean_draw_prob": float(pred["p_draw"].mean()),
        "observed_draw_rate": float((pred["outcome"] == 1).mean()),
        "window_pred_over_obs": m["window"]["pred_over_obs"],
        "window_pred_over_obs_by_season": per_season,
    }


def report() -> dict:
    out = {"runs": {}, "comparisons": []}
    for exp_id in REPORT_IDS:
        out["runs"][exp_id] = _run_summary(exp_id)
        r = out["runs"][exp_id]
        print(
            f"\n{exp_id}: RPS {r['rps']:.5f}  ECE home {r['ece']['home']:.4f} draw {r['ece']['draw']:.5f} "
            f"away {r['ece']['away']:.4f} mean {r['ece']['mean']:.4f}  "
            f"draw pred {r['mean_draw_prob']:.4f} obs {r['observed_draw_rate']:.4f}  "
            f"window pred/obs {r['window_pred_over_obs']:.4f}"
        )
        for season, ratio in r["window_pred_over_obs_by_season"].items():
            print(f"    {season}: window pred/obs {ratio:.4f}")
    ids = load_predictions("XT-champC")["match_id"].unique()
    gap = tightness().reindex(ids)
    cuts = np.quantile(gap.to_numpy(), [1 / 3, 2 / 3])
    label = pd.cut(gap, [-np.inf, cuts[0], cuts[1], np.inf], labels=TIGHTNESS)
    for a, b, question in [PRIMARY] + SECONDARY:
        result = compare(a, b)
        entry = {"baseline": a, "candidate": b, "question": question, **result, "by_tightness": {}}
        for t in TIGHTNESS:
            entry["by_tightness"][t] = subset_compare(a, b, label[label == t].index.to_numpy())
        out["comparisons"].append(entry)
        p = result["pooled"]
        print(f"\n{question}\n  {b} vs {a}: dRPS {p['d_rps']:+.5f} [{p['lo']:+.5f}, {p['hi']:+.5f}] dECE {result['d_ece']:+.4f} -> {result['verdict']}")
        for ph, r in result["by_phase"].items():
            print(f"    {ph:>7}: {r['d_rps']:+.5f} [{r['lo']:+.5f}, {r['hi']:+.5f}]")
        for t in TIGHTNESS:
            r = entry["by_tightness"][t]["pooled"]
            print(f"    {t:>8}: {r['d_rps']:+.5f} [{r['lo']:+.5f}, {r['hi']:+.5f}] n={r['n_matches']}")
    path = EXPERIMENTS / "DR-compare"
    path.mkdir(exist_ok=True)
    (path / "results.json").write_text(json.dumps(out, indent=2, default=float))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if not args.report:
        frame = None
        for exp_id, structures, spec, fit_mode in RUNS:
            if (EXPERIMENTS / exp_id).exists():
                print(f"{exp_id} exists, skipped", flush=True)
                continue
            if frame is None:
                frame = restricted_frame()
                print(f"restricted frame: {frame['match_id'].nunique()} matches", flush=True)
            run(exp_id, structures, spec, frame=frame, fit_mode=fit_mode)
            print(f"{exp_id} done", flush=True)
    report()


if __name__ == "__main__":
    main()
