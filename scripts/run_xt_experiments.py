#!/usr/bin/env python3
"""xT vs xG through the full harness, on the matches that have WhoScored data.

    PYTHONPATH=src python3 scripts/run_xt_experiments.py           # run missing, then compare
    PYTHONPATH=src python3 scripts/run_xt_experiments.py --report  # compare only

Every run uses the same restricted frame (seasons 2020-2025, has_xt == 1),
the harness folds (2023/2024/2025) and seeds (0, 1, 2). Existing experiment
folders are never overwritten. Comparisons are written to
experiments/XT-compare/results.json.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from wpm.harness import metrics
from wpm.harness.data import PRIOR, load
from wpm.harness.run import EXPERIMENTS, compare, load_predictions, run

RUNS = [
    ("XT-base", ["B"], "state+tuned"),
    ("XT-xg", ["B"], "state+tuned+evidence"),
    ("XT-xt", ["B"], "state+tuned+xt"),
    ("XT-both", ["B"], "state+tuned+evidence+xt"),
    ("XT-champC", ["C"], "state+tuned"),
]
COMPARISONS = [
    ("XT-base", "XT-xt", "Does xT help over state+tuned?"),
    ("XT-base", "XT-xg", "Does xG evidence help over state+tuned?"),
    ("XT-xg", "XT-xt", "xT instead of xG evidence"),
    ("XT-xg", "XT-both", "xT on top of xG evidence"),
]
TIGHTNESS = ("tight", "medium", "mismatch")


def restricted_frame() -> pd.DataFrame:
    frame = load(list(range(2020, 2026)))
    return frame[frame["has_xt"] == 1].reset_index(drop=True)


def tightness() -> pd.Series:
    """Tertiles of |prior_p_home - prior_p_away| over the scored matches."""
    prior = pd.read_parquet(
        PRIOR, columns=["match_id", "prior_p_home", "prior_p_away"], filters=[("season", "<=", 2025)]
    )
    gap = (prior["prior_p_home"] - prior["prior_p_away"]).abs()
    return pd.Series(gap.to_numpy(), index=prior["match_id"])


def subset_compare(a: str, b: str, ids: np.ndarray) -> dict:
    pa, pb = load_predictions(a), load_predictions(b)
    pa, pb = pa[pa["match_id"].isin(ids)], pb[pb["match_id"].isin(ids)]
    boot = metrics.paired_bootstrap(pa, pb)
    ea = metrics.classwise_ece(pa[metrics.PROB].to_numpy(), pa["outcome"].to_numpy().astype(int))["mean"]
    eb = metrics.classwise_ece(pb[metrics.PROB].to_numpy(), pb["outcome"].to_numpy().astype(int))["mean"]
    return {"pooled": boot["pooled"], "by_phase": boot["by_phase"], "d_ece": eb - ea}


def report() -> dict:
    out = {"runs": {}, "comparisons": []}
    for exp_id, _, spec in RUNS:
        m = json.loads((EXPERIMENTS / exp_id / "metrics.json").read_text())
        out["runs"][exp_id] = {
            "features": spec,
            "rps": m["outcome"]["pooled"]["rps"],
            "log_loss": m["outcome"]["pooled"]["log_loss"],
            "ece": m["outcome"]["pooled"]["ece"]["mean"],
            "ece_draw": m["outcome"]["pooled"]["ece"]["draw"],
            "per_fold_rps": m["per_fold_rps"],
            "window_deviance": m.get("window", {}).get("poisson_deviance"),
            "kickoff": m["kickoff"],
            "n_rows": m["outcome"]["pooled"]["n"],
        }
    best = min(("XT-xt", "XT-xg", "XT-both"), key=lambda k: out["runs"][k]["rps"])
    pairs = COMPARISONS + [("XT-champC", best, f"Best evidence model ({best}) vs the reference champion (C, state+tuned)")]

    preds = load_predictions("XT-base")
    ids = preds["match_id"].unique()
    gap = tightness().reindex(ids)
    if gap.isna().any():
        raise ValueError(f"{int(gap.isna().sum())} matches have no prior probabilities")
    cuts = np.quantile(gap.to_numpy(), [1 / 3, 2 / 3])
    label = pd.cut(gap, [-np.inf, cuts[0], cuts[1], np.inf], labels=TIGHTNESS)
    out["tightness_cuts"] = [float(c) for c in cuts]
    out["tightness_counts"] = label.value_counts().reindex(TIGHTNESS).astype(int).to_dict()

    for a, b, question in pairs:
        result = compare(a, b)
        entry = {"baseline": a, "candidate": b, "question": question, **result, "by_tightness": {}}
        for t in TIGHTNESS:
            entry["by_tightness"][t] = subset_compare(a, b, label[label == t].index.to_numpy())
        out["comparisons"].append(entry)
        print(f"{b} vs {a}: dRPS {result['pooled']['d_rps']:+.5f} [{result['pooled']['lo']:+.5f}, {result['pooled']['hi']:+.5f}] dECE {result['d_ece']:+.4f} -> {result['verdict']}")
        for t in TIGHTNESS:
            r = entry["by_tightness"][t]["pooled"]
            print(f"    {t:>8}: dRPS {r['d_rps']:+.5f} [{r['lo']:+.5f}, {r['hi']:+.5f}] n={r['n_matches']}")
    path = EXPERIMENTS / "XT-compare"
    path.mkdir(exist_ok=True)
    (path / "results.json").write_text(json.dumps(out, indent=2, default=float))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if not args.report:
        frame = None
        for exp_id, structures, spec in RUNS:
            if (EXPERIMENTS / exp_id).exists():
                print(f"{exp_id} exists, skipped")
                continue
            if frame is None:
                frame = restricted_frame()
                print(f"restricted frame: {frame['match_id'].nunique()} matches, seasons {sorted(frame['season'].unique())}")
            run(exp_id, structures, spec, frame=frame)
    report()


if __name__ == "__main__":
    main()
