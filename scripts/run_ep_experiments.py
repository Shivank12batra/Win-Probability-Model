#!/usr/bin/env python3
"""In-match evidence carried through the projections (reports/evidence_projection.md).

    PYTHONPATH=src python3 scripts/run_ep_experiments.py           # run missing, then compare
    PYTHONPATH=src python3 scripts/run_ep_experiments.py --report  # compare only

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
    ("EP-champC", ["C"], "state+tuned", ["EP-champC"]),
    ("EP-xt", ["B", "C"], "state+tuned+xt", ["EP-xt-B", "EP-xt-C"]),
    ("EP-xg", ["B", "C"], "state+tuned+evidence", ["EP-xg-B", "EP-xg-C"]),
]
PRIMARY = ("XT-champC", "EP-xt-C", "PRIMARY: xT inside the recursion vs the champion")
SECONDARY = [
    ("XT-champC", "EP-xg-C", "xG inside the recursion vs the champion"),
    ("EP-xg-C", "EP-xt-C", "xT vs xG, both inside the recursion"),
    ("XT-xt", "EP-xt-B", "Frozen projection with xT: old vs carried-forward evidence"),
    ("XT-xg", "EP-xg-B", "Frozen projection with xG: old vs carried-forward evidence"),
    ("EP-xt-B", "EP-xt-C", "xT model: frozen vs recursive"),
]


def regression_check() -> float:
    a, b = load_predictions("XT-champC"), load_predictions("EP-champC")
    m = a.merge(b, on=["match_id", "window_index"], suffixes=("_a", "_b"))
    assert len(m) == len(a) == len(b)
    return float(max((m[f"{c}_a"] - m[f"{c}_b"]).abs().max() for c in ("p_home", "p_draw", "p_away")))


def report() -> dict:
    out = {"regression_max_abs_diff": regression_check(), "runs": {}, "comparisons": []}
    print(f"EP-champC vs XT-champC max |diff| = {out['regression_max_abs_diff']:.2e}")
    for exp_id in ["XT-champC", "XT-xt", "XT-xg", "EP-xt-B", "EP-xt-C", "EP-xg-B", "EP-xg-C"]:
        m = json.loads((EXPERIMENTS / exp_id / "metrics.json").read_text())
        out["runs"][exp_id] = {
            "rps": m["outcome"]["pooled"]["rps"],
            "ece": m["outcome"]["pooled"]["ece"]["mean"],
            "ece_draw": m["outcome"]["pooled"]["ece"]["draw"],
            "kickoff": m["kickoff"],
            "by_phase": {k: v["rps"] for k, v in m["outcome"].get("by_phase", {}).items()},
        }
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
    path = EXPERIMENTS / "EP-compare"
    path.mkdir(exist_ok=True)
    (path / "results.json").write_text(json.dumps(out, indent=2, default=float))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if not args.report:
        frame = None
        for exp_id, structures, spec, folders in RUNS:
            if all((EXPERIMENTS / f).exists() for f in folders):
                print(f"{exp_id} exists, skipped", flush=True)
                continue
            if frame is None:
                frame = restricted_frame()
                print(f"restricted frame: {frame['match_id'].nunique()} matches", flush=True)
            run(exp_id, structures, spec, frame=frame)
            print(f"{exp_id} done", flush=True)
    report()


if __name__ == "__main__":
    main()
