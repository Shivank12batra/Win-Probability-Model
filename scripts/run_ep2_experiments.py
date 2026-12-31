#!/usr/bin/env python3
"""EP2: evidence rates shrunk toward the team's expected pace (reports/evidence_projection.md).

    PYTHONPATH=src python3 scripts/run_ep2_experiments.py           # run missing, then compare
    PYTHONPATH=src python3 scripts/run_ep2_experiments.py --report  # compare only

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
    ("EP2-xtp", ["B", "C"], "state+tuned+xtp", ["EP2-xtp-B", "EP2-xtp-C"]),
    ("EP2-xgp", ["B", "C"], "state+tuned+xgp", ["EP2-xgp-B", "EP2-xgp-C"]),
]
PRIMARY = ("XT-champC", "EP2-xtp-C", "PRIMARY: team-prior xT inside the recursion vs the champion")
SECONDARY = [
    ("EP-xt-C", "EP2-xtp-C", "Team-prior xT vs league-shrunk xT, both inside the recursion"),
    ("XT-champC", "EP2-xgp-C", "Team-prior xG inside the recursion vs the champion"),
    ("EP2-xgp-C", "EP2-xtp-C", "Team-prior xT vs team-prior xG, both inside the recursion"),
    ("EP2-xtp-B", "EP2-xtp-C", "Team-prior xT model: frozen vs recursive"),
]


def report() -> dict:
    out = {"runs": {}, "comparisons": []}
    for exp_id in ["XT-champC", "EP-xt-B", "EP-xt-C", "EP2-xtp-B", "EP2-xtp-C", "EP2-xgp-B", "EP2-xgp-C"]:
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
    path = EXPERIMENTS / "EP2-compare"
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
