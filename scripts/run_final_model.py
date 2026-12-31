#!/usr/bin/env python3
"""FM: the main model with and without xT (reports/final_model.md).

    PYTHONPATH=src:scripts python3 scripts/run_final_model.py
"""

from __future__ import annotations

import json
import sys

import pandas as pd

from run_goal_recency_experiments import run_by_season
from run_tuning_experiments import leaders
from wpm.harness import formula, window_model
from wpm.harness.data import load
from wpm.harness.run import EXPERIMENTS, compare


def main() -> None:
    frame = formula.neutral_missing_xt(load())
    if not (EXPERIMENTS / "FM-lgb-C").exists():  # the old LightGBM on the corrected red cards
        run_by_season("FM-lgb-C", "state+tuned", frame)
    window_model.fit = formula.fit
    for exp_id, spec in (("FM-base-C", formula.SPEC), ("FM-xt-C", formula.SPEC_XT)):
        if not (EXPERIMENTS / exp_id).exists():
            run_by_season(exp_id, spec, frame, seeds=[0])
    out = {}
    for a, b in (("S-champ-C", "FM-lgb-C"), ("FM-base-oldreds-C", "FM-base-C"), ("FM-lgb-C", "FM-base-C"), ("FM-base-C", "FM-xt-C"), ("FM-lgb-C", "FM-xt-C")):
        r, m, lead = compare(a, b), json.loads((EXPERIMENTS / b / "metrics.json").read_text()), leaders(b, frame)
        out[f"{b} vs {a}"], p = {**r, "leaders_60": lead}, r["pooled"]
        print(f"{b} vs {a}: RPS {m['outcome']['pooled']['rps']:.5f} kickoff {m['kickoff']['model_rps']:.4f} dRPS {p['d_rps']:+.5f} [{p['lo']:+.5f}, {p['hi']:+.5f}] dECE {r['d_ece']:+.4f} -> {r['verdict']} | leaders {lead[0]:.3f} won {lead[1]:.3f}")
        print("   ", {k: (round(v["d_rps"], 5), round(v["lo"], 5), round(v["hi"], 5)) for k, v in r["by_phase"].items()})
    path = EXPERIMENTS / "FM-compare"
    path.mkdir(exist_ok=True)
    (path / "results.json").write_text(json.dumps(out, indent=2, default=float))
    # The weights to use are written by run_lead_fix.py, which superseded FM-xt-C.


if __name__ == "__main__":
    sys.exit(main())
