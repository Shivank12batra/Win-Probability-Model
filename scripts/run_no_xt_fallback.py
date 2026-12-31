#!/usr/bin/env python3
"""LF-noxt: the main model refitted without xT, for live use when no xT feed exists.

    PYTHONPATH=src:scripts python3 scripts/run_no_xt_fallback.py

Not a candidate to replace LF-both-C; it measures what running without xT costs.
"""
import json

from run_goal_recency_experiments import run_by_season
from run_lead_fix import MINUTES, gaps
from wpm.harness import formula, window_model
from wpm.harness.data import load
from wpm.harness.run import EXPERIMENTS, compare

frame = formula.neutral_missing_xt(load())
window_model.ADDED_TIME = window_model.added_time_table(frame)
window_model.fit = formula.fit_one_goal
if not (EXPERIMENTS / "LF-noxt-C").exists():
    run_by_season("LF-noxt-C", formula.SPEC, frame, seeds=[0])
for a in ("LF-both-C", "FM-lgb-C"):
    r = compare(a, "LF-noxt-C")
    p = r["pooled"]
    print(f"LF-noxt-C vs {a}: dRPS {p['d_rps']:+.5f} [{p['lo']:+.5f}, {p['hi']:+.5f}] dECE {r['d_ece']:+.4f}")
print("RPS", json.loads((EXPERIMENTS / "LF-noxt-C" / "metrics.json").read_text())["outcome"]["pooled"]["rps"])
home = frame.loc[frame.is_home == 1, ["match_id", "window_index", "score_diff"]]
g = gaps("LF-noxt-C", home)
print({k: (round(v["gap"], 3), round(v["se"], 3)) for k, v in g.items() if k.split("_")[1] in ("30", "HT", "60", "85")})
