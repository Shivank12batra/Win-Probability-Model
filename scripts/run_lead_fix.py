#!/usr/bin/env python3
"""LF: own effect for one-goal leads + added time by goal gap (reports/lead_fix.md).

    PYTHONPATH=src:scripts python3 scripts/run_lead_fix.py
"""

from __future__ import annotations

import json

import numpy as np

from run_goal_recency_experiments import run_by_season
from wpm.harness import formula, window_model
from wpm.harness.data import ROOT, features_for, load
from wpm.harness.run import EXPERIMENTS, compare, load_predictions

BASE = "FM-xt-C"
RUNS = {"LF-shape-C": (True, False), "LF-time-C": (False, True), "LF-both-C": (True, True)}
MINUTES = {3: "15", 6: "30", 10: "HT", 13: "60", 16: "75", 18: "85", 19: "90"}


def gaps(exp_id: str, home) -> dict:
    """Said minus won: one-goal leaders and the favourite in level games."""
    m = load_predictions(exp_id).merge(home, on=["match_id", "window_index"], validate="one_to_one")
    m["rps"] = ((m.p_home - (m.outcome == 0)) ** 2 + (m.p_away - (m.outcome == 2)) ** 2) / 2
    out = {}
    for w, name in MINUTES.items():
        for kind, diff in (("lead", 1), ("level", 0)):
            g = m[(m.window_index == w) & (m.score_diff.abs() == diff)]
            side = g.score_diff > 0 if diff else g.p_home >= g.p_away
            miss = np.where(side, g.p_home - (g.outcome == 0), g.p_away - (g.outcome == 2))
            out[f"{kind}_{name}"] = dict(n=len(g), gap=miss.mean(), se=miss.std() / len(g) ** 0.5, rps=g.rps.mean(),
                                         by_season={int(s): float(miss[g.season == s].mean()) for s in sorted(g.season.unique())})
    return out


def main() -> None:
    frame = formula.neutral_missing_xt(load())
    table = window_model.added_time_table(frame)
    print("added time after 90' by goal gap 0/1/2/3+:", {s: table[i, 19].round(2).tolist() for i, s in enumerate(window_model._SEASONS)})
    for exp_id, (one_goal, added) in RUNS.items():
        window_model.fit = formula.fit_one_goal if one_goal else formula.fit
        window_model.ADDED_TIME = table if added else None
        if not (EXPERIMENTS / exp_id).exists():
            run_by_season(exp_id, formula.SPEC_XT, frame, seeds=[0])
    home = frame.loc[frame.is_home == 1, ["match_id", "window_index", "score_diff"]]
    out = {BASE: gaps(BASE, home)}
    for exp_id in RUNS:
        r = {**compare(BASE, exp_id), "gaps": gaps(exp_id, home)}
        out[exp_id], p = r, r["pooled"]
        print(f"{exp_id}: dRPS {p['d_rps']:+.5f} [{p['lo']:+.5f}, {p['hi']:+.5f}] dECE {r['d_ece']:+.4f}")
        print("   ", {k: (round(v["d_rps"], 5), round(v["lo"], 5), round(v["hi"], 5)) for k, v in r["by_phase"].items()})
    for kind in ("lead", "level"):
        for name in MINUTES.values():
            k = f"{kind}_{name}"
            row = [out[BASE][k]] + [out[e]["gaps"][k] for e in RUNS]
            print(f"{k:9s} n={row[0]['n']}", " ".join(f"{e}:{v['gap']:+.3f}(rps {v['rps']:.4f})" for e, v in zip((BASE, *RUNS), row)), f"se {row[0]['se']:.3f}", {s: round(v, 3) for s, v in row[-1]["by_season"].items()})
    a, b = out[BASE], out["LF-both-C"]
    new = b["gaps"]
    checks = {
        "lead gap shrinks >= 1 point at HT and 60'": all(abs(a[f"lead_{m}"]["gap"]) - abs(new[f"lead_{m}"]["gap"]) >= 0.01 for m in ("HT", "60")),
        "lead gap shrinks at 30'": abs(new["lead_30"]["gap"]) < abs(a["lead_30"]["gap"]),
        "level games unbiased": all(abs(new[f"level_{m}"]["gap"]) <= 1.96 * new[f"level_{m}"]["se"] for m in ("30", "HT", "60")),
        "RPS not worse": b["pooled"]["hi"] < 0.0001,
        "dECE <= 0": b["d_ece"] <= 0,
    }
    print(checks, "->", "ADOPT" if all(checks.values()) else "REJECT")
    path = EXPERIMENTS / "LF-compare"
    path.mkdir(exist_ok=True)
    (path / "results.json").write_text(json.dumps({**out, "checks": checks}, indent=2, default=float))
    if all(checks.values()):  # the weights to use: every season except the sealed one
        features = features_for(formula.SPEC_XT)
        final = formula.fit_one_goal(frame, None, features).to_dict()
        added = {str(s): {"first_half": table[i, 9].tolist(), "second_half": table[i, 19].tolist()} for i, s in enumerate(window_model._SEASONS)}
        (ROOT / "models" / "formula_xt.json").write_text(json.dumps({"features": features, "train_seasons": sorted(int(s) for s in frame["season"].unique()), **final, "added_time_by_goal_gap": added}, indent=2))


if __name__ == "__main__":
    main()
