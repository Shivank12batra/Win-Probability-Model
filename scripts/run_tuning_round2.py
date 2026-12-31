#!/usr/bin/env python3
"""TC: fixed LightGBM start and training on the latest seasons (reports/tuning.md, round 2).

    PYTHONPATH=src:scripts python3 scripts/run_tuning_round2.py
"""

from __future__ import annotations

import json

import pandas as pd

import run_tuning_experiments as tu
from wpm.harness import window_model
from wpm.harness.config import TEST_SEASONS, fold
from wpm.harness.data import features_for, load
from wpm.harness.run import EXPERIMENTS, compare, run

SPEC = "state+tuned+recency"
HALF_LIVES = (None, 3, 2, 1)


def half_lives(frame: pd.DataFrame) -> dict:
    features, best = features_for(SPEC), {}
    for season in TEST_SEASONS:
        f = fold(season)
        train, valid = frame[frame["season"].isin(f["train"])], frame[frame["season"].isin(f["valid"])]
        y = valid["target_goals"].to_numpy()
        scores = [tu.deviance(y, window_model.predict(tu.fit_glm_recency(train, valid, features, 0, h), valid, features)) for h in HALF_LIVES]
        best[season] = HALF_LIVES[scores.index(min(scores))]
        print(f"[half-life] {season}: {best[season]} {[round(s, 5) for s in scores]}", flush=True)
    return best


def experiment(exp_id: str, spec: str, seeds, fit, frame: pd.DataFrame) -> None:
    if (EXPERIMENTS / exp_id / "metrics.json").exists():
        return
    window_model.fit = fit
    try:
        run(exp_id, ["C"], spec, seeds=seeds, frame=frame)
    finally:
        window_model.fit = tu.default_fit


def main() -> None:
    frame = load()
    window_model.START_AT_AVERAGE = True
    experiment("TC-lgbdefault-C", "state+tuned", None, tu.default_fit, frame)
    best = tu.tune("lgb", frame, "lgb-fixed-start")
    experiment("TC-lgb-C", "pruned", None, lambda tr, va, fe, s: tu.fit_lgb(tr, va, fe, s, best[int(va["season"].iloc[0]) + 1]["setting"]), frame)

    def latest(half=lambda season: None):
        return lambda tr, va, fe, s: tu.fit_glm_recency(pd.concat([tr, va], ignore_index=True), None, fe, s, half(int(va["season"].iloc[0]) + 1))

    experiment("TC-glm-latest-C", SPEC, [0], latest(), frame)
    chosen = half_lives(frame)
    experiment("TC-glm-decay-C", SPEC, [0], latest(chosen.get), frame)
    if not (EXPERIMENTS / "TC-blend-C").exists():
        tu.blend("TC-lgb-C", "TC-glm-latest-C", "TC-blend-C", frame)

    out = {"half_lives": chosen}
    new = ["TC-lgbdefault-C", "TC-lgb-C", "TC-glm-latest-C", "TC-glm-decay-C", "TC-blend-C"]
    pairs = [("GR-recency-C", e) for e in new] + [
        ("S-champ-C", "TC-lgbdefault-C"), ("TU-lgb-C", "TC-lgb-C"), ("TU-glm-recency-C", "TC-glm-latest-C"),
        ("TC-glm-latest-C", "TC-glm-decay-C"), ("TC-glm-latest-C", "TC-blend-C"), ("TC-glm-latest-C", "TC-lgb-C"), ("S-champ-C", "TC-glm-latest-C"),
    ]
    for a, b in pairs:
        r, m = compare(a, b), json.loads((EXPERIMENTS / b / "metrics.json").read_text())
        p, lead = r["pooled"], tu.leaders(b, frame)
        out[f"{b} vs {a}"] = {**r, "leaders_60": lead}
        print(f"{b} vs {a}: RPS {m['outcome']['pooled']['rps']:.5f} kickoff {m['kickoff']['model_rps']:.4f} dRPS {p['d_rps']:+.5f} [{p['lo']:+.5f}, {p['hi']:+.5f}] dECE {r['d_ece']:+.4f} -> {r['verdict']} | leaders {lead[0]:.3f} won {lead[1]:.3f}")
    path = EXPERIMENTS / "TC-compare"
    path.mkdir(exist_ok=True)
    (path / "results.json").write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
