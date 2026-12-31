#!/usr/bin/env python3
"""The full development sweep (steps 3 and 4), then a report.

Runs that already exist under experiments/ are skipped, so this is safe to
re-run after adding entries. Every comparison uses the same folds, seeds and
decision rule (wpm.harness.metrics).

    python3 scripts/sweep.py            # run everything missing, then report
    python3 scripts/sweep.py --report   # report only
"""

from __future__ import annotations

import argparse
import json

from wpm.harness.data import PRIOR, load
from wpm.harness.run import EXPERIMENTS, compare, run

# (id, structures, features)
LADDER = [
    ("L1-state", ["B"], "state"),
    ("L2-elo", ["B"], "state+elo"),
    ("L3-evidence", ["B"], "state+elo+evidence"),
    ("L4-league", ["B"], "state+elo+evidence+league"),
    ("X-interactions", ["B"], "state+elo+interactions"),
]
PRIOR_RUNS = [
    ("P1-tuned", ["B"], "state+tuned"),
    ("P2-tuned-dc", ["B"], "state+tuned+dc"),
    ("P3-tuned-dc-evidence", ["B"], "state+tuned+dc+evidence"),
    ("S-prior", ["B", "C"], "state+tuned+dc"),
    ("S-prior-A", ["A"], "state+tuned+dc"),
    ("S-prior-D", ["D"], "state+tuned+dc"),
    ("X2-istate", ["B"], "state+elo+istate"),
    ("S-champ", ["B", "C"], "state+tuned"),
    ("S-champ-istate", ["B", "C"], "state+tuned+istate"),
]
STRUCTURE = [
    ("S-static", ["B", "C"], "state+elo"),  # writes S-static-B and S-static-C
    ("S-static-A", ["A"], "state+elo"),
    ("S-static-D", ["D"], "state+elo"),
    ("S-full-A", ["A"], "state+elo+evidence"),
    ("S-full-D", ["D"], "state+elo+evidence"),
]

# (baseline, candidate, question)
COMPARISONS = [
    ("L2-elo-nooffset", "L2-elo", "Exposure offset in the window model (rate per minute)"),
    ("L1-state", "L2-elo", "Does Elo help over game state alone?"),
    ("L2-elo", "L3-evidence", "Does in-match evidence (xG/shot rates) help?"),
    ("L3-evidence", "L4-league", "Does a league indicator help?"),
    ("L2-elo", "X-interactions", "Do the hand-made interaction columns help a tree model? (includes an xG product)"),
    ("L2-elo", "X2-istate", "Interaction columns without the xG product (clean test)"),
    ("S-champ-B", "S-champ-C", "Champion features (state+tuned): frozen (B) vs recursive (C)"),
    ("S-champ-C", "S-prior-C", "Recursive: do Dixon-Coles expected goals add?"),
    ("S-champ-C", "S-champ-istate-C", "Recursive: do state interaction columns add?"),
    ("L2-elo", "P1-tuned", "Tuned Elo (per-league home advantage) vs current Elo"),
    ("P1-tuned", "P2-tuned-dc", "Do Dixon-Coles expected goals add to tuned Elo?"),
    ("P2-tuned-dc", "P3-tuned-dc-evidence", "With the better prior, does in-match evidence still help?"),
    ("S-prior-B", "S-prior-C", "Better prior: frozen (B) vs recursive (C)"),
    ("S-prior-B", "S-prior-A", "Better prior: B vs remaining-time target (A)"),
    ("S-prior-B", "S-prior-D", "Better prior: B vs direct classifier (D)"),
    ("S-static-B", "S-static-C", "Frozen (B) vs recursive (C) projection"),
    ("S-static-B", "S-static-A", "5-min windows (B) vs remaining-time target (A)"),
    ("S-static-B", "S-static-D", "Rate model (B) vs direct W/D/L classifier (D)"),
    ("L3-evidence", "S-full-A", "With evidence: B vs A"),
    ("L3-evidence", "S-full-D", "With evidence: B vs D"),
]


def _exists(exp_id: str, structures) -> bool:
    ids = [exp_id] if len(structures) == 1 else [f"{exp_id}-{s}" for s in structures]
    return all((EXPERIMENTS / i / "metrics.json").exists() for i in ids)


def run_all() -> None:
    frame = load()
    plan = LADDER + STRUCTURE + (PRIOR_RUNS if PRIOR.exists() else [])
    for exp_id, structures, features in plan:
        if _exists(exp_id, structures):
            print(f"skip {exp_id}")
            continue
        run(exp_id, structures, features, frame=frame)


def report() -> None:
    lines = ["# Experiment results", "", "Folds: test seasons 2023/24, 2024/25, 2025/26 (walk-forward). 3 seeds, predictions averaged.", ""]
    lines += ["## Runs", "", "| id | structure | features | RPS | log loss | class ECE (mean / draw) | kickoff RPS (model / market) | per-fold RPS |", "|---|---|---|---|---|---|---|---|"]
    for path in sorted(EXPERIMENTS.glob("*/metrics.json")):
        m = json.loads(path.read_text())
        c = json.loads((path.parent / "config.json").read_text())
        o = m["outcome"]["pooled"]
        k = m["kickoff"]
        folds = " / ".join(f"{v:.4f}" for v in m["per_fold_rps"].values())
        lines.append(
            f"| {path.parent.name} | {c['structure']} | {c['features']} | {o['rps']:.5f} | {o['log_loss']:.4f} | "
            f"{o['ece']['mean']:.4f} / {o['ece']['draw']:.4f} | {k['model_rps']:.4f} / {k['market_rps']:.4f} | {folds} |"
        )
    lines += ["", "## Comparisons (paired match bootstrap, dRPS < 0 = candidate better)", ""]
    for a, b, question in COMPARISONS:
        if not ((EXPERIMENTS / a / "metrics.json").exists() and (EXPERIMENTS / b / "metrics.json").exists()):
            continue
        r = compare(a, b)
        p = r["pooled"]
        lines += [f"### {question}", f"`{b}` vs `{a}`: dRPS {p['d_rps']:+.5f} [{p['lo']:+.5f}, {p['hi']:+.5f}], dECE {r['d_ece']:+.4f} -> **{r['verdict']}**", ""]
        lines += ["| phase | dRPS | 95% CI |", "|---|---|---|"]
        for name, q in r["by_phase"].items():
            lines.append(f"| {name} | {q['d_rps']:+.5f} | [{q['lo']:+.5f}, {q['hi']:+.5f}] |")
        lines.append("")
    out = EXPERIMENTS.parent / "reports" / "experiments.md"
    out.write_text("\n".join(lines))
    print(f"wrote {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if not args.report:
        run_all()
    report()
