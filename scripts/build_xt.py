#!/usr/bin/env python3
"""Build start-of-window xT features from WhoScored events.

    PYTHONPATH=src python3 scripts/build_xt.py [--workers 7]

Reads only matches that are in model_dataset.parquet with season 2020-2025
(the sealed season 2026 is never opened). Each WhoScored file is checked
against the FotMob row it is mapped to (final score, date, team names, goals
per window). A match is dropped (status in xt_coverage.csv) when its final
score disagrees (wrong match), when after the timing guard a WhoScored goal
lands in an earlier window than FotMob's or the goal counts differ (broken
clock / missing events), or when a regular window (0-8, 10-18) has no
WhoScored events at all (missing stretch of the match).

Writes
  data/processed/xt_windows.parquet   (match_id, window_index, is_home) + xT columns
  data/processed/xt_coverage.csv      one row per model match: mapping/check status
  data/processed/xt_actions_summary.csv  per-match action counts (for the report)
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from wpm.features import whoscored_quality, xt
from wpm.harness.config import SEALED_SEASON

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "processed" / "model_dataset.parquet"
STATUS = ROOT / "data" / "processed" / "whoscored_status.csv"
QUEUE = ROOT / "data" / "processed" / "reep" / "whoscored_queue.csv"
RAW = ROOT / "data" / "raw" / "whoscored"
OUT = ROOT / "data" / "processed" / "xt_windows.parquet"
COVERAGE = ROOT / "data" / "processed" / "xt_coverage.csv"
ACTIONS = ROOT / "data" / "processed" / "xt_actions_summary.csv"


def _process(task):
    match_id, ws_id, truth = task
    path = RAW / f"{int(ws_id)}.json.gz"
    rec = {"match_id": match_id, "whoscored_id": int(ws_id)}
    if not path.exists():
        rec["status"] = "no_file"
        return rec, None, None
    try:
        payload = json.load(gzip.open(path))
    except Exception as exc:  # pragma: no cover
        rec["status"] = f"bad_file: {exc}"
        return rec, None, None
    ev = xt.events_frame(payload)
    rec.update(whoscored_quality.check_match(payload, ev, truth))
    if rec["status"] != "ok":
        return rec, None, None
    actions = pd.concat([xt.pass_actions(ev), xt.carry_actions(ev)], ignore_index=True)
    feats = xt.window_features(actions, match_id=match_id)
    summary = {
        "match_id": match_id,
        "passes": int((actions["kind"] == "pass").sum()),
        "carries": int((actions["kind"] == "carry").sum()),
        "xt_pass_home": float(actions.loc[(actions.kind == "pass") & (actions.is_home == 1), "xt"].sum()),
        "xt_pass_away": float(actions.loc[(actions.kind == "pass") & (actions.is_home == 0), "xt"].sum()),
        "xt_carry_home": float(actions.loc[(actions.kind == "carry") & (actions.is_home == 1), "xt"].sum()),
        "xt_carry_away": float(actions.loc[(actions.kind == "carry") & (actions.is_home == 0), "xt"].sum()),
    }
    return rec, feats, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    xt.load_grid()  # fail fast if the grid is missing
    cols = ["match_id", "season", "date", "home", "away", "window_index", "is_home", "target_goals", "final_goals_for", "final_goals_against"]
    # Filter while reading: sealed-season rows never reach memory.
    m = pd.read_parquet(DATASET, columns=cols, filters=[("season", ">=", 2020), ("season", "<=", 2025), ("season", "!=", SEALED_SEASON)])
    home = m[m["is_home"].astype(bool)].sort_values(["match_id", "window_index"])
    away = m[~m["is_home"].astype(bool)].sort_values(["match_id", "window_index"])

    status = pd.read_csv(STATUS)
    queue = pd.read_csv(QUEUE)
    ok = status[status["status"] == "ok"][["fotmob_id", "whoscored_id", "season"]]
    # The two mapping files must agree.
    j = ok.merge(queue[["fotmob_id", "whoscored_id"]], on="whoscored_id", suffixes=("", "_q"))
    disagree = int((j["fotmob_id"] != j["fotmob_id_q"]).sum())
    ws_of = dict(zip(ok["fotmob_id"], ok["whoscored_id"]))

    tasks, coverage = [], []
    hg, ag = home.groupby("match_id"), away.groupby("match_id")
    for match_id, h in hg:
        a = ag.get_group(match_id)
        if match_id not in ws_of:
            coverage.append({"match_id": match_id, "status": "no_whoscored", "season": int(h["season"].iloc[0])})
            continue
        truth = {
            "date": str(h["date"].iloc[0])[:10],
            "home": h["home"].iloc[0],
            "away": h["away"].iloc[0],
            "fg_h": int(h["final_goals_for"].iloc[0]),
            "fg_a": int(h["final_goals_against"].iloc[0]),
            "gw_h": h["target_goals"].to_numpy().astype(int),
            "gw_a": a["target_goals"].to_numpy().astype(int),
        }
        tasks.append((match_id, ws_of[match_id], truth))
    if args.limit:
        tasks = tasks[: args.limit]
    seasons = home.drop_duplicates("match_id").set_index("match_id")["season"]

    feats, summaries = [], []
    with Pool(args.workers) as pool:
        for k, (rec, f, s) in enumerate(pool.imap_unordered(_process, tasks, chunksize=8)):
            rec["season"] = int(seasons[rec["match_id"]])
            coverage.append(rec)
            if f is not None:
                feats.append(f)
                summaries.append(s)
            if (k + 1) % 1000 == 0:
                print(f"{k + 1}/{len(tasks)}", flush=True)

    cov = pd.DataFrame(coverage).sort_values("match_id")
    cov.to_csv(COVERAGE, index=False)
    pd.DataFrame(summaries).sort_values("match_id").to_csv(ACTIONS, index=False)
    out = pd.concat(feats, ignore_index=True).sort_values(["match_id", "window_index", "is_home"])
    out["is_home"] = out["is_home"].astype(int)
    out.to_parquet(OUT, index=False)

    print(f"mapping files disagree on {disagree} ids")
    print(cov["status"].value_counts().to_string())
    okc = cov[cov["status"] == "ok"]
    print(f"model matches 2020-2025: {len(cov)}; with xT: {len(okc)} ({len(okc) / len(cov):.1%})")
    print(okc.groupby("season").size().to_string())
    print(f"date agrees {okc['date_ok'].mean():.3%}; name similarity >= 0.6: {(okc['name_sim'] >= 0.6).mean():.3%}")
    print(f"goal windows identical: {okc['goal_windows_equal'].mean():.3%}")
    print("goal-window shift (WhoScored vs FotMob), no lag:")
    print(okc["goal_window_shift"].fillna("").value_counts().to_string())
    print(f"with the {xt.LAG_SECONDS:.0f}s guard:")
    print(okc["goal_window_shift_lagged"].fillna("").value_counts().to_string())
    print(f"wrote {OUT} ({len(out):,} rows)")


if __name__ == "__main__":
    sys.exit(main())
