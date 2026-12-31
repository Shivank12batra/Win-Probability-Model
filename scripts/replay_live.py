#!/usr/bin/env python3
"""Replay finished matches through the live code, minute by minute.

    PYTHONPATH=src python3 scripts/replay_live.py [--limit 50] [--step 5]

Feeds each stored WhoScored file to the live parser cut off at each moment, as
if it were in play, and scores the forecasts. Ratings are level (0 + home
advantage) unless the clubs are known, so this checks the plumbing, not the
model's accuracy.
"""
import argparse
import gzip
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from wpm.live import feeds
from wpm.live.forecast import forecast

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "whoscored"


def cut(centre: dict, half: int, minutes: float) -> dict:
    """The match centre as it stood ``minutes`` into ``half``."""
    limit = minutes + (45 if half == 2 else 0)
    keep = [
        e for e in centre["events"]
        if e["period"]["value"] < half
        or (e["period"]["value"] == half and e["minute"] + (e.get("second") or 0) / 60 <= limit)
    ]
    return {**centre, "events": [e for e in keep if e["period"]["value"] in (1, 2)], "statusCode": 3}


def moments(step: float):
    return [(h, float(m)) for h in (1, 2) for m in np.arange(0.5, 48, step)]


def run(task):
    path, step = task
    centre = json.load(gzip.open(path))
    final = feeds.read_whoscored(centre)
    want = tuple(int(x) for x in centre["score"].split(":"))
    row = dict(id=path.name.split(".")[0], match=f"{centre['home']['name']} v {centre['away']['name']}", score=want, parsed=final.score, reds=final.reds, status=final.status)
    out = []
    for half, minutes in moments(step):
        s = feeds.read_whoscored(cut(centre, half, minutes))
        if s.status not in (feeds.FIRST, feeds.SECOND) or (s.status == feeds.FIRST) != (half == 1):
            continue
        s.clock = minutes
        p = forecast(feeds.to_state(s, s), 70.0)
        q = forecast(feeds.to_state(s, None), 70.0)
        out.append(dict(half=half, minutes=minutes, score=s.score, **p, no_xt_home=q["home"]))
    row["path"] = out
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--step", type=float, default=6)
    args = ap.parse_args()
    files = sorted(RAW.glob("*.json.gz"))[: args.limit]
    with Pool(6) as pool:
        rows = pool.map(run, [(f, args.step) for f in files], chunksize=2)
    bad = [r for r in rows if r["score"] != r["parsed"] or r["status"] != "done"]
    print(f"{len(rows)} matches, {sum(len(r['path']) for r in rows)} forecasts; score parsed wrongly: {len(bad)}")
    for r in bad:
        print("  ", r["id"], r["match"], r["score"], r["parsed"], r["status"])
    t = pd.DataFrame([dict(id=r["id"], y=int(np.sign(r["score"][1] - r["score"][0])) + 1, **p) for r in rows for p in r["path"]])
    probs = t[["home", "draw", "away"]].to_numpy()
    assert np.allclose(probs.sum(1), 1) and (probs > 0).all() and (probs < 1).all()
    hit = np.eye(3)[t["y"]]
    t["rps"] = ((probs.cumsum(1) - hit.cumsum(1))[:, :2] ** 2).sum(1) / 2
    print(t.groupby(["half", pd.cut(t["minutes"], [0, 15, 30, 48])], observed=True)["rps"].agg(["mean", "size"]).round(4))
    print("xT v no-xT home chance, mean and largest gap:", (t.home - t.no_xt_home).abs().mean().round(4), (t.home - t.no_xt_home).abs().max().round(4))
