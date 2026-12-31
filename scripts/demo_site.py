#!/usr/bin/env python3
"""Fill data/live-demo/ with one replayed match so the site can be looked at.

    PYTHONPATH=src python3 scripts/demo_site.py <whoscored file> <home> <away> <half> <minute>
"""
import gzip, json, sys, warnings
from datetime import timedelta
from pathlib import Path
from wpm.live import feeds, poller
from replay_live import cut

warnings.filterwarnings("ignore")
path, home, away, half, minute = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5])
real = poller.LIVE
poller.LIVE = real.parent / "live-demo"
P = poller.Poller()
P.fixtures = json.loads((real / "fixtures.json").read_text())
P.elo = poller.ratings.current(feeds.results(P.fixtures), 2026, poller.ratings.clubs())
P.docs = {}
for f in P.this_round():
    P.before_kickoff(f)
f = dict(id="demo", round=19, kickoff=poller.iso(poller.utc() - timedelta(minutes=80)), home=home, away=away, finished=False, cancelled=False, score=None)
P.fixtures.append(f)
P.before_kickoff(f)
centre = json.load(gzip.open(path))
s = feeds.read_whoscored(cut(centre, half, minute))
s.clock = minute
P.update(f, s, s)
P.dirty |= {x["id"] for x in P.this_round()}
P.publish(P.this_round())
