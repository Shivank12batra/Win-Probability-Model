"""The once-a-minute job: read both feeds, forecast, save, publish.

    PYTHONPATH=src python3 -m wpm.live.poller run          # keep going
    PYTHONPATH=src python3 -m wpm.live.poller once         # one round, then stop
    PYTHONPATH=src python3 -m wpm.live.poller pause|resume # hide live numbers on the site

Everything it knows is in data/live/ (never in git): one JSON per match for the
site, and forecasts.jsonl, an append-only record of what was said and when.
Where to publish comes from data/live/site.json: {"url": ..., "secret_file": ...}.
Without that file it only writes locally.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
import traceback
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional

from curl_cffi import requests

from ..features import clock
from . import feeds, ratings
from .feeds import DONE, FIRST, HALF, OFF, PRE, SECOND, FeedError, Snapshot
from .forecast import State, forecast

ROOT = Path(__file__).resolve().parents[3]
LIVE = ROOT / "data" / "live"
EVERY = 60  # seconds
STALE_PASSES = 4.0  # minutes without a pass event before xT counts as missing
SITE_AGENT = "win-chance-poller/1.0"


def utc() -> datetime:
    return datetime.now(timezone.utc)


def iso(t: datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def parse(t: str) -> datetime:
    return datetime.strptime(t, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def log(*parts) -> None:
    print(iso(utc()), *parts, flush=True)


def alert(text: str) -> None:
    log("ALERT", text)
    script = f"display notification {json.dumps(text)} with title \"Win Chance\""
    subprocess.run(["osascript", "-e", script], capture_output=True)


def slug(f: dict) -> str:
    part = lambda s: re.sub(r"[^a-z0-9]+", "-", s.lower().replace("'", "")).strip("-")
    return f"{part(f['home'])}-v-{part(f['away'])}-{f['kickoff'][:10]}"


class Source:
    """Remembers refusals. Waits longer after each one instead of pushing."""

    def __init__(self, name: str):
        self.name, self.failures, self.until = name, 0, 0.0

    def call(self, fn, *args):
        if time.time() < self.until:
            return None
        try:
            out = fn(*args)
        except KeyError:
            raise  # an unknown club name is our mistake: never guess
        except Exception as e:
            self.failures += 1
            wait = min(30 * 2 ** self.failures, 900) if self.failures >= 3 else 0
            self.until = time.time() + wait
            log(self.name, "failed", self.failures, f"wait {wait}s", repr(e)[:200])
            if self.failures == 3:
                alert(f"{self.name} has failed three times in a row")
            return None
        self.failures = 0
        return out


def minute_label(s: Snapshot) -> str:
    if s.status == HALF:
        return "HT"
    if s.status == DONE:
        return "FT"
    half = 1 if s.status == FIRST else 2
    end = clock.FIRST_HALF_END * half
    m = int(s.clock) + (0 if half == 1 else clock.FIRST_HALF_END)
    return f"{end}+{m - end + 1}" if m >= end else str(m + 1)


def axis(s: Snapshot) -> float:
    """Place on the chart: 0-90, first-half added time held at 45."""
    if s.status == PRE:
        return 0.0
    if s.status == FIRST:
        return round(min(s.clock, 45.0), 1)
    if s.status == HALF:
        return 45.0
    return round(min(45.0 + s.clock, 97.0), 1)


def shares(p: Dict[str, float]) -> List[float]:
    return [round(100 * p[k], 1) for k in ("home", "draw", "away")]


class Poller:
    def __init__(self):
        (LIVE / "matches").mkdir(parents=True, exist_ok=True)
        self.fotmob, self.espn, self.whoscored = Source("FotMob"), Source("ESPN"), Source("WhoScored")
        self.fixtures: List[dict] = []
        self.fixtures_at = 0.0
        self.elo: Optional[ratings.Elo] = None
        self.ws_ids: Dict[str, Dict] = {}
        self.ws_asked: Dict[str, float] = {}
        self.docs: Dict[str, dict] = {}
        self.dirty: set = set()
        self.site_failures = 0
        self.added: Dict[str, Dict[int, Optional[float]]] = {}
        self.ticked: Dict[str, tuple] = {}

    # ------------------------------------------------------------- schedule
    def refresh_fixtures(self) -> None:
        rows = self.fotmob.call(feeds.fotmob_fixtures)
        if rows is None:
            if not self.fixtures and (LIVE / "fixtures.json").exists():
                rows = json.loads((LIVE / "fixtures.json").read_text())
            else:
                return
        self.fixtures, self.fixtures_at = rows, time.time()
        (LIVE / "fixtures.json").write_text(json.dumps(rows))
        self.elo = ratings.current(feeds.results(rows), clock.SERVING_SEASON, ratings.clubs())

    def this_round(self) -> List[dict]:
        """What the home page shows: the next round to finish, plus any other
        match near now and the last day's results we have forecasts for."""
        now = utc()
        open_ = [f for f in self.fixtures if not f["finished"] and not f["cancelled"] and parse(f["kickoff"]) > now - timedelta(hours=4)]
        near = [f for f in open_ if parse(f["kickoff"]) < now + timedelta(days=1)]
        done = [f for f in self.fixtures if f["finished"] and parse(f["kickoff"]) > now - timedelta(days=2) and self.doc(f).get("start")]
        pick = min(open_, key=lambda f: f["kickoff"])["round"] if open_ else None
        rows = {f["id"]: f for f in self.fixtures if f["round"] == pick and not f["cancelled"]}
        rows.update({f["id"]: f for f in near + done})
        return sorted(rows.values(), key=lambda f: (f["kickoff"], f["home"]))

    def whoscored_id(self, f: dict) -> Optional[int]:
        date = f["kickoff"][:10].replace("-", "")
        if (f["home"], f["away"]) not in self.ws_ids.get(date, {}) and time.time() - self.ws_asked.get(date, 0) > 600:
            self.ws_asked[date] = time.time()
            found = self.whoscored.call(feeds.whoscored_ids, date)
            if found is None:
                self.ws_asked[date] = time.time() - 540  # ask again in a minute
                return None
            self.ws_ids[date] = found
        return self.ws_ids.get(date, {}).get((f["home"], f["away"]))

    # ------------------------------------------------------------ documents
    def doc(self, f: dict) -> dict:
        if f["id"] not in self.docs:
            path = LIVE / "matches" / f"{f['id']}.json"
            self.docs[f["id"]] = json.loads(path.read_text()) if path.exists() else {}
        d = self.docs[f["id"]]
        clubs = ratings.clubs()
        d.update(
            id=f["id"], slug=slug(f), round=f["round"], kickoff=f["kickoff"], home=f["home"], away=f["away"],
            short=[clubs[f["home"]]["short"], clubs[f["away"]]["short"]],
        )
        for key, empty in (("status", PRE), ("points", []), ("events", []), ("score", None), ("reds", [0, 0])):
            d.setdefault(key, empty)
        return d

    def save(self, d: dict) -> None:
        (LIVE / "matches" / f"{d['id']}.json").write_text(json.dumps(d))
        self.dirty.add(d["id"])

    def before_kickoff(self, f: dict) -> None:
        d = self.doc(f)
        if d["status"] not in (PRE, OFF):
            return
        diff = self.elo.diff(f["home"], f["away"])
        if d.get("rating_diff") != round(diff, 2):
            p = shares(forecast(State(0, 0.0, xt=([0.0] * 20, [0.0] * 20)), diff))
            d.update(rating_diff=round(diff, 2), now=p, start=p, points=[[0.0, *p, 0, 0]], updated=iso(utc()))
            self.record(d, "0", [0, 0], p, True)
            self.save(d)

    def finished(self, f: dict) -> None:
        """A result seen on the fixture list for a match the poller did not see end."""
        d = self.doc(f)
        if d["status"] != DONE and f["score"]:
            d.update(status=DONE, minute="FT", score=f["score"], updated=iso(utc()))
            d["now"] = self.outcome(f["score"])
            self.save(d)

    @staticmethod
    def outcome(score) -> List[float]:
        h, a = score
        return [100.0 * (h > a), 100.0 * (h == a), 100.0 * (h < a)]

    def record(self, d: dict, minute: str, score, p, with_xt: bool, kind: str = "live") -> None:
        with open(LIVE / "forecasts.jsonl", "a") as out:
            out.write(json.dumps(dict(at=iso(utc()), id=d["id"], match=f"{d['home']} v {d['away']}", kind=kind, minute=minute, score=list(score), p=p, xt=with_xt)) + "\n")

    # ----------------------------------------------------------------- live
    def update(self, f: dict, main: Optional[Snapshot], passes: Optional[Snapshot]) -> None:
        d = self.doc(f)
        if passes is not None and passes.status == PRE:
            passes = None
        if main is not None and passes is not None:
            feeds.without_bench_reds(main, passes)
        if passes is not None and (main is None or self.frozen(f["id"], main) or self.behind(main, passes)):
            main = passes
        if main is None or d["status"] == DONE:
            return
        if main.status == OFF:
            d.update(status=OFF, updated=iso(utc()))
            return self.save(d)
        if main.status == PRE:
            return
        diff = d.get("rating_diff")
        if diff is None:
            diff = d["rating_diff"] = round(self.elo.diff(f["home"], f["away"]), 2)
        usable = passes is not None and passes.centre is not None and self.fresh(main, passes)
        score = list(main.score)
        if main.status == DONE:
            p = self.outcome(score)
        else:
            if usable and not any(q[0] > 0 for q in d["points"]) and axis(main) > 6:
                self.fill_in(d, main, passes, diff)
            p = shares(forecast(feeds.to_state(main, passes if usable else None), diff))
        x, m = axis(main), minute_label(main)
        point = [x, *p, *score]
        points = d["points"]
        if points and points[-1][0] >= x:  # half time, added time: keep one point per minute
            if points[-1][4:] == score and main.status != DONE:
                points[-1] = point
            else:
                points.append([max(x, points[-1][0]), *point[1:]])
        else:
            points.append(point)
        agree = passes is None or tuple(passes.score) == tuple(main.score)
        d.update(
            status=main.status, minute=m, score=score, reds=list(main.reds), now=p, xt=bool(usable) or main.status == DONE,
            feed=main.source, feeds_agree=agree, updated=iso(utc()),
            events=[dict(kind=e.kind, side=e.side, minute=e.label, x=self.event_x(e), player=e.player, note=e.note) for e in main.events if e.kind != "bench red"],
        )
        self.record(d, m, score, p, bool(usable))
        self.save(d)
        log(f"{f['home']} v {f['away']}", m, score, p, "xT" if usable else "no xT", "" if agree else "FEEDS DISAGREE")

    def frozen(self, match_id: str, main: Snapshot) -> bool:
        """True when the main clock has not moved for four minutes of play."""
        now = (main.status, main.clock)
        if self.ticked.get(match_id, (None,))[0] != now:
            self.ticked[match_id] = (now, time.time())
        return main.status in (FIRST, SECOND) and time.time() - self.ticked[match_id][1] > 240

    @staticmethod
    def behind(main: Snapshot, passes: Snapshot) -> bool:
        order = {PRE: 0, FIRST: 1, HALF: 2, SECOND: 3, DONE: 4}
        if main.status == OFF or main.status == DONE:
            return False
        if order[passes.status] != order[main.status]:
            return order[passes.status] > order[main.status] + (passes.status != DONE)
        return passes.clock - main.clock > STALE_PASSES

    def added_time(self, f: dict, event: dict, main: Snapshot) -> None:
        """Ask for the announced added time only while a half is in it."""
        known = self.added.setdefault(f["id"], {1: None, 2: None})
        half = 1 if main.status == FIRST else 2
        if main.status in (FIRST, SECOND) and main.clock >= clock.FIRST_HALF_END and known[half] is None:
            known.update({k: v for k, v in (self.espn.call(feeds.fetch_added_time, event["id"]) or {}).items() if v})
        main.announced = dict(known)

    @staticmethod
    def event_x(e) -> float:
        base, _, extra = e.label.partition("+")
        first = e.window <= clock.FIRST_HALF_STOPPAGE
        return min(float(base), 45.0) if first else min(float(base) + float(extra or 0), 97.0)

    @staticmethod
    def fresh(main: Snapshot, passes: Snapshot) -> bool:
        if passes.status == PRE:
            return main.status == FIRST and main.clock < STALE_PASSES
        if main.status in (FIRST, SECOND) and passes.status == main.status:
            return main.clock - passes.clock <= STALE_PASSES
        if main.status == SECOND and passes.status in (FIRST, HALF):
            return main.clock <= STALE_PASSES
        return True

    def fill_in(self, d: dict, main: Snapshot, passes: Snapshot, diff: float) -> None:
        """Draw the part of the match before the poller was watching."""
        for half, last in ((1, 45.0), (2, main.clock if main.status == SECOND else 0.0)):
            if half == 1 and main.status == FIRST:
                last = main.clock
            t = 2.0
            while t < last - 1:
                limit = t + (45 if half == 2 else 0)
                events = [
                    e for e in passes.centre["events"]
                    if e["period"]["value"] in (1, 2)
                    and (e["period"]["value"] < half or (e["period"]["value"] == half and e["minute"] + (e.get("second") or 0) / 60 <= limit))
                ]
                s = feeds.read_whoscored({**passes.centre, "events": events, "statusCode": 3})
                s.status, s.clock = (FIRST if half == 1 else SECOND), t
                p = shares(forecast(feeds.to_state(s, s), diff))
                d["points"].append([axis(s), *p, *s.score])
                self.record(d, minute_label(s), s.score, p, True, "filled in later")
                t += 3.0

    @staticmethod
    def read(parser, raw) -> Optional[Snapshot]:
        """A page we cannot make sense of this minute is skipped, not a refusal."""
        try:
            return parser(raw)
        except Exception as e:
            log("unreadable page", repr(e)[:200])
            return None

    def round_trip(self) -> bool:
        """One pass over everything. True while a match is on."""
        now = utc()
        shown = self.this_round() if self.fixtures else []
        watching = [
            f for f in self.fixtures
            if not f["cancelled"] and parse(f["kickoff"]) - timedelta(minutes=5) <= now <= parse(f["kickoff"]) + timedelta(hours=3, minutes=30)
            and self.doc(f)["status"] not in (DONE, OFF)
        ]
        # One pull of the fixture list every 6 hours, every 10 minutes around matches.
        soon = any(abs((parse(f["kickoff"]) - now).total_seconds()) < 4 * 3600 for f in shown)
        if time.time() - self.fixtures_at > (600 if soon else 6 * 3600):
            self.refresh_fixtures()
            shown = self.this_round()
        for f in shown:
            self.finished(f) if f["finished"] else self.before_kickoff(f)
        ids = {f["id"]: self.whoscored_id(f) for f in watching}

        def read_mains() -> List[Optional[Snapshot]]:
            days = {d: self.espn.call(feeds.fetch_espn, d) or {} for d in {f["kickoff"][:10].replace("-", "") for f in watching}}
            out = []
            for f in watching:
                event = days[f["kickoff"][:10].replace("-", "")].get((f["home"], f["away"]))
                main = None if event is None else self.read(feeds.read_espn, event)
                if main is not None:
                    self.added_time(f, event, main)
                out.append(main)
            return out

        def read_passes(f):
            if not ids[f["id"]]:
                return None
            centre = self.whoscored.call(feeds.fetch_whoscored, ids[f["id"]])
            return None if centre is None else self.read(feeds.read_whoscored, centre)

        # One request at a time per site; the two sites side by side.
        with ThreadPoolExecutor(2) as pool:
            mains, passes = pool.submit(read_mains), pool.submit(lambda: [read_passes(f) for f in watching])
            mains, passes = mains.result(), passes.result()
        for f, m, w in zip(watching, mains, passes):
            try:
                self.update(f, m, w)
            except Exception:
                log("could not update", f["home"], f["away"], traceback.format_exc())
        self.publish(shown)
        return bool(watching)

    # -------------------------------------------------------------- publish
    def board(self, shown: List[dict]) -> dict:
        keys = ("id", "slug", "kickoff", "home", "away", "short", "status", "minute", "score", "reds", "now", "start", "xt", "updated")
        return dict(
            round=max((f["round"] for f in shown), default=None), at=iso(utc()), paused=(LIVE / "PAUSED").exists(),
            matches=[{k: d[k] for k in keys if k in d} for d in (self.doc(f) for f in shown)],
        )

    def publish(self, shown: List[dict]) -> None:
        board = self.board(shown)
        for d in (self.doc(f) for f in shown):
            if d.get("paused", False) != board["paused"]:
                d["paused"] = board["paused"]
                self.save(d)
        (LIVE / "board.json").write_text(json.dumps(board))
        config = LIVE / "site.json"
        if not config.exists():
            return
        site = json.loads(config.read_text())
        ids = {f["id"] for f in shown} & self.dirty
        body = dict(board=board, matches={self.docs[i]["slug"]: self.docs[i] for i in ids})
        try:
            r = requests.post(
                site["url"].rstrip("/") + "/api/ingest", data=json.dumps(body), timeout=20,
                headers={"Authorization": "Bearer " + Path(site["secret_file"]).expanduser().read_text().strip(), "Content-Type": "application/json", "User-Agent": SITE_AGENT},
            )
            if r.status_code != 200:
                raise RuntimeError(f"{r.status_code} {r.text[:120]}")
            self.dirty -= ids
            self.site_failures = 0
        except Exception as e:
            self.site_failures += 1
            log("publish failed", self.site_failures, repr(e)[:200])
            if self.site_failures == 3:
                alert("The website has not taken an update for three minutes")

    def run(self) -> None:
        while True:
            began = time.time()
            try:
                busy = self.round_trip()
            except Exception:
                busy = True
                log("round failed", traceback.format_exc())
            time.sleep(max(5.0, (EVERY if busy else 5 * EVERY) - (time.time() - began)))


def main() -> None:
    warnings.filterwarnings("ignore")
    command = sys.argv[1] if len(sys.argv) > 1 else "run"
    if command in ("pause", "resume"):
        flag = LIVE / "PAUSED"
        flag.touch() if command == "pause" else flag.unlink(missing_ok=True)
        print(command, "- takes effect at the next update")
    elif command == "once":
        Poller().round_trip()
    else:
        Poller().run()


if __name__ == "__main__":
    main()
