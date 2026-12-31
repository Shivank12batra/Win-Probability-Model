"""The live feeds, read once a minute, turned into one ``Snapshot`` each.

ESPN's public scoreboard gives clock, score and cards for every match in one
request. WhoScored's match centre gives the passes behind xT, and stands in for
ESPN if that fails. FotMob gives fixtures and results only: its pages are cached
for ten minutes (seen on 31 Dec 2026), too slow for a live clock.
No proxies: a refusal is an error for the caller to back off from.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from curl_cffi import requests

from ..features import clock, xt
from .forecast import State
from .ratings import Result, club

FOTMOB = "https://www.fotmob.com"
LEAGUE_PAGE = f"{FOTMOB}/leagues/47/matches/premier-league"
WHOSCORED = "https://www.whoscored.com"
ESPN = "https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1"
_NEXT = re.compile(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', re.S)
_CENTRE = re.compile(r"matchCentreData:\s*(\{.*?\}|null),\s*\n\s*matchCentreEventTypeJson", re.S)

PRE, FIRST, HALF, SECOND, DONE, OFF = "pre", "first", "half", "second", "done", "off"


class FeedError(RuntimeError):
    pass


@dataclass
class Event:
    kind: str  # "goal", "red", or "bench red" (shown to someone not playing)
    side: int  # 0 home, 1 away: the side that gets the goal / loses the player
    window: int
    label: str  # "45+2"
    player: str = ""
    note: str = ""  # "own goal", "pen"


@dataclass
class Snapshot:
    source: str
    status: str
    clock: float = 0.0  # minutes played in the current half
    events: List[Event] = field(default_factory=list)
    announced: Dict[int, Optional[float]] = field(default_factory=lambda: {1: None, 2: None})
    centre: Optional[dict] = None  # raw WhoScored match centre, for xT

    @property
    def score(self) -> Tuple[int, int]:
        g = [e.side for e in self.events if e.kind == "goal"]
        return g.count(0), g.count(1)

    @property
    def reds(self) -> Tuple[int, int]:
        r = [e.side for e in self.events if e.kind == "red"]
        return r.count(0), r.count(1)


# ----------------------------------------------------------------- fetching
def _get(url: str, **kwargs) -> requests.Response:
    r = requests.get(url, timeout=25, **kwargs)
    if r.status_code != 200:
        raise FeedError(f"{r.status_code} from {url}")
    return r


def _next_data(url: str) -> dict:
    m = _NEXT.search(_get(url, headers={"User-Agent": "Mozilla/5.0"}).text)
    if not m:
        raise FeedError(f"no page data at {url}")
    return json.loads(m.group(1))["props"]["pageProps"]


def fotmob_fixtures() -> List[dict]:
    """The season's 380 matches with our club names."""
    rows = []
    for m in _next_data(LEAGUE_PAGE)["fixtures"]["allMatches"]:
        s = m["status"]
        score = [int(x) for x in s["scoreStr"].split("-")] if s.get("finished") and s.get("scoreStr") else None
        rows.append(
            dict(
                id=str(m["id"]), round=int(m["round"]), kickoff=s["utcTime"][:19] + "Z", url=FOTMOB + m["pageUrl"].split("#")[0],
                home=club(m["home"]["name"], "fotmob"), away=club(m["away"]["name"], "fotmob"),
                finished=bool(s.get("finished")) and not s.get("cancelled"), cancelled=bool(s.get("cancelled")), score=score,
            )
        )
    if len(rows) != 380:
        raise FeedError(f"expected 380 fixtures, got {len(rows)}")
    return rows


def results(fixtures: List[dict], season: int = clock.SERVING_SEASON) -> List[Result]:
    return [Result(season, f["kickoff"], f["home"], f["away"], *f["score"]) for f in fixtures if f["finished"] and f["score"]]


def fetch_espn(date: str) -> Dict[Tuple[str, str], dict]:
    """{(home, away): match} for ``YYYYMMDD``: every match in one request."""
    out = {}
    for e in _get(f"{ESPN}/scoreboard?dates={date}").json()["events"]:
        teams = {t["homeAway"]: club(t["team"]["displayName"], "espn") for t in e["competitions"][0]["competitors"]}
        out[teams["home"], teams["away"]] = e
    return out


def fetch_added_time(event_id: str) -> Dict[int, Optional[float]]:
    """Announced added minutes per half, from ESPN's commentary."""
    return read_added_time(_get(f"{ESPN}/summary?event={event_id}").json().get("commentary") or [])


def whoscored_ids(date: str) -> Dict[Tuple[str, str], int]:
    """{(home, away): id} of the Premier League matches on ``YYYYMMDD``."""
    day = _get(f"{WHOSCORED}/livescores/data?d={date}", impersonate="chrome136").json()
    out = {}
    for t in day["tournaments"]:
        if t.get("regionName") == "England" and t.get("tournamentName") == "Premier League":
            for m in t["matches"]:
                out[club(m["homeTeamName"], "whoscored"), club(m["awayTeamName"], "whoscored")] = int(m["id"])
    return out


def fetch_whoscored(match_id: int) -> Optional[dict]:
    """The match centre, or None while it is empty (before kickoff)."""
    return whoscored_centre(_get(f"{WHOSCORED}/Matches/{match_id}/Live", impersonate="chrome136").text)


def whoscored_centre(html: str) -> Optional[dict]:
    m = _CENTRE.search(html)
    if not m:
        raise FeedError("no match centre on the WhoScored page")
    return json.loads(m.group(1))


# -------------------------------------------------------------------- ESPN
_ADDED = re.compile(r"announced (\d+) minutes? of added time", re.I)
_CLOCK = re.compile(r"(\d+)'?(?:\+(\d+))?")


def _minute(text: str) -> Tuple[int, int]:
    m = _CLOCK.match(text or "")
    if not m:
        raise FeedError(f"cannot read the minute {text!r}")
    return int(m.group(1)), int(m.group(2) or 0)


def read_added_time(commentary: List[dict]) -> Dict[int, Optional[float]]:
    out: Dict[int, Optional[float]] = {1: None, 2: None}
    for c in commentary:
        m = _ADDED.search(c.get("text") or "")
        if m and 0 < int(m.group(1)) <= clock.MAX_PLAUSIBLE_ADDED:
            minute = _minute((c.get("time") or {}).get("displayValue"))[0]
            out[1 if minute <= clock.FIRST_HALF_END else 2] = float(m.group(1))
    return out


def read_espn(event: dict) -> Snapshot:
    kind, period = event["status"]["type"], event["status"].get("period") or 0
    game = event["competitions"][0]
    if kind["name"] in ("STATUS_POSTPONED", "STATUS_CANCELED", "STATUS_ABANDONED"):
        return Snapshot("ESPN", OFF)
    if kind["state"] == "pre":
        return Snapshot("ESPN", PRE)
    snap = Snapshot("ESPN", SECOND if period >= 2 else FIRST)
    if kind["completed"]:
        snap.status = DONE
    elif kind["name"] == "STATUS_HALFTIME":
        snap.status = HALF
    elif kind["state"] != "in":
        raise FeedError(f"unknown ESPN status {kind['name']}")
    else:  # 19' is the 19th minute: 18.5 played, give or take half a minute
        minute, extra = _minute(event["status"]["displayClock"])
        base = clock.FIRST_HALF_END if snap.status == SECOND else 0
        snap.clock = max(minute + extra - 0.5 - base, 0.0)
    sides = {t["id"]: 0 if t["homeAway"] == "home" else 1 for t in game["competitors"]}
    for d in game.get("details") or []:
        goal = d["scoringPlay"] and not d.get("shootout")
        if not goal and not d["redCard"]:
            continue
        minute, extra = _minute(d["clock"]["displayValue"])
        people = d.get("athletesInvolved") or []
        half = 1 if minute <= clock.FIRST_HALF_END else 2
        snap.events.append(
            Event(
                "goal" if goal else "red" if people else "bench red", sides[d["team"]["id"]],
                clock.event_window(half, minute, extra), f"{minute}+{extra}" if extra else str(minute),
                people[0]["displayName"] if people else "", "own goal" if d["ownGoal"] else "pen" if d["penaltyKick"] else "",
            )
        )
    shown = [int(t["score"]) for t in sorted(game["competitors"], key=lambda t: sides[t["id"]])]
    if shown != list(snap.score):
        raise FeedError(f"ESPN score {shown} does not match its goal list {snap.score}")
    return snap


# --------------------------------------------------------------- WhoScored
def read_whoscored(centre: Optional[dict]) -> Snapshot:
    if not centre or not centre.get("events"):
        return Snapshot("WhoScored", PRE)
    home_id = centre["home"]["teamId"]
    names = {int(k): v for k, v in centre.get("playerIdNameDictionary", {}).items()}
    order = sorted(range(len(centre["events"])), key=lambda i: _when(centre["events"][i]) + (i,))
    events = [centre["events"][i] for i in order]
    playing = {p["playerId"] for side in ("home", "away") for p in centre[side]["players"] if p.get("isFirstEleven")}
    known, seen, last = bool(playing), {1: set(), 2: set()}, 0.0
    period, out = 1, []
    for e in events:
        p, kind = e["period"]["value"], e["type"]["displayName"]
        if p not in (1, 2):
            continue
        t = e["minute"] + (e.get("second") or 0) / 60.0 - (clock.FIRST_HALF_END if p == 2 else 0)
        if kind in ("Start", "End"):
            seen[p].add(kind)
        if p > period:
            period, last = p, 0.0
        last = max(last, t)
        player, side = e.get("playerId"), 0 if e["teamId"] == home_id else 1
        w = xt.whoscored_window(p, e["minute"], e.get("second") or 0)
        if kind == "SubstitutionOn":
            playing.add(player)
        elif kind == "SubstitutionOff":
            playing.discard(player)
        elif kind == "Goal" and e.get("isGoal"):
            tags = {q["type"]["displayName"] for q in e.get("qualifiers", [])}
            own = "OwnGoal" in tags
            out.append(Event("goal", 1 - side if own else side, w, _label(p, e["minute"]), names.get(player, ""), "own goal" if own else "pen" if "Penalty" in tags else ""))
        elif kind == "Card" and (e.get("cardType") or {}).get("displayName") in ("Red", "SecondYellow"):
            on = not known or player in playing
            out.append(Event("red" if on else "bench red", side, w, _label(p, e["minute"]), names.get(player, "")))
            playing.discard(player)
    status = FIRST if period == 1 else SECOND
    if centre.get("statusCode") == 6 or "End" in seen[2]:
        status = DONE
    elif period == 1 and "End" in seen[1]:
        status = HALF
    return Snapshot("WhoScored", status, last, out, centre=centre)


def _when(e: dict) -> tuple:
    return e["period"]["value"], e["minute"], e.get("second") or 0


def without_bench_reds(main: Snapshot, passes: Snapshot) -> None:
    """Drop from ``main`` the red cards WhoScored shows went to someone not playing."""
    for bench in [e for e in passes.events if e.kind == "bench red"]:
        for e in main.events:
            if e.kind == "red" and e.side == bench.side and abs(int(e.label.split("+")[0]) - int(bench.label.split("+")[0])) <= 2:
                e.kind = "bench red"
                break


def _label(period: int, minute: int) -> str:
    end = clock.FIRST_HALF_END * period
    return f"{end}+{minute - end + 1}" if minute >= end else str(minute + 1)


def xt_per_window(centre: dict, half: int, minutes: float) -> Tuple[np.ndarray, np.ndarray]:
    """xT per window for (home, away), using passes at least LAG_SECONDS old.

    ``minutes`` is the clock of the current ``half``. Same 60 s delay as the
    training features (wpm.features.xt).
    """
    upto = minutes * 60.0 - xt.LAG_SECONDS

    def usable(e: dict) -> bool:
        p, m, sec = _when(e)
        return p < half or (p == half and (m - (clock.FIRST_HALF_END if p == 2 else 0)) * 60 + sec <= upto)

    a = xt.match_actions({**centre, "events": [e for e in centre["events"] if usable(e)]})
    return tuple(xt._per_window(a, h, ("pass", "carry"), False) for h in (1, 0))


# ------------------------------------------------------------- model state
def to_state(main: Snapshot, passes: Optional[Snapshot] = None) -> State:
    """Model input from the main feed plus, if it is alive, the pass feed."""
    if main.status == PRE:
        window, into, half = 0, 0.0, 1
    elif main.status == HALF:
        window, into, half = clock.FIRST_HALF_STOPPAGE + 1, 0.0, 2
    else:
        half = 1 if main.status == FIRST else 2
        base = 0 if half == 1 else clock.FIRST_HALF_STOPPAGE + 1
        k = min(int(main.clock // clock.WINDOW_MINUTES), clock.REGULAR_WINDOWS_PER_HALF)
        window, into = base + k, main.clock - k * clock.WINDOW_MINUTES
    goals = tuple([min(e.window, window) for e in main.events if e.kind == "goal" and e.side == s] for s in (0, 1))
    if main.status == PRE:  # no xT is missing yet
        per = (np.zeros(clock.N_WINDOWS), np.zeros(clock.N_WINDOWS))
    else:
        per = xt_per_window(passes.centre, half, into if main.status == HALF else main.clock) if passes is not None and passes.centre else None
    announced = main.announced.get(half) if clock.in_stoppage(window) else None
    return State(window, into, goals, main.reds, announced, per)
