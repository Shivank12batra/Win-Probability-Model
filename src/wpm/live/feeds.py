"""The two live feeds, read once a minute, turned into one ``Snapshot`` each.

FotMob gives clock, score, cards and added time: the same source the model was
trained on. WhoScored gives the passes behind xT, and stands in for FotMob if
that fails. No proxies: a refusal is an error for the caller to back off from.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
from curl_cffi import requests

from ..features import clock, xt
from ..features.windows import GOAL_TYPES, RED_CARD_TYPES, parse_events
from ..ingest.fotmob import FotMob
from .forecast import State
from .ratings import Result, club

FOTMOB = "https://www.fotmob.com"
LEAGUE_PAGE = f"{FOTMOB}/leagues/47/matches/premier-league"
WHOSCORED = "https://www.whoscored.com"
FOTMOB_TZ = ZoneInfo("Europe/Oslo")  # half start times on the match page
_NEXT = re.compile(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', re.S)
_CENTRE = re.compile(r"matchCentreData:\s*(\{.*?\}|null),\s*\n\s*matchCentreEventTypeJson", re.S)

PRE, FIRST, HALF, SECOND, DONE, OFF = "pre", "first", "half", "second", "done", "off"


class FeedError(RuntimeError):
    pass


@dataclass
class Event:
    kind: str  # "goal" or "red"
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
    var_check: bool = False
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


def fetch_fotmob(url: str, match_id: str) -> dict:
    page = _next_data(url)
    got = str(page["general"]["matchId"])
    if got != str(match_id):  # one page serves every meeting of the two clubs
        raise FeedError(f"FotMob page is for match {got}, wanted {match_id}")
    return page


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


# ------------------------------------------------------------------ FotMob
def _fotmob_time(text: str) -> Optional[datetime]:
    return datetime.strptime(text, "%d.%m.%Y %H:%M:%S").replace(tzinfo=FOTMOB_TZ) if text else None


def read_fotmob(page: dict, now: Optional[datetime] = None) -> Snapshot:
    now = now or datetime.now(timezone.utc)
    status = page["header"]["status"]
    halfs = {k: _fotmob_time(v) for k, v in (status.get("halfs") or {}).items()}
    start1, end1, start2 = (halfs.get(k) for k in ("firstHalfStarted", "firstHalfEnded", "secondHalfStarted"))
    if status.get("cancelled"):
        return Snapshot("fotmob", OFF)
    if status.get("finished"):
        state, since = DONE, None
    elif start2:
        state, since = SECOND, start2
    elif end1:
        state, since = HALF, None
    elif start1:
        state, since = FIRST, start1
    elif status.get("started"):
        raise FeedError("FotMob says started but gives no start time")
    else:
        return Snapshot("fotmob", PRE)

    raw = (page["content"].get("matchFacts") or {}).get("events") or {}
    raw = raw.get("events") or []
    frame = FotMob().events_from_details(page)
    snap = Snapshot(
        "fotmob", state, max((now - since).total_seconds() / 60.0, 0.0) if since else 0.0,
        announced=clock.announced_added_from_events(frame), var_check=bool(page.get("hasPendingVAR")),
    )
    if len(frame):
        parsed = parse_events(frame)
        for i, e in parsed.iterrows():
            goal, red = e["type"] in GOAL_TYPES, e["type"] == "Card" and e["card"] in RED_CARD_TYPES and bool(e["on_pitch"])
            if goal or red:
                src = raw[i]
                added = src.get("overloadTime")
                snap.events.append(
                    Event(
                        "goal" if goal else "red", 0 if e["is_home"] else 1, int(e["window"]),
                        f"{src['time']}+{added}" if added else str(src["time"]),
                        src.get("nameStr") or (src.get("player") or {}).get("name") or "",
                        "own goal" if src.get("ownGoal") else "pen" if src.get("goalDescription") == "Penalty" else "",
                    )
                )
    shown = status.get("scoreStr")
    if shown and [int(x) for x in shown.split("-")] != list(snap.score):
        raise FeedError(f"FotMob score {shown} does not match its goal list {snap.score}")
    return snap


# --------------------------------------------------------------- WhoScored
def read_whoscored(centre: Optional[dict]) -> Snapshot:
    if not centre or not centre.get("events"):
        return Snapshot("whoscored", PRE)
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
            if not known or player in playing:
                out.append(Event("red", side, w, _label(p, e["minute"]), names.get(player, "")))
                playing.discard(player)
    status = FIRST if period == 1 else SECOND
    if centre.get("statusCode") == 6 or "End" in seen[2]:
        status = DONE
    elif period == 1 and "End" in seen[1]:
        status = HALF
    return Snapshot("whoscored", status, last, out, centre=centre)


def _when(e: dict) -> tuple:
    return e["period"]["value"], e["minute"], e.get("second") or 0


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
