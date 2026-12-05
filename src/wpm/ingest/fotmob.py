"""FotMob ingestion.

FotMob is an undocumented internal JSON API. It is the primary live source:
fixtures, live clock, score, xG, shot maps with per-shot xG, momentum and events.

Verified working 2026-11. Treat every field as optional and validate before use.
"""

from __future__ import annotations

import base64
import hashlib
import json
import time
from typing import Any, Dict, List, Optional

import pandas as pd

from .http import HttpClient

BASE = "https://www.fotmob.com/api/data"

# FotMob signs every API request with an ``x-mas`` header. The body is the
# request path, a millisecond timestamp, and two build constants. The signature
# is the uppercase MD5 of the JSON body concatenated with a secret baked into
# the current production bundle. If FotMob redeploys, refresh these three
# constants from the site's JS (search the chunks for ``x-mas``).
_FOTMOB_SECRET = "7904890c1fc8d1be61e1f96b5de3c1c1516c8195448754e907086f5d4b5e10f4"
_FOTMOB_FOO = "production:2e6209295465638759b4e7bdbf103653b78d919c"
_FOTMOB_BUILD = "1796219728594"


def _fotmob_sign(path: str) -> Dict[str, str]:
    """Return the ``x-mas`` header for one request path (including query)."""
    body = {
        "url": path,
        "code": int(time.time() * 1000),
        "foo": _FOTMOB_FOO,
        "buildTime": _FOTMOB_BUILD,
    }
    payload = json.dumps(body, separators=(",", ":"))
    signature = hashlib.md5((payload + _FOTMOB_SECRET).encode()).hexdigest().upper()
    token = base64.b64encode(
        json.dumps({"body": body, "signature": signature}, separators=(",", ":")).encode()
    ).decode()
    return {"x-mas": token}

TOP_FIVE_HINTS = (
    "Premier League",
    "LaLiga",
    "La Liga",
    "Bundesliga",
    "Serie A",
    "Ligue 1",
)


class FotMob:
    def __init__(self, client: Optional[HttpClient] = None, min_interval: float = 1.5) -> None:
        self.client = client or HttpClient(
            min_interval=min_interval,
            headers={"Referer": "https://www.fotmob.com/", "Accept": "application/json"},
            signer=_fotmob_sign,
        )

    # ------------------------------------------------------------------ fixtures
    def matches_on(self, date: str) -> pd.DataFrame:
        """All matches on a date. ``date`` is ``YYYYMMDD``."""
        payload = self.client.get_json(f"{BASE}/matches", params={"date": date})
        rows: List[Dict[str, Any]] = []
        for league in payload.get("leagues", []):
            for match in league.get("matches", []):
                status = match.get("status", {}) or {}
                rows.append(
                    {
                        "league": league.get("name"),
                        "league_id": league.get("id"),
                        "match_id": match.get("id"),
                        "utc_time": status.get("utcTime"),
                        "home": (match.get("home") or {}).get("name"),
                        "home_id": (match.get("home") or {}).get("id"),
                        "away": (match.get("away") or {}).get("name"),
                        "away_id": (match.get("away") or {}).get("id"),
                        "home_score": (match.get("home") or {}).get("score"),
                        "away_score": (match.get("away") or {}).get("score"),
                        "started": bool(status.get("started")),
                        "finished": bool(status.get("finished")),
                        "cancelled": bool(status.get("cancelled")),
                        "score_str": status.get("scoreStr"),
                        "reason": (status.get("reason") or {}).get("short"),
                    }
                )
        return pd.DataFrame(rows)

    def top_five_matches_on(self, date: str) -> pd.DataFrame:
        df = self.matches_on(date)
        if df.empty:
            return df
        return df[df["league"].isin(TOP_FIVE_HINTS)].reset_index(drop=True)

    def live(self, date: str) -> pd.DataFrame:
        df = self.matches_on(date)
        if df.empty:
            return df
        return df[df["started"] & ~df["finished"] & ~df["cancelled"]].reset_index(drop=True)

    # ------------------------------------------------------------------ detail
    def match_details(self, match_id: int) -> Dict[str, Any]:
        return self.client.get_json(f"{BASE}/matchDetails", params={"matchId": match_id})

    def match_meta(self, match_id: int) -> Dict[str, Any]:
        return self.meta_from_details(self.match_details(match_id))

    def meta_from_details(self, details: Dict[str, Any]) -> Dict[str, Any]:
        general = details.get("general", {}) or {}
        home = general.get("homeTeam") or {}
        away = general.get("awayTeam") or {}
        if not home or not away:
            teams = (details.get("header", {}) or {}).get("teams", []) or []
            if len(teams) == 2:
                home = {"name": teams[0].get("name"), "id": teams[0].get("id")}
                away = {"name": teams[1].get("name"), "id": teams[1].get("id")}
        return {
            "match_id": int(general.get("matchId", 0) or 0),
            "league": general.get("leagueName"),
            "league_id": general.get("leagueId"),
            "round": general.get("matchRound"),
            "home": home.get("name"),
            "home_id": home.get("id"),
            "away": away.get("name"),
            "away_id": away.get("id"),
        }

    def shots(self, match_id: int) -> pd.DataFrame:
        return self.shots_from_details(self.match_details(match_id))

    def shots_from_details(self, details: Dict[str, Any]) -> pd.DataFrame:
        shots = (details.get("content", {}) or {}).get("shotmap", {}).get("shots", []) or []
        columns = [
            "id",
            "teamId",
            "playerName",
            "min",
            "minAdded",
            "x",
            "y",
            "expectedGoals",
            "expectedGoalsOnTarget",
            "eventType",
            "situation",
            "shotType",
            "isOnTarget",
            "isBlocked",
            "isFromInsideBox",
            "period",
        ]
        if not shots:
            return pd.DataFrame(columns=columns)
        df = pd.DataFrame(shots)
        for column in columns:
            if column not in df.columns:
                df[column] = None
        return df[columns]

    def events(self, match_id: int) -> pd.DataFrame:
        return self.events_from_details(self.match_details(match_id))

    def events_from_details(self, details: Dict[str, Any]) -> pd.DataFrame:
        events = (
            (details.get("content", {}) or {}).get("matchFacts", {}).get("events", {}) or {}
        ).get("events", []) or []
        rows: List[Dict[str, Any]] = []
        for event in events:
            rows.append(
                {
                    "event_id": event.get("eventId"),
                    "type": event.get("type"),
                    "minute": event.get("time"),
                    "added": event.get("overloadTime"),
                    "is_home": event.get("isHome"),
                    "player": event.get("playerName") or (event.get("player") or {}).get("name"),
                    "card": event.get("card"),
                    "home_score": event.get("homeScore"),
                    "away_score": event.get("awayScore"),
                }
            )
        return pd.DataFrame(rows)

    def live_xg(self, match_id: int) -> Dict[str, Optional[float]]:
        """Current side-by-side xG from the live stats block."""
        details = self.match_details(match_id)
        stats = ((details.get("content", {}) or {}).get("stats") or {}).get("Periods", {})
        block = (stats.get("All") or {}).get("stats", []) or []
        out: Dict[str, Optional[float]] = {"home_xg": None, "away_xg": None}
        for group in block:
            for stat in group.get("stats", []) or []:
                if stat.get("key") == "expected_goals":
                    values = stat.get("stats") or []
                    if len(values) == 2:
                        out["home_xg"] = _to_float(values[0])
                        out["away_xg"] = _to_float(values[1])
        return out


def _to_float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
