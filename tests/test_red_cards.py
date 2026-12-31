import pandas as pd

from wpm.features.windows import build_windows
from wpm.ingest.fotmob import FotMob


def card(minute, person, home):
    return {"type": "Card", "card": "Red", "time": minute, "isHome": home, "playerId": person}


def details(events, starters=True):
    side = lambda ids: {"starters": [{"id": i} for i in ids]} if starters else {}
    return {"content": {"matchFacts": {"events": {"events": events}}, "lineup": {"homeTeam": side([1, 2]), "awayTeam": side([11, 12])}}}


def red_diff(events, **kw):
    frame = FotMob().events_from_details(details(events, **kw))
    rows = build_windows("H", "A", 1, 2, frame, pd.DataFrame(), season=2023)
    return rows[rows.is_home].set_index("window_index").red_diff


SUB = {"type": "Substitution", "time": 30, "isHome": True, "swap": [{"id": "3"}, {"id": "1"}]}


def test_only_players_on_the_pitch_leave_a_team_short():
    assert red_diff([card(20, 1, True)]).iloc[-1] == 1  # starter
    assert red_diff([card(20, 99, True)]).iloc[-1] == 0  # manager
    assert red_diff([SUB, card(60, 1, True)]).iloc[-1] == 0  # already taken off
    assert red_diff([SUB, card(60, 3, True)]).iloc[-1] == 1  # came on
    assert red_diff([card(20, 11, False)]).iloc[-1] == -1


def test_without_a_lineup_every_red_counts():
    assert red_diff([card(20, 99, True)], starters=False).iloc[-1] == 1
