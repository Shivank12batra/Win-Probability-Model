from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from wpm.live import feeds, poller, ratings
from wpm.live.feeds import DONE, FIRST, HALF, PRE, SECOND, Event, Snapshot

KICKOFF = datetime(2027, 1, 2, 15, 0, 20, tzinfo=timezone.utc)
at = lambda t: t.astimezone(feeds.FOTMOB_TZ).strftime("%d.%m.%Y %H:%M:%S")


def page(events=(), score="0 - 0", **halfs):
    status = {"started": bool(halfs), "finished": False, "cancelled": False, "scoreStr": score, "halfs": {k: at(v) for k, v in halfs.items()}}
    lineup = {"homeTeam": {"starters": [{"id": 1}, {"id": 2}]}, "awayTeam": {"starters": [{"id": 11}]}}
    return {"general": {"matchId": "9"}, "header": {"status": status}, "content": {"matchFacts": {"events": {"events": list(events)}}, "lineup": lineup}}


goal = lambda minute, home, added=None, own=None: {"type": "Goal", "time": minute, "overloadTime": added, "isHome": home, "nameStr": "A", "ownGoal": own}
card = lambda minute, home, person, colour="Red": {"type": "Card", "time": minute, "isHome": home, "card": colour, "playerId": person}


def test_clock_runs_from_the_real_kickoff():
    s = feeds.read_fotmob(page(firstHalfStarted=KICKOFF), KICKOFF + timedelta(minutes=12, seconds=30))
    assert (s.status, s.clock) == (FIRST, 12.5)
    st = feeds.to_state(s)
    assert (st.window, st.into) == (2, 2.5)


def test_half_time_and_second_half():
    halfs = dict(firstHalfStarted=KICKOFF, firstHalfEnded=KICKOFF + timedelta(minutes=48))
    s = feeds.read_fotmob(page(**halfs), KICKOFF + timedelta(minutes=55))
    assert s.status == HALF and feeds.to_state(s).window == 10
    halfs["secondHalfStarted"] = KICKOFF + timedelta(minutes=63)
    s = feeds.read_fotmob(page(**halfs), KICKOFF + timedelta(minutes=63 + 46))
    st = feeds.to_state(s)
    assert s.status == SECOND and st.window == 19 and st.into == pytest.approx(1)


def test_goals_cards_and_added_time():
    ev = [goal(12, True), goal(45, False, 2, True), card(50, True, 2), card(51, True, 77), card(52, False, 11, "YellowRed"), {"type": "AddedTime", "time": 90, "minutesAddedInput": 6}]
    s = feeds.read_fotmob(page(ev, "1 - 1", firstHalfStarted=KICKOFF, firstHalfEnded=KICKOFF, secondHalfStarted=KICKOFF), KICKOFF + timedelta(minutes=47))
    assert s.score == (1, 1)
    assert s.reds == (1, 1)  # 77 was not on the pitch
    assert [e.window for e in s.events if e.kind == "goal"] == [2, 9]
    assert s.events[1].label == "45+2" and s.events[1].note == "own goal"
    assert feeds.to_state(s).announced == 6


def test_overturned_events_just_disappear():
    before = feeds.read_fotmob(page([goal(20, True), card(21, False, 11)], "1 - 0", firstHalfStarted=KICKOFF), KICKOFF + timedelta(minutes=22))
    after = feeds.read_fotmob(page([], "0 - 0", firstHalfStarted=KICKOFF), KICKOFF + timedelta(minutes=24))
    assert (before.score, before.reds, after.score, after.reds) == ((1, 0), (0, 1), (0, 0), (0, 0))


def test_a_half_updated_page_is_refused():
    with pytest.raises(feeds.FeedError):
        feeds.read_fotmob(page([], "1 - 0", firstHalfStarted=KICKOFF), KICKOFF + timedelta(minutes=5))


def test_a_goal_stamped_ahead_of_the_clock_counts_now():
    s = Snapshot("x", FIRST, 24.8, [Event("goal", 0, 5, "26")])
    st = feeds.to_state(s)
    assert st.window == 4 and st.goals == ([4], [])


def test_unknown_club_stops():
    with pytest.raises(KeyError):
        ratings.club("Real Madrid", "fotmob")
    for source in ("fotmob", "whoscored"):
        names = [c[source] for c in ratings.clubs().values()]
        assert len(names) == len(set(names)) == 20


def test_ratings_refuse_a_repeated_match():
    r = ratings.Result(2026, "2026-08-21", "Arsenal", "Coventry", 3, 0)
    with pytest.raises(ValueError):
        ratings.current([r, r], 2026, ratings.clubs())
    elo = ratings.current([], 2026, ratings.clubs())
    assert elo.ratings["Coventry"] == elo.ratings["Hull"] == elo.ratings["Ipswich"] == 1500


FIXTURE = dict(id="1", round=19, kickoff="2027-01-02T15:00:00Z", home="Arsenal", away="Ipswich", finished=False, cancelled=False, score=None, url="")


@pytest.fixture
def job(tmp_path, monkeypatch):
    monkeypatch.setattr(poller, "LIVE", tmp_path)
    monkeypatch.setattr(poller, "alert", lambda text: None)
    p = poller.Poller()
    p.fixtures, p.elo = [FIXTURE], ratings.current([], 2026, ratings.clubs())
    p.before_kickoff(FIXTURE)
    return p


def test_a_match_from_start_to_finish(job):
    d = job.doc(FIXTURE)
    assert d["status"] == PRE and sum(d["now"]) == pytest.approx(100, abs=0.2)
    job.update(FIXTURE, Snapshot("fotmob", PRE), None)
    assert d["status"] == PRE
    g = Event("goal", 0, 2, "12", "A")
    job.update(FIXTURE, Snapshot("fotmob", FIRST, 14, [g]), None)
    assert d["xt"] is False and d["minute"] == "15" and d["score"] == [1, 0] and d["now"][0] > d["start"][0]
    job.update(FIXTURE, Snapshot("fotmob", HALF, 0, [g]), None)
    n = len(d["points"])
    job.update(FIXTURE, Snapshot("fotmob", HALF, 0, [g]), None)
    assert len(d["points"]) == n and d["minute"] == "HT"
    job.update(FIXTURE, Snapshot("fotmob", SECOND, 49, [g]), None)
    assert d["minute"] == "90+5" and 95 < d["now"][0] < 100
    job.update(FIXTURE, Snapshot("fotmob", DONE, 0, [g]), None)
    assert d["now"] == [100, 0, 0] and d["status"] == DONE
    xs = [p[0] for p in d["points"]]
    assert xs == sorted(xs)
    job.update(FIXTURE, Snapshot("fotmob", FIRST, 3), None)  # a stale page cannot restart it
    assert d["status"] == DONE


def test_both_feeds_down_changes_nothing(job):
    before = dict(job.doc(FIXTURE))
    job.update(FIXTURE, None, None)
    assert job.doc(FIXTURE) == before


def test_silent_pass_feed_counts_as_missing():
    f = poller.Poller.fresh
    assert f(Snapshot("a", FIRST, 20), Snapshot("b", FIRST, 18))
    assert not f(Snapshot("a", FIRST, 20), Snapshot("b", FIRST, 10))
    assert not f(Snapshot("a", SECOND, 20), Snapshot("b", HALF, 47))
    assert not f(Snapshot("a", FIRST, 20), Snapshot("b", PRE))


def test_refusals_make_it_wait(monkeypatch):
    monkeypatch.setattr(poller, "alert", lambda text: None)
    calls = []
    def refuse():
        calls.append(1)
        raise feeds.FeedError("403")
    s = poller.Source("site")
    for _ in range(6):
        assert s.call(refuse) is None
    assert len(calls) == 3
