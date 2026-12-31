import pytest

from wpm.live import feeds, poller, ratings
from wpm.live.feeds import DONE, FIRST, HALF, PRE, SECOND, Event, Snapshot

def match(shown, name="STATUS_FIRST_HALF", period=1, score=(0, 0), details=()):
    state = "pre" if name == "STATUS_SCHEDULED" else "post" if name in ("STATUS_FULL_TIME", "STATUS_POSTPONED") else "in"
    return {
        "id": "1", "status": {"displayClock": shown, "period": period, "type": {"name": name, "state": state, "completed": name == "STATUS_FULL_TIME"}},
        "competitions": [{"competitors": [{"id": "7", "homeAway": "home", "score": str(score[0])}, {"id": "8", "homeAway": "away", "score": str(score[1])}], "details": list(details)}],
    }


def detail(shown, home, goal=True, own=False, who="A"):
    return dict(
        clock={"displayValue": shown}, team={"id": "7" if home else "8"}, scoringPlay=goal, redCard=not goal, ownGoal=own, penaltyKick=False,
        athletesInvolved=[{"displayName": who}] if who else [],
    )


@pytest.mark.parametrize(
    "shown,name,period,status,minutes,window",
    [
        ("0'", "STATUS_SCHEDULED", 0, PRE, 0, 0),
        ("1'", "STATUS_FIRST_HALF", 1, FIRST, 0.5, 0),
        ("13'", "STATUS_FIRST_HALF", 1, FIRST, 12.5, 2),
        ("45'+3'", "STATUS_FIRST_HALF", 1, FIRST, 47.5, 9),
        ("45'", "STATUS_HALFTIME", 1, HALF, 0, 10),
        ("46'", "STATUS_SECOND_HALF", 2, SECOND, 0.5, 10),
        ("90'+2'", "STATUS_SECOND_HALF", 2, SECOND, 46.5, 19),
        ("90'+7'", "STATUS_FULL_TIME", 2, DONE, 0, None),
        ("0'", "STATUS_POSTPONED", 0, feeds.OFF, 0, None),
    ],
)
def test_the_clock(shown, name, period, status, minutes, window):
    s = feeds.read_espn(match(shown, name, period))
    assert (s.status, s.clock) == (status, minutes)
    if window is not None:
        assert feeds.to_state(s).window == window


def test_goals_and_cards():
    ev = [detail("12'", True), detail("45'+2'", False, own=True), detail("50'", True, False), detail("51'", True, False, who=None)]
    s = feeds.read_espn(match("60'", "STATUS_SECOND_HALF", 2, (1, 1), ev))
    assert s.score == (1, 1) and s.reds == (1, 0)  # a card with no player is a coach's
    assert [e.window for e in s.events if e.kind == "goal"] == [2, 9]
    assert s.events[1].label == "45+2" and s.events[1].note == "own goal"


def test_a_red_whoscored_gives_to_the_bench_does_not_count():
    s = feeds.read_espn(match("60'", "STATUS_SECOND_HALF", 2, (0, 0), [detail("50'", True, False), detail("58'", False, False)]))
    feeds.without_bench_reds(s, Snapshot("w", SECOND, 14, [Event("bench red", 0, 10, "51")]))
    assert s.reds == (0, 1)


def test_overturned_events_just_disappear():
    before = feeds.read_espn(match("22'", score=(1, 0), details=[detail("20'", True), detail("21'", False, False)]))
    after = feeds.read_espn(match("24'"))
    assert (before.score, before.reds, after.score, after.reds) == ((1, 0), (0, 1), (0, 0), (0, 0))


def test_a_half_updated_score_is_refused():
    with pytest.raises(feeds.FeedError):
        feeds.read_espn(match("5'", score=(1, 0)))


def test_added_time_from_the_commentary():
    say = lambda t, n: {"time": {"displayValue": t}, "text": f"Fourth official has announced {n} minutes of added time."}
    assert feeds.read_added_time([say("45'", 8), say("90'+1'", 1)]) == {1: 8.0, 2: 1.0}
    assert feeds.read_added_time([say("90'", 71)]) == {1: None, 2: None}


def test_a_goal_stamped_ahead_of_the_clock_counts_now():
    s = Snapshot("x", FIRST, 24.8, [Event("goal", 0, 5, "26")])
    st = feeds.to_state(s)
    assert st.window == 4 and st.goals == ([4], [])


def test_unknown_club_stops():
    with pytest.raises(KeyError):
        ratings.club("Real Madrid", "fotmob")
    for source in ("fotmob", "espn", "whoscored"):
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


def test_whoscored_takes_over_when_the_main_feed_stops(job, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(poller.time, "time", lambda: now[0])
    d = job.doc(FIXTURE)
    job.update(FIXTURE, Snapshot("ESPN", FIRST, 10), Snapshot("WhoScored", FIRST, 10))
    assert d["feed"] == "ESPN"
    now[0] += 300  # same clock five minutes later
    job.update(FIXTURE, Snapshot("ESPN", FIRST, 10), Snapshot("WhoScored", FIRST, 13))
    assert d["feed"] == "WhoScored" and d["minute"] == "14"
    job.update(FIXTURE, Snapshot("ESPN", FIRST, 11), Snapshot("WhoScored", FIRST, 16))
    assert d["feed"] == "WhoScored"
    job.update(FIXTURE, None, Snapshot("WhoScored", HALF, 47))
    assert d["minute"] == "HT"
    job.update(FIXTURE, Snapshot("ESPN", SECOND, 1), Snapshot("WhoScored", HALF, 47))
    assert d["feed"] == "ESPN"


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
