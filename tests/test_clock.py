import pytest

from wpm.features.clock import (
    EXPECTED_ADDED_BY_SEASON,
    OVERRUN,
    SERVING_SEASON,
    announced_missing,
    event_window,
    expected_added,
    exposure_minutes,
    shot_window,
    time_remaining,
    window_period,
    window_start_minute,
)

SEASON = 2026


def test_event_window_first_half_stoppage_is_nine():
    # 45+2 is first-half stoppage, not the 45-50 second-half window.
    assert event_window(1, 45, 2) == 9


def test_event_window_regular_boundaries():
    assert event_window(1, 1, 0) == 0
    assert event_window(1, 5, 0) == 0
    assert event_window(1, 6, 0) == 1
    assert event_window(1, 45, 0) == 8
    assert event_window(2, 46, 0) == 10
    assert event_window(2, 50, 0) == 10
    assert event_window(2, 51, 0) == 11
    assert event_window(2, 90, 0) == 18


def test_event_window_second_half_stoppage():
    assert event_window(2, 90, 3) == 19
    assert event_window(2, 91, 0) == 19
    assert event_window(2, 95, 0) == 19


def test_shot_window_uses_period_field():
    assert shot_window("FirstHalf", 45, 2) == 9
    assert shot_window("FirstHalf", 44, 0) == 8
    assert shot_window("SecondHalf", 46, 0) == 10
    assert shot_window("SecondHalf", 90, 4) == 19


def test_grid_metadata():
    assert [window_period(i) for i in range(9)] == [1] * 9
    assert window_period(9) == 1
    assert window_period(10) == 2
    assert window_start_minute(0) == 0
    assert window_start_minute(8) == 40
    assert window_start_minute(9) == 45
    assert window_start_minute(10) == 45
    assert window_start_minute(18) == 85
    assert window_start_minute(19) == 90


def test_expected_added_is_season_aware():
    # 2024 uses the 2023 median (3 and 5), 2026 uses 2025 (2 and 5).
    assert expected_added(1, 2024) == 3.0
    assert expected_added(2, 2024) == 5.0
    assert expected_added(1, 2026) == 2.0
    assert expected_added(2, 2026) == 5.0
    assert expected_added(1, SERVING_SEASON) == 2.0
    # Every later season must be in the table.
    for season in (2020, 2021, 2022, 2023, 2025):
        assert season in EXPECTED_ADDED_BY_SEASON
        assert expected_added(1, season) > 0


def test_season_is_required():
    # No silent default for anything that depends on the season.
    with pytest.raises(TypeError):
        expected_added(1)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        time_remaining(0)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        exposure_minutes(0)  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        expected_added(1, 2019)


def test_time_remaining_is_monotone_over_the_grid():
    announced = {1: 3.0, 2: 5.0}
    values = []
    for index in range(20):
        current = announced[window_period(index)] if index in (9, 19) else None
        values.append(time_remaining(index, current, season=SEASON))
    assert all(a >= b for a, b in zip(values, values[1:]))
    expected_1 = expected_added(1, SEASON) + OVERRUN[1]
    expected_2 = expected_added(2, SEASON) + OVERRUN[2]
    assert values[0] == 45 + expected_1 + 45 + expected_2
    assert values[9] == 3.0 + OVERRUN[1] + 45 + expected_2
    assert values[10] == 45 + expected_2
    assert values[18] == 5 + expected_2
    assert values[19] == 5.0 + OVERRUN[2]


def test_per_season_expected_value_is_used_before_announcement():
    # A large announcement must not leak backwards into the 40-45 window, and
    # the expected stoppage there depends on the season.
    for season in (2022, 2024, 2026):
        expected_1 = expected_added(1, season) + OVERRUN[1]
        expected_2 = expected_added(2, season) + OVERRUN[2]
        assert time_remaining(8, 9.0, season=season) == 5 + expected_1 + 45 + expected_2
        assert time_remaining(10, 9.0, season=season) == 45 + expected_2
        assert time_remaining(18, 9.0, season=season) == 5 + expected_2
    # A season with a bigger expectation must produce more remaining time.
    assert time_remaining(8, None, season=2024) > time_remaining(8, None, season=2026)


def test_announced_value_is_used_from_the_stoppage_window():
    # At the stoppage window start the announcement is known and used, plus
    # the overrun (play continues past it).
    assert time_remaining(9, 9.0, season=SEASON) == 9.0 + OVERRUN[1] + 45 + expected_added(2, SEASON) + OVERRUN[2]
    assert time_remaining(19, 9.0, season=SEASON) == 9.0 + OVERRUN[2]


def test_overrun_is_applied():
    assert OVERRUN[1] == pytest.approx(0.54)
    assert OVERRUN[2] == pytest.approx(0.78)
    assert exposure_minutes(9, {1: 3.0, 2: 4.0}, season=SEASON) == 3.0 + OVERRUN[1]
    assert exposure_minutes(19, {1: 3.0, 2: 6.0}, season=SEASON) == 6.0 + OVERRUN[2]


def test_exposure_and_missing_flag():
    assert exposure_minutes(0, season=SEASON) == 5
    assert exposure_minutes(18, season=SEASON) == 5
    # Missing announcement: the absence is known at the stoppage window, so the
    # half is imputed as announced 0 and only the overrun remains.
    assert exposure_minutes(9, {1: None, 2: 4.0}, season=SEASON) == OVERRUN[1]
    assert exposure_minutes(19, {1: 3.0, 2: None}, season=SEASON) == OVERRUN[2]
    assert announced_missing(9, {1: None, 2: 4.0}) == 1
    assert announced_missing(9, {1: 3.0, 2: 4.0}) == 0
    assert announced_missing(10, {1: None, 2: None}) == 0
    # NaN announcements are treated as missing.
    assert announced_missing(19, {1: None, 2: float("nan")}) == 1
    # time_remaining at a missing stoppage window is the overrun only.
    assert time_remaining(19, None, season=SEASON) == OVERRUN[2]
