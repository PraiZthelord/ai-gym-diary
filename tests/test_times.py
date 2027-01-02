from datetime import date

import pytest

from gym_diary.times import Dates, find_dates

TUESDAY = date(2025, 12, 30)


@pytest.mark.parametrize("words", [None, "", "  "])
def test_no_time_words_means_everything_up_to_today(words):
    assert find_dates(words, TUESDAY) == Dates(None, "2025-12-30")


@pytest.mark.parametrize(
    ("words", "start", "end"),
    [
        ("today", "2025-12-30", "2025-12-30"),
        ("yesterday", "2025-12-29", "2025-12-29"),
        ("this week", "2025-12-29", "2025-12-30"),
        ("this month", "2025-12-01", "2025-12-30"),
        ("this year", "2025-01-01", "2025-12-30"),
        ("last week", "2025-12-22", "2025-12-28"),
        ("last month", "2025-11-01", "2025-11-30"),
        ("last year", "2024-01-01", "2024-12-31"),
        ("in the last 30 days", "2025-12-01", "2025-12-30"),
        ("in the last 2 weeks", "2025-12-17", "2025-12-30"),
        ("in the last 1 day", "2025-12-30", "2025-12-30"),
        ("in the last 1 week", "2025-12-24", "2025-12-30"),
        ("in August", "2025-08-01", "2025-08-31"),
        ("in August 2024", "2024-08-01", "2024-08-31"),
        ("in 2024", "2024-01-01", "2024-12-31"),
        ("since August", "2025-08-01", "2025-12-30"),
        ("since August 2024", "2024-08-01", "2025-12-30"),
    ],
)
def test_each_kind_of_time(words, start, end):
    assert find_dates(words, TUESDAY) == Dates(start, end)


@pytest.mark.parametrize(
    ("today", "words", "start", "end"),
    [
        # Weeks start on Monday, so on a Monday this week is one day long.
        (date(2025, 12, 29), "this week", "2025-12-29", "2025-12-29"),
        (date(2025, 12, 29), "last week", "2025-12-22", "2025-12-28"),
        (date(2025, 12, 28), "this week", "2025-12-22", "2025-12-28"),
        (date(2025, 12, 28), "last week", "2025-12-15", "2025-12-21"),
        # Over New Year.
        (date(2026, 1, 1), "yesterday", "2025-12-31", "2025-12-31"),
        (date(2026, 1, 1), "this week", "2025-12-29", "2026-01-01"),
        (date(2026, 1, 1), "last month", "2025-12-01", "2025-12-31"),
        (date(2026, 1, 1), "this year", "2026-01-01", "2026-01-01"),
        (date(2026, 1, 1), "in the last 2 days", "2025-12-31", "2026-01-01"),
        # February, with and without a leap day, and from a longer month.
        (date(2024, 3, 31), "last month", "2024-02-01", "2024-02-29"),
        (date(2025, 3, 31), "last month", "2025-02-01", "2025-02-28"),
        (date(2024, 2, 29), "last year", "2023-01-01", "2023-12-31"),
    ],
)
def test_edges_of_weeks_months_and_years(today, words, start, end):
    assert find_dates(words, today) == Dates(start, end)


@pytest.mark.parametrize(
    ("today", "words", "start", "end"),
    [
        # Without a year, it's the latest August that has started.
        (date(2025, 7, 31), "in August", "2024-08-01", "2024-08-31"),
        (date(2025, 8, 1), "in August", "2025-08-01", "2025-08-01"),
        (date(2025, 8, 15), "in August", "2025-08-01", "2025-08-15"),
        (date(2025, 7, 31), "since August", "2024-08-01", "2025-07-31"),
        # The current month or year stops at today.
        (date(2025, 8, 15), "in August 2025", "2025-08-01", "2025-08-15"),
        (date(2025, 8, 15), "in 2025", "2025-01-01", "2025-08-15"),
        (date(2025, 8, 15), "since August 2025", "2025-08-01", "2025-08-15"),
    ],
)
def test_months_and_years_never_go_past_today(today, words, start, end):
    assert find_dates(words, today) == Dates(start, end)


@pytest.mark.parametrize("words", ["in January 2026", "since January 2026", "in 2026"])
def test_a_time_that_has_not_started_is_unclear(words):
    assert find_dates(words, TUESDAY) is None


def test_every_month_is_known():
    months = "January February March April May June July August September October November December"
    last_days = [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]  # 2024 is a leap year
    for number, (month, last) in enumerate(zip(months.split(), last_days, strict=True), start=1):
        expected = Dates(f"2024-{number:02}-01", f"2024-{number:02}-{last}")
        assert find_dates(f"in {month} 2024", TUESDAY) == expected


@pytest.mark.parametrize(
    ("short", "full"),
    [
        ("last 30 days", "in the last 30 days"),
        ("the last 30 days", "in the last 30 days"),
        ("in last 30 days", "in the last 30 days"),
        ("August", "in August"),
        ("August 2024", "in August 2024"),
        ("2024", "in 2024"),
        ("LAST  Month", "last month"),
        (" last month? ", "last month"),
        ("last month.", "last month"),
        ("last month,", "last month"),
        ("last month!", "last month"),
    ],
)
def test_small_differences_in_writing_do_not_matter(short, full):
    assert find_dates(full, TUESDAY) is not None
    assert find_dates(short, TUESDAY) == find_dates(full, TUESDAY)


def test_years_from_1900_to_2099_are_known():
    today = date(2100, 1, 1)
    assert find_dates("in 1900", today) == Dates("1900-01-01", "1900-12-31")
    assert find_dates("in 2099", today) == Dates("2099-01-01", "2099-12-31")
    assert find_dates("in 1899", today) is None
    assert find_dates("in 2100", today) is None


@pytest.mark.parametrize(
    ("words", "start"),
    [("in the last 3650 days", "2016-01-03"), ("in the last 521 weeks", "2016-01-06")],
)
def test_the_longest_number_of_days(words, start):
    assert find_dates(words, TUESDAY) == Dates(start, "2025-12-30")


@pytest.mark.parametrize(
    "words",
    [
        "in the last 0 days",
        "in the last 3651 days",
        "in the last 522 weeks",
        "in the last 99999999999 days",
        "in the last -3 days",
        "in the last 2.5 weeks",
        "in the last 3 months",
        # Could be the past 30 days or the whole month before this one.
        "in the last month",
        "the last week",
        "in the last year",
        "recently",
        "last summer",
        "last Monday",
        "on 5 August",
        "before August",
        "since 2024",
        "since last month",
        "August 24",
        "last month and this month",
        "not last month",
        "?",
    ],
)
def test_anything_else_is_unclear(words):
    assert find_dates(words, TUESDAY) is None
