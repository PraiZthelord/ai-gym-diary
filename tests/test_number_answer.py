"""Check the number answers on a small made-up diary, with answers worked out by hand."""

from contextlib import closing

import pytest

from gym_diary.db import connect
from gym_diary.diary import SetEntry, add_session
from gym_diary.number_answer import answer_number
from gym_diary.number_choice import NumberChoice
from gym_diary.times import Dates

NOVEMBER = Dates("2025-11-01", "2025-11-30")
ALL = Dates(None, "2025-12-30")
NOTE_DAYS = "Days with only a note aren't counted."


@pytest.fixture
def conn():
    with closing(connect(":memory:")) as conn:
        add_session(conn, "2025-10-31", [SetEntry("squat", 200, 1)])
        add_session(conn, "2025-11-05", [SetEntry("squat", 120, 4), SetEntry("bench", 80, 5)])
        add_session(conn, "2025-11-20", [], "private note")
        add_session(
            conn, "2025-11-25", [SetEntry("squat", 122.5, 3, 8.5), SetEntry("squat", 100, 8)]
        )
        add_session(conn, "2025-12-02", [SetEntry("leg_press", 160, 12)])
        yield conn


def answer(conn, function, lift="squat", dates=NOVEMBER):
    return answer_number(conn, NumberChoice(function, lift, dates)).splitlines()


def test_best_set(conn):
    assert answer(conn, "best_set") == [
        "I understood: best set, squat, 1 to 30 November 2025",
        "Heaviest set: 122.5 kg x 3 (RPE 8.5) on 2025-11-25",
    ]


def test_last_session(conn):
    assert answer(conn, "last_session") == [
        "I understood: last session, squat, 1 to 30 November 2025",
        "Last done on 2025-11-25: 122.5 kg x 3 (RPE 8.5), 100 kg x 8",
    ]


def test_lift_history(conn):
    assert answer(conn, "lift_history", dates=ALL) == [
        "I understood: every set, squat, everything up to 30 December 2025",
        "4 sets on 3 days:",
        "    2025-10-31: 200 kg x 1",
        "    2025-11-05: 120 kg x 4",
        "    2025-11-25: 122.5 kg x 3 (RPE 8.5), 100 kg x 8",
    ]


def test_count_lift_days(conn):
    assert answer(conn, "count_lift_days") == [
        "I understood: number of days, squat, 1 to 30 November 2025",
        "2 days: 2025-11-05, 2025-11-25",
    ]


def test_count_training_days_says_that_note_days_are_left_out(conn):
    assert answer(conn, "count_training_days", lift=None) == [
        "I understood: number of training days, 1 to 30 November 2025",
        "2 days: 2025-11-05, 2025-11-25",
        NOTE_DAYS,
    ]


def test_one_day_and_one_set_are_not_plural(conn):
    assert answer(conn, "count_lift_days", "leg_press", ALL)[1] == "1 day: 2025-12-02"
    assert answer(conn, "lift_history", "leg_press", ALL)[1:] == [
        "1 set on 1 day:",
        "    2025-12-02: 160 kg x 12",
    ]


def test_a_lift_is_shown_without_underscores(conn):
    assert answer(conn, "best_set", "leg_press", ALL)[0] == (
        "I understood: best set, leg press, everything up to 30 December 2025"
    )


@pytest.mark.parametrize(
    "function", ["best_set", "last_session", "lift_history", "count_lift_days"]
)
def test_no_sets_found_is_said_with_the_lift_and_dates(conn, function):
    understood, *rest = answer(conn, function, "romanian_deadlift")
    assert understood.endswith(", romanian deadlift, 1 to 30 November 2025")
    assert rest == ["No sets saved for romanian deadlift, 1 to 30 November 2025."]


def test_no_training_days_found(conn):
    dates = Dates("2025-11-20", "2025-11-20")
    assert answer(conn, "count_training_days", None, dates) == [
        "I understood: number of training days, 20 November 2025",
        "No training days saved, 20 November 2025.",
        NOTE_DAYS,
    ]


@pytest.mark.parametrize(
    ("start", "end", "shown"),
    [
        (None, "2025-12-30", "everything up to 30 December 2025"),
        ("2025-12-30", "2025-12-30", "30 December 2025"),
        ("2025-11-01", "2025-11-30", "1 to 30 November 2025"),
        ("2025-08-01", "2025-12-30", "1 August to 30 December 2025"),
        ("2024-11-05", "2025-11-30", "5 November 2024 to 30 November 2025"),
    ],
)
def test_how_dates_are_shown(conn, start, end, shown):
    first = answer(conn, "best_set", dates=Dates(start, end))[0]
    assert first == f"I understood: best set, squat, {shown}"
