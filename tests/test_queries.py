import pytest

from gym_diary import db, demo
from gym_diary.db import LIFTS
from gym_diary.diary import SetEntry, add_session, get_session
from gym_diary.queries import (
    best_set,
    count_lift_days,
    count_training_days,
    last_session,
    lift_history,
)
from gym_diary.question_set import read_lines, work_out
from gym_diary.trial_diary import TRIAL_PATH, load_trial_diary


@pytest.fixture
def empty():
    c = db.connect(":memory:")
    yield c
    c.close()


@pytest.fixture
def conn(empty):
    """Small diary with answers worked out by hand. Added out of date order on purpose."""
    add_session(empty, "2025-03-10", [SetEntry("squat", 110, 3), SetEntry("squat", 110, 5, 9)])
    add_session(empty, "2025-03-20", [SetEntry("squat", 110, 5), SetEntry("bench", 70, 5)])
    add_session(empty, "2025-03-01", [SetEntry("squat", 100, 8), SetEntry("bench", 75, 2)])
    add_session(empty, "2025-03-15", [], "rest day")
    return empty


@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    path = tmp_path_factory.mktemp("demo") / "fake.db"
    demo.build_demo(path)
    c = db.connect(path)
    yield c
    c.close()


def test_best_set_heaviest_then_reps_then_earliest(conn):
    best = best_set(conn, "squat")
    assert (best.date, best.weight_kg, best.reps, best.rpe) == ("2025-03-10", 110, 5, 9)


def test_best_set_is_heaviest_even_with_fewer_reps(conn):
    best = best_set(conn, "bench")
    assert (best.date, best.weight_kg, best.reps) == ("2025-03-01", 75, 2)


def test_ids_point_to_the_right_entry(conn):
    logged_sets = [best_set(conn, "squat"), *lift_history(conn, "bench")]
    for logged in [*logged_sets, *last_session(conn, "squat")]:
        session = get_session(conn, logged.session_id)
        assert session.date == logged.date
        [entry] = [e for e in session.sets if e.id == logged.set_id]
        assert (entry.lift, entry.weight_kg, entry.reps, entry.rpe) == (
            logged.lift,
            logged.weight_kg,
            logged.reps,
            logged.rpe,
        )


def test_history_is_oldest_first_and_only_that_lift(conn):
    history = lift_history(conn, "squat")
    assert [(s.date, s.weight_kg, s.reps) for s in history] == [
        ("2025-03-01", 100, 8),
        ("2025-03-10", 110, 3),
        ("2025-03-10", 110, 5),
        ("2025-03-20", 110, 5),
    ]
    assert {s.lift for s in history} == {"squat"}


@pytest.mark.parametrize(
    ("start", "end", "sets", "days"),
    [
        (None, None, 4, 3),
        ("2025-03-10", None, 3, 2),  # start day included
        (None, "2025-03-10", 3, 2),  # end day included
        ("2025-03-10", "2025-03-10", 2, 1),
        ("2025-03-11", "2025-03-19", 0, 0),  # only a notes-only day
        ("2026-01-01", None, 0, 0),
    ],
)
def test_date_ranges(conn, start, end, sets, days):
    assert len(lift_history(conn, "squat", start, end)) == sets
    assert count_training_days(conn, start, end).count == days
    assert count_lift_days(conn, "squat", start, end).count == days  # squats on every one


@pytest.mark.parametrize(
    ("lift", "similar"),
    [
        ("deadlift", ["romanian_deadlift"]),
        ("bench", ["leg_press", "incline_bench", "close_grip_bench"]),
        ("squat", ["bulgarian_split_squat"]),
    ],
)
def test_similar_lifts_are_never_mixed_up(empty, lift, similar):
    # The similar lifts are heavier, so mixing them up would change the best set.
    heavier = [SetEntry(name, 200, 5) for name in similar]
    add_session(empty, "2025-03-01", [SetEntry(lift, 100, 5), *heavier])
    add_session(empty, "2025-03-08", heavier)  # so the last day and the counts would change too
    assert best_set(empty, lift).weight_kg == 100
    assert [s.lift for s in lift_history(empty, lift)] == [lift]
    assert [(s.date, s.lift) for s in last_session(empty, lift)] == [("2025-03-01", lift)]
    assert [day.date for day in count_lift_days(empty, lift).days] == ["2025-03-01"]
    for name in similar:
        assert [s.lift for s in lift_history(empty, name)] == [name, name]
        assert [(s.date, s.lift) for s in last_session(empty, name)] == [("2025-03-08", name)]
        assert count_lift_days(empty, name).count == 2


def test_no_data_is_a_clear_answer(empty, conn):
    assert best_set(conn, "deadlift") is None
    assert lift_history(conn, "deadlift") == []
    assert last_session(conn, "deadlift") == []
    assert count_lift_days(conn, "deadlift").count == 0
    assert count_lift_days(conn, "deadlift").days == ()


def test_empty_diary(empty):
    assert best_set(empty, "squat") is None
    assert lift_history(empty, "squat") == []
    assert last_session(empty, "squat") == []
    assert count_lift_days(empty, "squat").count == 0
    assert count_training_days(empty).count == 0


FOR_ONE_LIFT = [best_set, lift_history, last_session, count_lift_days]


@pytest.mark.parametrize("function", FOR_ONE_LIFT)
@pytest.mark.parametrize("lift", ["benhc", "Squat", "", None])
def test_unknown_lift_is_an_error(conn, function, lift):
    with pytest.raises(ValueError, match="unknown lift"):
        function(conn, lift)


@pytest.fixture(params=[*FOR_ONE_LIFT, count_training_days])
def with_dates(request, conn):
    """Each function that takes dates, ready to be called with only the dates."""

    def call(**dates):
        lift = [] if request.param is count_training_days else ["squat"]
        return request.param(conn, *lift, **dates)

    return call


@pytest.mark.parametrize("bad", ["01/03/2025", "2025-02-30", "20250301", ""])
def test_bad_date_is_an_error(with_dates, bad):
    for dates in ({"start": bad}, {"end": bad}):
        with pytest.raises(ValueError, match="YYYY-MM-DD"):
            with_dates(**dates)


def test_start_after_end_is_an_error(with_dates):
    with pytest.raises(ValueError, match="after"):
        with_dates(start="2025-03-20", end="2025-03-01")


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        ("2025-03-11", None, ("2025-03-20", 110, 5)),
        (None, "2025-03-09", ("2025-03-01", 100, 8)),  # the 110s on the next day don't count
        ("2025-03-20", "2025-03-20", ("2025-03-20", 110, 5)),  # both days included
        ("2025-03-01", "2025-03-10", ("2025-03-10", 110, 5)),
    ],
)
def test_best_set_between_dates(conn, start, end, expected):
    best = best_set(conn, "squat", start, end)
    assert (best.date, best.weight_kg, best.reps) == expected


def test_best_set_without_a_set_between_the_dates(conn):
    assert best_set(conn, "squat", "2025-03-11", "2025-03-19") is None


def test_last_session_has_every_set_of_that_lift_on_the_latest_day(conn):
    # The last day added is not the latest one, and the latest one also has bench.
    assert [(s.date, s.lift, s.weight_kg, s.reps) for s in last_session(conn, "squat")] == [
        ("2025-03-20", "squat", 110, 5)
    ]
    add_session(conn, "2025-03-25", [SetEntry("bench", 60, 5)])
    add_session(conn, "2025-03-26", [], "rest day, thought about squats")
    assert {s.date for s in last_session(conn, "squat")} == {"2025-03-20"}


def test_last_session_before_an_end_date(conn):
    earlier = last_session(conn, "squat", end="2025-03-19")
    assert [(s.date, s.weight_kg, s.reps) for s in earlier] == [
        ("2025-03-10", 110, 3),
        ("2025-03-10", 110, 5),
    ]
    assert last_session(conn, "squat", start="2025-03-21") == []


def test_counts_return_the_days_they_counted_oldest_first(conn):
    training, squats = count_training_days(conn), count_lift_days(conn, "squat")
    bench = count_lift_days(conn, "bench")
    # 2025-03-10 has two squat sets and counts once. 2025-03-15 has only a note.
    assert [day.date for day in training.days] == ["2025-03-01", "2025-03-10", "2025-03-20"]
    assert [day.date for day in squats.days] == ["2025-03-01", "2025-03-10", "2025-03-20"]
    assert [day.date for day in bench.days] == ["2025-03-01", "2025-03-20"]
    for counted in (training, squats, bench):
        assert counted.count == len(counted.days)
        for day in counted.days:
            assert get_session(conn, day.session_id).date == day.date


@pytest.mark.parametrize(
    ("lift", "expected"),
    [
        ("squat", ("2025-04-04", 142.5, 3)),
        ("bench", ("2025-04-04", 92.5, 3)),
        ("deadlift", ("2025-04-02", 170, 3)),
    ],
)
def test_best_sets_in_fake_diary(fake, lift, expected):
    best = best_set(fake, lift)
    assert (best.date, best.weight_kg, best.reps) == expected


def test_training_days_in_fake_diary(fake):
    assert count_training_days(fake).count == 37
    # March 2025 has 13 Mondays, Wednesdays and Fridays, and the 14th was missed.
    assert count_training_days(fake, "2025-03-01", "2025-03-31").count == 12


def test_equal_sets_on_one_day_follow_set_number(empty):
    sid = add_session(empty, "2025-03-01", [])
    # Saved in reverse, so the order can't come from the ids.
    for number in (3, 2, 1):
        empty.execute(
            "INSERT INTO sets (session_id, set_number, lift, weight_kg, reps, rpe)"
            " VALUES (?, ?, 'squat', 140, 3, ?)",
            (sid, number, 6 + number),
        )
    assert best_set(empty, "squat").rpe == 7  # set 1
    assert [s.rpe for s in lift_history(empty, "squat")] == [7, 8, 9]
    assert [s.rpe for s in last_session(empty, "squat")] == [7, 8, 9]


@pytest.fixture(scope="module")
def trial():
    conn = load_trial_diary()
    yield conn, read_lines(TRIAL_PATH)
    conn.close()


RANGES = [
    (None, None),
    ("2025-09-01", None),
    (None, "2025-08-15"),
    ("2025-10-01", "2025-10-31"),
    ("2025-11-25", "2025-11-25"),
    ("2024-01-01", "2024-12-31"),  # before the diary starts
]


@pytest.mark.parametrize(("start", "end"), RANGES)
@pytest.mark.parametrize("lift", LIFTS)
def test_every_function_agrees_with_separate_code(trial, lift, start, end):
    """question_set works the same answers out in plain Python, without SQL.

    The lifts and dates are listed here. They don't come from the test questions.
    """
    conn, days = trial

    def separate(function, lift=lift):
        question = {"id": "x", "function": function, "lift": lift, "start": start, "end": end}
        try:
            return work_out(question, days)
        except ValueError as error:
            assert "nothing in the diary" in str(error)
            return None

    def rows(result):
        return [
            (row["date"], row["weight_kg"], row["reps"])
            for row in (result["answer"] if result else [])
            for _ in range(row["set_count"])
        ]

    def logged(sets):
        return [(s.date, s.weight_kg, s.reps) for s in sets]

    dates = (start, end)
    assert logged(lift_history(conn, lift, *dates)) == rows(separate("lift_history"))
    assert logged(last_session(conn, lift, *dates)) == rows(separate("last_session"))

    best, expected = best_set(conn, lift, *dates), separate("best_set")
    if expected is None:
        assert best is None
    else:
        assert {"weight_kg": best.weight_kg, "reps": best.reps} == expected["answer"]
        assert [best.date] == expected["right_dates"]

    for counted, expected in (
        (count_lift_days(conn, lift, *dates), separate("count_lift_days")),
        (count_training_days(conn, *dates), separate("count_training_days", lift=None)),
    ):
        assert counted.count == (expected["answer"] if expected else 0)
        assert [d.date for d in counted.days] == (expected["right_dates"] if expected else [])
