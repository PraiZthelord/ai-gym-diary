import pytest

from gym_diary import db, demo
from gym_diary.diary import SetEntry, add_session, get_session
from gym_diary.queries import best_set, count_training_days, lift_history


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
    for logged in [best_set(conn, "squat"), *lift_history(conn, "bench")]:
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
    assert count_training_days(conn, start, end) == days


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
    entries = [SetEntry(lift, 100, 5), *(SetEntry(name, 200, 5) for name in similar)]
    add_session(empty, "2025-03-01", entries)
    assert best_set(empty, lift).weight_kg == 100
    assert [s.lift for s in lift_history(empty, lift)] == [lift]
    for name in similar:
        assert [s.lift for s in lift_history(empty, name)] == [name]


def test_no_data_is_a_clear_answer(empty, conn):
    assert best_set(conn, "deadlift") is None
    assert lift_history(conn, "deadlift") == []


def test_empty_diary(empty):
    assert best_set(empty, "squat") is None
    assert lift_history(empty, "squat") == []
    assert count_training_days(empty) == 0


@pytest.mark.parametrize("lift", ["benhc", "Squat", ""])
def test_unknown_lift_is_an_error(conn, lift):
    with pytest.raises(ValueError, match="unknown lift"):
        best_set(conn, lift)
    with pytest.raises(ValueError, match="unknown lift"):
        lift_history(conn, lift)


@pytest.mark.parametrize("bad", ["01/03/2025", "2025-02-30", "20250301", ""])
def test_bad_date_is_an_error(conn, bad):
    for kwargs in ({"start": bad}, {"end": bad}):
        with pytest.raises(ValueError, match="YYYY-MM-DD"):
            lift_history(conn, "squat", **kwargs)
        with pytest.raises(ValueError, match="YYYY-MM-DD"):
            count_training_days(conn, **kwargs)


def test_start_after_end_is_an_error(conn):
    with pytest.raises(ValueError, match="after"):
        lift_history(conn, "squat", "2025-03-20", "2025-03-01")
    with pytest.raises(ValueError, match="after"):
        count_training_days(conn, "2025-03-20", "2025-03-01")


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
    assert count_training_days(fake) == 37
    # March 2025 has 13 Mondays, Wednesdays and Fridays, and the 14th was missed.
    assert count_training_days(fake, "2025-03-01", "2025-03-31") == 12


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
