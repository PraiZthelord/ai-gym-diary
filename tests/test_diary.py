import pytest

from gym_diary import db
from gym_diary.diary import SetEntry, add_session, add_to_day, get_session, list_sessions

SQUAT = SetEntry("squat", 140, 5, 8.5)
BENCH = SetEntry("bench", 92.5, 3)
DEADLIFT = SetEntry("deadlift", 180, 1, 10)


@pytest.fixture
def conn():
    c = db.connect(":memory:")
    yield c
    c.close()


def values(session):
    return [(s.set_number, s.lift, s.weight_kg, s.reps, s.rpe) for s in session.sets]


def count(conn, table):
    return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def test_session_reads_back_the_same(conn):
    sid = add_session(conn, "2025-01-06", [SQUAT, BENCH, DEADLIFT], "felt strong")
    session = get_session(conn, sid)
    assert (session.id, session.date, session.notes) == (sid, "2025-01-06", "felt strong")
    assert values(session) == [
        (1, "squat", 140, 5, 8.5),
        (2, "bench", 92.5, 3, None),
        (3, "deadlift", 180, 1, 10),
    ]


def test_every_set_has_its_own_id(conn):
    add_session(conn, "2025-01-06", [SQUAT, BENCH])
    add_session(conn, "2025-01-08", [SQUAT])
    ids = [s.id for session in list_sessions(conn) for s in session.sets]
    assert None not in ids
    assert len(set(ids)) == 3


def test_empty_diary(conn):
    assert list_sessions(conn) == []
    assert get_session(conn, 1) is None


def test_notes_only_session_allowed(conn):
    sid = add_session(conn, "2025-01-07", [], "rest day, slept badly")
    session = get_session(conn, sid)
    assert session.sets == []
    assert session.notes == "rest day, slept badly"
    assert list_sessions(conn) == [session]


def test_list_is_in_date_order_with_the_right_sets(conn):
    add_session(conn, "2025-02-01", [DEADLIFT])
    add_session(conn, "2025-01-06", [SQUAT, BENCH])
    add_session(conn, "2025-01-20", [], "rest")
    sessions = list_sessions(conn)
    assert [s.date for s in sessions] == ["2025-01-06", "2025-01-20", "2025-02-01"]
    assert [[e.lift for e in s.sets] for s in sessions] == [["squat", "bench"], [], ["deadlift"]]


def test_get_and_list_agree(conn):
    sid = add_session(conn, "2025-01-06", [SQUAT, BENCH], "x")
    add_session(conn, "2025-01-08", [DEADLIFT])
    assert get_session(conn, sid) == list_sessions(conn)[0]


def test_bad_set_saves_nothing(conn):
    with pytest.raises(ValueError, match="set 3 is invalid"):
        add_session(conn, "2025-01-06", [SQUAT, BENCH, SetEntry("squat", -5, 5)])
    assert count(conn, "sessions") == 0
    assert count(conn, "sets") == 0
    # The date is still free, so the corrected session can be saved.
    add_session(conn, "2025-01-06", [SQUAT])


def test_untracked_lift_gives_clear_error_and_saves_nothing(conn):
    with pytest.raises(ValueError, match="set 2 is invalid: unknown lift"):
        add_session(conn, "2025-01-06", [SQUAT, SetEntry("not_a_lift", 50, 10)])
    assert count(conn, "sessions") == 0


def test_duplicate_date_keeps_first_session(conn):
    sid = add_session(conn, "2025-01-06", [SQUAT], "first")
    before = get_session(conn, sid)
    with pytest.raises(ValueError, match="already exists for 2025-01-06"):
        add_session(conn, "2025-01-06", [BENCH], "second")
    assert list_sessions(conn) == [before]


@pytest.mark.parametrize("bad", ["06/01/2025", "2025-02-30", ""])
def test_bad_date_gives_clear_error(conn, bad):
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        add_session(conn, bad, [SQUAT])


def test_missing_notes_value_rejected(conn):
    with pytest.raises(ValueError, match="notes"):
        add_session(conn, "2025-01-06", [SQUAT], None)


def test_data_survives_reopening(tmp_path):
    path = tmp_path / "d.db"
    first = db.connect(path)
    sid = add_session(first, "2025-01-06", [SQUAT], "saved")
    saved = get_session(first, sid)
    first.close()

    second = db.connect(path)
    assert list_sessions(second) == [saved]
    second.close()


def test_sql_in_notes_is_plain_text(conn):
    text = "it's heavy\"; DROP TABLE sets; --"
    sid = add_session(conn, "2025-01-06", [SQUAT], text)
    assert get_session(conn, sid).notes == text
    assert count(conn, "sets") == 1


def test_add_to_a_new_day_creates_its_session(conn):
    add_session(conn, "2025-01-06", [SQUAT], "other day")
    other_day = list_sessions(conn)[0]
    sid = add_to_day(conn, "2025-01-08", [BENCH, DEADLIFT], "felt strong")
    session = get_session(conn, sid)
    assert (session.date, session.notes) == ("2025-01-08", "felt strong")
    assert values(session) == [(1, "bench", 92.5, 3, None), (2, "deadlift", 180, 1, 10)]
    assert list_sessions(conn) == [other_day, session]


def test_add_to_a_day_keeps_what_was_there(conn):
    sid = add_session(conn, "2025-01-06", [SQUAT, BENCH], "morning")
    before = get_session(conn, sid)
    assert add_to_day(conn, "2025-01-06", [DEADLIFT, SQUAT], "evening") == sid
    after = get_session(conn, sid)
    assert after.sets[:2] == before.sets
    assert values(after)[2:] == [(3, "deadlift", 180, 1, 10), (4, "squat", 140, 5, 8.5)]
    assert after.notes == "morning\nevening"
    assert count(conn, "sessions") == 1


@pytest.mark.parametrize(
    ("old", "new", "joined"),
    [
        ("", "new", "new"),
        ("old", "", "old"),
        ("", "", ""),
        (" old\n", "  two\nlines ü ", " old\n\n  two\nlines ü "),
    ],
)
def test_added_notes_keep_their_exact_text(conn, old, new, joined):
    sid = add_session(conn, "2025-01-06", [SQUAT], old)
    add_to_day(conn, "2025-01-06", [], new)
    assert get_session(conn, sid).notes == joined
    assert count(conn, "sets") == 1


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        (SetEntry("squat", 0, 5), "set 2 is invalid"),
        (SetEntry("not_a_lift", 50, 10), "set 2 is invalid: unknown lift"),
    ],
)
def test_failed_add_leaves_the_day_as_it_was(conn, bad, message):
    add_session(conn, "2025-01-06", [SQUAT, BENCH], "first")
    before = list_sessions(conn)
    with pytest.raises(ValueError, match=message):
        add_to_day(conn, "2025-01-06", [DEADLIFT, bad], "second")
    assert list_sessions(conn) == before


def test_failed_add_to_a_new_day_saves_nothing(conn):
    with pytest.raises(ValueError, match="set 1 is invalid"):
        add_to_day(conn, "2025-01-06", [SetEntry("squat", 0, 5)], "note")
    assert list_sessions(conn) == []


def test_add_to_day_rejects_missing_notes(conn):
    add_session(conn, "2025-01-06", [SQUAT], "first")
    before = list_sessions(conn)
    with pytest.raises(ValueError, match="notes"):
        add_to_day(conn, "2025-01-06", [BENCH], None)
    assert list_sessions(conn) == before


def test_add_to_day_rejects_a_bad_date(conn):
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        add_to_day(conn, "2025-02-30", [SQUAT])
    assert list_sessions(conn) == []
