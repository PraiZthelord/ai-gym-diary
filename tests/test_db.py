import sqlite3

import pytest

from gym_diary import db


@pytest.fixture
def conn():
    c = db.connect(":memory:")
    yield c
    c.close()


def add_session(conn, date="2025-01-06"):
    return conn.execute("INSERT INTO sessions (session_date) VALUES (?)", (date,)).lastrowid


def add_set(conn, sid, n=1, lift="squat", kg=100.0, reps=5, rpe=None):
    return conn.execute(
        "INSERT INTO sets (session_id, set_number, lift, weight_kg, reps, rpe)"
        " VALUES (?, ?, ?, ?, ?, ?)",
        (sid, n, lift, kg, reps, rpe),
    )


def test_tables_created(conn):
    names = {r["name"] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"sessions", "sets"} <= names


def test_connect_is_repeatable(tmp_path):
    p = tmp_path / "d.db"
    db.connect(p).close()
    db.connect(p).close()  # second call must not fail


def test_connect_creates_parent_folder(tmp_path):
    p = tmp_path / "nested" / "d.db"
    db.connect(p).close()
    assert p.exists()


def test_default_path_is_in_private_folder():
    assert db.DEFAULT_DB_PATH.parts[-3:] == ("data", "private", "diary.db")


def test_valid_rows_accepted_with_and_without_rpe(conn):
    sid = add_session(conn)
    add_set(conn, sid, 1, rpe=None)
    add_set(conn, sid, 2, rpe=8.5)
    assert conn.execute("SELECT COUNT(*) FROM sets").fetchone()[0] == 2


def test_second_session_same_day_rejected(conn):
    add_session(conn, "2025-01-06")
    with pytest.raises(sqlite3.IntegrityError):
        add_session(conn, "2025-01-06")


@pytest.mark.parametrize(
    "bad", ["06/01/2025", "2025-13-01", "2025-02-30", "yesterday", "", "2025-01-06 10:00"]
)
def test_bad_dates_rejected(conn, bad):
    with pytest.raises(sqlite3.IntegrityError):
        add_session(conn, bad)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lift": "curl"},
        {"lift": "Squat"},
        {"lift": None},
        {"kg": 0},
        {"kg": -20},
        {"reps": 0},
        {"reps": -1},
        {"rpe": 0.5},
        {"rpe": 11},
        {"rpe": 8.3},
        {"n": 0},
        {"kg": "abc"},
        {"kg": 1e999},
        {"kg": 1e6},
        {"reps": "x"},
        {"reps": 2.5},
        {"n": 1.5},
    ],
)
def test_invalid_sets_rejected(conn, kwargs):
    sid = add_session(conn)
    with pytest.raises(sqlite3.IntegrityError):
        add_set(conn, sid, **kwargs)


@pytest.mark.parametrize("part", db.LIFTS_BY_BODY_PART)
def test_every_body_part_has_three_lifts_that_can_be_saved(conn, part):
    lifts = db.LIFTS_BY_BODY_PART[part]
    assert len(set(lifts)) >= 3
    sid = add_session(conn)
    for number, lift in enumerate(lifts, start=1):
        add_set(conn, sid, number, lift=lift)


def test_no_lift_is_listed_twice():
    assert len(set(db.LIFTS)) == len(db.LIFTS)


def test_new_lift_in_the_list_works_in_an_existing_diary(tmp_path, monkeypatch):
    path = tmp_path / "d.db"
    old = db.connect(path)
    add_set(old, add_session(old))
    old.commit()
    old.close()
    monkeypatch.setattr(db, "LIFTS", (*db.LIFTS, "made_up_lift"))
    new = db.connect(path)
    add_set(new, 1, 2, lift="made_up_lift")
    assert [r["lift"] for r in new.execute("SELECT lift FROM sets ORDER BY set_number")] == [
        "squat",
        "made_up_lift",
    ]
    new.close()


def test_boundary_rpe_values_accepted(conn):
    sid = add_session(conn)
    add_set(conn, sid, 1, rpe=1)
    add_set(conn, sid, 2, rpe=10)


def test_set_needs_existing_session(conn):
    with pytest.raises(sqlite3.IntegrityError):
        add_set(conn, 999)


def test_duplicate_set_number_rejected(conn):
    sid = add_session(conn)
    add_set(conn, sid, 1)
    with pytest.raises(sqlite3.IntegrityError):
        add_set(conn, sid, 1)


def test_deleting_session_deletes_its_sets(conn):
    sid = add_session(conn)
    add_set(conn, sid, 1)
    conn.execute("DELETE FROM sessions WHERE id = ?", (sid,))
    assert conn.execute("SELECT COUNT(*) FROM sets").fetchone()[0] == 0


def test_notes_default_to_empty_string(conn):
    sid = add_session(conn)
    assert conn.execute("SELECT notes FROM sessions WHERE id = ?", (sid,)).fetchone()[0] == ""


def test_integer_weight_accepted(conn):
    sid = add_session(conn)
    add_set(conn, sid, 1, kg=100)


def test_numeric_strings_are_stored_as_numbers(conn):
    # SQLite converts "100" to a number on insert, so what is stored is valid.
    sid = add_session(conn)
    add_set(conn, sid, "1", kg="100", reps="5", rpe="8")
    row = conn.execute(
        "SELECT typeof(weight_kg) w, typeof(reps) r, typeof(rpe) p FROM sets"
    ).fetchone()
    assert (row["w"], row["r"], row["p"]) == ("real", "integer", "real")
