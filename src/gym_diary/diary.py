"""Save training sessions and read them back."""

import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass

from gym_diary.db import LIFTS


@dataclass(frozen=True)
class SetEntry:
    lift: str
    weight_kg: float
    reps: int
    rpe: float | None = None
    # Filled in when the set is read back from the database.
    id: int | None = None
    set_number: int | None = None


@dataclass(frozen=True)
class Session:
    id: int
    date: str
    notes: str
    sets: list[SetEntry]


def add_session(
    conn: sqlite3.Connection, date: str, sets: Sequence[SetEntry], notes: str = ""
) -> int:
    """Save one session with its sets and return the session id.

    The date is YYYY-MM-DD. Sets are numbered 1, 2, 3 in the order given; any id or
    set_number already on them is ignored. If anything is invalid, nothing is saved
    and ValueError is raised.
    """
    with conn:  # commits on success, rolls back on any error
        session_id = _insert_session(conn, date, notes)
        _insert_sets(conn, session_id, sets)
    return session_id


def add_to_day(
    conn: sqlite3.Connection, date: str, sets: Sequence[SetEntry], notes: str = ""
) -> int:
    """Save sets and a note on a day, keeping anything already there. Return the session id.

    If the day has a session, new sets are numbered after its last set and the note goes on
    a new line below its note. If anything is invalid, nothing changes and ValueError is raised.
    """
    with conn:  # commits on success, rolls back on any error
        row = conn.execute("SELECT id FROM sessions WHERE session_date = ?", (date,)).fetchone()
        if row is None:
            session_id = _insert_session(conn, date, notes)
        else:
            session_id = row["id"]
            _append_note(conn, session_id, notes)
        _insert_sets(conn, session_id, sets)
    return session_id


def _insert_session(conn: sqlite3.Connection, date: str, notes: str) -> int:
    try:
        return conn.execute(
            "INSERT INTO sessions (session_date, notes) VALUES (?, ?)", (date, notes)
        ).lastrowid
    except sqlite3.IntegrityError as exc:
        if exc.sqlite_errorname == "SQLITE_CONSTRAINT_UNIQUE":
            raise ValueError(f"a session already exists for {date}") from exc
        if exc.sqlite_errorname == "SQLITE_CONSTRAINT_CHECK":
            raise ValueError("date must be a real date written as YYYY-MM-DD") from exc
        raise ValueError(f"session is invalid: {exc}") from exc


def _append_note(conn: sqlite3.Connection, session_id: int, notes: str) -> None:
    """Put a note below the session's own, with a line break only if both have text."""
    try:
        conn.execute(
            "UPDATE sessions SET notes = notes"
            " || CASE WHEN notes = '' OR :new = '' THEN '' ELSE char(10) END || :new"
            " WHERE id = :id",
            {"new": notes, "id": session_id},
        )
    except sqlite3.IntegrityError as exc:
        raise ValueError(f"session is invalid: {exc}") from exc


def _insert_sets(conn: sqlite3.Connection, session_id: int, sets: Sequence[SetEntry]) -> None:
    """Add sets after the session's last set. Errors count from the first set given."""
    last = conn.execute(
        "SELECT COALESCE(MAX(set_number), 0) FROM sets WHERE session_id = ?", (session_id,)
    ).fetchone()[0]
    for number, entry in enumerate(sets, start=1):
        try:
            conn.execute(
                "INSERT INTO sets (session_id, set_number, lift, weight_kg, reps, rpe)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (session_id, last + number, entry.lift, entry.weight_kg, entry.reps, entry.rpe),
            )
        except sqlite3.IntegrityError as exc:
            if entry.lift not in LIFTS:
                raise ValueError(f"set {number} is invalid: unknown lift") from exc
            raise ValueError(f"set {number} is invalid: {exc}") from exc


def get_session(conn: sqlite3.Connection, session_id: int) -> Session | None:
    """Return one session with its sets, or None if the id doesn't exist."""
    row = conn.execute(
        "SELECT id, session_date, notes FROM sessions WHERE id = ?", (session_id,)
    ).fetchone()
    if row is None:
        return None
    set_rows = conn.execute(
        "SELECT * FROM sets WHERE session_id = ? ORDER BY set_number", (session_id,)
    )
    return _to_session(row, [_to_set(r) for r in set_rows])


def list_sessions(conn: sqlite3.Connection) -> list[Session]:
    """Return every session with its sets, oldest first."""
    sets_by_session: dict[int, list[SetEntry]] = {}
    for r in conn.execute("SELECT * FROM sets ORDER BY session_id, set_number"):
        sets_by_session.setdefault(r["session_id"], []).append(_to_set(r))
    rows = conn.execute("SELECT id, session_date, notes FROM sessions ORDER BY session_date")
    return [_to_session(row, sets_by_session.get(row["id"], [])) for row in rows]


def _to_session(row: sqlite3.Row, sets: list[SetEntry]) -> Session:
    return Session(id=row["id"], date=row["session_date"], notes=row["notes"], sets=sets)


def _to_set(row: sqlite3.Row) -> SetEntry:
    return SetEntry(
        lift=row["lift"],
        weight_kg=row["weight_kg"],
        reps=row["reps"],
        rpe=row["rpe"],
        id=row["id"],
        set_number=row["set_number"],
    )
