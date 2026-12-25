"""Answer number questions with SQL, and say which diary entries the answer came from."""

import sqlite3
from dataclasses import dataclass
from datetime import date

from gym_diary.db import LIFTS


@dataclass(frozen=True)
class LoggedSet:
    """One set, with the ids needed to cite it."""

    set_id: int
    session_id: int
    date: str
    lift: str
    weight_kg: float
    reps: int
    rpe: float | None


_SELECT_SETS = """
SELECT sets.id AS set_id, session_id, session_date AS date, lift, weight_kg, reps, rpe
FROM sets JOIN sessions ON sessions.id = sets.session_id
"""

# A missing start or end means "no limit". Both days are included.
_IN_DATE_RANGE = """
(:start IS NULL OR session_date >= :start) AND (:end IS NULL OR session_date <= :end)
"""


def best_set(conn: sqlite3.Connection, lift: str) -> LoggedSet | None:
    """Return the heaviest set of a lift, or None if it was never logged.

    If weights tie, more reps wins, then the earlier set.
    """
    _check_lift(lift)
    row = conn.execute(
        _SELECT_SETS
        + "WHERE lift = ? ORDER BY weight_kg DESC, reps DESC, session_date, set_number LIMIT 1",
        (lift,),
    ).fetchone()
    return None if row is None else LoggedSet(**row)


def lift_history(
    conn: sqlite3.Connection, lift: str, start: str | None = None, end: str | None = None
) -> list[LoggedSet]:
    """Return every set of a lift between two dates, oldest first."""
    _check_lift(lift)
    _check_dates(start, end)
    rows = conn.execute(
        _SELECT_SETS + f"WHERE lift = :lift AND {_IN_DATE_RANGE} ORDER BY session_date, set_number",
        {"lift": lift, "start": start, "end": end},
    )
    return [LoggedSet(**row) for row in rows]


def count_training_days(
    conn: sqlite3.Connection, start: str | None = None, end: str | None = None
) -> int:
    """Count days with at least one set between two dates. Notes-only days don't count."""
    _check_dates(start, end)
    return conn.execute(
        "SELECT COUNT(*) FROM sessions"
        " WHERE EXISTS (SELECT 1 FROM sets WHERE sets.session_id = sessions.id)"
        f" AND {_IN_DATE_RANGE}",
        {"start": start, "end": end},
    ).fetchone()[0]


def _check_lift(lift: str) -> None:
    if lift not in LIFTS:
        raise ValueError(f"unknown lift {lift!r}, expected one of: {', '.join(LIFTS)}")


def _check_dates(start: str | None, end: str | None) -> None:
    for value in (start, end):
        if value is not None and not _is_iso_date(value):
            raise ValueError("dates must be real dates written as YYYY-MM-DD")
    if start is not None and end is not None and start > end:
        raise ValueError("the start date is after the end date")


def _is_iso_date(value: str) -> bool:
    try:
        # The comparison rejects other ISO forms Python accepts, such as 20250106.
        return date.fromisoformat(value).isoformat() == value
    except ValueError:
        return False
