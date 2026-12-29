"""Load the FAKE diary for testing search. Every day in it was made up by AI."""

import json
import sqlite3
from pathlib import Path

from gym_diary.db import connect, mark_as_fake
from gym_diary.diary import SetEntry, add_session

TRIAL_PATH = (
    Path(__file__).resolve().parents[2] / "evals" / "fake_diary_made_up_by_ai" / "diary.jsonl"
)


def load_trial_diary(path: str | Path = TRIAL_PATH) -> sqlite3.Connection:
    """Build the diary in memory, labelled as fake. It never opens a diary file."""
    conn = connect(":memory:")
    try:
        mark_as_fake(conn)
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        for number, line in enumerate(lines, start=1):
            try:
                day = json.loads(line)
                if any(s["set_count"] < 1 for s in day["sets"]):
                    raise ValueError("set_count must be at least 1")
                sets = [
                    SetEntry(s["lift"], s["weight_kg"], s["reps"], None)
                    for s in day["sets"]
                    for _ in range(s["set_count"])
                ]
                add_session(conn, day["date"], sets, day["note"])
            except (KeyError, TypeError, ValueError, sqlite3.Error) as error:
                raise ValueError(f"line {number}: {error}") from error
    except BaseException:
        conn.close()
        raise
    return conn
