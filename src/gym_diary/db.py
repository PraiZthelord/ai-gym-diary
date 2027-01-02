"""SQLite diary: schema and connection setup."""

import sqlite3
from pathlib import Path

# The only list of lifts, each with the other names it goes by. To track another lift, add it
# here: connect() adds it to diaries that already exist. Each lift is listed once, under the
# body part it mainly trains. Capitals, spaces, hyphens and plurals don't matter in names.
LIFTS_BY_BODY_PART = {
    "chest": {
        "bench": (
            "bench press",
            "flat bench",
            "flat bench press",
            "barbell bench",
            "barbell bench press",
            "benched",
            "benching",
        ),
        "incline_bench": ("incline bench press", "incline barbell bench press"),
        "chest_fly": ("pec fly", "pec deck"),
    },
    "back": {
        "deadlift": (
            "DL",
            "conventional deadlift",
            "barbell deadlift",
            "deadlifted",
            "deadlifting",
        ),
        "barbell_row": ("BB row", "bent over row", "bent over barbell row"),
        "lat_pulldown": ("lat pull",),
    },
    "shoulders": {
        "overhead_press": ("OHP", "military press", "strict press", "barbell overhead press"),
        "lateral_raise": ("lat raise", "side raise", "side lateral raise"),
        "rear_delt_fly": ("rear delt raise", "reverse fly", "reverse pec deck"),
    },
    "biceps": {
        "barbell_curl": ("BB curl",),
        "hammer_curl": ("dumbbell hammer curl",),
        "preacher_curl": ("EZ bar preacher curl",),
    },
    "triceps": {
        "close_grip_bench": ("close grip bench press", "CGBP"),
        "triceps_pushdown": ("tricep pushdown", "pushdown", "rope pushdown"),
        "skull_crusher": ("lying triceps extension", "lying tricep extension"),
    },
    "quads": {
        "squat": (
            "back squat",
            "barbell squat",
            "low bar squat",
            "high bar squat",
            "squatted",
            "squatting",
        ),
        "leg_press": (),
        "leg_extension": ("quad extension",),
    },
    "hamstrings": {
        "romanian_deadlift": ("RDL", "romanian", "romanian DL"),
        "leg_curl": ("hamstring curl", "lying leg curl", "seated leg curl"),
        "good_morning": (),
    },
    "glutes": {
        "hip_thrust": ("barbell hip thrust", "hip thruster"),
        "bulgarian_split_squat": ("bulgarian", "bulgarian squat", "BSS"),
        "cable_kickback": ("glute kickback",),
    },
}
LIFTS = tuple(lift for lifts in LIFTS_BY_BODY_PART.values() for lift in lifts)

# Real diary lives here. This folder is ignored by git.
DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "private" / "diary.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id           INTEGER PRIMARY KEY,
    session_date TEXT NOT NULL UNIQUE
                 CHECK (date(session_date) IS NOT NULL
                        AND date(session_date) = session_date),
    notes        TEXT NOT NULL DEFAULT ''
);

-- The lifts a set may use, filled in from LIFTS.
CREATE TABLE IF NOT EXISTS lifts (
    name TEXT PRIMARY KEY NOT NULL
);

CREATE TABLE IF NOT EXISTS sets (
    id         INTEGER PRIMARY KEY,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    set_number INTEGER NOT NULL
               CHECK (typeof(set_number) = 'integer' AND set_number >= 1),
    lift       TEXT NOT NULL REFERENCES lifts(name),
    weight_kg  REAL NOT NULL
               CHECK (typeof(weight_kg) IN ('real', 'integer')
                      AND weight_kg > 0 AND weight_kg < 1e6),
    reps       INTEGER NOT NULL
               CHECK (typeof(reps) = 'integer' AND reps >= 1),
    rpe        REAL CHECK (rpe IS NULL
                           OR (typeof(rpe) IN ('real', 'integer')
                               AND rpe BETWEEN 1 AND 10
                               AND rpe * 2 = CAST(rpe * 2 AS INTEGER))),
    UNIQUE (session_id, set_number)
);

CREATE INDEX IF NOT EXISTS idx_sets_lift ON sets(lift);

-- Facts about the diary itself, such as whether its data is fake.
CREATE TABLE IF NOT EXISTS diary_info (
    key   TEXT PRIMARY KEY NOT NULL,
    value TEXT NOT NULL
);
"""


def connect(path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open the diary database and make sure the tables exist.

    Pass ":memory:" for a throwaway database (used in tests).
    """
    path_str = str(path)
    if path_str != ":memory:":
        Path(path_str).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path_str)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    with conn:
        conn.executemany("INSERT OR IGNORE INTO lifts (name) VALUES (?)", [(n,) for n in LIFTS])
    return conn


def mark_as_fake(conn: sqlite3.Connection) -> None:
    """Label this diary as made-up data. Only the demo builder should call this."""
    with conn:
        conn.execute("INSERT OR REPLACE INTO diary_info (key, value) VALUES ('is_fake', 'yes')")


def is_fake(conn: sqlite3.Connection) -> bool:
    """True if this diary is labelled as made-up data."""
    row = conn.execute("SELECT value FROM diary_info WHERE key = 'is_fake'").fetchone()
    return row is not None and row[0] == "yes"
