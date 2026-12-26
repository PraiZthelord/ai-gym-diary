"""Build a FAKE diary for the demo. Every lift and note here is made up.

Run with: python -m gym_diary.demo
"""

import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

from gym_diary import db
from gym_diary.diary import SetEntry, add_session

FAKE_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "demo" / "fake_diary.db"

SEED = 42
START = date(2025, 1, 6)  # a Monday
WEEKS = 13
EASY_WEEK = 7
BAD_DAY_CHANCE = 0.12
NO_RPE_CHANCE = 0.2

# Working weight in kg in the first and last week.
PROGRESS = {
    "squat": (120, 135),
    "bench": (80, 87.5),
    "deadlift": (150, 170),
    "incline_bench": (60, 67.5),
    "chest_fly": (30, 40),
    "barbell_row": (70, 80),
    "lat_pulldown": (60, 70),
    "overhead_press": (45, 52.5),
    "lateral_raise": (7.5, 12.5),
    "rear_delt_fly": (20, 27.5),
    "barbell_curl": (30, 37.5),
    "hammer_curl": (12.5, 17.5),
    "preacher_curl": (25, 32.5),
    "close_grip_bench": (65, 72.5),
    "triceps_pushdown": (25, 35),
    "skull_crusher": (25, 32.5),
    "leg_press": (180, 220),
    "leg_extension": (50, 65),
    "romanian_deadlift": (100, 115),
    "leg_curl": (40, 50),
    "good_morning": (40, 50),
    "hip_thrust": (110, 140),
    "bulgarian_split_squat": (30, 40),
    "cable_kickback": (10, 17.5),
}

# Days after Monday -> (lift, sets, reps, share of the working weight)
TRAINING_DAYS = {
    0: [("squat", 3, 5, 1.0), ("bench", 3, 5, 1.0)],
    2: [("deadlift", 3, 3, 1.0), ("bench", 3, 8, 0.85)],
    4: [("squat", 3, 3, 1.05), ("bench", 3, 3, 1.05)],
}

# Days after Monday -> extra lifts in odd weeks, extra lifts in even weeks
EXTRA_LIFTS = {
    0: (
        ("barbell_row", "leg_extension", "lateral_raise", "barbell_curl"),
        ("leg_press", "chest_fly", "rear_delt_fly", "hammer_curl"),
    ),
    2: (
        ("overhead_press", "lat_pulldown", "triceps_pushdown"),
        ("incline_bench", "leg_curl", "preacher_curl"),
    ),
    4: (
        ("romanian_deadlift", "close_grip_bench", "cable_kickback"),
        ("hip_thrust", "bulgarian_split_squat", "good_morning", "skull_crusher"),
    ),
}
EXTRA_SETS, EXTRA_REPS = 2, 10

# (week, days after Monday)
MISSED = {(4, 2), (10, 4)}
NOTES_ONLY = {
    (3, 5): "Rest day. Long walk with a friend.",
    (4, 3): "Missed yesterday, work ran late.",
    (8, 6): "Rest day. Watched a powerlifting meet, want to enter one this year.",
    (11, 5): "Rest day. Ordered new lifting shoes.",
}
SPECIAL_NOTES = {
    (1, 0): "First session in the new diary.",
    (2, 4): "New belt today, squats felt tighter.",
    (6, 0): "Switched to low bar squat.",
    (9, 2): "Tried hook grip on deadlift, thumbs hated it.",
    (12, 0): "First session in the new lifting shoes.",
    (13, 4): "Last session of the block, happy with the progress.",
}
BAD_DAY_NOTES = [
    "Slept badly, bar felt slow.",
    "Stressful day at work, cut the weight a bit.",
    "Gym was packed, rushed my rest times.",
]
NORMAL_NOTES = ["", "", "", "Good session.", "Bar speed felt good.", "Bench pause was cleaner."]


def generate_sessions(seed: int = SEED) -> list[tuple[str, list[SetEntry], str]]:
    """Return the made-up sessions as (date, sets, notes). Same seed, same result."""
    rng = random.Random(seed)
    sessions = []
    for week in range(1, WEEKS + 1):
        for day in range(7):
            key = (week, day)
            when = (START + timedelta(weeks=week - 1, days=day)).isoformat()
            if key in NOTES_ONLY:
                sessions.append((when, [], NOTES_ONLY[key]))
            elif day in TRAINING_DAYS and key not in MISSED:
                # Days with a special note are never bad days, so notes and lifts agree.
                bad_day = key not in SPECIAL_NOTES and rng.random() < BAD_DAY_CHANCE
                sets = _training_sets(rng, week, day, bad_day)
                sessions.append((when, sets, _note(rng, key, bad_day)))
    return sessions


def build_demo(path: str | Path = FAKE_DB_PATH) -> int:
    """Create the fake diary and return its number of sessions.

    An existing file is replaced only if it is already labelled fake.
    """
    path = Path(path)
    if path.exists():
        if not _is_fake_file(path):
            raise FileExistsError(f"{path} is not labelled as a fake diary, so it was left alone")
        path.unlink()

    sessions = generate_sessions()
    conn = db.connect(path)
    try:
        db.mark_as_fake(conn)  # first, so even a half-built file carries the label
        for when, sets, notes in sessions:
            add_session(conn, when, sets, notes)
    finally:
        conn.close()
    return len(sessions)


def _training_sets(rng: random.Random, week: int, day: int, bad_day: bool) -> list[SetEntry]:
    sets = []
    extras = EXTRA_LIFTS[day][(week - 1) % 2]
    plan = TRAINING_DAYS[day] + [(lift, EXTRA_SETS, EXTRA_REPS, 1.0) for lift in extras]
    for lift, set_count, reps, share in plan:
        first, last = PROGRESS[lift]
        weight = (first + (last - first) * (week - 1) / (WEEKS - 1)) * share
        effort = 8.0
        if week == EASY_WEEK:
            weight, effort = weight * 0.85, 6.0
        elif bad_day:
            weight, effort = weight * 0.95, 9.0
        weight = round(weight / 2.5) * 2.5  # smallest jump with normal plates
        for number in range(set_count):
            rpe = min(10.0, effort + 0.5 * number + rng.choice([-0.5, 0.0, 0.5]))
            sets.append(SetEntry(lift, weight, reps, None if rng.random() < NO_RPE_CHANCE else rpe))
    return sets


def _note(rng: random.Random, key: tuple[int, int], bad_day: bool) -> str:
    if key in SPECIAL_NOTES:
        return SPECIAL_NOTES[key]
    if bad_day:
        return rng.choice(BAD_DAY_NOTES)
    if key[0] == EASY_WEEK:
        return "Easy week, kept everything light."
    return rng.choice(NORMAL_NOTES)


def _is_fake_file(path: Path) -> bool:
    """Check the label read-only, so a real diary is never touched."""
    try:
        conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
        try:
            return db.is_fake(conn)
        finally:
            conn.close()
    except sqlite3.DatabaseError:  # not a database, or it has no label table
        return False


if __name__ == "__main__":
    total = build_demo()
    print(f"FAKE diary with {total} sessions written to {FAKE_DB_PATH}")
