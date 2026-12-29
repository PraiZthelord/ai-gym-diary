import json
import sqlite3
from collections import Counter

import pytest

from gym_diary import demo, made_up, trial_diary
from gym_diary.db import LIFTS, is_fake
from gym_diary.diary import list_sessions
from gym_diary.trial_diary import TRIAL_PATH, load_trial_diary

DAYS = [json.loads(line) for line in TRIAL_PATH.read_text(encoding="utf-8").splitlines()]
GOOD = {"date": "2025-01-01", "topic": "x", "note": "a note", "sets": []}
A_SET = {"lift": "squat", "set_count": 2, "reps": 5, "weight_kg": 100}


@pytest.fixture
def sessions():
    conn = load_trial_diary()
    yield list_sessions(conn)
    conn.close()


def plain(note):
    return " ".join(note.casefold().split())


def write(path, *days):
    path.write_text("\n".join(json.dumps(day) for day in days), encoding="utf-8")
    return path


def test_all_60_days_are_loaded_in_order(sessions):
    assert [(s.date, s.notes) for s in sessions] == [(d["date"], d["note"]) for d in DAYS]
    assert len(sessions) == 60
    assert sum(not s.sets for s in sessions) == 21


def test_the_diary_is_labelled_fake():
    conn = load_trial_diary()
    assert is_fake(conn)
    conn.close()
    readme = (TRIAL_PATH.parent / "README.md").read_text(encoding="utf-8")
    assert readme.startswith("# FAKE diary") and "made up by AI" in readme


def test_each_set_is_repeated_and_keeps_its_numbers(tmp_path):
    conn = load_trial_diary(write(tmp_path / "days.jsonl", GOOD | {"sets": [A_SET]}))
    [session] = list_sessions(conn)
    assert [(s.lift, s.weight_kg, s.reps, s.rpe) for s in session.sets] == [
        ("squat", 100, 5, None)
    ] * 2
    conn.close()


def test_every_note_is_different_and_not_copied(sessions):
    notes = [plain(s.notes) for s in sessions]
    assert all(notes) and len(set(notes)) == 60
    made_up_lines = made_up.NOTES_PATH.read_text(encoding="utf-8").splitlines()
    others = {plain(json.loads(line)["text"]) for line in made_up_lines}
    others |= {plain(note) for _, _, note in demo.generate_sessions()}
    assert not others & set(notes)


def test_every_topic_has_2_or_3_notes():
    topics = Counter(day["topic"] for day in DAYS)
    assert len(topics) >= 12
    assert set(topics.values()) == {2, 3}


def test_some_lifts_are_never_logged(sessions):
    logged = {s.lift for session in sessions for s in session.sets}
    assert len(set(LIFTS) - logged) >= 3


def test_no_diary_file_is_opened(monkeypatch):
    opened = []
    monkeypatch.setattr(
        trial_diary, "connect", lambda path: opened.append(path) or sqlite3.connect(path)
    )
    monkeypatch.setattr(trial_diary, "mark_as_fake", lambda conn: None)
    monkeypatch.setattr(trial_diary, "add_session", lambda *args: None)
    load_trial_diary().close()
    assert opened == [":memory:"]


@pytest.mark.parametrize(
    "bad",
    [
        {"date": "2025-01-02"},
        GOOD | {"date": "2025-02-30"},
        GOOD,  # the same date twice
        GOOD | {"date": "2025-01-02", "sets": [A_SET | {"lift": "yoga"}]},
        GOOD | {"date": "2025-01-02", "sets": [A_SET | {"reps": 0}]},
        GOOD | {"date": "2025-01-02", "sets": [A_SET | {"set_count": 0}]},
        GOOD | {"date": "2025-01-02", "note": ["a list"]},  # refused by SQLite itself
        "not a day",
    ],
)
def test_a_bad_line_is_named(tmp_path, bad):
    with pytest.raises(ValueError, match="^line 2: "):
        load_trial_diary(write(tmp_path / "days.jsonl", GOOD, bad))
