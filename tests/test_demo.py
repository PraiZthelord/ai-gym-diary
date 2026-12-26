from datetime import date
from itertools import pairwise

import pytest

from gym_diary import db, demo
from gym_diary.diary import SetEntry, add_session, list_sessions


@pytest.fixture
def demo_path(tmp_path):
    path = tmp_path / "fake.db"
    demo.build_demo(path)
    return path


def read(path):
    conn = db.connect(path)
    try:
        return list_sessions(conn), db.is_fake(conn)
    finally:
        conn.close()


def test_two_builds_are_identical(tmp_path, demo_path):
    other = tmp_path / "other.db"
    demo.build_demo(other)
    assert read(other) == read(demo_path)


def test_seed_changes_the_data():
    assert demo.generate_sessions(1) != demo.generate_sessions(2)


def test_size_and_dates(demo_path):
    sessions, _ = read(demo_path)
    # 13 weeks x 3 days, minus 2 missed, plus 4 days with only notes
    assert len(sessions) == 41
    assert (sessions[0].date, sessions[-1].date) == ("2025-01-06", "2025-04-04")
    training_weekdays = {date.fromisoformat(s.date).weekday() for s in sessions if s.sets}
    assert training_weekdays == {0, 2, 4}


def test_includes_gaps_the_app_must_handle(demo_path):
    sessions, _ = read(demo_path)
    notes_only = [s for s in sessions if not s.sets]
    assert len(notes_only) == 4
    assert all(s.notes for s in notes_only)
    rpes = [e.rpe for s in sessions for e in s.sets]
    assert None in rpes
    assert any(r is not None for r in rpes)


@pytest.mark.parametrize("lift", ["squat", "bench", "deadlift"])
def test_lifts_improve_but_not_every_time(demo_path, lift):
    sessions, _ = read(demo_path)
    tops = [
        max(e.weight_kg for e in s.sets if e.lift == lift)
        for s in sessions
        if any(e.lift == lift for e in s.sets)
    ]
    assert tops[-1] > tops[0]
    assert any(later < earlier for earlier, later in pairwise(tops))
    assert all(kg % 2.5 == 0 for kg in tops)


@pytest.mark.parametrize("lift", demo.PROGRESS)
def test_every_demo_lift_is_trained_and_improves(demo_path, lift):
    sessions, _ = read(demo_path)
    weights = [e.weight_kg for s in sessions for e in s.sets if e.lift == lift]
    assert weights[-1] > weights[0]


def test_demo_has_three_lifts_for_every_body_part():
    for lifts in db.LIFTS_BY_BODY_PART.values():
        assert len(set(lifts) & set(demo.PROGRESS)) >= 3


def test_demo_is_labelled_fake_and_normal_diary_is_not(demo_path, tmp_path):
    assert read(demo_path)[1] is True
    assert read(tmp_path / "normal.db")[1] is False


def test_rebuild_replaces_a_fake_diary(demo_path):
    conn = db.connect(demo_path)
    add_session(conn, "2030-01-01", [], "extra")
    conn.close()
    demo.build_demo(demo_path)
    assert "2030-01-01" not in [s.date for s in read(demo_path)[0]]


def test_refuses_to_replace_a_real_diary(tmp_path):
    path = tmp_path / "real.db"
    conn = db.connect(path)
    add_session(conn, "2025-01-06", [SetEntry("squat", 100, 5)], "mine")
    conn.close()
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        demo.build_demo(path)
    assert path.read_bytes() == before


@pytest.mark.parametrize("content", [b"", b"just some text, not a database"])
def test_refuses_to_replace_other_files(tmp_path, content):
    path = tmp_path / "other.db"
    path.write_bytes(content)
    with pytest.raises(FileExistsError):
        demo.build_demo(path)
    assert path.read_bytes() == content


def test_default_path_is_the_demo_folder():
    assert demo.FAKE_DB_PATH.parts[-3:] == ("data", "demo", "fake_diary.db")


def test_easy_week_is_lighter_than_the_week_before():
    first_weight = {d: sets[0].weight_kg for d, sets, _ in demo.generate_sessions() if sets}
    # Week 6 day -> same day in week 7, the easy week
    for before, easy in [
        ("2025-02-10", "2025-02-17"),
        ("2025-02-12", "2025-02-19"),
        ("2025-02-14", "2025-02-21"),
    ]:
        assert first_weight[easy] < 0.9 * first_weight[before]


def test_bad_days_are_lighter_than_the_last_same_weekday():
    last_weight = {}
    checked = 0
    for when, sets, note in demo.generate_sessions():
        if not sets:
            continue
        weekday = date.fromisoformat(when).weekday()
        if note in demo.BAD_DAY_NOTES and weekday in last_weight:
            assert sets[0].weight_kg < last_weight[weekday]
            checked += 1
        last_weight[weekday] = sets[0].weight_kg
    assert checked > 0
