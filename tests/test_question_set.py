"""Check the number questions, the no-answer questions, and the split of all 75 questions."""

import json
from collections import Counter

import pytest

from gym_diary import question_set as qs
from gym_diary.db import LIFTS
from gym_diary.queries import best_set, count_training_days, lift_history
from gym_diary.trial_diary import TRIAL_PATH, load_trial_diary

DAYS = qs.read_lines(TRIAL_PATH)
NOTE = qs.read_lines(qs.NOTE_PATH)
NUMBER = qs.read_lines(qs.NUMBER_PATH)
NO_ANSWER = qs.read_lines(qs.NO_ANSWER_PATH)
SPLIT = json.loads(qs.SPLIT_PATH.read_text(encoding="utf-8"))
LOGGED = {s["lift"] for day in DAYS for s in day["sets"]}


def a_set(lift, weight_kg, reps):
    return {"lift": lift, "set_count": 1, "reps": reps, "weight_kg": weight_kg}


SMALL_DIARY = [
    {"date": "2025-01-05", "sets": [a_set("bench", 90, 2), a_set("close_grip_bench", 200, 9)]},
    {"date": "2025-01-01", "sets": [a_set("bench", 90, 2), a_set("bench", 90, 1)]},
    {"date": "2025-01-03", "sets": []},
    {"date": "2025-01-04", "sets": [a_set("squat", 100, 5)]},
    {"date": "2025-01-07", "sets": [a_set("bench", 60, 8)]},
]


def ask(function, lift=None, start=None, end=None):
    question = {"id": "x", "function": function, "lift": lift, "start": start, "end": end}
    return qs.work_out(question, SMALL_DIARY)


def test_best_set_prefers_weight_then_reps_then_the_earlier_day():
    assert ask("best_set", "bench") == {
        "answer": {"weight_kg": 90, "reps": 2},
        "right_dates": ["2025-01-01"],
    }


def test_counts_skip_days_with_only_a_note_and_include_both_end_days():
    assert ask("count_training_days")["answer"] == 4
    assert ask("count_training_days", start="2025-01-01", end="2025-01-05") == {
        "answer": 3,
        "right_dates": ["2025-01-01", "2025-01-04", "2025-01-05"],
    }
    assert ask("count_lift_days", "bench")["answer"] == 3


def test_last_session_is_the_latest_day_and_history_is_oldest_first():
    assert ask("last_session", "bench") == {
        "answer": [{"date": "2025-01-07", "set_count": 1, "reps": 8, "weight_kg": 60}],
        "right_dates": ["2025-01-07"],
    }
    history = ask("lift_history", "bench", end="2025-01-05")
    assert [row["date"] for row in history["answer"]] == ["2025-01-01"] * 2 + ["2025-01-05"]


def test_a_number_question_must_have_an_answer():
    with pytest.raises(ValueError, match="nothing in the diary"):
        ask("best_set", "deadlift")
    with pytest.raises(ValueError, match="unknown function"):
        ask("guess", "bench")


@pytest.mark.parametrize("q", NUMBER, ids=lambda q: q["id"])
def test_saved_answer_is_the_one_worked_out(q):
    assert {key: q[key] for key in ("answer", "right_dates")} == qs.work_out(q, DAYS)


def test_some_answers_read_from_the_diary_by_hand():
    by_id = {q["id"]: q for q in NUMBER}
    assert by_id["s01"]["answer"] == {"weight_kg": 122.5, "reps": 3}
    assert by_id["s01"]["right_dates"] == ["2025-11-25"]
    assert by_id["s09"]["answer"] == 6
    assert by_id["s13"]["right_dates"] == ["2025-12-13"]
    # The Romanian deadlifts on 2025-10-05 are not deadlifts.
    assert by_id["s20"]["answer"] == 6
    assert "2025-10-05" not in by_id["s20"]["right_dates"]


def test_the_existing_sql_functions_agree():
    """Two separate ways of working it out. best_set can't take dates yet, so those are skipped."""
    conn = load_trial_diary()
    checked = Counter()
    for q in NUMBER:
        dates = (q["start"], q["end"])
        if q["function"] == "best_set" and dates == (None, None):
            best = best_set(conn, q["lift"])
            assert {"weight_kg": best.weight_kg, "reps": best.reps} == q["answer"], q["id"]
            assert [best.date] == q["right_dates"], q["id"]
        elif q["function"] == "lift_history":
            expected = [
                (row["date"], row["weight_kg"], row["reps"])
                for row in q["answer"]
                for _ in range(row["set_count"])
            ]
            found = lift_history(conn, q["lift"], *dates)
            assert [(s.date, s.weight_kg, s.reps) for s in found] == expected, q["id"]
        elif q["function"] == "count_training_days":
            assert count_training_days(conn, *dates) == q["answer"], q["id"]
        else:
            continue
        checked[q["function"]] += 1
    conn.close()
    assert checked == {"best_set": 3, "lift_history": 4, "count_training_days": 4}


def test_there_are_20_number_questions_4_for_each_function():
    assert [q["id"] for q in NUMBER] == [f"s{n:02}" for n in range(1, 21)]
    assert Counter(q["function"] for q in NUMBER) == dict.fromkeys(qs.NUMBER_TUNING, 4)
    for q in NUMBER:
        assert (q["lift"] is None) == (q["function"] == "count_training_days"), q["id"]
        assert q["lift"] is None or q["lift"] in LIFTS, q["id"]
        assert (q["end"] or "") <= qs.TODAY, q["id"]


def test_today_is_after_the_last_day_in_the_diary():
    assert max(day["date"] for day in DAYS) <= qs.TODAY


def test_there_are_15_no_answer_questions():
    assert [q["id"] for q in NO_ANSWER] == [f"n{n}" for n in (13, 14, 15, *range(44, 56))]
    assert Counter(q["kind"] for q in NO_ANSWER) == {
        "lift_never_logged": 4,
        "outside_dates": 3,
        "near_miss": 3,
        "topic_never_mentioned": 5,
    }
    assert all(q["right_dates"] == [] for q in NO_ANSWER)


def test_no_answer_questions_really_have_no_answer_where_code_can_tell():
    dates = {day["date"] for day in DAYS}
    for q in NO_ANSWER:
        if q["kind"] == "lift_never_logged":
            assert q["lift"] in LIFTS and q["lift"] not in LOGGED, q["id"]
        elif q["kind"] == "outside_dates":
            assert q["start"] <= q["end"] < min(dates), q["id"]
        elif q["kind"] == "near_miss":
            assert q["near_date"] in dates, q["id"]


def test_all_75_questions_are_different():
    everything = NOTE + NUMBER + NO_ANSWER
    assert len({q["id"] for q in everything}) == 75
    assert len({q["question"].casefold() for q in everything}) == 75


def test_the_saved_split_is_the_one_the_code_makes():
    assert SPLIT == {"seed": 2026, **qs.split_questions(NOTE, NUMBER, NO_ANSWER)}


def test_every_question_is_in_exactly_one_part():
    ids = SPLIT["tuning"] + SPLIT["held_back"]
    assert sorted(ids) == sorted(q["id"] for q in NOTE + NUMBER + NO_ANSWER)


def test_both_parts_have_the_same_mix():
    def mix(part):
        chosen = set(SPLIT[part])
        return [
            Counter(q[key] for q in questions if q["id"] in chosen)
            for questions, key in ((NOTE, "shares_word"), (NUMBER, "function"), (NO_ANSWER, "kind"))
        ]

    assert mix("tuning") == [
        {True: 5, False: 5},
        dict.fromkeys(qs.NUMBER_TUNING, 1),
        qs.NO_ANSWER_TUNING,
    ]
    assert mix("held_back") == [
        {True: 15, False: 15},
        dict.fromkeys(qs.NUMBER_TUNING, 3),
        {
            "lift_never_logged": 3,
            "outside_dates": 2,
            "near_miss": 2,
            "topic_never_mentioned": 3,
        },
    ]


def test_wording_and_file_order_do_not_change_the_split():
    reworded = [q | {"question": "?"} for q in reversed(NUMBER)]
    split = qs.split_questions(NOTE[::-1], reworded, NO_ANSWER[::-1])
    assert split == qs.split_questions(NOTE, NUMBER, NO_ANSWER)
    assert split != qs.split_questions(NOTE, NUMBER, NO_ANSWER, seed=1)


def test_an_unknown_group_is_refused():
    with pytest.raises(ValueError, match="kind"):
        qs.split_questions(NOTE, NUMBER, [*NO_ANSWER, {"id": "n99", "kind": "other"}])


def test_the_commands_rebuild_the_saved_files(tmp_path, monkeypatch):
    saved = {name: getattr(qs, name).read_text("utf-8") for name in ("NUMBER_PATH", "SPLIT_PATH")}
    unanswered = [
        {key: value for key, value in q.items() if key not in ("answer", "right_dates")}
        for q in NUMBER
    ]
    (tmp_path / "NUMBER_PATH").write_text("\n".join(map(json.dumps, unanswered)), "utf-8")
    for name in saved:
        monkeypatch.setattr(qs, name, tmp_path / name)
    qs.main(["--answers"])
    qs.main(["--split"])
    assert {name: (tmp_path / name).read_text("utf-8") for name in saved} == saved


def test_a_wrong_option_changes_nothing():
    with pytest.raises(SystemExit):
        qs.main([])
