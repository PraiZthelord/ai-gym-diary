"""Tests for scoring the notes made up by AI. No test asks the model."""

import json
from datetime import datetime

import pytest

from gym_diary import made_up
from gym_diary.entry import ReadSet, prepare_to_confirm
from gym_diary.llm import ModelError
from gym_diary.made_up import HELD_BACK, TUNING, check_note, silent_mistakes, split_notes
from gym_diary.scoring import Case

NOTES = [json.loads(n) for n in made_up.NOTES_PATH.read_text(encoding="utf-8").splitlines()]


def row(weight, reps=8, set_count=1, name="bench", lift="bench", rpe=None):
    return {
        "name": name,
        "lift": lift,
        "weight": weight,
        "reps": reps,
        "set_count": set_count,
        "rpe": rpe,
    }


def form(*rows):
    return {"sets": list(rows), "other_exercises": []}


def silent(note, expected, *got):
    return silent_mistakes(expected, prepare_to_confirm(note, list(got)))


def test_the_saved_split_can_be_made_again():
    saved = json.loads(made_up.SPLIT_PATH.read_text(encoding="utf-8"))
    assert saved == {"seed": made_up.SEED, **split_notes(NOTES)}


def test_the_halves_share_no_note_and_hold_every_scored_note():
    halves = split_notes(NOTES)
    scored = {n["id"] for n in NOTES if not n["ambiguous"] and n["category"] != "pounds"}
    assert (len(halves[TUNING]), len(halves[HELD_BACK])) == (47, 47)
    assert set(halves[TUNING]) | set(halves[HELD_BACK]) == scored
    assert len(scored) == 94


def test_every_style_is_shared_equally():
    halves = split_notes(NOTES)
    styles = {n["id"]: n["category"] for n in NOTES}
    tuning, held_back = ([styles[i] for i in halves[name]] for name in (TUNING, HELD_BACK))
    assert all(abs(tuning.count(s) - held_back.count(s)) <= 1 for s in {*tuning, *held_back})


def test_the_seed_decides_the_split():
    assert split_notes(NOTES, 1) == split_notes(NOTES, 1) != split_notes(NOTES, 2)


BENCH = [ReadSet("bench", 60, 8, None, "bench")]


def test_right_sets_have_no_silent_mistake():
    assert silent("bench 60kg x8", BENCH, *BENCH) == []


@pytest.mark.parametrize(
    ("note", "got", "mistakes"),
    [
        ("bench 60kg x8", BENCH * 3, ["extra set"] * 2),
        ("bench 60kg x8", [], ["missing set"]),
        ("bench 60kg 65 x8", [ReadSet("bench", 65, 8, None, "bench")], ["wrong weight"]),
        ("bench then squat 60kg x8", [ReadSet("squat", 60, 8, None, "squat")], ["wrong lift"]),
        ("bench 60kg x8 5", [ReadSet("bench", 60, 5, None, "bench")], ["wrong reps"]),
        ("bench 60kg x8 7", [ReadSet("bench", 60, 8, 7, "bench")], ["wrong rpe"]),
        # The app asks about all of these: numbers that aren't in the note or are missing,
        # and a lift name it doesn't know.
        ("bench 60kg x8", [ReadSet("bench", 65, 8, None, "bench")], []),
        ("bench 60kg x8", [ReadSet("bench", 60, None, None, "bench")], []),
        ("bnch 60kg x8", [ReadSet("squat", 60, 8, None, "bnch")], []),
        # A question about the lift doesn't show that there are too many sets.
        ("bnch 60kg x8", [ReadSet("bench", 60, 8, None, "bnch")] * 2, ["extra set"]),
        ("dips and bench 60kg x8", [*BENCH, ReadSet(None, 60, 8, None, "dips")], []),
    ],
)
def test_mistakes_are_silent_unless_the_app_asks(note, got, mistakes):
    assert silent(note, BENCH, *got) == mistakes


def test_the_wrong_order_is_silent():
    sets = [ReadSet("bench", w, 8, None, "bench") for w in (60, 70)]
    assert silent("bench 60kg 70kg x8", sets, *reversed(sets)) == ["order of the sets"]


@pytest.mark.parametrize("sets_each", [1, 2])
def test_the_set_count_question_is_answered_as_the_note_means(sets_each):
    expected = [ReadSet("bench", w, 8, None) for w in (60, 70) for _ in range(sets_each)]
    answer = form(row(60, set_count=2), row(70, set_count=2))
    assert check_note("bench 2x8 60kg 70kg", expected, answer) == (expected, [])


def test_a_half_is_counted():
    answers = {
        "bench 60kg x8": form(row(60)),
        "bench 60kg 65 x8 5": form(row(65, reps=5)),  # two mistakes, but one note
        "bench 60kg for 8": form(row(65)),
        "bench 60 kg x8": ModelError("no answer"),
    }

    def read(text):
        if isinstance(answers[text], Exception):
            raise answers[text]
        return answers[text]

    cases = [Case(text, text, form(row(60))) for text in answers]
    result = made_up.score_half(cases, read, datetime(2026, 1, 1))
    counts = {name: count for name, count in result.items() if name != "notes"}
    assert counts == {
        "total": 4,
        "sets_right": 1,
        "notes_with_silent_mistakes": 1,
        "unusable": 1,
    }


def test_held_back_notes_are_never_printed_and_saving_is_optional(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(made_up, "fill_in_form", lambda text: form())
    made_up.main([], tmp_path)
    assert list(tmp_path.iterdir()) == []
    made_up.main(["--save"], tmp_path)
    [path] = tmp_path.iterdir()
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["instructions"] == made_up.INSTRUCTIONS
    printed = capsys.readouterr().out
    halves = made_up.load_halves()
    assert not any(repr(case.text) in printed for case in halves[HELD_BACK])
    assert any(repr(case.text) in printed for case in halves[TUNING])
    # An empty form is only right for notes without tracked lifts, and all of those are in tuning.
    assert "tuning: 3/47 sets right" in printed
    assert "held_back: 0/47 sets right" in printed


def test_no_other_option_is_accepted():
    with pytest.raises(SystemExit):
        made_up.main(["--all"])
