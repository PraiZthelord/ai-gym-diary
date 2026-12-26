"""The short texts here only test the scoring code. They are not evaluation notes."""

import json
from datetime import datetime

import pytest

from gym_diary.entry import FORM_SCHEMA, ReadSet
from gym_diary.llm import ModelError, ModelUnavailable
from gym_diary.scoring import (
    RESULTS_FOLDER,
    Case,
    find_invented,
    find_invented_exercises,
    load_cases,
    prompt_version,
    save_report,
    score,
)

NOW = datetime(2026, 1, 2, 3, 4, 5)


def form(*rows, others=()):
    names = ["lift", "weight", "reps", "set_count", "rpe"]
    sets = [{"name": None} | dict(zip(names, r, strict=True)) for r in rows]
    return {"sets": sets, "other_exercises": list(others)}


SQUAT = ("squat", 140, 5, 1, None)
A = ReadSet("squat", 140, 5, None)
B = ReadSet("bench", 90, 3, None)
C = ReadSet("deadlift", 180, 1, 9)


def run(expected, answer, text="squat 140 kg 5"):
    def read(_):
        if isinstance(answer, Exception):
            raise answer
        return answer

    return score([Case("a", text, expected)], read, "m:1b", "v1-abc", NOW)


def counts(report):
    return report.exact, report.invented_values, report.no_answer


def test_right_answer():
    assert counts(run(form(SQUAT), form(SQUAT))) == (1, 0, 0)


def test_no_lift_is_right_when_the_list_is_empty():
    assert counts(run(form(), form())) == (1, 0, 0)


def test_other_exercises_not_in_the_note_are_invented():
    assert counts(run(form(SQUAT), form(SQUAT, others=["juggling"]))) == (0, 1, 0)


def test_lifts_lost_as_other_are_counted_and_make_the_answer_unusable():
    report = run(form(SQUAT), form(others=["RDLs", "bench press", "yoga"]))
    assert counts(report) == (0, 0, 1)
    assert report.lost_lifts == 2
    assert report.cases[0].lost == ["RDLs", "bench press"]
    assert run(form(SQUAT), form(SQUAT)).lost_lifts == 0


def test_the_written_name_is_not_scored():
    answer = form(SQUAT)
    answer["sets"][0]["name"] = "squat"
    assert counts(run(form(SQUAT), answer)) == (1, 0, 0)


def test_wrong_other_exercises_are_not_exact():
    text = "squat 140 kg 5, fake moves, Yoga"
    right = form(SQUAT, others=["fake moves", "Yoga"])
    assert counts(run(right, form(SQUAT, others=["yoga", "Fake  moves"]), text)) == (1, 0, 0)
    for others in ([], ["yoga"], ["yoga", "yoga", "fake moves"]):
        report = run(right, form(SQUAT, others=others), text)
        assert counts(report) == (0, 0, 0)
        assert report.cases[0].wrong == ["other exercises"]
    assert run(right, form(), text).cases[0].wrong == ["sets", "other exercises"]


@pytest.mark.parametrize(
    ("name", "made_up"),
    [("Calf raises", 0), ("planks", 0), ("s", 1), ("plank", 1), ("alf raises", 1), ("dips", 1)],
)
def test_other_exercise_must_be_whole_words_from_the_note(name, made_up):
    text = "did calf  raises, planks."
    assert len(find_invented_exercises(text, [name])) == made_up


@pytest.mark.parametrize(
    ("lift", "similar"), [("romanian_deadlift", "deadlift"), ("leg_press", "bench")]
)
def test_reading_a_similar_lift_is_not_exact(lift, similar):
    right, wrong = (form((name, 100, 8, 1, None)) for name in (lift, similar))
    assert counts(run(right, wrong, text=f"{lift} 100 kg 8")) == (0, 0, 0)


def test_grouped_and_separate_sets_are_the_same_answer():
    grouped = form(("squat", 140, 5, 3, None))
    assert counts(run(grouped, form(SQUAT, SQUAT, SQUAT))) == (1, 0, 0)


@pytest.mark.parametrize(
    "wrong",
    [
        ("bench", 140, 5, 1, None),
        ("bulgarian_split_squat", 140, 5, 1, None),
        ("squat", 5, 5, 1, None),
        ("squat", 140, 140, 1, None),
        ("squat", 140, None, 1, None),
    ],
)
def test_one_wrong_field_is_not_exact_but_nothing_is_invented(wrong):
    assert counts(run(form(SQUAT), form(wrong))) == (0, 0, 0)


def test_missed_set_and_wrong_order_are_not_exact():
    bench = ("bench", 90, 3, 1, None)
    assert counts(run(form(SQUAT, bench), form(SQUAT))) == (0, 0, 0)
    assert counts(run(form(SQUAT, bench), form(bench, SQUAT))) == (0, 0, 0)


def test_right_sets_in_the_wrong_order_are_not_invented():
    assert find_invented("", [A, C], [C, A]) == []
    assert find_invented("", [A, B, C], [C, A, B]) == []
    # The same set twice, but only written once, is still an extra set.
    assert find_invented("", [A, C], [C, A, A]) == ["extra set"]


@pytest.mark.parametrize(("position", "value"), [(0, "squat"), (1, 140), (2, 5), (4, 8)])
def test_filling_in_a_missing_value_is_invented(position, value):
    full = list(SQUAT)
    full[position] = value
    gap = list(SQUAT)
    gap[position] = None
    assert counts(run(form(gap), form(full), text="squat 140 kg 5 8")) == (0, 1, 0)


def test_number_not_in_the_note_is_invented():
    converted = ("squat", 63.5, 5, 1, None)
    assert counts(run(form(SQUAT), form(converted))) == (0, 1, 0)


def test_decimal_numbers_in_the_note_are_recognised():
    for text in ("squat 102.5 kg 5", "squat 102,5 kg 5"):
        right = [ReadSet("squat", 100, 5, None)]
        assert find_invented(text, right, [ReadSet("squat", 102.5, 5, None)]) == []


@pytest.mark.parametrize(
    ("text", "written", "not_written"),
    [
        ("5,3,1", [5, 3, 1], [4, 31]),
        ("100,105,110", [100, 105, 110], [10]),
        ("102.5x5", [102.5, 5], [102, 2.5]),
        ("102,5", [102.5], [103]),
    ],
)
def test_lists_and_decimals_in_the_note(text, written, not_written):
    right = [ReadSet("squat", 999, 1, None)]
    for weight in written:
        assert find_invented(text, right, [ReadSet("squat", weight, 1, None)]) == []
    for weight in not_written:
        assert len(find_invented(text, right, [ReadSet("squat", weight, 1, None)])) == 1


def test_extra_sets_are_invented():
    assert counts(run(form(), form(SQUAT))) == (0, 1, 0)
    assert counts(run(form(SQUAT), form(("squat", 140, 5, 3, None)))) == (0, 2, 0)


def test_one_skipped_set_does_not_make_the_others_look_invented():
    assert find_invented("", [A, B, C], [B, C]) == []
    assert find_invented("", [A, B, C], [A, C]) == []
    assert find_invented("", [A, C], [A, B, C]) == ["extra set"]
    # First set skipped, second slightly misread, and a made-up one added at the end
    first = ReadSet("squat", 315, 5, None)
    misread = ReadSet("deadlift", 180, 1, 8)
    extra = ReadSet("bench", 90, 3, None)
    assert find_invented("", [first, C], [misread, extra]) == [
        "rpe: 8, which isn't in the note",
        "extra set",
    ]


def test_badly_misread_set_is_paired_not_counted_as_extra():
    wrong = ReadSet("bench", 5, 140, 5)
    assert find_invented("140 5", [A], [wrong]) == ["rpe: 5, but the note doesn't say"]


@pytest.mark.parametrize("answer", [ModelError("too slow"), {"sets": "nonsense"}])
def test_no_usable_answer_is_counted_and_explained(answer):
    report = run(form(SQUAT), answer)
    assert counts(report) == (0, 0, 1)
    assert report.cases[0].problem
    # An unusable form is kept, to see what the model wrote.
    assert report.cases[0].answer == (None if isinstance(answer, Exception) else answer)


def test_program_errors_are_not_hidden_as_no_answer():
    with pytest.raises(ZeroDivisionError):
        run(form(SQUAT), ZeroDivisionError())


def test_no_score_if_the_model_is_unavailable():
    with pytest.raises(ModelUnavailable):
        run(form(SQUAT), ModelUnavailable("Ollama is off"))


def test_totals_over_several_notes():
    answers = {
        "right": form(SQUAT),
        "invents 2": form(("squat", 63.5, 5, 1, 8)),
        "fails": {"sets": None},
        "also right": form(SQUAT),
    }
    cases = [Case(text, text, form(SQUAT)) for text in answers]
    report = score(cases, answers.get, "m:1b", "v1-abc", NOW)
    assert (report.total, report.exact, report.no_answer) == (4, 2, 1)
    assert (report.invented_values, report.notes_with_invented_values) == (2, 1)
    assert report.summary().splitlines() == [
        "m:1b, prompt v1-abc, 2026-01-02T03:04:05",
        "Notes skipped:   0",
        "Exact matches:   2/4",
        "Invented values: 2, counted per set or exercise (in 1/4 notes)",
        "Unusable answers: 1/4",
        'Lifts lost as "other": 0 (these answers count as unusable)',
    ]


def test_prompt_version_changes_with_the_prompt():
    version = prompt_version("v1", "Read it.", FORM_SCHEMA)
    assert version.startswith("v1-")
    assert version == prompt_version("v1", "Read it.", FORM_SCHEMA)
    assert version != prompt_version("v1", "Read it!", FORM_SCHEMA)
    assert version != prompt_version("v1", "Read it.", {})


def test_saved_report_has_everything_and_is_never_replaced(tmp_path):
    report = run(form(SQUAT), form(SQUAT), text="squat 140 kg 5 \u0938")
    path = save_report(report, tmp_path / "results")
    assert path.name == "2026-01-02T03-04-05_m-1b_v1-abc.json"
    before = path.read_bytes()
    saved = json.loads(before.decode("utf-8"))
    assert saved["model"] == "m:1b"
    assert saved["prompt_version"] == "v1-abc"
    assert saved["date"] == "2026-01-02T03:04:05"
    assert (saved["exact"], saved["total"], saved["invented_values"]) == (1, 1, 0)
    assert saved["cases"][0]["text"] == "squat 140 kg 5 \u0938"
    assert saved["cases"][0]["answer"] == form(SQUAT)
    with pytest.raises(FileExistsError):
        save_report(report, tmp_path / "results")
    assert path.read_bytes() == before


def test_results_folder_is_in_the_project_evals_folder():
    assert RESULTS_FOLDER.parts[-2:] == ("evals", "results")


S = {"lift": "squat", "weight": 140, "unit": "kg", "reps": 5, "rpe": None}


def write_lines(path, *cases):
    path.write_text("\n".join(json.dumps(c) for c in cases) + "\n\n", encoding="utf-8")
    return path


def test_load_cases_keeps_the_text_exactly(tmp_path):
    text = "  Sqaut 140kg x5 \u0939\u094b  "
    path = write_lines(tmp_path / "c.jsonl", {"id": "1", "type": "typo", "text": text, "sets": [S]})
    assert load_cases(path) == [Case("1", text, form(SQUAT))]


def test_load_cases_keeps_other_exercises(tmp_path):
    line = {"id": "1", "text": "x", "sets": [], "other_exercises": ["yoga"]}
    [case] = load_cases(write_lines(tmp_path / "c.jsonl", line))
    assert case.expected["other_exercises"] == ["yoga"]


@pytest.mark.parametrize(
    "bad",
    [
        {"id": "2", "text": "x"},
        {"id": "2", "text": "x", "sets": "y"},
        {"id": "2", "text": "x", "sets": [S | {"lift": "not_a_lift"}]},
        {"id": "1", "text": "x", "sets": []},  # id used twice
    ],
)
def test_load_cases_reports_the_bad_line(tmp_path, bad):
    good = {"id": "1", "text": "x", "sets": []}
    with pytest.raises(ValueError, match="line 2"):
        load_cases(write_lines(tmp_path / "c.jsonl", good, bad))
