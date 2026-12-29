import io
import json
import sqlite3
import sys
from dataclasses import replace
from datetime import date
from types import SimpleNamespace

import pytest

from gym_diary import add
from gym_diary.add import (
    ask_about_set_counts,
    ask_about_sets,
    confirm_and_save,
    describe,
    edit_sets,
)
from gym_diary.db import connect, mark_as_fake
from gym_diary.diary import SetEntry, add_session, list_sessions
from gym_diary.entry import ReadSet, prepare_to_confirm, read_form, sets_to_save
from gym_diary.llm import ModelError, ModelUnavailable
from gym_diary.scoring import RESULTS_FOLDER

# What the model really answered for the made-up practice notes, so no test needs Ollama.
SAVED_RUN = RESULTS_FOLDER / "2026-12-26T14-39-54_qwen3-vl-8b_v3-bde13808.json"
CASES = {c["id"]: c for c in json.loads(SAVED_RUN.read_text(encoding="utf-8"))["cases"]}


def screen(note, *sets, others=()):
    return describe(note, prepare_to_confirm(note, list(sets)), list(others))


def screen_for(case_id):
    case = CASES[case_id]
    read = read_form(case["answer"])
    return screen(case["text"], *read.sets, others=read.other_exercises)


# t04 has no screen: its answer is refused before there is anything to show.
@pytest.mark.parametrize(
    ("case_id", "expected"),
    [
        (
            "p07",
            """\
Your note: shoulder felt weird so I skipped bench and went home

'shoulder felt weird so I skipped bench and went home' (which lift?), 1 set: ? kg x ?
Compare this with your note before you type yes.

1. 'shoulder felt weird so I skipped bench and went home' (which lift?), \
weight missing, reps missing""",
        ),
        (
            "p08",
            """\
Your note: squat 62.5x6, 72.5x4, then leg curls 3x12 at 35

squat, 2 sets: 62.5 kg x 6; 72.5 kg x 4
leg curl, 3 sets: 35 kg x 12, 12, 12
Compare this with your note before you type yes.

1. squat, 62.5 kg, 6 reps (kg assumed)
2. squat, 72.5 kg, 4 reps (kg assumed)
3. leg curl, 35 kg, 12 reps (kg assumed)
4. leg curl, 35 kg, 12 reps (kg assumed)
5. leg curl, 35 kg, 12 reps (kg assumed)""",
        ),
        (
            "p17",
            """\
Your note: bech pres 47,5kg x4 finally!!

'bech pres' (overhead press?), 1 set: 47.5 kg x 4
Compare this with your note before you type yes.

1. 'bech pres' (overhead press?), 47.5 kg, 4 reps""",
        ),
        (
            "p20",
            """\
Your note: calf raises 3x20 and planks, nothing else

'calf raises' (which lift?), 3 sets: ? kg x 20, 20, 20
Compare this with your note before you type yes.

1. 'calf raises' (which lift?), weight missing, 20 reps
2. 'calf raises' (which lift?), weight missing, 20 reps
3. 'calf raises' (which lift?), weight missing, 20 reps

Other exercises (they stay only in your note): planks""",
        ),
        (
            "t10",
            """\
Your note: rowing machine 10 min, then lat pulldown 52.5kg for 8

'rowing machine' (which lift?), 1 set: ? kg x ?
lat pulldown, 1 set: 52.5 kg x 8
Compare this with your note before you type yes.

1. 'rowing machine' (which lift?), weight missing, reps missing
2. lat pulldown, 52.5 kg, 8 reps""",
        ),
    ],
)
def test_screen_for_saved_answers(case_id, expected):
    assert screen_for(case_id) == expected


def test_rpe_is_shown_when_given():
    shown = screen("squat 140kg x5 @8.5", ReadSet("squat", 140.0, 5, 8.5, "squat"))
    assert shown.endswith("1. squat, 140 kg, 5 reps, RPE 8.5")


def test_unnamed_lift_is_shown_as_a_guess():
    note = "140kg x5, 60kg x8"
    shown = screen(note, ReadSet("squat", 140, 5, None), ReadSet(None, 60, 8, None))
    assert shown.endswith("1. squat?, 140 kg, 5 reps\n2. which lift?, 60 kg, 8 reps")


def test_weight_is_never_rounded():
    shown = screen("squat 1000.125kg x1", ReadSet("squat", 1000.125, 1, None, "squat"))
    assert "1000.125 kg" in shown


def test_note_without_sets_or_other_exercises():
    assert screen("rest day") == "Your note: rest day\n\nNo sets."


def test_note_is_shown_exactly_but_names_stay_on_one_line():
    note = "  bech\n pres 80kg x5\n\nplanks\n and dips "
    shown = screen(
        note, ReadSet("bench", 80, 5, None, "bech\n pres"), others=["planks\n and dips", "abs"]
    )
    assert shown == (
        f"Your note: {note}\n\n'bech pres' (bench?), 1 set: 80 kg x 5\n"
        "Compare this with your note before you type yes.\n\n"
        "1. 'bech pres' (bench?), 80 kg, 5 reps\n\n"
        "Other exercises (they stay only in your note): planks and dips, abs"
    )


def lift_lines(*sets):
    """The lines between the note and the request to compare them."""
    return screen("note", *sets).split("\n\n")[1].splitlines()[:-1]


def test_every_set_of_a_lift_is_on_one_line():
    bench = ReadSet("bench", 70, 8, None)
    assert lift_lines(bench, bench, bench, bench) == ["bench?, 4 sets: 70 kg x 8, 8, 8, 8"]


def test_a_lift_done_twice_keeps_one_line_and_the_order_of_its_sets():
    squats = [ReadSet("squat", w, r, None) for w, r in ((60, 8), (70, 5), (70, 4), (60, 12))]
    curl = ReadSet("leg_curl", 32.5, 10, 9)
    assert lift_lines(*squats[:2], curl, *squats[2:]) == [
        "squat?, 4 sets: 60 kg x 8; 70 kg x 5, 4; 60 kg x 12",
        "leg curl?, 1 set: 32.5 kg x 10",
    ]


def test_words_that_are_not_in_the_note_are_not_quoted():
    shown = screen("bech pres 80kg x5", ReadSet("bench", 80, 5, None, "bench press"))
    assert shown.endswith("1. bench?, 80 kg, 5 reps")


def test_one_rep_is_singular():
    assert screen("squat 140kg x1", ReadSet("squat", 140, 1, None, "squat")).endswith(" 1 rep")


def answer_questions(note, sets, answers, others=()):
    """Answer with a script. Every answer must be used, and no extra question asked."""
    left, asked, shown = list(answers), [], []

    def ask(prompt):
        asked.append(prompt)
        return left.pop(0)

    kept, names = ask_about_sets(
        prepare_to_confirm(note, list(sets)), list(others), ask, shown.append
    )
    assert left == []
    return [(s.lift, s.weight_kg, s.reps) for s in kept], names, asked, "\n".join(shown)


@pytest.mark.parametrize(
    ("case_id", "answers", "expected_sets", "expected_others"),
    [
        ("p07", ["remove"], [], []),
        ("p17", ["bench"], [("bench", 47.5, 4)], []),
        ("p20", ["other"], [], ["planks", "calf raises"]),
        ("t10", ["other"], [("lat_pulldown", 52.5, 8)], ["rowing machine"]),
    ],
)
def test_questions_for_saved_answers(case_id, answers, expected_sets, expected_others):
    case = CASES[case_id]
    read = read_form(case["answer"])
    kept, others, _, _ = answer_questions(case["text"], read.sets, answers, read.other_exercises)
    assert (kept, others) == (expected_sets, expected_others)


def test_clear_sets_are_not_asked_about():
    note, sets = "squat 100kg x5", [ReadSet("squat", 100, 5, None, "squat")]
    assert answer_questions(note, sets, []) == ([("squat", 100, 5)], [], [], "")


def test_yes_accepts_the_suggested_lift_and_the_answer_can_be_saved():
    note = "bech 80kg x5"
    checked, _ = ask_about_sets(
        prepare_to_confirm(note, [ReadSet("bench", 80, 5, None, "bech")]),
        [],
        lambda _: " YES ",
        lambda _: None,
    )
    assert [e.lift for e in sets_to_save(checked)] == ["bench"]


def test_unusable_lift_answers_are_asked_again():
    # There is no suggestion here, so "yes" isn't an answer either.
    sets = [ReadSet(None, 20, 10, None, "curls")]
    answers = ["", "y", "yes", "curls", "Hammer Curls"]
    kept, _, asked, shown = answer_questions("curls 20kg x10", sets, answers)
    assert kept == [("hammer_curl", 20, 10)]
    assert len(asked) == 5
    assert '"yes"' not in asked[0]
    assert shown.count("isn't one of the choices") == 4


def test_enter_does_not_accept_a_suggestion():
    sets = [ReadSet("bench", 80, 5, None, "bech")]
    kept, _, asked, _ = answer_questions("bech 80kg x5", sets, ["", "squat"])
    assert kept == [("squat", 80, 5)]
    assert len(asked) == 2


def test_one_answer_covers_sets_with_the_same_name_and_shows_them_all():
    note = "pulldown 55kg x4, 45kg x8"
    sets = [
        ReadSet("lat_pulldown", 55, 4, None, "pulldown"),
        ReadSet("lat_pulldown", 45, 8, None, "pulldown"),
    ]
    kept, _, asked, shown = answer_questions(note, sets, ["yes"])
    assert kept == [("lat_pulldown", 55, 4), ("lat_pulldown", 45, 8)]
    assert len(asked) == 1
    assert "55 kg, 4 reps" in shown and "45 kg, 8 reps" in shown


def test_same_name_with_different_suggestions_is_asked_twice():
    sets = [ReadSet("squat", 100, 5, None, "sq"), ReadSet("leg_press", 200, 5, None, "sq")]
    kept, _, _, _ = answer_questions("sq 100kg x5, 200kg x5", sets, ["yes", "yes"])
    assert kept == [("squat", 100, 5), ("leg_press", 200, 5)]


def test_unnamed_sets_are_asked_one_by_one():
    sets = [ReadSet(None, 100, 5, None), ReadSet(None, 60, 5, None)]
    kept, others, _, _ = answer_questions("100kg x5, 60kg x5", sets, ["squat", "other"])
    assert kept == [("squat", 100, 5)]
    assert others == ["an exercise without a clear name"]


def test_missing_numbers_are_filled_in_after_the_lift():
    sets = [ReadSet(None, None, None, None, "sqt")]
    kept, _, asked, _ = answer_questions("sqt today", sets, ["squat", "62,5 kg", "5"])
    assert kept == [("squat", 62.5, 5)]
    assert ["Weight" in asked[1], "reps" in asked[2]] == [True, True]


@pytest.mark.parametrize(
    ("weight", "reps", "answers", "expected"),
    [
        (
            None,
            5,
            ["", "0", "-5", "abc", "100 lb", "1,000", "1.000", "1,00", "1001", "1000"],
            (1000, 5),
        ),
        (100, None, ["", "0", "-1", "5.5", "five", "1001", "9" * 5000, "1000"], (100, 1000)),
    ],
)
def test_unusable_numbers_are_asked_again(weight, reps, answers, expected):
    sets = [ReadSet("squat", weight, reps, None, "squat")]
    kept, _, _, shown = answer_questions("squat 100 x5", sets, answers)
    assert kept == [("squat", *expected)]
    assert shown.count("Please type") == len(answers) - 1


@pytest.mark.parametrize("answers", [["remove"], ["100", "remove"]])
def test_only_the_set_with_missing_numbers_is_removed(answers):
    sets = [ReadSet("squat", None, None, None, "squat"), ReadSet("bench", 80, 5, None, "bench")]
    kept, others, _, _ = answer_questions("squat, bench 80kg x5", sets, answers)
    assert (kept, others) == ([("bench", 80, 5)], [])


@pytest.mark.parametrize(("typed", "weight"), [("62.5", 62.5), ("62,5", 62.5), ("61.25kg", 61.25)])
def test_decimal_weights_are_accepted(typed, weight):
    kept, _, _, _ = answer_questions(
        "squat x5", [ReadSet("squat", None, 5, None, "squat")], [typed]
    )
    assert kept == [("squat", weight, 5)]


def check_sets(note, sets, answers, others=()):
    """Like answer_questions, but returns the whole sets."""
    left = list(answers)
    kept, _ = ask_about_sets(
        prepare_to_confirm(note, sets), others, lambda _: left.pop(0), lambda _: None
    )
    assert left == []
    return kept


def test_rpe_is_kept_when_missing_numbers_are_filled_in():
    [kept] = check_sets("squat @8.5", [ReadSet("squat", None, None, 8.5, "squat")], ["100", "5"])
    assert (kept.weight_kg, kept.reps, kept.rpe) == (100, 5, 8.5)


def test_questions_show_the_set_and_what_is_asked():
    sets = [ReadSet("squat", 100, 5, None, "squat"), ReadSet("bench", None, None, None, "bech")]
    _, _, asked, shown = answer_questions("squat 100kg x5, bech", sets, ["yes", "80", "5"])
    assert shown == (
        "\nSet 2 of 2: 'bech' (bench?), weight missing, reps missing\nIs 'bech' bench?"
        "\n\nSet 2 of 2: bench, weight missing, reps missing"
        "\n\nSet 2 of 2: bench, 80 kg, reps missing"
    )
    assert asked[1:] == ['Weight in kg, or "remove": ', 'Number of reps, or "remove": ']


def test_sets_keep_their_number_after_another_is_removed():
    sets = [ReadSet(None, None, None, None, "rower"), ReadSet("squat", None, 5, None, "squat")]
    _, _, _, shown = answer_questions("rower, squat x5", sets, ["other", "100"])
    assert "Set 2 of 2: squat, weight missing, 5 reps" in shown


def test_other_exercises_are_not_changed_in_place_or_listed_twice():
    others = ["planks"]
    sets = prepare_to_confirm("planks", [ReadSet(None, None, None, None, "planks")])
    _, names = ask_about_sets(sets, others, lambda _: "other", lambda _: None)
    assert names == ["planks"]
    sets = prepare_to_confirm("yoga", [ReadSet(None, None, None, None, "yoga")])
    _, names = ask_about_sets(sets, others, lambda _: "other", lambda _: None)
    assert (names, others) == (["planks", "yoga"], ["planks"])


def test_enter_repeats_the_weight_and_reps_of_the_set_before():
    sets = [ReadSet("squat", None, None, None, "squat")] * 3
    answers = ["", "90", "", "5", "", "", "95", ""]
    kept, _, asked, shown = answer_questions("squat 3 sets", sets, answers)
    assert kept == [("squat", 90, 5), ("squat", 90, 5), ("squat", 95, 5)]
    assert asked[1] == 'Weight in kg, or "remove": '
    assert asked[4] == 'Weight in kg, or Enter for 90 (or "remove"): '
    assert asked[5] == 'Number of reps, or Enter for 5 (or "remove"): '
    assert shown.count("Please type") == 2  # Enter on the first set, once for each number


def test_enter_never_repeats_a_value_from_another_lift():
    sets = [
        ReadSet("squat", None, 5, None, "squat"),
        ReadSet("bench", None, 5, None, "bench"),
        ReadSet("squat", None, 5, None, "squat"),
    ]
    answers = ["100", "", "80", ""]
    kept, _, asked, _ = answer_questions("squat, bench, squat x5", sets, answers)
    assert kept == [("squat", 100, 5), ("bench", 80, 5), ("squat", 100, 5)]
    assert "Enter" not in asked[1]


def test_enter_never_repeats_a_removed_set():
    sets = [ReadSet("squat", None, None, None, "squat")] * 2
    kept, _, asked, _ = answer_questions("squat", sets, ["90", "remove", "", "80", "5"])
    assert kept == [("squat", 80, 5)]
    assert "Enter" not in asked[2]


@pytest.mark.parametrize(
    ("numbers", "answers", "expected", "word"),
    [
        ((0, 5, 8), ["100"], (100, 5, 8), "weight"),
        ((-20, 5, None), ["100"], (100, 5, None), "weight"),
        ((1001, 5, None), ["100"], (100, 5, None), "weight"),
        ((100, 0, 8), ["5"], (100, 5, 8), "reps"),
        ((100, 1001, None), ["5"], (100, 5, None), "reps"),
        ((100, 5, 8.3), ["", "8.3", "11", "0", "8,5"], (100, 5, 8.5), "RPE"),
        ((100, 5, 0), ["none"], (100, 5, None), "RPE"),
        ((100, 5, 10.5), ["10"], (100, 5, 10), "RPE"),
    ],
)
def test_impossible_numbers_from_the_model_are_asked_about(numbers, answers, expected, word):
    note = f"squat {numbers}"
    sets = [ReadSet("squat", *numbers, "squat")]
    [kept] = check_sets(note, sets, answers)
    assert (kept.weight_kg, kept.reps, kept.rpe) == expected
    _, _, _, shown = answer_questions(note, sets, answers)
    assert f"The {word} can't be right." in shown


def test_a_typed_weight_is_not_marked_as_assumed_kg():
    [kept] = check_sets("squat 0x5", [ReadSet("squat", 0, 5, None, "squat")], ["100"])
    assert not kept.kg_assumed


def test_impossible_rpe_is_removed_with_its_set():
    assert check_sets("squat", [ReadSet("squat", 100, 5, 11, "squat")], ["remove"]) == []


def test_saved_answers_only_get_number_questions_where_the_note_has_no_such_number():
    asked = [
        case_id
        for case_id, case in CASES.items()
        if case_id != "t04"  # refused before there are sets
        for s in prepare_to_confirm(case["text"], read_form(case["answer"]).sets)
        if s.doubtful
    ]
    assert asked == ["t02"]  # "a bench single" never writes the 1


THREE_SETS = [
    ReadSet("squat", 100, 5, 8, "squat"),
    ReadSet("squat", 110, 3, None, "squat"),
    ReadSet("bench", 80, 6, None, "bench"),
]


def edit(answers, sets=None):
    """Edit with a script. The sets have no unit in the note, so kg is assumed."""
    if sets is None:
        sets = prepare_to_confirm("squat 100x5 @8, 110x3, bench 80x6", THREE_SETS)
    before, left, asked, shown = list(sets), list(answers), [], []

    def ask(prompt):
        asked.append(prompt)
        return left.pop(0)

    edited = edit_sets(sets, ask, shown.append)
    assert left == []
    assert sets == before  # the list that was passed in stays the same
    return edited, before, asked, shown


def test_done_changes_nothing():
    edited, before, asked, shown = edit([" DONE "])
    assert edited == before
    assert (len(asked), len(shown)) == (1, 1)


@pytest.mark.parametrize(
    ("what", "typed", "changes"),
    [
        ("weight", "92,5 kg", {"weight_kg": 92.5, "kg_assumed": False}),
        ("Reps", "4", {"reps": 4}),
        ("RPE", "8.5", {"rpe": 8.5}),
        ("rpe", "None", {"rpe": None}),
        ("lift", "Hammer Curls", {"lift": "hammer_curl"}),
        ("lift", "Romanian deadlift", {"lift": "romanian_deadlift"}),
    ],
)
def test_change_only_touches_one_value_of_one_set(what, typed, changes):
    edited, before, _, _ = edit(["change 1", what, typed, "done"])
    assert edited == [replace(before[0], **changes), *before[1:]]


def test_the_new_list_is_shown_after_a_change():
    _, _, asked, shown = edit(["change 2", "weight", "90", "done"])
    assert asked == [
        "\nchange 1, remove 1, or done: ",
        "Change what? lift, weight, reps or rpe: ",
        "Weight in kg: ",
        "\nchange 1, remove 1, or done: ",
    ]
    assert len(shown) == 2
    assert shown[1] == (
        "\n1. squat, 100 kg, 5 reps, RPE 8 (kg assumed)\n2. squat, 90 kg, 3 reps"
        "\n3. bench, 80 kg, 6 reps (kg assumed)"
    )


def test_remove_renumbers_the_other_sets():
    edited, before, _, shown = edit(["remove 1", "change 2", "reps", "7", "remove 1", "done"])
    assert edited == [replace(before[2], reps=7)]
    assert shown[1].startswith("\n1. squat, 110 kg") and "\n2. bench" in shown[1]


def test_editing_ends_when_the_last_set_is_removed():
    edited, _, _, shown = edit(["remove 3", "remove 2", "remove 1"])
    assert (edited, shown[-1]) == ([], "\nNo sets.")
    assert edit([], [])[0] == []


USAGE = 'Please type "change" or "remove" with a set number, or "done".'
FIELDS = "Nothing was changed. Please choose lift, weight, reps or rpe."
LIFT = "Nothing was changed. That isn't a tracked lift. Tracked lifts: bench, "
WEIGHT = "Nothing was changed. Please type a weight in kg above 0"
REPS = "Nothing was changed. Please type a whole number of reps"
RPE = "Nothing was changed. Please type an RPE from 1 to 10"


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        ([""], USAGE),
        (["remove"], USAGE),
        (["change"], USAGE),
        (["remove -1"], USAGE),
        (["remove 1 2"], USAGE),
        (["remove 0"], 'There is no set 0. Type the set number first, like "remove 1".'),
        (["remove 4"], 'There is no set 4. Type the set number first, like "remove 1".'),
        (["change 85"], 'There is no set 85. Type the set number first, like "change 1".'),
        (["change 1", ""], FIELDS),
        (["change 1", "date"], FIELDS),
        (["change 1", "lift", ""], LIFT),
        (["change 1", "lift", "front squat"], LIFT),
        (["change 1", "weight", ""], WEIGHT),
        (["change 1", "weight", "0"], WEIGHT),
        (["change 1", "weight", "1.000"], WEIGHT),
        (["change 1", "weight", "100 lb"], WEIGHT),
        (["change 1", "reps", ""], REPS),
        (["change 1", "reps", "5.5"], REPS),
        (["change 1", "reps", "none"], REPS),
        (["change 1", "rpe", ""], RPE),
        (["change 1", "rpe", "11"], RPE),
    ],
)
def test_a_mistake_changes_nothing_and_is_explained(mistake, message):
    edited, before, _, shown = edit([*mistake, "done"])
    assert edited == before
    assert len(shown) == 2  # the list once, then the explanation
    assert shown[1].startswith(message)


def test_a_change_settles_the_questions_about_that_value_only():
    note = "sqat 60x100kg"
    sets = prepare_to_confirm(note, [ReadSet("squat", 60, 100, None, "sqat")])
    [s], _, _, _ = edit(["change 1", "weight", "100", "done"], sets)
    assert (s.doubtful, s.lift_question) == (("reps",), sets[0].lift_question)
    [s], _, _, _ = edit(["change 1", "reps", "60", "change 1", "lift", "squat", "done"], [s])
    assert [(e.lift, e.weight_kg, e.reps) for e in sets_to_save([s])] == [("squat", 100, 60)]


TODAY = date(2026, 12, 28)  # a Monday
NOTE = "  squat 100kg x5\n\nfelt good "
ONE_SET = prepare_to_confirm(NOTE, [ReadSet("squat", 100, 5, None, "squat")])
SAVED_SET = ("squat", 100, 5)


@pytest.fixture
def conn():
    connection = connect(":memory:")
    yield connection
    connection.close()


def save(conn, answers, sets=ONE_SET, note=NOTE, others=()):
    """Answer the last screen with a script. An answer that is an error is raised."""
    left, asked, shown = list(answers), [], []

    def ask(prompt):
        asked.append(prompt)
        answer = left.pop(0)
        if isinstance(answer, type):
            raise answer
        return answer

    result = confirm_and_save(conn, note, list(sets), list(others), ask, shown.append, TODAY)
    assert left == []
    return result, asked, shown


def diary(conn):
    return [
        (s.date, s.notes, [(e.lift, e.weight_kg, e.reps) for e in s.sets])
        for s in list_sessions(conn)
    ]


def test_yes_saves_the_sets_and_the_exact_note_for_today(conn):
    session_id, asked, shown = save(conn, [" YES "], others=["planks"])
    assert diary(conn) == [("2026-12-28", NOTE, [SAVED_SET])]
    assert session_id == list_sessions(conn)[0].id
    assert asked == ["\nSave this? yes, date, edit or cancel: "]
    screen_text, saved = shown
    assert screen_text == (
        f"\nYour note: {NOTE}\n\nsquat, 1 set: 100 kg x 5\n"
        "Compare this with your note before you type yes.\n\n1. squat, 100 kg, 5 reps\n\n"
        "Other exercises (they stay only in your note): planks\n\n"
        "Date: Monday 2026-12-28 (today)"
    )
    assert saved == "Saved 1 set and your note for 2026-12-28."


@pytest.mark.parametrize("answer", ["", "y", "yes please", "save", "no"])
def test_anything_but_a_full_yes_saves_nothing_and_asks_again(conn, answer):
    result, _, shown = save(conn, [answer, "cancel"])
    assert (result, diary(conn)) == (None, [])
    assert shown[1].endswith("Nothing was saved yet. Please type yes, date, edit or cancel.")
    assert shown[-1] == "Nothing was saved."


@pytest.mark.parametrize("answers", [[KeyboardInterrupt], ["date", KeyboardInterrupt]])
def test_ctrl_c_saves_nothing(conn, answers):
    with pytest.raises(KeyboardInterrupt):
        save(conn, answers)
    assert diary(conn) == []


@pytest.mark.parametrize(
    ("old_sets", "old_note", "there"),
    [
        ([SetEntry("bench", 80, 6)], "old\n", "1 set and a note"),
        ([SetEntry("bench", 80, 6)] * 2, "", "2 sets"),
        ([], "old", "a note"),
    ],
)
def test_a_day_that_has_something_is_added_to(conn, old_sets, old_note, there):
    add_session(conn, "2026-12-27", old_sets, old_note)
    _, _, shown = save(conn, ["date", "2026-12-27", "yes"])
    joined = f"{old_note}\n{NOTE}" if old_note else NOTE
    old = [("bench", 80, 6)] * len(old_sets)
    assert diary(conn) == [("2026-12-27", joined, [*old, SAVED_SET])]
    assert "already has" not in shown[0]
    assert shown[1].endswith(
        f"Date: Sunday 2026-12-27\nThis day already has {there}."
        " That stays, and the new sets and note are added after it."
    )


@pytest.mark.parametrize(
    ("typed", "reason"),
    [
        ("2026-02-30", "a real date"),
        ("20261227", "a real date"),
        ("27-12-2026", "a real date"),
        ("", "a real date"),
        ("2026-12-29", "in the future"),
    ],
)
def test_a_refused_date_keeps_the_old_one(conn, typed, reason):
    _, _, shown = save(conn, ["date", "2026-12-26", "date", typed, "yes"])
    assert [row[0] for row in diary(conn)] == ["2026-12-26"]
    assert "Date: Saturday 2026-12-26\n\nThe date was not changed. " in shown[2]
    assert reason in shown[2]


def test_the_date_can_be_changed_back_to_today(conn):
    _, _, shown = save(conn, ["date", "2026-12-27", "date", "2026-12-28", "yes"])
    assert [row[0] for row in diary(conn)] == ["2026-12-28"]
    assert "(today)" not in shown[1] and "(today)" in shown[2]


def test_a_refused_set_can_be_corrected_and_then_saved(conn):
    note = "squat 100kg"
    sets = prepare_to_confirm(note, [ReadSet("squat", 100, None, None, "squat")])
    answers = ["yes", "edit", "change 1", "reps", "5", "done", "yes"]
    _, _, shown = save(conn, answers, sets, note)
    assert shown[1].endswith("Nothing was saved. Set 1: the weight or reps are missing.")
    assert diary(conn) == [("2026-12-28", note, [SAVED_SET])]


def test_the_lift_lines_follow_an_edit(conn):
    note = "bench 70kg 8, 8, 7"
    sets = prepare_to_confirm(note, [ReadSet("bench", 70, 8, None, "bench")] * 3)
    answers = ["edit", "change 3", "reps", "7", "done", "edit", "remove 1", "done", "cancel"]
    _, _, shown = save(conn, answers, sets, note)
    lines = [text.splitlines()[3] for text in shown if text.startswith("\nYour note:")]
    assert lines == [
        "bench, 3 sets: 70 kg x 8, 8, 8",
        "bench, 3 sets: 70 kg x 8, 8, 7",
        "bench, 2 sets: 70 kg x 8, 7",
    ]


def test_only_the_note_is_saved_when_no_sets_are_left(conn):
    add_session(conn, "2026-12-27", [SetEntry("bench", 80, 6)], "old")
    answers = ["edit", "remove 1", "edit", "date", "2026-12-27", "yes"]
    _, asked, shown = save(conn, answers)
    assert diary(conn) == [("2026-12-27", f"old\n{NOTE}", [("bench", 80, 6)])]
    assert asked[-1] == "\nSave this? yes, date or cancel: "
    assert any(text.endswith("Only your note will be saved.") for text in shown)
    assert "Compare this" in shown[0] and "Compare this" not in shown[-2]
    assert "Please type yes, date or cancel." in shown[-3]
    assert shown[-2].endswith("That stays, and only your new note is added after it.")
    assert shown[-1] == "Saved your note for 2026-12-27."


@pytest.mark.parametrize(
    ("lock", "can_look"),
    [
        (["BEGIN IMMEDIATE"], True),
        (["BEGIN EXCLUSIVE"], False),
        # Only reading, which lets the sets be written but not the final commit.
        (["BEGIN", "SELECT * FROM sessions"], True),
    ],
)
def test_a_locked_diary_keeps_the_corrections_and_saves_once(tmp_path, lock, can_look):
    conn, other = connect(tmp_path / "test.db"), connect(tmp_path / "test.db")
    conn.execute("PRAGMA busy_timeout = 0")
    for command in lock:
        other.execute(command).fetchall()
    answers = iter(["edit", "change 1", "weight", "90", "done", "yes", "yes"])
    prompts, shown = [], []

    def ask(prompt):
        if "Nothing was saved." in shown[-1]:  # the first yes failed
            other.rollback()
            assert diary(other) == []
        prompts.append(prompt)
        return next(answers)

    confirm_and_save(conn, NOTE, ONE_SET, [], ask, shown.append, TODAY)
    assert len(prompts) == 7
    assert shown[-2].endswith(
        "Nothing was saved. The diary is in use by another program."
        " Close it there, then type yes again."
    )
    assert ("Couldn't check what is already on this day." in shown[0]) == (not can_look)
    assert diary(other) == [("2026-12-28", NOTE, [("squat", 90, 5)])]
    conn.close()
    other.close()


def test_the_id_of_the_saved_session_is_returned(conn):
    other_id = add_session(conn, "2026-12-01", [])
    session_id, _, _ = save(conn, ["yes"])
    assert session_id != other_id
    assert [s.id for s in list_sessions(conn) if s.date == "2026-12-28"] == [session_id]


def test_the_date_is_today_by_default(conn, monkeypatch):
    class FixedDate(date):
        @classmethod
        def today(cls):
            return cls(2026, 3, 4)

    monkeypatch.setattr(add, "date", FixedDate)
    confirm_and_save(conn, NOTE, ONE_SET, [], lambda _: "yes", lambda _: None)
    assert [row[0] for row in diary(conn)] == ["2026-03-04"]


def test_a_diary_that_cannot_be_written_is_explained(conn):
    conn.execute("PRAGMA query_only = ON")
    _, _, shown = save(conn, ["yes", "cancel"])
    assert diary(conn) == []
    assert shown[1].endswith("Nothing was saved. Attempt to write a readonly database.")


@pytest.mark.parametrize("name", ["SQLITE_BUSY", "SQLITE_BUSY_SNAPSHOT", "SQLITE_LOCKED"])
def test_every_kind_of_lock_gets_the_same_advice(conn, monkeypatch, name):
    error = sqlite3.OperationalError("locked")
    error.sqlite_errorname = name

    def fail(*_):
        raise error

    monkeypatch.setattr(add, "add_to_day", fail)
    _, _, shown = save(conn, ["yes", "cancel"])
    assert shown[1].endswith("Close it there, then type yes again.")


def test_an_explanation_never_ends_with_two_full_stops():
    connection = connect(":memory:")
    connection.close()
    _, _, shown = save(connection, ["yes", "cancel"])
    assert shown[1].endswith("Nothing was saved. Cannot operate on a closed database.")


# From here on: the whole command, with a script instead of the keyboard and the model.
CLEAR_FORM = {
    "sets": [
        {"name": "squat", "lift": "squat", "weight": 100, "reps": 5, "set_count": 1, "rpe": None}
    ],
    "other_exercises": [],
}


class Command:
    def __init__(self, path, monkeypatch, capsys):
        self.path, self.monkeypatch, self.capsys = path, monkeypatch, capsys
        self.events = []  # the order in which things happened
        self.read = []  # the notes the model got
        monkeypatch.setattr(add, "DEFAULT_DB_PATH", path)
        monkeypatch.setattr(add, "_drop_waiting_input", lambda: self.events.append("drop"))

    def run(self, typed, form=CLEAR_FORM, arguments=()):
        """Return what was shown and the message it stopped with, or None if it just ended.

        The form is what the model answers, or a list with one answer for each attempt.
        """
        left, forms = list(typed), list(form) if isinstance(form, list) else [form]

        def type_next(prompt=""):
            self.events.append(prompt or "note")
            answer = left.pop(0)
            if isinstance(answer, type):
                raise answer
            return answer

        def read(note):
            self.events.append("model")
            self.read.append(note)
            answer = forms.pop(0)
            if isinstance(answer, (Exception, type)):
                raise answer
            return answer

        self.monkeypatch.setattr("builtins.input", type_next)
        self.monkeypatch.setattr(add, "fill_in_form", read)
        stopped = None
        try:
            add.main(list(arguments))
        except SystemExit as error:
            stopped = error.code
        assert left == []
        return self.capsys.readouterr().out, stopped

    def saved(self):
        conn = connect(self.path)
        try:
            return [(notes, sets) for _, notes, sets in diary(conn)]
        finally:
            conn.close()


@pytest.fixture
def command(tmp_path, monkeypatch, capsys):
    return Command(tmp_path / "own.db", monkeypatch, capsys)


def test_a_clear_note_only_needs_a_yes(command):
    shown, stopped = command.run(["  squat 100kg x5", "", "felt good ", " DONE", "yes"])
    assert stopped is None
    assert command.saved() == [("  squat 100kg x5\n\nfelt good ", [SAVED_SET])]
    assert shown.startswith(f"Your diary: {command.path}\n")
    # Waiting input is dropped after the model has answered and before the first question.
    assert command.events[-3:] == [
        "model",
        "drop",
        "\nSave this? yes, date, edit or cancel: ",
    ]


def test_the_questions_come_before_the_last_screen(command):
    case = CASES["t10"]
    shown, _ = command.run([case["text"], "done", "other", "yes"], case["answer"])
    assert command.saved() == [(case["text"], [("lat_pulldown", 52.5, 8)])]
    assert "Other exercises (they stay only in your note): rowing machine" in shown


def test_another_diary_can_be_used_and_a_fake_one_is_labelled(command, tmp_path):
    path = tmp_path / "fake.db"
    conn = connect(path)
    mark_as_fake(conn)
    shown, _ = command.run(["squat 100kg x5", "done", "yes"], arguments=["--diary", str(path)])
    assert shown.startswith(f"FAKE diary: {path}\n")
    assert [row[1:] for row in diary(conn)] == [("squat 100kg x5", [SAVED_SET])]
    conn.close()
    assert not command.path.exists()


def test_a_file_that_is_not_a_diary_is_refused_and_not_changed(command, tmp_path):
    # Other programs, some with the same table names. The last three only lack one thing.
    sessions = "CREATE TABLE sessions (id, session_date, notes);"
    sets = "CREATE TABLE sets (id, session_id, set_number, lift, weight_kg, reps, rpe);"
    lifts = "CREATE TABLE lifts (name);"
    others = {
        "recipes.db": "CREATE TABLE recipes (name)",
        "one_table.db": sessions,
        "app.db": "CREATE TABLE sessions (id, started); CREATE TABLE sets (id, lift)",
        "no_rpe.db": sessions + lifts + sets.replace(", rpe", ""),
        "no_notes.db": sessions.replace(", notes", "") + lifts + sets,
        "no_lifts.db": sessions + sets,
    }
    for name, tables in others.items():
        other = sqlite3.connect(tmp_path / name)
        other.executescript(tables)
        other.close()
    (tmp_path / "empty.db").touch()
    (tmp_path / "text.txt").write_text("squat 100kg x5" * 100, encoding="utf-8")
    for name in (*others, "empty.db", "text.txt"):
        path = tmp_path / name
        before = path.read_bytes()
        assert (
            command.run([], arguments=["--diary", str(path)])[1] == f"This is not a diary: {path}"
        )
        assert path.read_bytes() == before
    assert "not a diary" in command.run([], arguments=["--diary", str(tmp_path)])[1]


def test_a_missing_file_is_refused_and_not_created(command, tmp_path):
    path = tmp_path / "typo.db"
    assert "no such file" in command.run([], arguments=["--diary", str(path)])[1]
    assert not path.exists()


@pytest.mark.parametrize("lock", ["BEGIN IMMEDIATE", "BEGIN EXCLUSIVE"])
@pytest.mark.parametrize("named", [True, False])
def test_a_locked_diary_stops_before_the_note_is_typed(command, monkeypatch, lock, named):
    other = connect(command.path)
    other.execute(lock)
    real_connect = sqlite3.connect
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: real_connect(*a, **k, timeout=0))
    _, stopped = command.run([], arguments=["--diary", str(command.path)] if named else [])
    assert stopped == "Can't open the diary. The diary is in use by another program."
    other.close()


@pytest.mark.parametrize("typed", [["done"], ["", "  ", "done"]])
def test_an_empty_note_never_reaches_the_model(command, typed):
    shown, stopped = command.run([*typed, KeyboardInterrupt])
    assert "Can't use this note: It is empty.\n\nType the note again" in shown
    assert (stopped, command.read, command.saved()) == ("\nNothing was saved.", [], [])


@pytest.mark.parametrize("note", ["squat 225 lb x5", "bench 12 stone x5"])
def test_pounds_and_stone_never_reach_the_model(command, note):
    shown, stopped = command.run([note, "done", KeyboardInterrupt])
    assert "Can't use this note: The diary only takes kg." in shown
    assert (stopped, command.read, command.saved()) == ("\nNothing was saved.", [], [])


@pytest.mark.parametrize(
    ("form", "problem"),
    [
        (ModelError("the answer got cut off"), "the answer got cut off\n"),
        ({"sets": []}, "the form must have two lists"),
        (CASES["t04"]["answer"], "their sets would be lost: chest flys.\n"),
    ],
)
def test_after_an_unusable_answer_the_note_can_be_typed_again(command, form, problem):
    typed = ["squat 100kg five", "done", "squat 100kg x5", "done", "yes"]
    shown, stopped = command.run(typed, [form, CLEAR_FORM])
    assert stopped is None
    assert "Can't use this note: " in shown and problem in shown
    assert command.read == ["squat 100kg five", "squat 100kg x5"]
    assert command.events.count("drop") == 2
    assert command.saved() == [("squat 100kg five\nsquat 100kg x5", [SAVED_SET])]


@pytest.mark.parametrize("before", [[], ["squat 100 lb x5", "done"]])
def test_without_ollama_it_stops_at_any_attempt(command, before):
    problem = ModelUnavailable("Run: ollama pull m")
    _, stopped = command.run([*before, "squat 100kg x5", "done"], problem)
    assert stopped == (
        "Nothing was saved. Problem: Run: ollama pull m\n"
        "Copy your note from above if you want to try again."
    )
    assert command.events[-1] == "drop"
    assert command.saved() == []


def test_every_version_is_shown_and_saved_oldest_first(command):
    typed = ["squat 225 lb x5-6", "done", "done", " squat 16 stone x5", "", "done"]
    shown, _ = command.run([*typed, "squat 100kg x5", "done", "yes"])
    assert command.read == ["squat 100kg x5"]
    versions = "squat 225 lb x5-6\n squat 16 stone x5\n"
    assert (
        f"\nEarlier versions, saved above your note:\n{versions}\n\n"
        "Your note: squat 100kg x5\n\nsquat, 1 set: 100 kg x 5\n"
        "Compare this with your note before you type yes.\n\n1. squat, 100 kg, 5 reps\n\nDate: "
    ) in shown  # and no reminder about the 5-6 of an earlier version
    assert command.saved() == [(f"{versions}\nsquat 100kg x5", [SAVED_SET])]


def test_the_same_version_is_saved_once(command):
    # As after a timeout, when the same note can work the second time.
    note, other = "squat 100kg x5", "squat 100 kg for 5"
    typed = [note, "done", other, "done", note, "done", "yes"]
    shown, _ = command.run(typed, [ModelError("no answer"), ModelError("no answer"), CLEAR_FORM])
    assert command.read == [note, other, note]
    assert command.saved() == [(f"{other}\n{note}", [SAVED_SET])]
    typed = [note, "done", note, "done", "yes"]
    shown, _ = command.run(typed, [ModelError("no answer"), CLEAR_FORM])
    assert "Earlier versions" not in shown


def test_numbers_of_an_earlier_version_are_not_trusted(command):
    form = {"sets": [CLEAR_FORM["sets"][0] | {"weight": 110}], "other_exercises": []}
    typed = ["squat 110 lb x5", "done", "squat 100kg x5", "done", "100", "yes"]
    shown, _ = command.run(typed, form)
    assert "Please check the weight" in shown
    assert command.saved()[0][1] == [SAVED_SET]


def test_the_unit_of_an_earlier_version_does_not_count(command):
    typed = ["squat 100kg x5", "done", "squat 100 x5", "done", "cancel"]
    shown, _ = command.run(typed, [ModelError("no answer"), CLEAR_FORM])
    assert "(kg assumed)" in shown


@pytest.mark.parametrize("stop", [KeyboardInterrupt, EOFError])
@pytest.mark.parametrize("typed", [[], ["squat 100kg x5"]])
def test_stopping_while_retyping_saves_nothing(command, stop, typed):
    _, stopped = command.run(["squat 225 lb x5", "done", *typed, stop])
    assert (stopped, command.saved()) == ("\nNothing was saved.", [])


@pytest.mark.parametrize("function", ["_open_diary", "list_sessions"])
def test_stopping_while_the_diary_opens(command, monkeypatch, function):
    def interrupted(_):
        raise KeyboardInterrupt

    monkeypatch.setattr(add, function, interrupted)
    assert command.run([]) == ("", "\nNothing was saved.")


@pytest.mark.parametrize("stop", [KeyboardInterrupt, EOFError])
@pytest.mark.parametrize("typed", [[], ["squat 100kg x5"], ["squat 100kg x5", "done"]])
def test_stopping_at_any_question_saves_nothing(command, stop, typed):
    assert command.run([*typed, stop])[1] == "\nNothing was saved."
    assert command.saved() == []


def test_stopping_while_the_model_reads_saves_nothing(command):
    _, stopped = command.run(["squat 100kg x5", "done"], KeyboardInterrupt)
    assert stopped == "\nNothing was saved."


def test_stopping_just_after_saving_says_so(command, monkeypatch):
    def interrupted(*args, **others):
        confirm_and_save(*args, **others)
        raise KeyboardInterrupt

    monkeypatch.setattr(add, "confirm_and_save", interrupted)
    _, stopped = command.run(["squat 100kg x5", "done", "yes"])
    assert stopped.startswith("\nStopped. The diary has a new entry, probably this one.")
    assert len(command.saved()) == 1


def test_stopping_says_so_if_the_diary_cannot_be_checked(command, monkeypatch):
    answers = [[]]  # the first look works

    def look(_):
        if answers:
            return answers.pop()
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(add, "list_sessions", look)
    _, stopped = command.run([KeyboardInterrupt])
    assert stopped == "\nStopped. Couldn't check whether your entry was saved."


def test_a_diary_that_fails_just_after_opening_is_explained(command, monkeypatch):
    def fail(_):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(add, "list_sessions", fail)
    assert command.run([])[1] == "Can't open the diary. Disk I/O error."


def test_input_that_is_not_text_is_explained(command):
    class NotText(UnicodeDecodeError):
        def __init__(self):
            super().__init__("utf-8", b"\xff", 0, 1, "invalid start byte")

    assert command.run([NotText])[1] == "Your input can't be read as text. Nothing was saved."


def test_exercises_the_model_calls_other_are_shown(command):
    form = CLEAR_FORM | {"other_exercises": ["planks"]}
    shown, _ = command.run(["squat 100kg x5, planks", "done", "yes"], form)
    assert "Other exercises (they stay only in your note): planks" in shown


def test_unusual_characters_do_not_stop_redirected_output(command, monkeypatch):
    # As on Windows when the output goes to a file.
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(io.BytesIO(), encoding="cp1252"))
    note = "squat 100kg x5 \u2192 \U0001f4aa"
    assert command.run([note, "done", "yes"])[1] is None
    assert command.saved() == [(note, [SAVED_SET])]


@pytest.mark.parametrize(("in_a_terminal", "left"), [(True, ""), (False, "yes\r")])
def test_waiting_keys_are_only_dropped_in_a_terminal(monkeypatch, in_a_terminal, left):
    waiting = list("yes\r")
    keyboard = SimpleNamespace(kbhit=lambda: bool(waiting), getwch=lambda: waiting.pop(0))
    monkeypatch.setitem(sys.modules, "msvcrt", keyboard)
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: in_a_terminal))
    add._drop_waiting_input()
    assert "".join(waiting) == left


def rows(count, *weights, name="incline bench", lift="incline_bench", reps=8, rpe=None):
    """The same number of sets at each weight, as the model gives them."""
    return [ReadSet(lift, w, reps, rpe, name) for w in weights for _ in range(count)]


def check_counts(sets, typed):
    """Return the weights that are left and everything that was shown."""
    note = "incline bench, leg curl, reps 8 10, rpe 7 9, 30 32.5 35 40"
    left, shown = list(typed), []
    kept = ask_about_set_counts(
        prepare_to_confirm(note, sets), lambda prompt: left.pop(0), shown.append
    )
    assert left == []
    return [s.weight_kg for s in kept], shown


def test_one_set_at_each_weight_can_be_chosen():
    weights, shown = check_counts(rows(3, 30, 32.5, 35), ["1"])
    assert weights == [30, 32.5, 35]
    [question] = shown
    assert question == (
        "\nincline bench, 8 reps at 30, 32.5 and 35 kg. Did you do:\n"
        "1. 3 sets, one at each weight\n"
        "2. 3 sets at each weight (9 sets)"
    )


def test_all_sets_at_each_weight_can_be_chosen():
    assert check_counts(rows(2, 30, 35), ["2"])[0] == [30, 30, 35, 35]


def test_the_set_count_question_waits_for_1_or_2():
    weights, shown = check_counts(rows(2, 30, 35), ["", "yes", " 1 "])
    assert weights == [30, 35]
    assert shown[1:] == ["Please type 1 or 2."] * 2


def test_only_the_unclear_sets_change():
    curls = rows(3, 40, name="leg curl", lift="leg_curl")
    sets = [*curls, *rows(3, 30, 32.5, 35), *curls]
    assert check_counts(sets, ["1"])[0] == [40] * 3 + [30, 32.5, 35] + [40] * 3


def test_the_same_weights_twice_are_two_questions():
    weights, _ = check_counts(rows(2, 30, 35, 30, 35), ["2", "1"])
    assert weights == [30, 30, 35, 35, 30, 35]


@pytest.mark.parametrize(
    "sets",
    [
        [],
        rows(1, 30),
        rows(1, 30, 35),
        rows(3, 30),
        rows(3, 30, 35),  # 3 sets but 2 weights
        rows(2, 30, 32.5, 35),
        rows(2, 30) + rows(3, 35),
        rows(2, 30) + rows(2, 35, reps=10),
        rows(2, 30, rpe=7) + rows(2, 35, rpe=9),
        rows(2, 30) + rows(2, 35, name="leg curl"),
        rows(2, 30) + rows(2, 35, lift="leg_curl"),
        rows(2, 30, None),
    ],
)
def test_other_sets_need_no_set_count_question(sets):
    assert check_counts(sets, []) == ([s.weight for s in sets], [])


def test_the_set_count_question_comes_first_and_the_answer_is_saved(command):
    row = CLEAR_FORM["sets"][0] | {"reps": 8, "set_count": 3}
    form = {"sets": [row | {"weight": w} for w in (60, 70, 80)], "other_exercises": []}
    note = "squat 3x8 60kg 70kg 80kg"
    shown, _ = command.run([note, "done", "1", "yes"], form)
    assert command.saved() == [(note, [("squat", w, 8) for w in (60, 70, 80)])]
    assert shown.index("Did you do:") < shown.index("Your note:")
    assert command.events.index("drop") < command.events.index("Type 1 or 2: ")


def test_the_set_count_question_comes_before_the_lift_question(command):
    row = CLEAR_FORM["sets"][0] | {"name": "sqt", "lift": None, "reps": 8, "set_count": 2}
    form = {"sets": [row | {"weight": w} for w in (60, 70)], "other_exercises": []}
    shown, _ = command.run(["sqt 2x8 60kg 70kg", "done", "1", "squat", "yes"], form)
    assert shown.index("Did you do:") < shown.index("Which lift is 'sqt'?")
    assert [sets for _, sets in command.saved()] == [[("squat", 60, 8), ("squat", 70, 8)]]
