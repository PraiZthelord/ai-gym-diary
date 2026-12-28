import json
from dataclasses import replace
from datetime import date

import pytest

from gym_diary.add import ask_about_sets, confirm_and_save, describe, edit_sets
from gym_diary.db import connect
from gym_diary.diary import SetEntry, add_session, list_sessions
from gym_diary.entry import ReadSet, prepare_to_confirm, read_form, sets_to_save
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

1. 'shoulder felt weird so I skipped bench and went home' (which lift?), \
weight missing, reps missing""",
        ),
        (
            "p08",
            """\
Your note: squat 62.5x6, 72.5x4, then leg curls 3x12 at 35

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

1. 'bech pres' (overhead press?), 47.5 kg, 4 reps""",
        ),
        (
            "p20",
            """\
Your note: calf raises 3x20 and planks, nothing else

1. 'calf raises' (which lift?), weight missing, 20 reps
2. 'calf raises' (which lift?), weight missing, 20 reps
3. 'calf raises' (which lift?), weight missing, 20 reps

Other exercises (they stay only in your note): planks""",
        ),
        (
            "t10",
            """\
Your note: rowing machine 10 min, then lat pulldown 52.5kg for 8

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
        f"Your note: {note}\n\n1. 'bech pres' (bench?), 80 kg, 5 reps\n\n"
        "Other exercises (they stay only in your note): planks and dips, abs"
    )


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
        f"\nYour note: {NOTE}\n\n1. squat, 100 kg, 5 reps\n\n"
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


def test_only_the_note_is_saved_when_no_sets_are_left(conn):
    add_session(conn, "2026-12-27", [SetEntry("bench", 80, 6)], "old")
    answers = ["edit", "remove 1", "edit", "date", "2026-12-27", "yes"]
    _, asked, shown = save(conn, answers)
    assert diary(conn) == [("2026-12-27", f"old\n{NOTE}", [("bench", 80, 6)])]
    assert asked[-1] == "\nSave this? yes, date or cancel: "
    assert any(text.endswith("Only your note will be saved.") for text in shown)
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
