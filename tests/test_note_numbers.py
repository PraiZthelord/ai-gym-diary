import pytest

from gym_diary.add import ask_about_sets, describe
from gym_diary.entry import ReadSet, prepare_to_confirm, sets_to_save
from gym_diary.note_numbers import doubtful_numbers

WEIGHT, REPS, RPE = "weight_kg", "reps", "rpe"


@pytest.mark.parametrize(
    ("note", "numbers"),
    [
        ("squat 100kg x5", (100, 5, None)),
        ("squat 100x5 @8.5", (100, 5, 8.5)),
        ("squat 3x5 62,5 kg", (62.5, 5, None)),
        ("squat 100kgx5", (100, 5, None)),
        ("squat 100kg 5,5,4", (100, 4, None)),
        ("squat 100kg - 5 reps", (100, 5, None)),
        ("squat 82.5,85,90 x3", (82.5, 3, None)),
        ("hammer curls 10kg x10", (10, 10, None)),
        ("squat", (None, None, None)),
        ("bench 3x5 - 100kg", (100, 5, None)),
        ("bench 5 - 100kg", (100, 5, None)),
        ("bench 3x5 - 100kg - rpe 8", (100, 5, 8)),
        ("squat 80,100,120kg x5", (80, 5, None)),
        ("squat 100kg 8,6", (100, 8, None)),
        ("squat 3x5 100kg", (100, 5, None)),
        ("squat 5 rpe 8 100kg", (100, 5, 8)),
        ("squat 100kg x5 with 2 plates a side", (100, 5, None)),
    ],
)
def test_clear_numbers_are_trusted(note, numbers):
    assert doubtful_numbers(note, *numbers) == ()


@pytest.mark.parametrize(
    ("note", "numbers", "doubtful"),
    [
        ("bench 1.000 kg x5", (1, 5, None), (WEIGHT,)),
        ("bench 1,000 kg x5", (1000, 5, None), (WEIGHT,)),
        ("bench 1.00 kg x5", (1, 5, None), (WEIGHT,)),
        ("squat 1.250 kg x3", (1250, 3, None), (WEIGHT,)),
        ("squat 3 sets 100kg", (100, 10, None), (REPS,)),
        ("squat 100kg for 5.5 reps", (100, 5, None), (REPS,)),
        ("squat 60x100kg", (60, 100, None), (WEIGHT, REPS)),
        ("squat x5", (100, 5, 8), (WEIGHT, RPE)),
        ("bench 1 000 kg x5", (1, 5, None), (WEIGHT,)),
        ("bench 1,250.5kg x5", (1, 5, None), (WEIGHT,)),
        ("bench 1,000,000 x5", (1, 5, None), (WEIGHT,)),
        ("bench .5kg x5", (5, 5, None), (WEIGHT,)),
        ("bench 1.000 kg, 1 set of 5", (1, 5, None), (WEIGHT,)),
        ("squat 2 plates x5", (2, 5, None), (WEIGHT,)),
        ("squat 2platesx5", (2, 5, None), (WEIGHT,)),
        ("squat 2-plate x5", (2, 5, None), (WEIGHT,)),
    ],
)
def test_other_numbers_must_be_checked(note, numbers, doubtful):
    assert doubtful_numbers(note, *numbers) == doubtful


@pytest.mark.parametrize("note", ["bench 12 stone x5", "bench 1 stone", "12stonex5", "11st x5"])
def test_stone_is_refused(note):
    with pytest.raises(ValueError, match="only takes kg"):
        prepare_to_confirm(note, [ReadSet("squat", 2, 5, None, "squat")])


@pytest.mark.parametrize(
    "note", ["squat 100kg x5, stone cold", "1st set squat 100kg x5", "21st squat 100kg x5"]
)
def test_kg_notes_with_those_words_are_fine(note):
    assert len(prepare_to_confirm(note, [ReadSet("squat", 100, 5, None, "squat")])) == 1


def run(note, sets, answers):
    left, asked, shown = list(answers), [], []

    def ask(prompt):
        asked.append(prompt)
        return left.pop(0)

    checked, _ = ask_about_sets(prepare_to_confirm(note, sets), [], ask, shown.append)
    assert left == []
    return checked, asked, "\n".join(shown)


def test_doubtful_numbers_are_marked_and_cannot_be_saved_unchecked():
    note = "squat 60x100kg @8"
    sets = prepare_to_confirm(note, [ReadSet("squat", 60, 100, 9, "squat")])
    assert describe(note, sets, []).endswith("1. squat, 60 kg?, 100 reps?, RPE 9?")
    with pytest.raises(ValueError, match="set 1: please check the numbers"):
        sets_to_save(sets)


def test_a_doubtful_number_can_be_accepted_or_corrected():
    sets = [ReadSet("squat", 60, 100, None, "squat")]
    checked, asked, shown = run("squat 60x100kg", sets, ["", "100", "60"])
    assert asked[0] == 'Weight in kg, "yes" for 60, or "remove": '
    assert "Please check the weight: it isn't clear in your note." in shown
    assert [(e.weight_kg, e.reps) for e in sets_to_save(checked)] == [(100, 60)]
    checked, _, _ = run("squat 60x100kg", sets, ["YES", "yes"])
    assert [(e.weight_kg, e.reps) for e in sets_to_save(checked)] == [(60, 100)]


def test_yes_is_not_an_answer_for_a_missing_or_impossible_number():
    checked, asked, _ = run(
        "squat 0kg", [ReadSet("squat", 0, None, None, "squat")], ["yes", "90", "yes", "5"]
    )
    assert [(s.weight_kg, s.reps) for s in checked] == [(90, 5)]
    assert not any('"yes"' in prompt for prompt in asked)


def test_enter_repeats_a_checked_answer_on_the_next_doubtful_set():
    sets = [ReadSet("squat", 100, 10, None, "squat")] * 2
    checked, asked, _ = run("squat 2 sets 100kg", sets, ["8", ""])
    assert [s.reps for s in checked] == [8, 8]
    assert asked[1] == 'Number of reps, "yes" for 10, or Enter for 8 (or "remove"): '


def test_enter_repeats_a_value_from_the_note():
    sets = [ReadSet("squat", 90, 5, None, "squat"), ReadSet("squat", None, 5, None, "squat")]
    checked, _, _ = run("squat 90kg x5, x5", sets, [""])
    assert [s.weight_kg for s in checked] == [90, 90]


def test_enter_replaces_an_impossible_value():
    sets = [ReadSet("squat", 90, 5, None, "squat"), ReadSet("squat", 0, 5, None, "squat")]
    checked, _, _ = run("squat 90kg x5, 0kg x5", sets, [""])
    assert [s.weight_kg for s in checked] == [90, 90]


def test_rpe_never_offers_enter():
    sets = [ReadSet("squat", 90, 5, 8, "squat"), ReadSet("squat", 90, 5, 11, "squat")]
    checked, asked, _ = run("squat 90kg x5 @8, x5 @11", sets, ["", "9"])
    assert [s.rpe for s in checked] == [8, 9]
    assert "Enter" not in asked[0]


@pytest.mark.parametrize("typed", ["1,250", "1.005", "1.250"])
def test_typed_weights_with_three_decimals_are_refused(typed):
    checked, _, _ = run("squat x5", [ReadSet("squat", None, 5, None, "squat")], [typed, "125"])
    assert [s.weight_kg for s in checked] == [125]


def test_other_exercise_over_two_lines_is_listed_once():
    sets = prepare_to_confirm("cable\nrows", [ReadSet(None, None, None, None, "cable\nrows")])
    _, others = ask_about_sets(sets, ["cable\nrows"], lambda _: "other", lambda _: None)
    assert others == ["cable rows"]


@pytest.mark.parametrize(
    ("note", "reminder"),
    [
        ("bench 100kg x5-6", '"5-6"'),
        ("bench 100kg x 5 - 6 - rpe 8", '"5 - 6"'),
        ("bench 100kg x5\u20136", '"5\u20136"'),
        ("bench 62.5-67,5kg x5", '"62.5-67,5"'),
        # Only one line, even with two ranges. A needless reminder is harmless.
        ("bench 100kg x5-6, rest 3-5 min", '"5-6", "3-5"'),
    ],
)
def test_one_reminder_points_out_numbers_with_a_dash(note, reminder):
    sets = prepare_to_confirm(note, [ReadSet("bench", None, None, None, "bench")])
    shown = describe(note, sets, ["planks"])
    assert shown.endswith(f"planks\n\nPlease check: your note says {reminder}.")
    assert shown.count("Please check") == 1


@pytest.mark.parametrize("note", ["bench 100kg x5", "close-grip bench 100kg - x5", "T-bar 3x5"])
def test_other_notes_get_no_reminder(note):
    assert "Please check" not in describe(note, [], [])


@pytest.mark.parametrize("reps", [5, 6])
def test_a_rep_range_is_pointed_out_but_not_asked_about(reps):
    note, sets = "squat 100kg x5-6", [ReadSet("squat", 100, reps, None, "squat")]
    checked, asked, _ = run(note, sets, [])
    assert ([s.reps for s in checked], asked) == ([reps], [])
    assert describe(note, checked, []).endswith('Please check: your note says "5-6".')


def test_a_rest_range_is_not_asked_about():
    _, asked, _ = run("squat 100kg x5, rest 3-5 min", [ReadSet("squat", 100, 5, None, "squat")], [])
    assert asked == []
