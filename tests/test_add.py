import json

import pytest

from gym_diary.add import describe
from gym_diary.entry import ReadSet, prepare_to_confirm, read_form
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
