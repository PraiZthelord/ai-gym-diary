from dataclasses import replace

import pytest

from gym_diary.diary import SetEntry
from gym_diary.entry import (
    FORM_SCHEMA,
    FormError,
    LostLiftError,
    ReadNote,
    ReadSet,
    confirm_lift,
    mentions_pounds,
    prepare_to_confirm,
    read_form,
    sets_to_save,
)


def row(**changes):
    values = {"name": None, "lift": "squat", "weight": 140, "reps": 5}
    values |= {"set_count": 1, "rpe": 8.5}
    return values | changes


def form(*rows, others=()):
    return {"sets": list(rows), "other_exercises": list(others)}


def test_reads_a_full_row():
    assert read_form(form(row())) == ReadNote([ReadSet("squat", 140, 5, 8.5)], [])


def test_no_lift_gives_no_sets():
    assert read_form(form()) == ReadNote([], [])


@pytest.mark.parametrize("name", ["squat", "leg presses", "Chest-flies", "RDLs", "bench press"])
def test_tracked_lift_as_another_exercise_is_an_error(name):
    with pytest.raises(LostLiftError) as error:
        read_form(form(others=["yoga", name]))
    assert error.value.names == [name]
    assert name not in str(error.value)


@pytest.mark.parametrize(
    ("name", "model_says", "lift"),
    [
        ("RDL", "deadlift", "romanian_deadlift"),  # code knows the name, so it wins
        ("bench press", "leg_press", "bench"),
        ("OHP", None, "overhead_press"),
        ("curls", "barbell_curl", None),  # could be several lifts
        ("press", "overhead_press", None),
        ("presses", "overhead_press", None),
        ("barbell bench", "bench", "bench"),
        ("paused RDL", "deadlift", "deadlift"),  # only a suggestion, see the questions below
        ("squta", "squat", "squat"),  # code doesn't know it, so the model decides
        ("mystery", None, None),
        (None, "squat", "squat"),
    ],
)
def test_written_name_decides_the_lift(name, model_says, lift):
    [read] = read_form(form(row(name=name, lift=model_says))).sets
    assert read.lift == lift


def prepare(note, name, lift, **changes):
    read = read_form(form(row(name=name, lift=lift, **changes))).sets
    [prepared] = prepare_to_confirm(note, read)
    return replace(prepared, doubtful=())  # these tests aren't about the numbers


@pytest.mark.parametrize(
    ("note", "name", "models_choice"),
    [
        ("RDL 100x8", "RDL", "deadlift"),
        ("Bench presses 60x5", "bench presses", "bench"),
        ("deadlift 180x1", "deadlift", None),
    ],
)
def test_known_names_need_no_check(note, name, models_choice):
    prepared = prepare(note, name, models_choice)
    assert prepared.lift_question is None
    assert len(sets_to_save([prepared])) == 1


@pytest.mark.parametrize(
    ("note", "name", "models_choice", "question"),
    [
        ("paused RDL 100x8", "paused RDL", "deadlift", "Is 'paused RDL' deadlift?"),
        ("sumo DL 100x8", "sumo DL", "deadlift", "Is 'sumo DL' deadlift?"),
        ("stiff leg deadlift 80x8", "stiff leg deadlift", "romanian_deadlift", None),
        ("hack squat 80x8", "hack squat", "leg_press", None),
        ("decline bench 80x8", "decline bench", "incline_bench", None),
        ("squta 80x8", "squta", "squat", "Is 'squta' squat?"),
        ("squta 80x8", "squat", "squat", "Is this squat?"),  # not the note's own words
        ("80x8", None, "squat", "Is this squat?"),
        ("80x8", None, None, "Which lift is this?"),
        ("curls 30x8", "curls", "barbell_curl", "Which lift is 'curls'?"),
        ("mystery 30x8", "mystery", None, "Which lift is 'mystery'?"),
    ],
)
def test_any_other_lift_must_be_checked_before_saving(note, name, models_choice, question):
    prepared = prepare(note, name, models_choice)
    assert prepared.lift_question is not None
    if question:
        assert prepared.lift_question == question
    with pytest.raises(ValueError, match="set 1: please check the lift"):
        sets_to_save([prepared])
    checked = confirm_lift(prepared, "romanian_deadlift")
    assert sets_to_save([checked]) == [
        SetEntry("romanian_deadlift", prepared.weight_kg, prepared.reps, prepared.rpe)
    ]


def test_only_a_tracked_lift_can_be_confirmed():
    with pytest.raises(ValueError, match="unknown lift"):
        confirm_lift(prepare("sumo DL 100x8", "sumo DL", "deadlift"), "sumo deadlift")


@pytest.mark.parametrize("missing", ["weight", "reps"])
def test_sets_with_missing_numbers_are_not_saved(missing):
    good = prepare("squat 140", "squat", "squat")
    bad = prepare("squat 140", "squat", "squat", **{missing: None})
    with pytest.raises(ValueError, match="set 2: the weight or reps"):
        sets_to_save([good, bad])


@pytest.mark.parametrize(
    ("note", "assumed"),
    [
        ("100 kg x5", False),
        ("100kgx5", False),
        ("100KGx5", False),
        ("100 kilos", False),
        ("100x5", True),
        ("100x5, ran 5 kilometers", True),
        ("100x5, xkg", True),
    ],
)
def test_user_is_told_when_kg_is_assumed(note, assumed):
    [prepared] = prepare_to_confirm(note, [ReadSet("squat", 100, 5, 8)])
    assert (prepared.lift, prepared.weight_kg, prepared.reps, prepared.rpe) == ("squat", 100, 5, 8)
    assert prepared.kg_assumed is assumed


@pytest.mark.parametrize(
    "note",
    [
        "squat 185 lb for 8",
        "squat 185LB",
        "squat 185lbx5",
        "squat 185lbsx5",
        "squat 185 pounds",
        "squat 185 Poundsx5",
        "squat 185#x5",
        "squat 185 # x5",
        "squat 100 kg, then 225 lb",
        "squat 225 lb x5, ran 5 kilometers",
    ],
)
def test_notes_in_pounds_are_refused(note):
    with pytest.raises(ValueError, match="only takes kg"):
        prepare_to_confirm(note, [ReadSet("squat", 185, 5, None)])


@pytest.mark.parametrize("note", ["elbow ok", "bulb", "pounding headache", "set 5 #2", ""])
def test_words_that_only_look_like_pounds_are_fine(note):
    assert not mentions_pounds(note)


def test_missing_weight_stays_missing_and_assumes_no_unit():
    [prepared] = prepare_to_confirm("", [ReadSet("squat", None, 5, None)])
    assert (prepared.weight_kg, prepared.kg_assumed) == (None, False)


def test_untracked_variations_of_a_lift_are_other_exercises():
    names = ["fake squat", "fake deadlift", "fake press"]
    assert read_form(form(others=names)).other_exercises == names


def test_other_exercises_are_named_but_give_no_sets():
    read = read_form(form(row(), others=["made-up moves", " Yoga "]))
    assert [s.lift for s in read.sets] == ["squat"]
    assert read.other_exercises == ["made-up moves", "Yoga"]


@pytest.mark.parametrize("field", ["lift", "weight", "reps", "rpe"])
def test_each_field_can_be_missing(field):
    [read] = read_form(form(row(**{field: None}))).sets
    assert getattr(read, field) is None
    [full] = read_form(form(row())).sets
    others = {"lift", "weight", "reps", "rpe"} - {field}
    assert all(getattr(read, f) == getattr(full, f) for f in others)


def test_set_count_repeats_the_set_in_order():
    sets = read_form(form(row(set_count=3), row(lift="bench", set_count=None))).sets
    assert [s.lift for s in sets] == ["squat", "squat", "squat", "bench"]
    assert len(read_form(form(row(set_count=50))).sets) == 50


SECRET = "private words"


@pytest.mark.parametrize(
    "bad",
    [
        {},
        [],
        None,
        {"sets": "squat", "other_exercises": []},
        form(row()) | {"note": SECRET},
        form(SECRET),
        form({"lift": "squat"}),
        form(row(extra=SECRET)),
        {"sets": [row()]},
        form() | {"other_exercises": SECRET},
        form() | {"other_exercises": None},
        form(others=[7, SECRET]),
        form(others=[" "]),
        form(others=["squat"]),
        form(row(), others=["yoga", "Romanian Deadlifts"]),
        form(others=["close-grip  bench"]),
        form(others=["leg_press"]),
        form(row(lift="curl")),
        form(row(lift="missing")),
        form(row(unit="kg")),
        form(row(name=7)),
        form(row(weight=SECRET)),
        form(row(weight="140")),
        form(row(weight=True)),
        form(row(weight="missing")),
        form(row(reps=5.5)),
        form(row(set_count=0)),
        form(row(set_count=-1)),
        form(row(set_count=51)),
        form(row(set_count=2.5)),
    ],
)
def test_bad_forms_are_errors_that_never_repeat_the_contents(bad):
    with pytest.raises(FormError) as error:
        read_form(bad)
    assert SECRET not in str(error.value)


def test_schema_allows_missing_everywhere_and_requires_every_field():
    assert set(FORM_SCHEMA["required"]) == set(FORM_SCHEMA["properties"]) == set(form())
    items = FORM_SCHEMA["properties"]["sets"]["items"]
    assert set(items["required"]) == set(items["properties"]) == set(row())
    assert all({"type": "null"} in field["anyOf"] for field in items["properties"].values())


@pytest.mark.parametrize("name", ["bech pres", None])
def test_written_name_is_kept_for_the_user_to_see(name):
    [prepared] = prepare_to_confirm("bech pres 80kg x5", [ReadSet("bench", 80, 5, None, name)])
    assert prepared.name == name


@pytest.mark.parametrize("name", ["bench press", "", "  "])
def test_name_that_is_not_in_the_note_is_dropped(name):
    [prepared] = prepare_to_confirm("bech pres 80kg x5", [ReadSet("bench", 80, 5, None, name)])
    assert prepared.name is None
    assert prepared.lift_question == "Is this bench?"


def test_name_over_two_lines_is_asked_about_on_one_line():
    note = "bech\n pres 80kg x5"
    [prepared] = prepare_to_confirm(note, [ReadSet("bench", 80, 5, None, "bech\n pres")])
    assert prepared.lift_question == "Is 'bech pres' bench?"
