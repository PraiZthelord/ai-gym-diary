import pytest

from gym_diary.db import LIFTS
from gym_diary.entry import FORM_SCHEMA, FormError, ReadNote, ReadSet, read_form


def row(**changes):
    values = {"lift": "squat", "weight": 140, "unit": "kg", "reps": 5, "set_count": 1, "rpe": 8.5}
    return values | changes


def form(*rows, others=()):
    return {"sets": list(rows), "other_exercises": list(others)}


def test_reads_a_full_row():
    assert read_form(form(row())) == ReadNote([ReadSet("squat", 140, "kg", 5, 8.5)], [])


def test_no_lift_gives_no_sets():
    assert read_form(form()) == ReadNote([], [])


def plural(lift):
    if lift.endswith("y"):
        return lift[:-1] + "ies"
    return lift + ("es" if lift.endswith(("s", "ch")) else "s")


@pytest.mark.parametrize("lift", LIFTS)
def test_no_tracked_lift_or_its_plural_can_be_another_exercise(lift):
    for name in (lift, plural(lift)):
        for written in (name, name.replace("_", " ").title(), name.replace("_", "-")):
            with pytest.raises(FormError, match="tracks"):
                read_form(form(others=[written]))


@pytest.mark.parametrize("name", ["leg presses", "chest flies", "chest flys", "incline benches"])
def test_common_plurals_are_recognised(name):
    with pytest.raises(FormError, match="tracks"):
        read_form(form(others=[name]))


def test_untracked_variations_of_a_lift_are_other_exercises():
    names = ["fake squat", "fake deadlift", "fake press"]
    assert read_form(form(others=names)).other_exercises == names


def test_other_exercises_are_named_but_give_no_sets():
    read = read_form(form(row(), others=["made-up moves", " Yoga "]))
    assert [s.lift for s in read.sets] == ["squat"]
    assert read.other_exercises == ["made-up moves", "Yoga"]


@pytest.mark.parametrize("field", ["lift", "weight", "unit", "reps", "rpe"])
def test_each_field_can_be_missing(field):
    [read] = read_form(form(row(**{field: None}))).sets
    assert getattr(read, field) is None
    [full] = read_form(form(row())).sets
    others = {"lift", "weight", "unit", "reps", "rpe"} - {field}
    assert all(getattr(read, f) == getattr(full, f) for f in others)


def test_set_count_repeats_the_set_in_order():
    sets = read_form(form(row(set_count=3), row(lift="bench", set_count=None))).sets
    assert [s.lift for s in sets] == ["squat", "squat", "squat", "bench"]
    assert len(read_form(form(row(set_count=50))).sets) == 50


@pytest.mark.parametrize(
    ("weight", "unit", "kg"),
    [
        (140, "kg", 140),
        (102.5, "kg", 102.5),
        (225, "lb", 102.06),
        (100, "lb", 45.36),
        (140, None, None),  # never guess the unit
        (None, "kg", None),
        (None, "lb", None),
    ],
)
def test_weight_in_kg(weight, unit, kg):
    assert ReadSet("squat", weight, unit, 5, None).weight_kg == kg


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
        form(row(unit="stone")),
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
