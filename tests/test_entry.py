import pytest

from gym_diary.entry import FORM_SCHEMA, FormError, ReadSet, read_form


def row(**changes):
    values = {"lift": "squat", "weight": 140, "unit": "kg", "reps": 5, "set_count": 1, "rpe": 8.5}
    return values | changes


def test_reads_a_full_row():
    assert read_form({"sets": [row()]}) == [ReadSet("squat", 140, "kg", 5, 8.5)]


def test_no_lift_gives_no_sets():
    assert read_form({"sets": []}) == []


@pytest.mark.parametrize("field", ["lift", "weight", "unit", "reps", "rpe"])
def test_each_field_can_be_missing(field):
    [read] = read_form({"sets": [row(**{field: None})]})
    assert getattr(read, field) is None
    [full] = read_form({"sets": [row()]})
    others = {"lift", "weight", "unit", "reps", "rpe"} - {field}
    assert all(getattr(read, f) == getattr(full, f) for f in others)


def test_set_count_repeats_the_set_in_order():
    sets = read_form({"sets": [row(set_count=3), row(lift="bench", set_count=None)]})
    assert [s.lift for s in sets] == ["squat", "squat", "squat", "bench"]
    assert len(read_form({"sets": [row(set_count=50)]})) == 50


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
    "form",
    [
        {},
        [],
        None,
        {"sets": "squat"},
        {"sets": [row()], "note": SECRET},
        {"sets": [SECRET]},
        {"sets": [{"lift": "squat"}]},
        {"sets": [row(extra=SECRET)]},
        {"sets": [row(lift="curl")]},
        {"sets": [row(lift="missing")]},
        {"sets": [row(unit="stone")]},
        {"sets": [row(weight=SECRET)]},
        {"sets": [row(weight="140")]},
        {"sets": [row(weight=True)]},
        {"sets": [row(weight="missing")]},
        {"sets": [row(reps=5.5)]},
        {"sets": [row(set_count=0)]},
        {"sets": [row(set_count=-1)]},
        {"sets": [row(set_count=51)]},
        {"sets": [row(set_count=2.5)]},
    ],
)
def test_bad_forms_are_errors_that_never_repeat_the_contents(form):
    with pytest.raises(FormError) as error:
        read_form(form)
    assert SECRET not in str(error.value)


def test_schema_allows_missing_everywhere_and_requires_every_field():
    items = FORM_SCHEMA["properties"]["sets"]["items"]
    assert set(items["required"]) == set(items["properties"]) == set(row())
    assert all({"type": "null"} in field["anyOf"] for field in items["properties"].values())
