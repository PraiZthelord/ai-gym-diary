"""The form the model fills in from a typed training note, and the code that reads it.

The model only copies what the note says. Anything the note doesn't say is missing, written
as null: in a trial, qwen3-vl:8b misused the word "missing" for values that were there.
Code does the maths: repeating sets and converting pounds to kilograms.
"""

from dataclasses import dataclass

from gym_diary.db import LIFTS

KG_PER_LB = 0.45359237
MAX_SET_COUNT = 50  # more than this is a misread, not a workout


UNITS = ("kg", "lb")


def _or_missing(allowed: dict) -> dict:
    return {"anyOf": [allowed, {"type": "null"}]}


_SET_FIELDS = {
    "lift": _or_missing({"type": "string", "enum": list(LIFTS)}),
    "weight": _or_missing({"type": "number"}),
    "unit": _or_missing({"type": "string", "enum": list(UNITS)}),
    "reps": _or_missing({"type": "integer"}),
    "set_count": _or_missing({"type": "integer"}),
    "rpe": _or_missing({"type": "number"}),
}

# "sets" only holds lifts the diary tracks. "other_exercises" names the rest in the note's own
# words, so the user can be told they won't be saved as lifts. Either list can be empty.
FORM_SCHEMA = {
    "type": "object",
    "properties": {
        "sets": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": _SET_FIELDS,
                "required": list(_SET_FIELDS),
                "additionalProperties": False,
            },
        },
        "other_exercises": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["sets", "other_exercises"],
    "additionalProperties": False,
}


class FormError(ValueError):
    """The form is not filled in properly. The message never repeats its contents."""


@dataclass(frozen=True)
class ReadSet:
    """One set as the note describes it. None means the note doesn't say."""

    lift: str | None
    weight: float | None
    unit: str | None
    reps: int | None
    rpe: float | None

    @property
    def weight_kg(self) -> float | None:
        """The weight in kg, or None if the weight or its unit is missing."""
        if self.weight is None or self.unit is None:
            return None
        return self.weight if self.unit == "kg" else round(self.weight * KG_PER_LB, 2)


@dataclass(frozen=True)
class ReadNote:
    """What a note says: sets of tracked lifts, and exercises the diary doesn't track."""

    sets: list[ReadSet]
    other_exercises: list[str]


def read_form(form: dict) -> ReadNote:
    """Turn a filled-in form into sets, one per set done, and the names of other exercises.

    A set_count of 3 gives three equal sets. If it's missing, the note described one set.
    """
    if (
        not isinstance(form, dict)
        or set(form) != {"sets", "other_exercises"}
        or not all(isinstance(value, list) for value in form.values())
    ):
        raise FormError('the form must have two lists, "sets" and "other_exercises"')
    others = form["other_exercises"]
    if not all(isinstance(name, str) and name.strip() for name in others):
        raise FormError("every other exercise must be a name")
    # Otherwise the sets of a tracked lift could be lost without anyone noticing.
    if any(_is_tracked(name) for name in others):
        raise FormError("a lift the diary tracks is listed as another exercise")
    sets = []
    for number, row in enumerate(form["sets"], start=1):
        if not isinstance(row, dict) or set(row) != set(_SET_FIELDS):
            raise FormError(f"row {number} doesn't have the right fields")
        count = _read_number(row, "set_count", number, whole=True)
        if count is None:
            count = 1
        if not 1 <= count <= MAX_SET_COUNT:
            raise FormError(f"row {number}: set_count must be from 1 to {MAX_SET_COUNT}")
        read_set = ReadSet(
            lift=_read_choice(row, "lift", number, LIFTS),
            weight=_read_number(row, "weight", number),
            unit=_read_choice(row, "unit", number, UNITS),
            reps=_read_number(row, "reps", number, whole=True),
            rpe=_read_number(row, "rpe", number),
        )
        sets.extend([read_set] * count)
    return ReadNote(sets, [name.strip() for name in others])


def _is_tracked(name: str) -> bool:
    """True for a tracked lift or its plural, ignoring capitals, hyphens and extra spaces.

    Other names for a lift, such as "RDL", are not recognised.
    """
    name = "_".join(name.casefold().replace("-", " ").replace("_", " ").split())
    singulars = {name, name.removesuffix("s"), name.removesuffix("es")}
    if name.endswith("ies"):
        singulars.add(name.removesuffix("ies") + "y")
    return not singulars.isdisjoint(LIFTS)


def _read_choice(row: dict, field: str, number: int, allowed: tuple[str, ...]) -> str | None:
    value = row[field]
    if value is not None and value not in allowed:
        raise FormError(f"row {number}: {field} is not one of the allowed words")
    return value


def _read_number(row: dict, field: str, number: int, whole: bool = False) -> float | None:
    value = row[field]
    # bool counts as a number in Python, so rule it out by exact type.
    if value is None or type(value) is int or (type(value) is float and not whole):
        return value
    raise FormError(f"row {number}: {field} must be a {'whole ' * whole}number or null")
