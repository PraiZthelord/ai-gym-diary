"""The form the model fills in from a typed training note, and the code that reads it.

The model only copies what the note says. Anything the note doesn't say is missing, written
as null: in a trial, qwen3-vl:8b misused the word "missing" for values that were there.
Code repeats equal sets. Weights are in kilograms only.
"""

import re
from dataclasses import dataclass, field, replace

from gym_diary.db import LIFTS
from gym_diary.diary import SetEntry
from gym_diary.names import find_lift, is_in_note, is_unclear
from gym_diary.note_numbers import doubtful_numbers

MAX_SET_COUNT = 50  # more than this is a misread, not a workout


# Weights are always in kg, so the form has no unit. Code checks the note instead.
# These also match straight before the reps, as in 100kgx5.
_KG = re.compile(r"(?<![a-z])(kgs?|kilos?|kilograms?)(?=x|[^a-z]|$)", re.IGNORECASE)
_POUNDS = re.compile(r"(?<![a-z])(lb|pounds?(?=x|[^a-z]|$))|\d\s*#(?!\d)", re.IGNORECASE)
# 12 stone or 12st, but not 1st, 21st or 31st.
_STONE = re.compile(
    r"\d\s*stones?(?=x|[^a-z]|$)|(?<!\d)(?!(?:1|21|31)st)\d+\s*st(?=x|[^a-z]|$)", re.IGNORECASE
)


def _or_missing(allowed: dict) -> dict:
    return {"anyOf": [allowed, {"type": "null"}]}


# "name" is the lift's name as written in the note. Code checks "lift" against it.
_SET_FIELDS = {
    "name": _or_missing({"type": "string"}),
    "lift": _or_missing({"type": "string", "enum": list(LIFTS)}),
    "weight": _or_missing({"type": "number"}),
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


class LostLiftError(FormError):
    """Tracked lifts are listed as other exercises, so their sets would be lost."""

    def __init__(self, names: list[str]):
        super().__init__("a lift the diary tracks is listed as another exercise")
        self.names = names  # from the note, so private


@dataclass(frozen=True)
class ReadSet:
    """One set as the note describes it. None means the note doesn't say."""

    lift: str | None
    weight: float | None  # in kg
    reps: int | None
    rpe: float | None
    # What the note calls the lift. Not compared, so scoring only looks at the values above.
    name: str | None = field(default=None, compare=False)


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
    lost = [name for name in others if find_lift(name)]
    if lost:
        raise LostLiftError(lost)
    sets = []
    for number, row in enumerate(form["sets"], start=1):
        if not isinstance(row, dict) or set(row) != set(_SET_FIELDS):
            raise FormError(f"row {number} doesn't have the right fields")
        if row["name"] is not None and not isinstance(row["name"], str):
            raise FormError(f"row {number}: name must be text or null")
        count = _read_number(row, "set_count", number, whole=True)
        if count is None:
            count = 1
        if not 1 <= count <= MAX_SET_COUNT:
            raise FormError(f"row {number}: set_count must be from 1 to {MAX_SET_COUNT}")
        read_set = ReadSet(
            lift=_read_lift(row, number),
            weight=_read_number(row, "weight", number),
            reps=_read_number(row, "reps", number, whole=True),
            rpe=_read_number(row, "rpe", number),
            name=row["name"],
        )
        sets.extend([read_set] * count)
    return ReadNote(sets, [name.strip() for name in others])


def _read_lift(row: dict, number: int) -> str | None:
    """Pick the lift by its written name if code knows it.

    Otherwise the model's lift is only a suggestion, which the user has to check.
    """
    lift, name = _read_choice(row, "lift", number, LIFTS), row["name"]
    if name is None:
        return lift
    return None if is_unclear(name) else find_lift(name) or lift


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


@dataclass(frozen=True)
class SetToConfirm:
    """One set as it would be saved. None means it's missing."""

    lift: str | None
    weight_kg: float | None
    reps: int | None
    rpe: float | None
    lift_question: str | None  # "please check": the set can't be saved until it's answered
    kg_assumed: bool  # True if the weight has no unit in the note, so the user is told
    name: str | None  # what the note calls the lift, never words that aren't in the note
    # Fields whose number isn't clearly in the note. They can't be saved until they're checked.
    doubtful: tuple[str, ...] = ()


def prepare_to_confirm(note: str, sets: list[ReadSet]) -> list[SetToConfirm]:
    """Get the sets read from a note ready for the user to check.

    Weights are in kg. If the note has no unit, the user is told kg is assumed.
    A note with pounds or stone is refused, so they are never saved as kg.
    """
    if mentions_pounds(note) or _STONE.search(note):
        raise ValueError("The diary only takes kg. Please write the weights in kg.")
    prepared = []
    for s in sets:
        kg_assumed = s.weight is not None and not _KG.search(note)
        # The model may give no name, or one that isn't in the note, such as a corrected typo.
        name = " ".join((s.name or "").split())  # on one line, even if the note breaks it
        if not name or not is_in_note(name, note):
            name = None
        question = _lift_question(name, s.lift)
        doubtful = doubtful_numbers(note, s.weight, s.reps, s.rpe)
        prepared.append(
            SetToConfirm(s.lift, s.weight, s.reps, s.rpe, question, kg_assumed, name, doubtful)
        )
    return prepared


def mentions_pounds(note: str) -> bool:
    """True if a note has pounds in it, such as 185 lb, 225lbsx5 or 185#."""
    return _POUNDS.search(note) is not None


def confirm_lift(entry: SetToConfirm, lift: str) -> SetToConfirm:
    """Record the lift the user chose, which answers the question about it."""
    if lift not in LIFTS:
        raise ValueError("unknown lift")
    return replace(entry, lift=lift, lift_question=None)


def sets_to_save(entries: list[SetToConfirm]) -> list[SetEntry]:
    """Turn checked sets into diary entries, refusing any that still need an answer."""
    for number, entry in enumerate(entries, start=1):
        if entry.lift_question is not None or entry.lift is None:
            raise ValueError(f"set {number}: please check the lift first")
        if entry.weight_kg is None or entry.reps is None:
            raise ValueError(f"set {number}: the weight or reps are missing")
        if entry.doubtful:
            raise ValueError(f"set {number}: please check the numbers first")
    return [SetEntry(e.lift, e.weight_kg, e.reps, e.rpe) for e in entries]


def _lift_question(name: str | None, lift: str | None) -> str | None:
    """Ask about the lift unless the note itself has a name that code knows."""
    if name is None:
        return "Which lift is this?" if lift is None else f"Is this {_readable(lift)}?"
    if lift is None:
        return f"Which lift is {name!r}?"
    return None if find_lift(name) == lift else f"Is {name!r} {_readable(lift)}?"


def _readable(lift: str) -> str:
    return lift.replace("_", " ")
