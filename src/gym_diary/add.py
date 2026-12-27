"""The confirmation screen: show what was read from a note before anything is saved.

So far it builds the text to show and asks about unclear lifts and missing weights or reps.
It saves nothing.
"""

import re
from collections.abc import Callable
from dataclasses import replace

from gym_diary.db import LIFTS
from gym_diary.entry import SetToConfirm, confirm_lift
from gym_diary.names import find_lift

# More than this is a typing mistake.
MAX_WEIGHT_KG = 1000
MAX_REPS = 1000

# A comma can be a decimal point, as in 47,5. In 1,000 it can't, so that is refused.
_WEIGHT = re.compile(r"([0-9]+(?:\.[0-9]+)?|[0-9]+,[0-9]{1,2})\s*(?:kgs?)?", re.IGNORECASE)
_REPS = re.compile(r"([0-9]+)\s*(?:reps?)?", re.IGNORECASE)


def describe(note: str, sets: list[SetToConfirm], other_exercises: list[str]) -> str:
    """The user's own note, every set on its own line, and the exercises that aren't tracked."""
    lines = [f"Your note: {note}", ""]
    lines += [f"{number}. {_describe_set(s)}" for number, s in enumerate(sets, start=1)]
    if not sets:
        lines.append("No sets.")
    if other_exercises:
        names = ", ".join(_one_line(name) for name in other_exercises)
        lines += ["", f"Other exercises (they stay only in your note): {names}"]
    return "\n".join(lines)


def _describe_set(s: SetToConfirm) -> str:
    weight = "weight missing" if s.weight_kg is None else f"{_number(s.weight_kg)} kg"
    reps = "reps missing" if s.reps is None else f"{s.reps} rep{'' if s.reps == 1 else 's'}"
    parts = [_describe_lift(s), weight, reps]
    if s.rpe is not None:
        parts.append(f"RPE {_number(s.rpe)}")
    return ", ".join(parts) + (" (kg assumed)" if s.kg_assumed else "")


def _describe_lift(s: SetToConfirm) -> str:
    """The lift's name, or how the note wrote it with a question mark if it needs checking."""
    lift = None if s.lift is None else s.lift.replace("_", " ")
    if lift and s.lift_question is None:
        return lift
    guess = f"{lift}?" if lift else "which lift?"
    return f"{_one_line(s.name)!r} ({guess})" if s.name else guess


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _number(value: float) -> str:
    return f"{value:.15g}"  # 100.0 as 100, without rounding what would be saved


def ask_about_sets(
    sets: list[SetToConfirm],
    other_exercises: list[str],
    ask: Callable[[str], str] = input,
    show: Callable[[str], None] = print,
) -> tuple[list[SetToConfirm], list[str]]:
    """Ask the user about unclear lifts, then about missing weights and reps.

    Returns the sets that are left and the names of the other exercises.
    """
    sets, others = _ask_about_lifts(sets, other_exercises, ask, show)
    complete = [_ask_for_numbers(s, ask, show) for s in sets]
    return [s for s in complete if s is not None], others


def _ask_about_lifts(sets, other_exercises, ask, show) -> tuple[list[SetToConfirm], list[str]]:
    """One answer covers the sets with the same name and question. Unnamed sets never share."""
    kept, others, answers = [], list(other_exercises), {}
    for number, s in enumerate(sets):
        if s.lift_question is None:
            kept.append(s)
            continue
        key = number if s.name is None else (s.name, s.lift_question)
        if key not in answers:
            same = (
                [s]
                if s.name is None
                else [other for other in sets if (other.name, other.lift_question) == key]
            )
            show("\n" + "\n".join(_describe_set(each) for each in same))
            answers[key] = _ask_lift(s, ask, show)
            if answers[key] == "other":
                name = _one_line(s.name) if s.name else "an exercise without a clear name"
                if name not in others:
                    others.append(name)
        if answers[key] in LIFTS:
            kept.append(confirm_lift(s, answers[key]))
    return kept, others


def _ask_lift(s: SetToConfirm, ask, show) -> str:
    """Return a tracked lift, "other" or "remove"."""
    yes = f'"yes" for {s.lift.replace("_", " ")}, ' if s.lift else ""
    show(s.lift_question)
    while True:
        answer = ask(f'Type {yes}a lift, "other" if it isn\'t tracked, or "remove": ').strip()
        word = answer.casefold()
        if word in ("other", "remove"):
            return word
        if word == "yes" and s.lift:
            return s.lift
        lift = find_lift(answer)
        if lift:
            return lift
        show("That isn't one of the choices. Tracked lifts: " + ", ".join(LIFTS).replace("_", " "))


def _ask_for_numbers(s: SetToConfirm, ask, show) -> SetToConfirm | None:
    """Fill in a missing weight and reps, or return None if the user removes the set."""
    if s.weight_kg is None:
        show("\n" + _describe_set(s))
        weight = _ask_number("Weight in kg", _read_weight, ask, show)
        if weight is None:
            return None
        s = replace(s, weight_kg=weight)
    if s.reps is None:
        show("\n" + _describe_set(s))
        reps = _ask_number("Number of reps", _read_reps, ask, show)
        if reps is None:
            return None
        s = replace(s, reps=reps)
    return s


def _ask_number(what: str, read, ask, show) -> float | None:
    """Ask until the answer is a usable number, or return None for "remove"."""
    while True:
        answer = ask(f'{what}, or "remove": ').strip()
        if answer.casefold() == "remove":
            return None
        try:
            return read(answer)
        except ValueError as problem:
            show(str(problem))


def _read_weight(answer: str) -> float:
    match = _WEIGHT.fullmatch(answer)
    weight = float(match[1].replace(",", ".")) if match else 0
    if not 0 < weight <= MAX_WEIGHT_KG:
        raise ValueError(
            f"Please type a weight in kg above 0 and up to {MAX_WEIGHT_KG}, like 62.5."
        )
    return weight


def _read_reps(answer: str) -> int:
    match = _REPS.fullmatch(answer)
    # The length check avoids Python's error for converting thousands of digits.
    reps = int(match[1]) if match and len(match[1]) <= 9 else 0
    if not 1 <= reps <= MAX_REPS:
        raise ValueError(f"Please type a whole number of reps from 1 to {MAX_REPS}.")
    return reps
