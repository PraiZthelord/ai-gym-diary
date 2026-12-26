"""The confirmation screen: show what was read from a note before anything is saved.

So far it only builds the text to show. It asks nothing and saves nothing.
"""

from gym_diary.entry import SetToConfirm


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
    reps = "reps missing" if s.reps is None else f"{s.reps} reps"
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
