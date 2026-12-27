"""Check the numbers the model read against the numbers that are really in the note.

A number is trusted if the note has it and it isn't written unclearly. Otherwise the user is
asked. An unclear number always wins: with "1.000 kg, 1 set", a weight of 1 is asked about.

This can't tell whether a clear number was put in the wrong place, except for reps that the
note gives in kg. It doesn't judge ranges such as 5-6: the screen only points them out.
"""

import re

WEIGHT, REPS, RPE = "weight_kg", "reps", "rpe"

_FIND = re.compile(
    r"""
    (?P<number>
        (?<![\w.,])\.\d+            # .5
        | \d{1,3}(?:[ ]0\d\d)+(?!\d)  # 1 000
        | \d+(?:[.,]\d+)*
    )
    (?:
        (?P<kg>\s*(?:kgs?|kilos?|kilograms?)(?=x|[^a-z]|$))
        | (?P<plates>\s*-?plates?(?=x|[^a-z]|$))
    )?
    """,
    re.IGNORECASE | re.VERBOSE,
)
_DASHED = re.compile(r"\d+(?:[.,]\d+)? *[-\u2013\u2014] *\d+(?:[.,]\d+)?")


def dashed_numbers(note: str) -> list[str]:
    """The places where a note has a number, a dash and a number, as in 5-6."""
    return _DASHED.findall(note)


def doubtful_numbers(
    note: str, weight: float | None, reps: int | None, rpe: float | None
) -> tuple[str, ...]:
    """Name the fields whose number isn't clearly in the note: "weight_kg", "reps" or "rpe"."""
    plain, in_kg = set(), set()
    unclear = {WEIGHT: set(), REPS: set(), RPE: set()}
    for match in _FIND.finditer(note):
        written = match["number"]
        values = _values(written)
        (in_kg if match["kg"] else plain).update(values)
        if match["plates"] or not values:
            for field in (WEIGHT,) if match["kg"] or match["plates"] else (WEIGHT, REPS):
                unclear[field].update(_possible_values(written))
        # "8,6" can be a decimal or two sets. Reps are whole, so for them it's two sets.
        pair = re.fullmatch(r"(\d{1,2}),(\d{1,2})", written)
        if pair and not match["kg"] and reps in (int(pair[1]), int(pair[2])):
            plain.add(reps)

    # Reps that the note only has in kg, as in 60x100kg, mean the two may be swapped.
    swapped = reps in in_kg and reps not in plain
    trusted = {WEIGHT: set() if swapped else plain | in_kg, REPS: plain, RPE: plain}
    return tuple(
        field
        for field, value in ((WEIGHT, weight), (REPS, reps), (RPE, rpe))
        if value is not None and (value not in trusted[field] or value in unclear[field])
    )


def _values(written: str) -> list[float]:
    """The number, every number of a list such as 5,5,4, or nothing if it's unclear."""
    parts = [written]
    if len(re.findall("[.,]", written)) > 1:
        parts = written.split(",")
        # 1,250.5 and 1,000,000 look like one big number, but 80,100,120 is a list.
        grouped = re.fullmatch(r"\d{1,3}(?:,\d{3})+(\.\d+)?", written)
        if grouped and (grouped[1] or ",0" in written):
            return []
    values = [
        float(part.replace(",", "."))
        for part in parts
        if re.fullmatch(r"\d+(?:[.,](?!00)\d{1,2})?", part)
    ]
    return values if len(values) == len(parts) else []


def _possible_values(written: str) -> set[float]:
    """What an unclear number could be read as: 1.000 as 1, 0 or 1000."""
    digits = re.findall(r"\d+", written)
    return {float(part) for part in [*digits, "".join(digits)]}
