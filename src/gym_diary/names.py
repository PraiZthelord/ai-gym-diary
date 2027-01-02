"""Match a lift's name, as someone writes it, to a lift the diary tracks.

Only exact names are trusted. For anything else, the user has to check the lift.
"""

import re

from gym_diary.db import LIFTS_BY_BODY_PART


def find_lift(written: str) -> str | None:
    """Return the lift with this name, or None if no lift has it.

    Capitals, spaces, hyphens and plurals don't matter. Typos are not recognised.
    """
    for key in _singulars(_key(written)):
        if key in _LIFT_BY_KEY:
            return _LIFT_BY_KEY[key]
    return None


def is_unclear(written: str) -> bool:
    """True if a name could mean several tracked lifts, such as "curls" or "press"."""
    words = _words(written)
    if not words or find_lift(written) is not None:
        return False
    fitting = [
        lift
        for lift, known in _WORDS_BY_LIFT.items()
        if all(any(word & other for other in known) for word in words)
    ]
    return len(fitting) > 1


def lifts_named_in(text: str) -> set[str]:
    """Return the lifts a text names, in any form find_lift knows.

    The longest name counts, so "romanian deadlift" doesn't name the deadlift too. That also
    works with a form of the last word, as in "romanian deadlifted".
    """
    words = re.findall(r"[^\W_]+", text)
    lifts, start = set(), 0
    while start < len(words):
        for end in range(min(len(words), start + _MOST_WORDS), start, -1):
            *before, last = words[start:end]
            lift = find_lift(" ".join([*before, last])) or find_lift(
                " ".join([*before, find_lift(last) or last])
            )
            if lift:
                lifts.add(lift)
                start = end
                break
        else:
            start += 1
    return lifts


def is_in_note(name: str, note: str) -> bool:
    """True if the note has this name as whole words, ignoring capitals and extra spaces."""
    name, note = (" ".join(text.casefold().split()) for text in (name, note))
    return re.search(rf"(?<!\w){re.escape(name)}(?!\w)", note) is not None


def _key(name: str) -> str:
    return re.sub(r"[\W_]+", "", name.casefold())


def _singulars(word: str) -> list[str]:
    """The word itself, then what it could be the plural of."""
    options = [word]
    if word.endswith("ies"):
        options.append(word.removesuffix("ies") + "y")
    if word.endswith("s"):
        options.append(word.removesuffix("s"))
    if word.endswith("es"):
        options.append(word.removesuffix("es"))
    return options


def _words(name: str) -> list[set[str]]:
    """The separate words of a name, each with its possible singulars."""
    return [set(_singulars(word)) for word in re.findall(r"[^\W_]+", name.casefold())]


_MOST_WORDS = 6  # more than any name has, even with "push-down" as two words
_LIFT_BY_KEY: dict[str, str] = {}
_WORDS_BY_LIFT: dict[str, list[set[str]]] = {}
for _part, _lifts in LIFTS_BY_BODY_PART.items():
    for _lift, _nicknames in _lifts.items():
        # The body part counts too, so "bicep curls" fits every biceps curl.
        _WORDS_BY_LIFT[_lift] = _words(" ".join([_part, _lift, *_nicknames]))
        for _name in (_lift, *_nicknames):
            if _LIFT_BY_KEY.setdefault(_key(_name), _lift) != _lift:
                raise ValueError(f"{_name!r} is a name for two lifts in LIFTS_BY_BODY_PART")
