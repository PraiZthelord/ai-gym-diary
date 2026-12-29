"""Type a training note, check what was read from it, and save it.

It asks about unclear set counts and lifts, and missing or impossible numbers, lets the
user change or remove sets, and saves only after a full "yes".

Run with: python -m gym_diary.add
          python -m gym_diary.add --diary data/demo/fake_diary.db   (another diary)
"""

import argparse
import re
import sqlite3
import sys
from collections.abc import Callable, Sequence
from contextlib import closing
from dataclasses import replace
from datetime import date
from itertools import groupby
from pathlib import Path

from gym_diary.db import DEFAULT_DB_PATH, LIFTS, connect, is_fake
from gym_diary.diary import Session, add_to_day, list_sessions
from gym_diary.entry import (
    LostLiftError,
    SetToConfirm,
    confirm_lift,
    prepare_to_confirm,
    read_form,
    sets_to_save,
)
from gym_diary.llm import ModelError, ModelUnavailable
from gym_diary.names import find_lift
from gym_diary.note_numbers import dashed_numbers
from gym_diary.reading import fill_in_form

# More than this is a typing mistake.
MAX_WEIGHT_KG = 1000
MAX_REPS = 1000

_TRACKED = "Tracked lifts: " + ", ".join(LIFTS).replace("_", " ")

# A comma or a dot starts the decimals. In 1,000, 1.000 or 1,00 it may not, so those are refused.
_WEIGHT = re.compile(r"([0-9]+(?:[.,](?!00)[0-9]{1,2})?)\s*(?:kgs?)?", re.IGNORECASE)
_REPS = re.compile(r"([0-9]+)\s*(?:reps?)?", re.IGNORECASE)
_RPE = re.compile(r"[0-9]{1,2}(?:[.,][0-9])?")
_EDIT = re.compile(r"(change|remove)\s+([0-9]{1,4})")


def describe(
    note: str,
    sets: list[SetToConfirm],
    other_exercises: list[str],
    earlier: Sequence[str] = (),
) -> str:
    """The user's own note, one line per lift to compare with it, every set, and the
    exercises that aren't tracked.

    Earlier versions of a retyped note are only shown. Nothing is read from them.
    """
    lines = ["Earlier versions, saved above your note:", *earlier, ""] if earlier else []
    lines += [f"Your note: {note}", ""]
    if sets:
        lines += [*_list_lifts(sets), "Compare this with your note before you type yes.", ""]
    lines.append(_list_sets(sets))
    if other_exercises:
        names = ", ".join(_one_line(name) for name in other_exercises)
        lines += ["", f"Other exercises (they stay only in your note): {names}"]
    dashed = ", ".join(f'"{found}"' for found in dashed_numbers(note))
    if dashed:
        lines += ["", f"Please check: your note says {dashed}."]
    return "\n".join(lines)


def _list_lifts(sets: list[SetToConfirm]) -> list[str]:
    """One line per lift, such as "bench, 4 sets: 70 kg x 8, 8, 8, 8"."""
    by_lift = {}
    for s in sets:
        by_lift.setdefault(_describe_lift(s), []).append(s)
    lines = []
    for lift, same_lift in by_lift.items():
        parts = []
        for weight, group in groupby(same_lift, lambda s: s.weight_kg):
            reps = ", ".join("?" if s.reps is None else str(s.reps) for s in group)
            parts.append(f"{'?' if weight is None else _number(weight)} kg x {reps}")
        lines.append(f"{lift}, {_count_sets(len(same_lift))}: {'; '.join(parts)}")
    return lines


def _list_sets(sets: list[SetToConfirm]) -> str:
    lines = [f"{number}. {_describe_set(s)}" for number, s in enumerate(sets, start=1)]
    return "\n".join(lines) or "No sets."


def _describe_set(s: SetToConfirm) -> str:
    """A question mark marks what the user has to check."""
    weight = "weight missing" if s.weight_kg is None else f"{_number(s.weight_kg)} kg"
    reps = "reps missing" if s.reps is None else f"{s.reps} rep{'' if s.reps == 1 else 's'}"
    weight += "?" * ("weight_kg" in s.doubtful)
    reps += "?" * ("reps" in s.doubtful)
    parts = [_describe_lift(s), weight, reps]
    if s.rpe is not None:
        parts.append(f"RPE {_number(s.rpe)}" + "?" * ("rpe" in s.doubtful))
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


def ask_about_set_counts(
    sets: list[SetToConfirm],
    ask: Callable[[str], str] = input,
    show: Callable[[str], None] = print,
) -> list[SetToConfirm]:
    """Ask what was meant when, for example, 3 sets are repeated at 3 different weights.

    The model reads "3x8 20 25 30" as 9 sets, but it usually means one set at each weight.
    """
    kept = []
    equal_sets = [list(group) for _, group in groupby(sets)]
    # Neighbours that only differ in weight, with the same number of sets at each.
    for (count, *_), block in groupby(equal_sets, _all_but_weight):
        block = list(block)
        unclear = (
            count > 1
            and len(block) % count == 0
            and all(group[0].weight_kg is not None for group in block)
        )
        size = count if unclear else len(block)
        for first in range(0, len(block), size):
            groups = block[first : first + size]
            if unclear and _is_one_set_at_each(groups, ask, show):
                groups = [group[:1] for group in groups]
            kept += [s for group in groups for s in group]
    return kept


def _all_but_weight(group: list[SetToConfirm]) -> tuple:
    s = group[0]
    return len(group), s.name, s.lift, s.reps, s.rpe


def _is_one_set_at_each(groups: list[list[SetToConfirm]], ask, show) -> bool:
    count, s = len(groups), groups[0][0]
    weights = [_number(group[0].weight_kg) for group in groups]
    reps = "" if s.reps is None else f", {s.reps} rep{'' if s.reps == 1 else 's'}"
    show(
        f"\n{_describe_lift(s)}{reps} at {', '.join(weights[:-1])} and {weights[-1]} kg."
        " Did you do:\n"
        f"1. {count} sets, one at each weight\n"
        f"2. {count} sets at each weight ({count * count} sets)"
    )
    while (answer := ask("Type 1 or 2: ").strip()) not in ("1", "2"):
        show("Please type 1 or 2.")
    return answer == "1"


def ask_about_sets(
    sets: list[SetToConfirm],
    other_exercises: list[str],
    ask: Callable[[str], str] = input,
    show: Callable[[str], None] = print,
) -> tuple[list[SetToConfirm], list[str]]:
    """Ask the user about unclear lifts, then about missing, impossible or doubtful numbers.

    Returns the sets that are left and the names of the other exercises.
    """
    # Sets keep the number they have on the screen, even after another one is removed.
    lines = [f"Set {number} of {len(sets)}: " for number in range(1, len(sets) + 1)]
    numbered, others = _ask_about_lifts(list(zip(lines, sets)), other_exercises, ask, show)
    complete, last_of_lift = [], {}
    for line, s in numbered:
        s = _ask_for_numbers(line, s, last_of_lift.get(s.lift), ask, show)
        if s is not None:
            complete.append(s)
            last_of_lift[s.lift] = s
    return complete, others


def _ask_about_lifts(numbered, other_exercises, ask, show):
    """One answer covers the sets with the same name and question. Unnamed sets never share."""
    kept, answers = [], {}
    others = [_one_line(name) for name in other_exercises]
    for line, s in numbered:
        if s.lift_question is None:
            kept.append((line, s))
            continue
        key = line if s.name is None else (s.name, s.lift_question)
        if key not in answers:
            same = [
                each_line + _describe_set(each)
                for each_line, each in numbered
                if each_line == line or (each.name, each.lift_question) == key
            ]
            show("\n" + "\n".join(same))
            answers[key] = _ask_lift(s, ask, show)
            if answers[key] == "other":
                name = s.name or "an exercise without a clear name"
                if name not in others:
                    others.append(name)
        if answers[key] in LIFTS:
            kept.append((line, confirm_lift(s, answers[key])))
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
        show(f"That isn't one of the choices. {_TRACKED}")


def _ask_for_numbers(line, s, before, ask, show) -> SetToConfirm | None:
    """Ask for each number that needs it, or return None if the user removes the set.

    "before" is the previous set of the same lift. Enter repeats its weight or reps.
    """
    for field, word, what, usable, read in _NUMBERS:
        value = getattr(s, field)
        doubtful = field in s.doubtful
        if usable(value) and not doubtful:
            continue
        show("\n" + line + _describe_set(s))
        if not usable(value) and value is not None:
            show(f"The {word} can't be right.")
        elif doubtful:
            show(f"Please check the {word}: it isn't clear in your note.")
        suggested = value if usable(value) else None
        repeat = getattr(before, field) if before and field != "rpe" else None
        answer = _ask_number(what, read, suggested, repeat, ask, show)
        if answer == "remove":
            return None
        s = _with_number(s, field, answer)
    return s


def _with_number(s: SetToConfirm, field: str, value: float | None) -> SetToConfirm:
    """Put in a number the user gave, which also settles any doubt about it."""
    still_doubtful = tuple(name for name in s.doubtful if name != field)
    s = replace(s, **{field: value}, doubtful=still_doubtful)
    # The question asked for kg.
    return replace(s, kg_assumed=False) if field == "weight_kg" else s


def _ask_number(what: str, read, suggested, repeat, ask, show) -> float | str | None:
    """Ask until the answer is usable.

    "yes" only counts if there is a suggested value, and Enter if there is one to repeat.
    """
    if suggested is not None:
        what = f'{what}, "yes" for {_number(suggested)}'
    prompt = f'{what}, or "remove": '
    if repeat is not None:
        prompt = f'{what}, or Enter for {_number(repeat)} (or "remove"): '
    while True:
        answer = ask(prompt).strip().casefold()
        if answer == "remove":
            return answer
        if answer == "yes" and suggested is not None:
            return suggested
        if not answer and repeat is not None:
            return repeat
        try:
            return read(answer)
        except ValueError as problem:
            show(str(problem))


def _weight_is_usable(weight: float | None) -> bool:
    return weight is not None and 0 < weight <= MAX_WEIGHT_KG


def _reps_are_usable(reps: int | None) -> bool:
    return reps is not None and 1 <= reps <= MAX_REPS


def _rpe_is_usable(rpe: float | None) -> bool:
    return rpe is None or (1 <= rpe <= 10 and rpe * 2 % 1 == 0)


def _read_weight(answer: str) -> float:
    match = _WEIGHT.fullmatch(answer)
    weight = float(match[1].replace(",", ".")) if match else None
    if not _weight_is_usable(weight):
        raise ValueError(
            f"Please type a weight in kg above 0 and up to {MAX_WEIGHT_KG}, like 100 or 62.5."
        )
    return weight


def _read_reps(answer: str) -> int:
    match = _REPS.fullmatch(answer)
    # The length check avoids Python's error for converting thousands of digits.
    reps = int(match[1]) if match and len(match[1]) <= 9 else None
    if not _reps_are_usable(reps):
        raise ValueError(f"Please type a whole number of reps from 1 to {MAX_REPS}.")
    return reps


def _read_rpe(answer: str) -> float | None:
    if answer == "none":
        return None
    match = _RPE.fullmatch(answer)
    rpe = float(answer.replace(",", ".")) if match else None
    if rpe is None or not _rpe_is_usable(rpe):
        raise ValueError('Please type an RPE from 1 to 10 in steps of 0.5, like 8.5, or "none".')
    return rpe


# Asked in this order: field, its name, the question, whether a value is usable, how to read one.
_NUMBERS = (
    ("weight_kg", "weight", "Weight in kg", _weight_is_usable, _read_weight),
    ("reps", "reps", "Number of reps", _reps_are_usable, _read_reps),
    ("rpe", "RPE", 'RPE, "none"', _rpe_is_usable, _read_rpe),
)


def edit_sets(
    sets: list[SetToConfirm],
    ask: Callable[[str], str] = input,
    show: Callable[[str], None] = print,
) -> list[SetToConfirm]:
    """Let the user change or remove sets until they type "done" or no sets are left.

    After a mistake nothing has changed, and the user is back at the first question.
    """
    sets = list(sets)
    show("\n" + _list_sets(sets))
    while sets:
        answer = ask("\nchange 1, remove 1, or done: ").strip().casefold()
        if answer == "done":
            break
        match = _EDIT.fullmatch(answer)
        if not match:
            show('Please type "change" or "remove" with a set number, or "done".')
            continue
        index = int(match[2]) - 1
        if not 0 <= index < len(sets):
            example = f'"{match[1]} 1"'
            show(f"There is no set {match[2]}. Type the set number first, like {example}.")
            continue
        if match[1] == "remove":
            del sets[index]
        else:
            try:
                sets[index] = _change_set(sets[index], ask)
            except ValueError as problem:
                show(f"Nothing was changed. {problem}")
                continue
        show("\n" + _list_sets(sets))
    return sets


def _change_set(s: SetToConfirm, ask) -> SetToConfirm:
    """Ask what to change and for the new value. A ValueError says why it can't be used."""
    choice = ask("Change what? lift, weight, reps or rpe: ").strip().casefold()
    if choice == "lift":
        lift = find_lift(ask("Lift: "))
        if not lift:
            raise ValueError(f"That isn't a tracked lift. {_TRACKED}")
        return confirm_lift(s, lift)
    for field, word, what, _, read in _NUMBERS:
        if choice == word.casefold():
            prompt = 'RPE, or "none": ' if field == "rpe" else f"{what}: "
            return _with_number(s, field, read(ask(prompt).strip().casefold()))
    raise ValueError("Please choose lift, weight, reps or rpe.")


def confirm_and_save(
    conn: sqlite3.Connection,
    note: str,
    sets: list[SetToConfirm],
    other_exercises: list[str],
    ask: Callable[[str], str] = input,
    show: Callable[[str], None] = print,
    today: date | None = None,
    earlier: Sequence[str] = (),
) -> int | None:
    """Show everything once more, and save the sets and the note only after a full "yes".

    Earlier versions of the note are saved above it, oldest first.
    Returns the session id, or None if the user cancels. If saving fails, nothing is saved
    and the user is asked again, with their corrections and date kept.
    """
    today = today or date.today()
    day, problem = today, None
    while True:
        lines = [describe(note, sets, other_exercises, earlier), ""]
        lines.append(f"Date: {day:%A} {day.isoformat()}" + " (today)" * (day == today))
        lines += _about_the_day(conn, day, bool(sets))
        if problem:  # last, so it's right above the question
            lines += ["", problem]
        show("\n" + "\n".join(lines))
        problem = None
        choices = "yes, date, edit or cancel" if sets else "yes, date or cancel"
        answer = ask(f"\nSave this? {choices}: ").strip().casefold()
        if answer == "yes":
            try:
                text = "\n".join([*earlier, note])
                session_id = add_to_day(conn, day.isoformat(), sets_to_save(sets), text)
            except (ValueError, sqlite3.Error) as error:
                problem = f"Nothing was saved. {_explain(error)}"
                if _is_locked(error):
                    problem += " Close it there, then type yes again."
            else:
                saved = f"{_count_sets(len(sets))} and your note" if sets else "your note"
                show(f"Saved {saved} for {day.isoformat()}.")
                return session_id
        elif answer == "date":
            try:
                day = _read_date(ask("Date, like 2026-12-27: ").strip(), today)
            except ValueError as error:
                problem = f"The date was not changed. {error}"
        elif answer == "edit" and sets:
            sets = edit_sets(sets, ask, show)
        elif answer == "cancel":
            show("Nothing was saved.")
            return None
        else:
            problem = f"Nothing was saved yet. Please type {choices}."


def _about_the_day(conn: sqlite3.Connection, day: date, has_sets: bool) -> list[str]:
    """Say what the day already has, and what would be added to it."""
    only_note = [] if has_sets else ["Only your note will be saved."]
    try:
        there = [s for s in list_sessions(conn) if s.date == day.isoformat()]
    except sqlite3.Error as error:
        return [f"Couldn't check what is already on this day. {_explain(error)}", *only_note]
    parts = []
    if there and there[0].sets:
        parts.append(_count_sets(len(there[0].sets)))
    if there and there[0].notes:
        parts.append("a note")
    if not parts:
        return only_note
    added = "the new sets and note are" if has_sets else "only your new note is"
    return [f"This day already has {' and '.join(parts)}. That stays, and {added} added after it."]


def _count_sets(count: int) -> str:
    return f"{count} set{'' if count == 1 else 's'}"


def _is_locked(error: Exception) -> bool:
    return getattr(error, "sqlite_errorname", "").startswith(("SQLITE_BUSY", "SQLITE_LOCKED"))


def _explain(error: Exception) -> str:
    if _is_locked(error):
        return "The diary is in use by another program."
    text = str(error).rstrip(".")
    return f"{text[:1].upper()}{text[1:]}."


def _read_date(answer: str, today: date) -> date:
    try:
        day = date.fromisoformat(answer)
    except ValueError:
        day = None
    # Python also reads forms such as 20261227, which are easy to mistype.
    if day is None or day.isoformat() != answer:
        raise ValueError("Please type a real date, like 2026-12-27.")
    if day > today:
        raise ValueError("That day is in the future.")
    return day


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m gym_diary.add", description="Type a training note and save it."
    )
    parser.add_argument("--diary", type=Path, help="use this diary file instead of your own")
    path = parser.parse_args(arguments).diary
    # Redirected output on Windows can't hold every character, which would stop the program.
    sys.stdout.reconfigure(errors="replace")
    # The diary is opened first, so no note is typed for nothing if that fails.
    try:
        conn = _open_diary(path)
        label, before = "FAKE" if is_fake(conn) else "Your", list_sessions(conn)
    except sqlite3.Error as error:
        raise SystemExit(f"Can't open the diary. {_explain(error)}") from None
    except KeyboardInterrupt:
        raise SystemExit("\nNothing was saved.") from None
    with closing(conn):
        try:
            print(f"{label} diary: {path or DEFAULT_DB_PATH}")
            _add_note(conn)
        except (KeyboardInterrupt, EOFError):
            raise SystemExit(f"\n{_after_stopping(conn, before)}") from None
        except UnicodeDecodeError:  # only when the input comes from a file or a program
            raise SystemExit("Your input can't be read as text. Nothing was saved.") from None


def _open_diary(path: Path | None) -> sqlite3.Connection:
    """Open the user's own diary, or another file if it already is a diary.

    Opening a file adds the diary's tables to it, so anything else has to be refused first.
    """
    if path is None:
        return connect(DEFAULT_DB_PATH)
    if not path.exists():
        raise SystemExit(f"There is no such file: {path}")
    if not path.is_file() or not _is_diary(path):
        raise SystemExit(f"This is not a diary: {path}")
    return connect(path)


def _is_diary(path: Path) -> bool:
    """Look for the diary's tables and columns without changing the file.

    Another training app can have tables with the same names, so the columns count too.
    """
    try:
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as conn:
            conn.execute("SELECT id, session_date, notes FROM sessions LIMIT 0")
            conn.execute(
                "SELECT id, session_id, set_number, lift, weight_kg, reps, rpe FROM sets LIMIT 0"
            )
            conn.execute("SELECT name FROM lifts LIMIT 0")
    except sqlite3.DatabaseError as error:
        # A missing table or column, or no database at all. Other problems, such as a lock,
        # say nothing about what the file is.
        if error.sqlite_errorname in ("SQLITE_ERROR", "SQLITE_NOTADB"):
            return False
        raise
    return True


def _add_note(conn: sqlite3.Connection) -> None:
    """Ask for a note until one can be used, then check and save it.

    The sets only come from the newest version, but every version is kept.
    """
    print('Type or paste your note. Type "done" on its own line to finish.')
    earlier = []
    while True:
        note = _type_note()
        # A version that is typed again counts as the newest, and is kept once.
        earlier = [version for version in earlier if version != note]
        try:
            sets, other_exercises = _read_note(note)
            break
        except ModelUnavailable as error:  # typing the note again wouldn't help
            raise SystemExit(
                f"Nothing was saved. Problem: {error}\n"
                "Copy your note from above if you want to try again."
            ) from None
        except (ModelError, ValueError) as error:
            print(f"Can't use this note: {_why_unusable(error)}")
        finally:
            # Also after a problem, or the rest of a pasted text would go into the next note.
            _drop_waiting_input()
        if note.strip():
            earlier.append(note)
        print(
            '\nType the note again, a bit differently if you can, then "done".'
            " Ctrl+C stops without saving."
        )
    sets = ask_about_set_counts(sets, input, print)
    sets, other_exercises = ask_about_sets(sets, other_exercises, input, print)
    confirm_and_save(conn, note, sets, other_exercises, input, print, earlier=earlier)


def _type_note() -> str:
    lines = []
    while (line := input()).strip().casefold() != "done":
        lines.append(line)
    return "\n".join(lines)


def _read_note(note: str) -> tuple[list[SetToConfirm], list[str]]:
    """Let the model read the note. A ModelError or ValueError says why it can't be used."""
    if not note.strip():
        raise ValueError("It is empty.")
    prepare_to_confirm(note, [])  # refuses pounds and stone without waiting for the model
    print("\nReading your note...")
    read = read_form(fill_in_form(note))
    return prepare_to_confirm(note, read.sets), read.other_exercises


def _why_unusable(error: Exception) -> str:
    if not isinstance(error, LostLiftError):
        return str(error)
    names = ", ".join(_one_line(name) for name in error.names)
    return (
        "The model listed these tracked lifts as other exercises, so their sets would be"
        f" lost: {names}."
    )


def _drop_waiting_input() -> None:
    """Throw away lines that are already waiting, so they can't answer a question.

    They come from a pasted text with "done" in the middle, or from typing during the wait.
    """
    if not sys.stdin.isatty():
        return
    try:
        import msvcrt
    except ImportError:  # not Windows
        import termios

        termios.tcflush(sys.stdin, termios.TCIFLUSH)
        return
    while msvcrt.kbhit():
        msvcrt.getwch()


def _after_stopping(conn: sqlite3.Connection, before: list[Session]) -> str:
    """Look in the diary, because Ctrl+C can come just after the entry was saved."""
    try:
        changed = list_sessions(conn) != before
    except sqlite3.Error:
        return "Stopped. Couldn't check whether your entry was saved."
    if not changed:
        return "Nothing was saved."
    # Almost certainly this entry, but another window could have saved one too.
    return "Stopped. The diary has a new entry, probably this one. Check before you type it again."


if __name__ == "__main__":
    main()
