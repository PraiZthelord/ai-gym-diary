"""Look up the number for a checked choice, and say it with what was understood.

Every number comes from SQL in queries.py. The model never writes one.
"""

import sqlite3
from datetime import date
from itertools import groupby

from gym_diary import queries
from gym_diary.number_choice import NumberChoice
from gym_diary.queries import DayCount, LoggedSet
from gym_diary.times import Dates, month_name

_IN_WORDS = {
    "best_set": "best set",
    "last_session": "last session",
    "lift_history": "every set",
    "count_lift_days": "number of days",
    "count_training_days": "number of training days",
}
_NOTE_DAYS = "Days with only a note aren't counted."


def answer_number(conn: sqlite3.Connection, choice: NumberChoice) -> str:
    """Return the answer, under a line that says which function, lift and dates were used."""
    lift = choice.lift and choice.lift.replace("_", " ")
    days = _describe_dates(choice.dates)
    understood = ", ".join(part for part in (_IN_WORDS[choice.function], lift, days) if part)
    return f"I understood: {understood}\n{_look_up(conn, choice, lift, days)}"


def _look_up(conn: sqlite3.Connection, choice: NumberChoice, lift: str | None, days: str) -> str:
    dates = {"start": choice.dates.start, "end": choice.dates.end}
    if choice.function == "count_training_days":
        found = queries.count_training_days(conn, **dates)
        answer = _count(found) if found.count else f"No training days saved, {days}."
        return f"{answer}\n{_NOTE_DAYS}"

    found = getattr(queries, choice.function)(conn, choice.lift, **dates)
    if not found or found == DayCount(()):
        return f"No sets saved for {lift}, {days}."
    if choice.function == "best_set":
        return f"Heaviest set: {_describe_set(found)} on {found.date}"
    if choice.function == "count_lift_days":
        return _count(found)
    by_day = [
        f"{day}: {', '.join(map(_describe_set, sets))}"
        for day, sets in groupby(found, key=lambda logged: logged.date)
    ]
    if choice.function == "last_session":
        return f"Last done on {by_day[0]}"
    heading = f"{_plural(len(found), 'set')} on {_plural(len(by_day), 'day')}:"
    return "\n    ".join([heading, *by_day])


def _count(found: DayCount) -> str:
    return f"{_plural(found.count, 'day')}: {', '.join(day.date for day in found.days)}"


def _plural(number: int, word: str) -> str:
    return f"{number} {word}{'s' * (number != 1)}"


def _describe_set(logged: LoggedSet) -> str:
    rpe = "" if logged.rpe is None else f" (RPE {logged.rpe:g})"
    return f"{logged.weight_kg:.10g} kg x {logged.reps}{rpe}"


def _describe_dates(dates: Dates) -> str:
    """Such as "1 to 30 November 2025", without repeating a month or year."""
    end = date.fromisoformat(dates.end)
    last = f"{end.day} {month_name(end)} {end.year}"
    if dates.start is None:
        return f"everything up to {last}"
    start = date.fromisoformat(dates.start)
    if start == end:
        return last
    first = str(start.day)
    if (start.year, start.month) != (end.year, end.month):
        first += f" {month_name(start)}"
    if start.year != end.year:
        first += f" {start.year}"
    return f"{first} to {last}"
