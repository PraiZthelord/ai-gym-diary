"""Turn time words copied from a question, such as "last month", into dates.

Only the times in part 3 of docs/number_questions_plan.md are known. Anything else is unclear,
so the user is told instead of getting a number for the wrong days.
"""

import re
from dataclasses import dataclass
from datetime import date, timedelta

MAX_DAYS = 3650

_MONTHS = (
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
)
_MONTH = rf"(?P<month>{'|'.join(_MONTHS)})"
_YEAR = r"(?P<year>(?:19|20)[0-9]{2})"

_LAST_DAYS = re.compile(r"(?:in )?(?:the )?last (?P<number>[0-9]{1,4}) (?P<unit>day|week)s?")
_IN_MONTH = re.compile(rf"(?:in )?{_MONTH}(?: {_YEAR})?")
_IN_YEAR = re.compile(rf"(?:in )?{_YEAR}")
_SINCE_MONTH = re.compile(rf"since {_MONTH}(?: {_YEAR})?")


@dataclass(frozen=True)
class Dates:
    """The first and last day to look at, both included. No start means from the beginning."""

    start: str | None
    end: str


def find_dates(words: str | None, today: date) -> Dates | None:
    """Return the dates the time words mean, or None if they are unclear.

    No words at all means everything up to today. No range ever goes past today.
    """
    if words is None or not words.strip():
        return Dates(None, today.isoformat())
    days = _first_and_last_day(" ".join(words.casefold().split()).rstrip(" .,?!"), today)
    if days is None or days[0] > today:
        return None
    start, end = days
    return Dates(start.isoformat(), min(end, today).isoformat())


def month_name(day: date) -> str:
    """The English month, whatever language the computer uses."""
    return _MONTHS[day.month - 1].capitalize()


def _first_and_last_day(words: str, today: date) -> tuple[date, date] | None:
    """The days the words mean. They may still be in the future."""
    day = timedelta(days=1)
    monday = today - today.weekday() * day
    first_of_month = today.replace(day=1)
    fixed = {
        "today": (today, today),
        "yesterday": (today - day, today - day),
        "this week": (monday, today),
        "this month": (first_of_month, today),
        "this year": (date(today.year, 1, 1), today),
        "last week": (monday - 7 * day, monday - day),
        "last month": ((first_of_month - day).replace(day=1), first_of_month - day),
        "last year": _whole_year(today.year - 1),
    }
    if words in fixed:
        return fixed[words]
    if match := _LAST_DAYS.fullmatch(words):
        number = int(match["number"]) * (7 if match["unit"] == "week" else 1)
        return (today - (number - 1) * day, today) if 1 <= number <= MAX_DAYS else None
    if match := _IN_MONTH.fullmatch(words):
        return _whole_month(match, today)
    if match := _SINCE_MONTH.fullmatch(words):
        return _whole_month(match, today)[0], today
    if match := _IN_YEAR.fullmatch(words):
        return _whole_year(int(match["year"]))
    return None


def _whole_year(year: int) -> tuple[date, date]:
    return date(year, 1, 1), date(year, 12, 31)


def _whole_month(match: re.Match, today: date) -> tuple[date, date]:
    """The month in the match. Without a year, the latest one that has started."""
    month = _MONTHS.index(match["month"]) + 1
    if match["year"]:
        year = int(match["year"])
    else:
        year = today.year if month <= today.month else today.year - 1
    next_month = date(year + month // 12, month % 12 + 1, 1)
    return date(year, month, 1), next_month - timedelta(days=1)
