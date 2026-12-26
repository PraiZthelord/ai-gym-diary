"""Score how well a model reads training notes, using made-up notes with known answers.

Saved results contain the notes, so never use this on a real diary.
"""

import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path

from gym_diary.entry import FormError, LostLiftError, ReadSet, read_form
from gym_diary.llm import ModelError, ModelUnavailable
from gym_diary.names import is_in_note

RESULTS_FOLDER = Path(__file__).resolve().parents[2] / "evals" / "results"

_FIELDS = [f.name for f in fields(ReadSet) if f.compare]
# Cost of leaving a set unpaired. Two unpaired sets cost more than one pair with every
# field wrong, so a badly misread set isn't counted as one missed set plus one extra.
_UNPAIRED = len(_FIELDS) / 2 + 0.5


@dataclass(frozen=True)
class Case:
    """A made-up note and the form a perfect reader would fill in."""

    id: str
    text: str
    expected: dict


@dataclass(frozen=True)
class CaseResult:
    id: str
    text: str
    expected: dict
    answer: dict | None  # what the model returned, even if unusable; None if it returned nothing
    problem: str | None  # why the answer was unusable, or None if it was fine
    exact: bool
    wrong: list[str]  # "sets", "other exercises" or both; empty if exact or unusable
    invented: list[str]
    lost: list[str]  # tracked lifts the model listed as other exercises


@dataclass(frozen=True)
class Report:
    model: str
    prompt_version: str
    date: str
    total: int  # notes scored, without the skipped ones
    skipped: int
    exact: int
    no_answer: int
    invented_values: int
    notes_with_invented_values: int
    lost_lifts: int
    cases: list[CaseResult]

    def summary(self) -> str:
        return (
            f"{self.model}, prompt {self.prompt_version}, {self.date}\n"
            f"Notes skipped:   {self.skipped}\n"
            f"Exact matches:   {self.exact}/{self.total}\n"
            f"Invented values: {self.invented_values}, counted per set or exercise"
            f" (in {self.notes_with_invented_values}/{self.total} notes)\n"
            f"Unusable answers: {self.no_answer}/{self.total}\n"
            f'Lifts lost as "other": {self.lost_lifts} (these answers count as unusable)'
        )


def load_cases(path: str | Path, skip: Callable[[str], bool] = lambda text: False) -> list[Case]:
    """Read notes from a file with one JSON object per line, checking every answer.

    Each line has an id, a text, the right sets and maybe other_exercises.
    Notes whose text makes skip() true are left out.
    """
    cases = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
            if skip(data["text"]):
                continue
            rows = [{"name": None, "set_count": 1} | row for row in data["sets"]]
            for row in rows:
                row.pop("unit", None)  # always kg, so it isn't scored
            others = data.get("other_exercises", [])
            case = Case(data["id"], data["text"], {"sets": rows, "other_exercises": others})
            read_form(case.expected)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"line {number}: {exc}") from exc
        if any(case.id == other.id for other in cases):
            raise ValueError(f"line {number}: the id {case.id!r} is used twice")
        cases.append(case)
    return cases


def prompt_version(label: str, instructions: str, schema: dict) -> str:
    """Name a prompt by its label plus a fingerprint, so any change to it shows."""
    content = json.dumps([instructions, schema])
    return f"{label}-{hashlib.sha256(content.encode()).hexdigest()[:8]}"


def score(
    cases: list[Case],
    read: Callable[[str], dict],
    model: str,
    version: str,
    now: datetime,
    skipped: int = 0,
) -> Report:
    """Let read() fill in a form for each note, and compare it with the right answer.

    skipped is how many notes were left out of the cases, to save it with the result.
    """
    results = [_score_case(case, read) for case in cases]
    return Report(
        model=model,
        prompt_version=version,
        date=now.isoformat(timespec="seconds"),
        total=len(results),
        skipped=skipped,
        **totals(results),
        cases=results,
    )


def totals(results: list[CaseResult]) -> dict[str, int]:
    """Count what a report shows, for all its notes or only some of them."""
    return {
        "exact": sum(r.exact for r in results),
        "no_answer": sum(r.problem is not None for r in results),
        "invented_values": sum(len(r.invented) for r in results),
        "notes_with_invented_values": sum(bool(r.invented) for r in results),
        "lost_lifts": sum(len(r.lost) for r in results),
    }


def save_report(report: Report, folder: str | Path = RESULTS_FOLDER) -> Path:
    """Save a report as a new file. An earlier result is never replaced."""
    name = f"{report.date}_{report.model}_{report.prompt_version}"
    path = Path(folder) / (re.sub(r"[^\w.-]", "-", name) + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(asdict(report), file, indent=2, ensure_ascii=False)
        file.write("\n")
    return path


def find_invented_exercises(text: str, got: list[str]) -> list[str]:
    """List the other exercises whose names aren't written in the note as whole words."""
    return [f"other exercise: {n}, which isn't in the note" for n in got if not is_in_note(n, text)]


def find_invented(text: str, expected: list[ReadSet], got: list[ReadSet]) -> list[str]:
    """List what the model made up in the sets. Three things count, once per set:

    - a value where the note doesn't say one
    - a wrong number that isn't written in the note
    - a whole set that isn't in the note

    Right sets in the wrong order are a mistake, but not made up. Only digits are
    recognised as written numbers, so a wrong 5 counts as made up if the note says "five".
    """
    written = _written_numbers(text)
    invented = []
    for right, answer in _pair_up(*_without_right_sets(expected, got)):
        if answer is None:
            continue  # a missed set is a mistake, but nothing was made up
        if right is None:
            invented.append("extra set")
            continue
        for field in _FIELDS:
            want, have = getattr(right, field), getattr(answer, field)
            if have is None or have == want:
                continue
            if want is None:
                invented.append(f"{field}: {have}, but the note doesn't say")
            elif not isinstance(have, str) and have not in written:
                invented.append(f"{field}: {have}, which isn't in the note")
    return invented


def _written_numbers(text: str) -> set[float]:
    numbers = {float(n) for n in re.findall(r"\d+(?:\.\d+)?", text)}
    # A comma can separate a list (5,3,1) or mark a decimal (102,5), so accept both.
    pairs = re.findall(r"(?=(?<!\d)(\d+,\d+))", text)
    return numbers | {float(pair.replace(",", ".")) for pair in pairs}


def _without_right_sets(
    expected: list[ReadSet], got: list[ReadSet]
) -> tuple[list[ReadSet], list[ReadSet]]:
    """Take out the sets that appear in both lists, whatever their order."""
    missed, wrong = list(expected), []
    for answer in got:
        if answer in missed:
            missed.remove(answer)
        else:
            wrong.append(answer)
    return missed, wrong


def _score_case(case: Case, read: Callable[[str], dict]) -> CaseResult:
    expected = read_form(case.expected).sets
    answer, problem, exact, wrong, invented, lost = None, None, False, [], [], []
    try:
        answer = read(case.text)
        got = read_form(answer)
    except ModelUnavailable:
        raise  # says nothing about how well the model reads, so there is no score
    except (ModelError, FormError) as exc:
        problem = str(exc)
        if isinstance(exc, LostLiftError):
            lost = exc.names
    else:
        if got.sets != expected:
            wrong.append("sets")
        if _plain(got.other_exercises) != _plain(case.expected["other_exercises"]):
            wrong.append("other exercises")
        exact = not wrong
        invented = find_invented(case.text, expected, got.sets)
        invented += find_invented_exercises(case.text, got.other_exercises)
    return CaseResult(
        case.id, case.text, case.expected, answer, problem, exact, wrong, invented, lost
    )


def _plain(names: list[str]) -> list[str]:
    """Names without capitals, extra spaces or order, to compare two lists."""
    return sorted(" ".join(name.casefold().split()) for name in names)


def _pair_up(
    expected: list[ReadSet], got: list[ReadSet]
) -> list[tuple[ReadSet | None, ReadSet | None]]:
    """Match each answered set to the right one, keeping order, with the fewest differences.

    Without this, one skipped set would make every later set look wrong.
    """
    # best[i][j] = (cost, pairs) for the first i expected and first j answered sets
    best = [[(0.0, [])] * (len(got) + 1) for _ in range(len(expected) + 1)]
    for i in range(len(expected) + 1):
        for j in range(len(got) + 1):
            options = []
            if i and j:
                right, answer = expected[i - 1], got[j - 1]
                differences = sum(getattr(right, f) != getattr(answer, f) for f in _FIELDS)
                cost, pairs = best[i - 1][j - 1]
                options.append((cost + differences, [*pairs, (right, answer)]))
            if i:
                cost, pairs = best[i - 1][j]
                options.append((cost + _UNPAIRED, [*pairs, (expected[i - 1], None)]))
            if j:
                cost, pairs = best[i][j - 1]
                options.append((cost + _UNPAIRED, [*pairs, (None, got[j - 1])]))
            if options:
                best[i][j] = min(options, key=lambda option: option[0])
    return best[-1][-1][1]
