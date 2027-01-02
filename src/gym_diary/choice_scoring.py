"""Score how well the AI picks the number function, lift and dates for 30 practice questions.

Command: python -m gym_diary.choice_scoring

The questions are about the FAKE diary, and no diary is opened. It takes no options, on
purpose, and always saves the result. The limits and rules are explained in DECISIONS.md.
Results hold question ids, choices, counts and settings, but no words from the questions.
"""

import hashlib
import json
import sys
from datetime import date, datetime
from pathlib import Path
from statistics import median
from time import perf_counter

from gym_diary.answer_scoring import ANSWER_MODEL_ID
from gym_diary.llm import (
    DEFAULT_MODEL,
    ModelError,
    ModelUnavailable,
    TextTooLong,
    installed_model_id,
)
from gym_diary.number_choice import INSTRUCTIONS, TOOLS, NumberChoice, UnclearQuestion, choose
from gym_diary.question_set import FOLDER, TODAY, read_lines
from gym_diary.scoring import RESULTS_FOLDER
from gym_diary.search_scoring import save_result
from gym_diary.times import Dates

QUESTIONS_PATH = FOLDER / "function_questions.jsonl"
RIGHT, WRONG, REFUSED = "right", "wrong", "refused"
LIMITS = {WRONG: 2, REFUSED: 6}  # the most allowed of all 30, set before scoring


def score_choices(questions: list[dict]) -> tuple[dict, dict[str, str]]:
    """Ask the AI every question once. Returns the result, and what to show for each answer."""
    settings = _settings()
    answers, details = {}, {}
    for q in questions:
        answers[q["id"]], details[q["id"]] = _answer(q)
    counts = _count(answers.values())
    limits = {name: {"at_most": most, "met": counts[name] <= most} for name, most in LIMITS.items()}
    seconds = [answer["seconds"] for answer in answers.values()]
    result = {
        "data": "practice questions about the FAKE diary, made up by AI",
        "today": TODAY,
        "settings": settings,
        "counts": counts,
        "number_questions": _count(answers[q["id"]] for q in questions if q["function"]),
        "no_function_fits": _count(answers[q["id"]] for q in questions if not q["function"]),
        "limits": limits,
        "within_limits": all(limit["met"] for limit in limits.values()),
        "seconds": {"median": median(seconds), "slowest": max(seconds)},
        "answers": answers,
    }
    return result, details


def _settings() -> dict:
    """Return the model and instructions used, refusing another version of the model."""
    model_id = installed_model_id(DEFAULT_MODEL)
    if not model_id.startswith(ANSWER_MODEL_ID):
        raise ModelError(f"the installed {DEFAULT_MODEL} is not version {ANSWER_MODEL_ID}")
    return {
        "model": DEFAULT_MODEL,
        "model_id": model_id,
        "thinking": True,  # the default of choose()
        "instructions_sha256": hashlib.sha256(INSTRUCTIONS.encode()).hexdigest(),
        "tools_sha256": hashlib.sha256(json.dumps(TOOLS).encode()).hexdigest(),
    }


def _answer(question: dict) -> tuple[dict, str]:
    """Ask one question. Returns what to save, and what to show, which may repeat its words."""
    right = _right_choice(question)
    start = perf_counter()
    try:
        choice = choose(question["question"], date.fromisoformat(TODAY))
    except (ModelUnavailable, TextTooLong) as problem:
        # Nothing was learned about the AI's choices, so the whole run stops.
        raise ModelError(f"{question['id']}: {problem}") from None
    except UnclearQuestion as problem:
        answer, shown = {"outcome": REFUSED, "why": "the lift or time was unclear"}, str(problem)
    except ModelError as problem:
        answer, shown = {"outcome": REFUSED, "why": str(problem)}, str(problem)
    else:
        if choice is None:
            # For a number question this gives no number, so it counts as refused.
            outcome = RIGHT if right is None else REFUSED
            answer = {"outcome": outcome, "why": "sent to the notes"}
        else:
            saved = {
                "function": choice.function,
                "lift": choice.lift,
                "start": choice.dates.start,
                "end": choice.dates.end,
            }
            answer = {"outcome": RIGHT if choice == right else WRONG, "choice": saved}
        shown = _describe(choice)
    return {**answer, "seconds": round(perf_counter() - start, 1)}, shown


def _right_choice(question: dict) -> NumberChoice | None:
    if question["function"] is None:
        return None
    dates = Dates(question["start"], question["end"])
    return NumberChoice(question["function"], question["lift"], dates)


def _describe(choice: NumberChoice | None) -> str:
    if choice is None:
        return "no function fits"
    start, end = choice.dates.start, choice.dates.end
    days = f"{start} to {end}" if start else f"up to {end}"
    return ", ".join(part for part in (choice.function, choice.lift, days) if part)


def _count(answers) -> dict[str, int]:
    outcomes = [answer["outcome"] for answer in answers]
    return {name: outcomes.count(name) for name in (RIGHT, WRONG, REFUSED)}


def summary(result: dict, questions: list[dict], details: dict[str, str]) -> str:
    """Say the result in plain words, with every question that was not right."""
    counts, total = result["counts"], len(questions)
    numbers, notes = result["number_questions"], result["no_function_fits"]
    lines = [
        "Practice questions about the FAKE diary",
        (
            f"Right: {counts[RIGHT]} of {total}"
            f" (number questions: {numbers[RIGHT]} of {sum(numbers.values())},"
            f" no function fits: {notes[RIGHT]} of {sum(notes.values())})"
        ),
    ]
    for name, limit in result["limits"].items():
        met = "ok" if limit["met"] else "MISSED"
        lines.append(
            f"{name.capitalize()}: {counts[name]} of {total} (at most {limit['at_most']}: {met})"
        )
    seconds = result["seconds"]
    lines += [
        f"Within the limits: {'yes' if result['within_limits'] else 'no'}",
        f"Seconds for one question: usually {seconds['median']}, slowest {seconds['slowest']}",
        "",
        "Questions to look at:" + (" none" if counts[RIGHT] == total else ""),
    ]
    for q in questions:
        outcome = result["answers"][q["id"]]["outcome"]
        if outcome != RIGHT:
            lines += [
                f"  {q['id']}, {outcome}: {q['question']}",
                f"    right: {_describe(_right_choice(q))}",
                f"    got: {details[q['id']]}",
            ]
    return "\n".join(lines)


def main(arguments: list[str], folder: Path = RESULTS_FOLDER) -> None:
    if arguments:
        raise SystemExit("This command takes no options")
    questions = read_lines(QUESTIONS_PATH)
    now = datetime.now()
    try:
        result, details = score_choices(questions)
    except ModelError as exc:
        raise SystemExit(f"Problem: {exc}. Nothing was scored or saved.") from None
    result = {"date": now.isoformat(timespec="seconds"), **result}
    path = save_result(result, "function-choices", now, folder)
    print(summary(result, questions, details))
    print(f"Saved to {path}")


if __name__ == "__main__":
    main(sys.argv[1:])
