"""Score how well the AI decides which notes answer a question, or says "I don't know".

Command: python -m gym_diary.answer_scoring

It uses the tuning questions and the FAKE diary only, and always saves the result. It takes no
options, on purpose. The limits and the rules are explained in DECISIONS.md.
Results hold question ids, dates, counts and settings, but no questions or notes.
"""

import hashlib
import json
import sys
from datetime import date, datetime
from pathlib import Path
from statistics import median
from time import perf_counter

from gym_diary.db import is_fake
from gym_diary.llm import (
    DEFAULT_MODEL,
    ModelError,
    ModelUnavailable,
    TextTooLong,
    installed_model_id,
)
from gym_diary.meaning_search import search_notes_by_meaning
from gym_diary.note_answer import INSTRUCTIONS, SCHEMA, notes_that_answer
from gym_diary.question_set import TODAY, TUNING
from gym_diary.scoring import RESULTS_FOLDER
from gym_diary.search_scoring import load_tuning_questions, meaning_settings, save_result
from gym_diary.trial_diary import load_trial_diary
from gym_diary.word_search import TOP

# The version chosen before scoring, as shown by: ollama list
ANSWER_MODEL_ID = "9cf69da2b16d"

# The first version, which gave the AI all 5 notes at once
OLD_RESULT = RESULTS_FOLDER / "2026-12-31T14-22-31_note-answers.json"

# The groups. For a note question, it depends on whether the search found a right note.
NO_ANSWER, FOUND, NOT_FOUND = "no_answer", "right_note_found", "right_note_not_found"
EXPECTED_FOUND = 9
EXPECTED_NOT_FOUND = ["n36"]

RIGHT, WRONG, I_DONT_KNOW, BROKEN = "right", "wrong", "i_dont_know", "broken"
OUTCOMES = (RIGHT, WRONG, I_DONT_KNOW, BROKEN)

# Set before scoring: name, what it counts, and the most that is allowed.
LIMITS = (
    ("no_answer_wrong", "Answered a question that has no answer", 1),
    ("found_i_dont_know", 'Said "I don\'t know" with a right note among the 5', 2),
    ("found_wrong", "Named only wrong notes with a right note among the 5", 1),
    ("broken", "Broken replies", 0),
)


class CannotScore(Exception):
    """The scoring must stop. The message is safe to show."""


def score_answers() -> dict:
    """Ask the AI every tuning question and count the outcomes."""
    settings = _answer_settings()
    search_settings = meaning_settings()
    notes, no_answers = load_tuning_questions()
    questions = notes + no_answers
    conn = load_trial_diary()
    try:
        if not is_fake(conn):
            raise CannotScore("only a diary labelled as fake can be scored")
        found = {
            q["id"]: [n.date for n in search_notes_by_meaning(conn, q["question"])]
            for q in questions
        }
        groups = _groups(notes, no_answers, found)
        answers = {
            q["id"]: {
                "group": groups[q["id"]],
                **_answer(conn, q, found[q["id"]]),
            }
            for q in questions
        }
    finally:
        conn.close()

    counts = {
        group: _count(a for a in answers.values() if a["group"] == group)
        for group in (NO_ANSWER, FOUND, NOT_FOUND)
    }
    counts[FOUND].update(_count_dates(notes, answers))
    limits = _check_limits(counts)
    return {
        "data": "FAKE diary made up by AI",
        "questions": TUNING,
        "top": TOP,
        "today": TODAY,
        "search_settings": search_settings,
        "answer_settings": settings,
        **counts,
        "limits": limits,
        "within_limits": all(limit["met"] for limit in limits.values()),
        "seconds": {
            "median": median(a["seconds"] for a in answers.values()),
            "slowest": max(a["seconds"] for a in answers.values()),
        },
        "answers": answers,
    }


def _answer_settings() -> dict:
    """Return the model and the prompt used, refusing another version of the model."""
    model_id = installed_model_id(DEFAULT_MODEL)
    if not model_id.startswith(ANSWER_MODEL_ID):
        raise CannotScore(f"the installed {DEFAULT_MODEL} is not version {ANSWER_MODEL_ID}")
    return {
        "model": DEFAULT_MODEL,
        "model_id": model_id,
        "method": "one note at a time",
        "prompt_sha256": hashlib.sha256(INSTRUCTIONS.encode()).hexdigest(),
        "form_sha256": hashlib.sha256(json.dumps(SCHEMA).encode()).hexdigest(),
    }


def _groups(notes: list[dict], no_answers: list[dict], found: dict) -> dict[str, str]:
    """Put each question in its group. The limits only fit the groups expected beforehand."""
    groups = {q["id"]: NO_ANSWER for q in no_answers}
    for q in notes:
        groups[q["id"]] = FOUND if set(q["right_dates"]) & set(found[q["id"]]) else NOT_FOUND
    not_found = [i for i, group in groups.items() if group == NOT_FOUND]
    if list(groups.values()).count(FOUND) != EXPECTED_FOUND or not_found != EXPECTED_NOT_FOUND:
        raise CannotScore(f"the groups are not as expected: the search missed {not_found}")
    return groups


def _answer(conn, question: dict, found: list[str]) -> dict:
    """Ask the AI one question. Say what came out and how long it took, with its search."""
    start = perf_counter()
    try:
        chosen = notes_that_answer(conn, question["question"], date.fromisoformat(TODAY))
    except (ModelUnavailable, TextTooLong):
        raise  # nothing was learned about the AI's answers, so the whole run stops
    except ModelError as exc:
        seconds = round(perf_counter() - start, 1)
        return {
            "outcome": BROKEN,
            "found": found,
            "named": [],
            "error": str(exc),
            "seconds": seconds,
        }
    seconds = round(perf_counter() - start, 1)
    named = [note.date for note in chosen]
    if not set(named) <= set(found):
        raise CannotScore(f"{question['id']}: the two searches found different notes")
    if not named:
        outcome = I_DONT_KNOW
    else:
        outcome = RIGHT if set(named) & set(question["right_dates"]) else WRONG
    return {"outcome": outcome, "found": found, "named": named, "seconds": seconds}


def _count(answers) -> dict[str, int]:
    outcomes = [answer["outcome"] for answer in answers]
    return {"questions": len(outcomes), **{name: outcomes.count(name) for name in OUTCOMES}}


def _count_dates(notes: list[dict], answers: dict) -> dict[str, int]:
    """Count the right dates that could be named, and wrong dates beside a right one."""
    could_name = named = 0
    extra = []
    for q in notes:
        answer = answers[q["id"]]
        if answer["group"] == FOUND:
            right = set(q["right_dates"])
            could_name += len(right & set(answer["found"]))
            named += len(right & set(answer["named"]))
            if answer["outcome"] == RIGHT:
                extra.append(len(set(answer["named"]) - right))
    return {
        "right_dates": could_name,
        "right_dates_named": named,
        "answers_with_extra_dates": sum(number > 0 for number in extra),
        "extra_dates": sum(extra),
    }


def _check_limits(counts: dict) -> dict[str, dict]:
    totals = {
        "no_answer_wrong": (counts[NO_ANSWER][WRONG], counts[NO_ANSWER]["questions"]),
        "found_i_dont_know": (counts[FOUND][I_DONT_KNOW], counts[FOUND]["questions"]),
        "found_wrong": (counts[FOUND][WRONG], counts[FOUND]["questions"]),
        "broken": (
            sum(group[BROKEN] for group in counts.values()),
            sum(group["questions"] for group in counts.values()),
        ),
    }
    return {
        name: {
            "count": totals[name][0],
            "questions": totals[name][1],
            "at_most": most,
            "met": totals[name][0] <= most,
        }
        for name, _, most in LIMITS
    }


def summary(result: dict) -> str:
    """Say the result in plain words, with every answer that was not fully good."""
    found, no_answer = result[FOUND], result[NO_ANSWER]
    lines = [
        "Tuning questions only, on the FAKE diary",
        f"Named a right note: {found[RIGHT]} of {found['questions']}",
        (
            f'Said "I don\'t know" when there is no answer: {no_answer[I_DONT_KNOW]}'
            f" of {no_answer['questions']}"
        ),
        "",
    ]
    for name, text, _ in LIMITS:
        limit = result["limits"][name]
        lines.append(
            f"{text}: {limit['count']} of {limit['questions']}"
            f" (at most {limit['at_most']}: {'ok' if limit['met'] else 'MISSED'})"
        )
    lines += [f"Within the limits: {'yes' if result['within_limits'] else 'no'}", ""]
    for question_id in EXPECTED_NOT_FOUND:
        outcome = result["answers"][question_id]["outcome"].replace("i_dont_know", "I don't know")
        lines.append(f"{question_id}, whose right note was not among the 5: {outcome}")
    lines += [
        f"Right dates named: {found['right_dates_named']} of {found['right_dates']}",
        (
            f"Wrong dates beside a right one: {found['extra_dates']}"
            f" in {found['answers_with_extra_dates']} answers"
        ),
    ]
    seconds = result["seconds"]
    lines.append(
        f"Seconds for one question: usually {seconds['median']}, slowest {seconds['slowest']}"
    )
    return "\n".join(lines + _not_good(result))


def side_by_side(old: dict, new: dict) -> str:
    """Show the counts of the first version next to this one."""
    rows = [("", "Old", "New")]

    def add(text, value):
        rows.append((text, value(old), value(new)))

    add("Named a right note", lambda r: f"{r[FOUND][RIGHT]} of {r[FOUND]['questions']}")
    add(
        'Said "I don\'t know" when there is no answer',
        lambda r: f"{r[NO_ANSWER][I_DONT_KNOW]} of {r[NO_ANSWER]['questions']}",
    )
    for name, text, _ in LIMITS:
        add(
            text,
            lambda r, name=name: (
                f"{r['limits'][name]['count']} of {r['limits'][name]['questions']}"
            ),
        )
    for question_id in EXPECTED_NOT_FOUND:
        add(
            f"{question_id}, whose right note was not among the 5",
            lambda r, i=question_id: r["answers"][i]["outcome"].replace(
                "i_dont_know", "I don't know"
            ),
        )
    add("Within the limits", lambda r: "yes" if r["within_limits"] else "no")
    lines = [f"{text:<55}{before:<14}{now}" for text, before, now in rows]
    same = all(old["answers"][i]["found"] == a["found"] for i, a in new["answers"].items())
    lines.append(f"Both had the same 5 notes for every question: {'yes' if same else 'no'}")
    return "\n".join(lines)


def _not_good(result: dict) -> list[str]:
    """List the questions with a bad outcome, or with a date too many or too few."""
    lines = ["", "Answers to look at:"]
    notes, no_answers = load_tuning_questions()
    for q in notes + no_answers:
        answer = result["answers"][q["id"]]
        could_name = set(q["right_dates"]) & set(answer["found"])
        if answer["outcome"] != BROKEN and set(answer["named"]) == could_name:
            continue
        lines += [
            f"  {q['id']}: {q['question']}",
            (
                f"    right: {', '.join(q['right_dates']) or 'no answer in the diary'};"
                f" named: {', '.join(answer['named']) or answer.get('error', 'nothing')}"
            ),
        ]
    return lines if len(lines) > 2 else ["", "Answers to look at: none"]


def main(arguments: list[str], folder: Path = RESULTS_FOLDER) -> None:
    if arguments:
        raise SystemExit("This command takes no options")
    old = json.loads(OLD_RESULT.read_text(encoding="utf-8"))
    now = datetime.now()
    try:
        result = {"date": now.isoformat(timespec="seconds"), **score_answers()}
    except (ModelError, CannotScore) as exc:
        raise SystemExit(f"Problem: {exc}. Nothing was scored or saved.") from None
    path = save_result(result, "note-answers", now, folder)
    print(summary(result))
    print()
    print(side_by_side(old, result))
    print(f"Saved to {path}")


if __name__ == "__main__":
    main(sys.argv[1:])
