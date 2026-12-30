"""Score a way of searching the notes, using the tuning questions and the FAKE diary only.

Commands: python -m gym_diary.search_scoring         (score the word search)
          python -m gym_diary.search_scoring --save  (also save the result)

There is no option for the held-back questions or for another diary, on purpose.
Results hold question ids, dates, counts and settings, but no questions or notes.
"""

import json
import sqlite3
import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from gym_diary.db import is_fake
from gym_diary.question_set import NO_ANSWER_PATH, NOTE_PATH, SPLIT_PATH, TUNING, read_lines
from gym_diary.scoring import RESULTS_FOLDER
from gym_diary.trial_diary import load_trial_diary
from gym_diary.word_search import COMMON_WORDS, TOP, search_notes

WORD_SEARCH = {
    "search": "BM25 (SQLite FTS5, default weights)",
    "words": "any shared word is enough, endings trimmed (Porter, built into FTS5)",
    "common_words": f"PostgreSQL 17 english.stop, {len(COMMON_WORDS)} words ignored",
}

# Takes the diary and a question. Returns the dates of the notes it found, best first.
Search = Callable[[sqlite3.Connection, str], list[str]]


def load_tuning_questions() -> tuple[list[dict], list[dict]]:
    """Return the tuning questions about notes, and the tuning questions with no answer."""
    tuning = set(json.loads(SPLIT_PATH.read_text(encoding="utf-8"))[TUNING])
    notes, no_answers = (
        [q for q in read_lines(path) if q["id"] in tuning] for path in (NOTE_PATH, NO_ANSWER_PATH)
    )
    return notes, no_answers


def score_search(search: Search, settings: dict) -> dict:
    """Ask the search every tuning question and count what it found."""
    notes, no_answers = load_tuning_questions()
    conn = load_trial_diary()
    try:
        if not is_fake(conn):
            raise ValueError("only a diary labelled as fake can be scored")
        days = {row["session_date"] for row in conn.execute("SELECT session_date FROM sessions")}
        returned = {}
        for question in notes + no_answers:
            dates = search(conn, question["question"])[:TOP]
            if not set(dates) <= days:  # also keeps note text out of saved results
                raise ValueError(f"{question['id']}: the search returned a date not in the diary")
            returned[question["id"]] = dates
    finally:
        conn.close()
    return {
        "data": "FAKE diary made up by AI",
        "questions": TUNING,
        "top": TOP,
        "settings": settings,
        "all_notes": count_found(notes, returned),
        "shares_word": count_found([q for q in notes if q["shares_word"]], returned),
        "no_shared_word": count_found([q for q in notes if not q["shares_word"]], returned),
        "missed": [q["id"] for q in notes if not set(q["right_dates"]) & set(returned[q["id"]])],
        "no_answer": {
            "questions": len(no_answers),
            "got_notes_anyway": sum(bool(returned[q["id"]]) for q in no_answers),
        },
        "returned_dates": returned,
    }


def count_found(questions: list[dict], returned: dict[str, list[str]]) -> dict[str, int]:
    """Count questions with at least one right date in the top 5, and all the right dates there."""
    hits = [set(q["right_dates"]) & set(returned[q["id"]][:TOP]) for q in questions]
    return {
        "questions": len(questions),
        "found": sum(bool(dates) for dates in hits),
        "right_dates": sum(len(q["right_dates"]) for q in questions),
        "right_dates_found": sum(len(dates) for dates in hits),
    }


def summary(result: dict) -> str:
    """Say the scores in plain words, as counts."""
    lines = ["Tuning questions only, on the FAKE diary"]
    for key, name in (
        ("all_notes", "All note questions"),
        ("shares_word", "Shares a key word"),
        ("no_shared_word", "Shares no key word"),
    ):
        part = result[key]
        lines.append(
            f"{name}: found {part['found']} of {part['questions']}"
            f" ({part['right_dates_found']} of {part['right_dates']} right notes)"
        )
    part = result["no_answer"]
    lines.append(
        f"No-answer questions: got notes anyway {part['got_notes_anyway']} of {part['questions']}"
    )
    return "\n".join(lines)


def save_result(result: dict, name: str, now: datetime, folder: Path = RESULTS_FOLDER) -> Path:
    """Save a result in a new file. It never replaces an old one."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{now:%Y-%m-%dT%H-%M-%S}_{name}.json"
    with path.open("x", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(result, indent=2) + "\n")
    return path


def word_search(conn: sqlite3.Connection, question: str) -> list[str]:
    return [found.date for found in search_notes(conn, question)]


def main(arguments: list[str], folder: Path = RESULTS_FOLDER) -> None:
    if arguments not in ([], ["--save"]):
        raise SystemExit("The only option is --save")
    now = datetime.now()
    result = {
        "date": now.isoformat(timespec="seconds"),
        **score_search(word_search, WORD_SEARCH),
    }
    print(summary(result))
    print(f"Missed questions: {len(result['missed'])}")
    for question in load_tuning_questions()[0]:
        if question["id"] in result["missed"]:
            got = ", ".join(result["returned_dates"][question["id"]]) or "nothing"
            print(f"  {question['id']}: {question['question']}")
            print(f"    right: {', '.join(question['right_dates'])}; got: {got}")
    if arguments:
        print(f"Saved to {save_result(result, 'word-search', now, folder)}")


if __name__ == "__main__":
    main(sys.argv[1:])
