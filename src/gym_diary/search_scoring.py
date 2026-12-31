"""Score a way of searching the notes, using the tuning questions and the FAKE diary only.

Commands: python -m gym_diary.search_scoring            (score the word search)
          python -m gym_diary.search_scoring --meaning  (score the meaning search)
Add --save to also save the result.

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
from gym_diary.llm import (
    EMBED_MODEL,
    NOTE_PREFIX,
    QUESTION_PREFIX,
    ModelError,
    embed_model_id,
)
from gym_diary.meaning_search import search_notes_by_meaning
from gym_diary.question_set import NO_ANSWER_PATH, NOTE_PATH, SPLIT_PATH, TUNING, read_lines
from gym_diary.scoring import RESULTS_FOLDER
from gym_diary.trial_diary import load_trial_diary
from gym_diary.word_search import COMMON_WORDS, TOP, search_notes

WORD_SEARCH = {
    "search": "BM25 (SQLite FTS5, default weights)",
    "words": "any shared word is enough, endings trimmed (Porter, built into FTS5)",
    "common_words": f"PostgreSQL 17 english.stop, {len(COMMON_WORDS)} words ignored",
}

# The version chosen before scoring, as shown by: ollama list
MEANING_MODEL_ID = "0a109f422b47"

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


def meaning_search(conn: sqlite3.Connection, question: str) -> list[str]:
    return [found.date for found in search_notes_by_meaning(conn, question)]


def meaning_settings() -> dict:
    """Return the settings of the meaning search, refusing another version of the model."""
    model_id = embed_model_id()
    if not model_id.startswith(MEANING_MODEL_ID):
        raise ModelError(f"the installed {EMBED_MODEL} is not version {MEANING_MODEL_ID}")
    return {
        "search": "cosine similarity between vectors, no lowest score",
        "model": f"{EMBED_MODEL}:latest",
        "model_id": model_id,
        "before_a_note": NOTE_PREFIX,
        "before_a_question": QUESTION_PREFIX,
    }


def score_meaning_search() -> dict:
    """Score the meaning search, and list the questions that only one of the searches finds."""
    result = score_search(meaning_search, meaning_settings())
    word = score_search(word_search, WORD_SEARCH)
    result["compared_with_word_search"] = {
        "settings": WORD_SEARCH,
        "word_search_found": word["all_notes"]["found"],
        "only_word_search": [i for i in result["missed"] if i not in word["missed"]],
        "only_meaning_search": [i for i in word["missed"] if i not in result["missed"]],
    }
    return result


def comparison(result: dict) -> str:
    """Say in plain words how the meaning search compares with the word search."""
    part = result["compared_with_word_search"]
    found, total = part["word_search_found"], result["all_notes"]["questions"]
    lines = [
        f"Word search on the same questions: found {found} of {total}",
        f"Only the word search finds: {', '.join(part['only_word_search']) or 'none'}",
        f"Only the meaning search finds: {', '.join(part['only_meaning_search']) or 'none'}",
    ]
    return "\n".join(lines)


def main(arguments: list[str], folder: Path = RESULTS_FOLDER) -> None:
    if sorted(arguments) not in ([], ["--meaning"], ["--save"], ["--meaning", "--save"]):
        raise SystemExit("The only options are --meaning and --save")
    now = datetime.now()
    if "--meaning" in arguments:
        name = "meaning-search"
        try:
            score = score_meaning_search()
        except ModelError as exc:
            raise SystemExit(f"Problem: {exc}. Nothing was scored or saved.") from None
    else:
        name = "word-search"
        score = score_search(word_search, WORD_SEARCH)
    result = {"date": now.isoformat(timespec="seconds"), **score}
    print(summary(result))
    if "--meaning" in arguments:
        print(comparison(result))
    print(f"Missed questions: {len(result['missed'])}")
    for question in load_tuning_questions()[0]:
        if question["id"] in result["missed"]:
            got = ", ".join(result["returned_dates"][question["id"]]) or "nothing"
            print(f"  {question['id']}: {question['question']}")
            print(f"    right: {', '.join(question['right_dates'])}; got: {got}")
    if "--save" in arguments:
        print(f"Saved to {save_result(result, name, now, folder)}")


if __name__ == "__main__":
    main(sys.argv[1:])
