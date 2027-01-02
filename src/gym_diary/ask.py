"""Ask your diary a question, about your saved sets or your notes.

The local AI picks a number function, and SQL finds the number. If no function fits, it shows
the notes that the AI picked, word for word. It never changes the diary.

Run with: python -m gym_diary.ask "What was my best squat last month?"
          python -m gym_diary.ask "When did I sleep badly?"
          python -m gym_diary.ask "..." --diary data/demo/fake_diary.db   (another diary)
"""

import argparse
import sqlite3
import sys
from contextlib import closing
from datetime import date
from pathlib import Path
from textwrap import indent

from gym_diary.add import _explain, _is_diary
from gym_diary.db import DEFAULT_DB_PATH, is_fake
from gym_diary.llm import ModelError
from gym_diary.note_answer import notes_that_answer
from gym_diary.number_answer import answer_number
from gym_diary.number_choice import UnclearQuestion, choose
from gym_diary.word_search import FoundNote


def describe(notes: list[FoundNote]) -> str:
    """Show each note with its date and its own text, or say that nothing was found."""
    if not notes:
        return "I couldn't find this in the notes closest to your question."
    lines = ["The AI picked these notes. It can be wrong, so check what they say:"]
    for note in notes:
        lines += ["", note.date, indent(note.note, "    ")]
    return "\n".join(lines)


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m gym_diary.ask", description="Ask a question about your training."
    )
    parser.add_argument(
        "question", help='your question, in quotes: "What was my best squat last month?"'
    )
    parser.add_argument("--diary", type=Path, help="use this diary file instead of your own")
    options = parser.parse_args(arguments)
    if not options.question.strip():
        raise SystemExit("Please type a question.")
    # Redirected output on Windows can't hold every character, which would stop the program.
    sys.stdout.reconfigure(errors="replace")
    try:
        with closing(_open_read_only(options.diary)) as conn:
            label = "FAKE" if is_fake(conn) else "Your"
            print(f"{label} diary: {options.diary or DEFAULT_DB_PATH}")
            print("Reading your question. This can take half a minute...\n", flush=True)
            _answer(conn, options.question, date.today())
    except ModelError as error:
        raise SystemExit(f"No answer. Problem: {error}") from None
    except sqlite3.Error as error:
        raise SystemExit(f"Can't read the diary. {_explain(error)}") from None
    except KeyboardInterrupt:
        raise SystemExit("\nStopped.") from None


def _answer(conn: sqlite3.Connection, question: str, today: date) -> None:
    """Answer from the saved sets, or from the notes if no number function fits."""
    try:
        choice = choose(question, today)
    except UnclearQuestion as problem:
        print(f"No number: {problem}")
        return
    if choice is not None:
        print(answer_number(conn, choice))
        return
    print("I understood: a question for your notes, not for your saved sets")
    print("Reading the notes closest to your question...\n", flush=True)
    print(describe(notes_that_answer(conn, question, today)))


def _open_read_only(path: Path | None) -> sqlite3.Connection:
    """Open a diary so that nothing can be written to it.

    The usual connect() adds missing tables, and makes a new file if there is none.
    """
    if path is None:
        path = DEFAULT_DB_PATH
        if not path.exists():
            raise SystemExit("You have no diary yet. Start one with: python -m gym_diary.add")
    if not path.exists():
        raise SystemExit(f"There is no such file: {path}")
    if not path.is_file() or not _is_diary(path):
        raise SystemExit(f"This is not a diary: {path}")
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row  # as in connect(), because the number functions need it
    return conn


if __name__ == "__main__":
    main()
