"""Find the diary notes whose meaning is closest to a question, even if they share no words.

The vectors are made again for each search and only kept in memory. Nothing is saved.
"""

import math
import sqlite3

from gym_diary.llm import TextTooLong, embed_notes, embed_question
from gym_diary.word_search import TOP, FoundNote


def search_notes_by_meaning(conn: sqlite3.Connection, question: str) -> list[FoundNote]:
    """Return the 5 notes closest in meaning to the question, best first.

    The score goes from -1 to 1. If scores tie, the newer note comes first. Notes come back
    even when none of them answers the question. Raises ModelError if the model can't be used.
    """
    rows = conn.execute("SELECT session_date, notes FROM sessions").fetchall()
    notes = [(date, note) for date, note in rows if note.strip()]
    if not notes or not question.strip():
        return []
    try:
        question_vector = embed_question(question)
    except TextTooLong:
        raise TextTooLong("the question is too long for the meaning search") from None
    found = [
        FoundNote(date, note, _closeness(question_vector, vector))
        for (date, note), vector in zip(notes, _note_vectors(notes), strict=True)
    ]
    return sorted(found, key=lambda result: (result.score, result.date), reverse=True)[:TOP]


def _note_vectors(notes: list[tuple[str, str]]) -> list[list[float]]:
    """Turn all notes into vectors at once. If one is too long, say which day it is from."""
    try:
        return embed_notes([note for _, note in notes])
    except TextTooLong:
        pass
    # Ollama doesn't say which note was too long, so try them one at a time.
    vectors = []
    for date, note in notes:
        try:
            vectors += embed_notes([note])
        except TextTooLong:
            raise TextTooLong(
                f"the note from {date} is too long for the meaning search, so nothing was searched"
            ) from None
    return vectors


def _closeness(a: list[float], b: list[float]) -> float:
    """Cosine similarity: 1 if two vectors point the same way, -1 if they point opposite ways."""
    return sum(x * y for x, y in zip(a, b, strict=True)) / (math.hypot(*a) * math.hypot(*b))
