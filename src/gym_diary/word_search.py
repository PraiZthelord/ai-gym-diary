"""Find the diary notes that share words with a question.

The score is BM25, as built into SQLite: rare words count more than frequent ones, and a match
in a short note counts more than one in a long note.
"""

import re
import sqlite3
from dataclasses import dataclass

TOP = 5  # how many notes a search returns

# Published list, unchanged: english.stop from PostgreSQL 17, 127 words.
# https://github.com/postgres/postgres/blob/REL_17_0/src/backend/snowball/stopwords/english.stop
_ENGLISH_STOP = """
i me my myself we our ours ourselves you your yours yourself yourselves he him his himself she
her hers herself it its itself they them their theirs themselves what which who whom this that
these those am is are was were be been being have has had having do does did doing a an the
and but if or because as until while of at by for with about against between into through
during before after above below to from up down in out on off over under again further then
once here there when where why how all any both each few more most other some such no nor not
only own same so than too very s t can will just don should now
"""
COMMON_WORDS = frozenset(_ENGLISH_STOP.split())


@dataclass(frozen=True)
class FoundNote:
    """One note, with the date needed to cite it. A higher score is a better match."""

    date: str
    note: str
    score: float


def search_notes(conn: sqlite3.Connection, question: str) -> list[FoundNote]:
    """Return up to 5 notes that share a word with the question, best first.

    Word endings and very common words don't count. If scores tie, the newer note comes first.
    """
    words = [w for w in re.findall(r"[^\W_]+", question.lower()) if w not in COMMON_WORDS]
    if not words:
        return []
    # The index is built in memory for each search, so nothing is added to the diary.
    index = sqlite3.connect(":memory:")
    try:
        # "porter" trims word endings in the notes and the question, so "belt" finds "belts".
        index.execute(
            "CREATE VIRTUAL TABLE notes"
            " USING fts5(date UNINDEXED, note, tokenize = 'porter unicode61')"
        )
        index.executemany(
            "INSERT INTO notes VALUES (?, ?)",
            [tuple(r) for r in conn.execute("SELECT session_date, notes FROM sessions")],
        )
        # The quotes make each word plain text, not a search command. SQLite's bm25 gives
        # better matches a lower number, so the sign is turned around.
        rows = index.execute(
            "SELECT date, note, -bm25(notes) AS score FROM notes WHERE notes MATCH ?"
            " ORDER BY score DESC, date DESC LIMIT ?",
            (" OR ".join(f'"{word}"' for word in words), TOP),
        )
        return [FoundNote(*row) for row in rows]
    finally:
        index.close()
