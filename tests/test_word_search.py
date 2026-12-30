"""Check the word search on tiny made-up notes, never on the frozen questions."""

import pytest

from gym_diary.db import connect
from gym_diary.diary import add_session
from gym_diary.word_search import COMMON_WORDS, search_notes


@pytest.fixture
def diary():
    conn = connect(":memory:")

    def fill(*notes):
        """Save one note per day, starting on 2025-01-01."""
        for day, note in enumerate(notes, start=1):
            add_session(conn, f"2025-01-{day:02}", [], note)
        return conn

    yield fill
    conn.close()


def dates(results):
    return [result.date for result in results]


def test_a_result_has_the_date_the_note_and_a_score(diary):
    conn = diary("New blue belt.", "Slept badly.", "Long walk.")
    (result,) = search_notes(conn, "Where is my BELT?")
    assert (result.date, result.note) == ("2025-01-01", "New blue belt.")
    assert result.score > 0


def test_one_shared_word_is_enough_and_more_shared_words_come_first(diary):
    conn = diary("Blue shoes today.", "Blue belt today.", "Rain.", "Snow.", "Wind.")
    results = search_notes(conn, "blue belt or red belt")
    assert dates(results) == ["2025-01-02", "2025-01-01"]
    assert results[0].score > results[1].score


def test_a_rare_word_counts_more_than_a_frequent_one(diary):
    conn = diary("tired belt", "tired knee", "tired back", "rain", "snow", "wind", "sun", "fog")
    assert dates(search_notes(conn, "tired belt"))[0] == "2025-01-01"
    assert dates(search_notes(conn, "tired knee"))[0] == "2025-01-02"


def test_a_short_note_beats_a_long_one_with_the_same_word(diary):
    long_note = "belt and then a great many other things happened at the club that evening"
    conn = diary(long_note, "belt day", "rain", "snow", "wind")
    assert dates(search_notes(conn, "belt")) == ["2025-01-02", "2025-01-01"]


def test_only_the_best_five_come_back_and_ties_go_to_the_newer_note(diary):
    conn = diary(*["same belt"] * 7)
    expected = ["2025-01-07", "2025-01-06", "2025-01-05", "2025-01-04", "2025-01-03"]
    assert dates(search_notes(conn, "belt")) == expected


def test_very_common_words_are_ignored(diary):
    conn = diary("When did I do this? It was the best.", "Belt.")
    assert dates(search_notes(conn, "When did I do the belt?")) == ["2025-01-02"]
    assert search_notes(conn, "When did I do this?") == []


def test_the_common_words_are_the_published_list():
    assert len(COMMON_WORDS) == 127
    assert {"i", "yourselves", "don", "now"} <= COMMON_WORDS
    assert not {"gym", "train", "workout"} & COMMON_WORDS


@pytest.mark.parametrize(
    ("note", "question"),
    [("Two belts.", "belt"), ("One belt.", "belts"), ("Jumped rope.", "jumping")],
)
def test_word_endings_are_trimmed_in_notes_and_questions(diary, note, question):
    (result,) = search_notes(diary(note), question)
    assert result.note == note  # the note itself comes back unchanged


@pytest.mark.parametrize("question", ["", "  ?!", "zebra", '"', "*", "note:", "_"])
def test_nothing_to_find_gives_an_empty_list(diary, question):
    assert search_notes(diary("Blue belt."), question) == []


@pytest.mark.parametrize(
    "question", ['"belt', "belt*", "note:belt", "belt AND zebra", "NOT belt", "(belt", "x'; belt--"]
)
def test_search_symbols_in_a_question_are_just_text(diary, question):
    assert dates(search_notes(diary("Blue belt."), question)) == ["2025-01-01"]


def test_empty_notes_and_empty_diaries_are_fine(diary):
    conn = diary()
    assert search_notes(conn, "belt") == []
    add_session(conn, "2025-01-01", [], "Belt.")
    conn.execute("INSERT INTO sessions (session_date) VALUES ('2025-01-02')")
    assert dates(search_notes(conn, "belt")) == ["2025-01-01"]


def test_searching_does_not_change_the_diary(diary):
    conn = diary("Blue belt.")
    before = list(conn.iterdump())
    search_notes(conn, "belt")
    assert list(conn.iterdump()) == before
