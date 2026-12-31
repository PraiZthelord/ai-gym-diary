"""Check the meaning search with tiny made-up vectors, never on the frozen questions."""

import pytest

from gym_diary import meaning_search
from gym_diary.db import connect
from gym_diary.diary import add_session
from gym_diary.llm import ModelError, ModelUnavailable, TextTooLong
from gym_diary.meaning_search import search_notes_by_meaning


class FakeModel:
    """Gives each text the vector chosen by the test, and refuses the texts in too_long."""

    def __init__(self):
        self.vectors = {}
        self.too_long = set()
        self.seen = []

    def embed_question(self, question):
        return self._embed([question])[0]

    def embed_notes(self, notes):
        return self._embed(notes)

    def _embed(self, texts):
        self.seen += texts
        if self.too_long & set(texts):
            raise TextTooLong("the text is too long for the model")
        return [self.vectors[text] for text in texts]


@pytest.fixture
def model(monkeypatch):
    fake = FakeModel()
    monkeypatch.setattr(meaning_search, "embed_question", fake.embed_question)
    monkeypatch.setattr(meaning_search, "embed_notes", fake.embed_notes)
    return fake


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


def test_the_closest_note_comes_first_with_its_date_and_score(diary, model):
    model.vectors = {"q": [1, 0], "away": [-1, 0], "same": [1, 0], "near": [0.6, 0.8]}
    results = search_notes_by_meaning(diary("away", "near", "same"), "q")
    assert [(r.date, r.note) for r in results] == [
        ("2025-01-03", "same"),
        ("2025-01-02", "near"),
        ("2025-01-01", "away"),
    ]
    assert [r.score for r in results] == pytest.approx([1, 0.6, -1])


def test_only_the_direction_of_a_vector_counts_not_its_size(diary, model):
    model.vectors = {"q": [0, 5], "big but off": [80, 60], "small but close": [0.3, 0.4]}
    results = search_notes_by_meaning(diary("big but off", "small but close"), "q")
    assert [r.note for r in results] == ["small but close", "big but off"]
    assert [r.score for r in results] == pytest.approx([0.8, 0.6])


def test_only_five_come_back_and_ties_go_to_the_newer_note(diary, model):
    model.vectors = {"q": [1, 0], "same": [0.6, 0.8], "best": [1, 0]}
    results = search_notes_by_meaning(diary("best", *["same"] * 6), "q")
    assert [r.date[-2:] for r in results] == ["01", "07", "06", "05", "04"]


def test_days_without_a_note_are_skipped(diary, model):
    model.vectors = {"q": [1, 0], "belt": [1, 0]}
    results = search_notes_by_meaning(diary("", " \n", "belt"), "q")
    assert [r.date for r in results] == ["2025-01-03"]
    assert sorted(model.seen) == ["belt", "q"]


@pytest.mark.parametrize(("notes", "question"), [([], "q"), ([""], "q"), (["belt"], " \n")])
def test_nothing_to_compare_gives_an_empty_list_without_the_model(diary, model, notes, question):
    assert search_notes_by_meaning(diary(*notes), question) == []
    assert model.seen == []


def test_a_note_that_is_too_long_is_named_by_its_date_only(diary, model):
    model.vectors = {"q": [1, 0], "fine": [1, 0], "also fine": [1, 0]}
    model.too_long = {"private long note"}
    with pytest.raises(TextTooLong) as error:
        search_notes_by_meaning(diary("fine", "private long note", "also fine"), "q")
    assert str(error.value) == (
        "the note from 2025-01-02 is too long for the meaning search, so nothing was searched"
    )
    assert error.value.__cause__ is None
    assert error.value.__suppress_context__


def test_a_question_that_is_too_long_is_not_blamed_on_a_note(diary, model):
    model.vectors = {"fine": [1, 0]}
    model.too_long = {"private long question"}
    with pytest.raises(TextTooLong) as error:
        search_notes_by_meaning(diary("fine"), "private long question")
    assert str(error.value) == "the question is too long for the meaning search"
    assert error.value.__suppress_context__


@pytest.mark.parametrize("problem", [ModelUnavailable("Ollama is off"), ModelError("bad reply")])
def test_other_problems_with_the_model_are_passed_on(diary, model, monkeypatch, problem):
    def fail(texts):
        raise problem

    model.vectors = {"q": [1, 0]}
    monkeypatch.setattr(meaning_search, "embed_notes", fail)
    with pytest.raises(ModelError) as error:
        search_notes_by_meaning(diary("belt"), "q")
    assert error.value is problem


def test_searching_does_not_change_the_diary(diary, model):
    model.vectors = {"q": [1, 0], "belt": [1, 0]}
    conn = diary("belt")
    before = list(conn.iterdump())
    search_notes_by_meaning(conn, "q")
    assert list(conn.iterdump()) == before


def test_notes_that_only_fit_one_at_a_time_are_all_searched(diary, model, monkeypatch):
    def one_at_a_time(notes):
        if len(notes) > 1:
            raise TextTooLong("the text is too long for the model")
        return model.embed_notes(notes)

    monkeypatch.setattr(meaning_search, "embed_notes", one_at_a_time)
    model.vectors = {"q": [1, 0], "off": [0, 1], "best": [1, 0], "near": [0.6, 0.8]}
    results = search_notes_by_meaning(diary("off", "best", "near"), "q")
    assert [r.date for r in results] == ["2025-01-02", "2025-01-03", "2025-01-01"]
    assert [r.score for r in results] == pytest.approx([1, 0.6, 0])
