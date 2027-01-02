"""Check the ask command with a made-up diary and a stand-in for the model. No test asks Ollama."""

import hashlib
import sqlite3
from contextlib import closing
from datetime import date

import pytest

from gym_diary import ask
from gym_diary.db import connect, mark_as_fake
from gym_diary.diary import SetEntry, add_session
from gym_diary.llm import ModelError, ModelUnavailable, TextTooLong
from gym_diary.number_choice import NumberChoice, UnclearQuestion
from gym_diary.times import Dates
from gym_diary.word_search import FoundNote

NOTHING = "I couldn't find this in the notes closest to your question."
FOR_THE_NOTES = "I understood: a question for your notes, not for your saved sets"
BEST_SQUAT = NumberChoice("best_set", "squat", Dates("2025-03-01", "2025-03-31"))
CLOCK = FoundNote("2025-03-02", "The clock runs slow", 0.91234)
LONG = FoundNote("2025-01-05", 'Two lines: "ok" & 5x5\n\n  second line, ümlaut', 0.5)


@pytest.fixture
def path(tmp_path):
    path = tmp_path / "my diary #1.db"
    with closing(connect(path)) as conn:
        add_session(conn, "2025-03-02", [SetEntry("squat", 100, 5)], CLOCK.note)
        add_session(conn, "2025-01-05", [], LONG.note)
    return path


@pytest.fixture
def model(monkeypatch):
    """Answers with the choice and notes set by the test, and keeps what it was asked."""

    class Fake:
        choice = None  # no function fits, so the notes are searched
        answer = ()
        chosen = ()
        asked = ()

        def choose(self, question, today):
            self.chosen += ((question, today),)
            if isinstance(self.choice, BaseException):
                raise self.choice
            return self.choice

        def __call__(self, conn, question, today):
            self.asked += ((question, today),)
            # The real one reads the notes too, so the diary must be open and readable.
            assert conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 2
            if isinstance(self.answer, BaseException):
                raise self.answer
            return list(self.answer)

    fake = Fake()
    monkeypatch.setattr(ask, "notes_that_answer", fake)
    monkeypatch.setattr(ask, "choose", fake.choose)
    return fake


@pytest.fixture
def run(path, model, capsys):
    def run(question="Is the clock slow?", diary=path):
        ask.main([question, "--diary", str(diary)])
        return capsys.readouterr().out

    return run


@pytest.fixture
def stops(model, capsys):
    """Run a command that has to stop, and return its message and what it had printed."""

    def stops(*arguments):
        with pytest.raises(SystemExit) as error:
            ask.main([str(a) for a in arguments])
        assert error.value.code not in (0, None)
        return str(error.value.code), capsys.readouterr().out

    return stops


def test_each_picked_note_is_shown_with_its_date_and_text(run, model):
    model.answer = (CLOCK, LONG)
    out = run()
    assert "2025-03-02\n    The clock runs slow\n" in out
    assert '2025-01-05\n    Two lines: "ok" & 5x5\n\n      second line, ümlaut\n' in out
    assert out.index("2025-03-02") < out.index("2025-01-05")  # closest first, not by date
    assert NOTHING not in out
    assert "0.9" not in out  # a score would look like a chance of being right
    assert "can be wrong" in out


def test_with_no_picked_note_it_says_so(run):
    out = run()
    assert NOTHING in out.splitlines()
    assert "2025-" not in out.replace(out.splitlines()[0], "")


@pytest.mark.parametrize("answer", [(), (CLOCK,)])
def test_it_says_when_it_took_the_question_to_the_notes(run, model, answer):
    model.answer = answer
    lines = run().splitlines()
    assert FOR_THE_NOTES in lines
    assert lines.index(FOR_THE_NOTES) < len(lines) - 1  # above the answer


def test_a_number_question_is_answered_from_the_sets_and_not_the_notes(run, model):
    model.choice = BEST_SQUAT
    lines = run("Best squat in March?").splitlines()
    assert lines[-2:] == [
        "I understood: best set, squat, 1 to 31 March 2025",
        "Heaviest set: 100 kg x 5 on 2025-03-02",
    ]
    assert model.chosen == (("Best squat in March?", date.today()),)
    assert model.asked == ()


def test_an_unclear_question_gives_no_number_says_why_and_skips_the_notes(run, model):
    model.choice = UnclearQuestion('I don\'t know the lift "front squat".')
    out = run("Best front squat?")
    assert out.splitlines()[-1] == 'No number: I don\'t know the lift "front squat".'
    assert "I understood" not in out
    assert model.asked == ()


@pytest.mark.parametrize("problem", [ModelError("a broken reply"), ModelUnavailable("off")])
def test_a_broken_choice_is_not_taken_to_the_notes(path, model, stops, problem):
    model.choice = problem
    message, out = stops("Best squat?", "--diary", path)
    assert message == f"No answer. Problem: {problem}"
    assert "I understood" not in out and NOTHING not in out
    assert model.asked == ()


def test_the_question_and_today_are_passed_on(run, model):
    run('Was "it" slow?')
    assert model.chosen == (('Was "it" slow?', date.today()),)
    assert model.asked == (('Was "it" slow?', date.today()),)


def test_it_says_which_diary_is_used(run, path):
    assert run().startswith(f"Your diary: {path}\n")
    with closing(connect(path)) as conn:
        mark_as_fake(conn)
    assert run().startswith(f"FAKE diary: {path}\n")


@pytest.mark.parametrize(
    "answer",
    [(), (CLOCK,), ModelError("bad"), ModelUnavailable("off"), KeyboardInterrupt(), BEST_SQUAT],
)
def test_the_diary_file_never_changes(path, model, answer):
    def state():
        files = sorted(file.name for file in path.parent.iterdir())
        return files, path.stat().st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest()

    # Without these the normal way of opening a diary would write to it.
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("DELETE FROM lifts WHERE name != 'squat'")
    if answer is BEST_SQUAT:
        model.choice = answer
    model.answer = answer
    before = state()
    try:
        ask.main(["Is it slow?", "--diary", str(path)])
    except SystemExit:
        pass
    assert state() == before


def test_the_diary_is_opened_so_that_writing_is_impossible(path, monkeypatch):
    def write(conn, question, today):
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("DELETE FROM sessions")
        return []

    monkeypatch.setattr(ask, "choose", lambda question, today: None)
    monkeypatch.setattr(ask, "notes_that_answer", write)
    ask.main(["Is it slow?", "--diary", str(path)])


def test_without_ollama_there_is_a_short_clear_message(path, model, stops):
    model.answer = ModelUnavailable("can't reach Ollama. Is it running? Start the Ollama app.")
    message, out = stops("Is it slow?", "--diary", path)
    assert message == (
        "No answer. Problem: can't reach Ollama. Is it running? Start the Ollama app."
    )
    assert NOTHING not in out


@pytest.mark.parametrize("problem", [ModelError("a broken reply"), TextTooLong("too long")])
def test_other_model_problems_are_not_i_dont_know(path, model, stops, problem):
    model.answer = problem
    message, out = stops("Is it slow?", "--diary", path)
    assert message == f"No answer. Problem: {problem}"
    assert NOTHING not in out


def test_ctrl_c_stops_without_an_error_report(path, model, stops):
    model.answer = KeyboardInterrupt()
    message, out = stops("Is it slow?", "--diary", path)
    assert "Stopped" in message
    assert NOTHING not in out


@pytest.mark.parametrize("question", ["", "  \n"])
def test_an_empty_question_is_refused(path, model, stops, question):
    message, _ = stops(question, "--diary", path)
    assert message == "Please type a question."
    assert model.chosen == model.asked == ()


def test_a_missing_file_is_refused_and_not_created(tmp_path, model, stops):
    missing = tmp_path / "missing.db"
    message, _ = stops("Is it slow?", "--diary", missing)
    assert message == f"There is no such file: {missing}"
    assert not missing.exists()
    assert model.chosen == model.asked == ()


def test_a_file_that_is_not_a_diary_is_refused_unchanged(tmp_path, model, stops):
    text, other, folder = tmp_path / "a.txt", tmp_path / "other.db", tmp_path / "folder"
    text.write_text("hello", encoding="utf-8")
    folder.mkdir()
    with closing(sqlite3.connect(other)) as conn, conn:
        conn.execute("CREATE TABLE sessions (id)")
    before = other.read_bytes()
    for file in (text, other, folder):
        message, _ = stops("Is it slow?", "--diary", file)
        assert message == f"This is not a diary: {file}"
    assert text.read_text(encoding="utf-8") == "hello"
    assert other.read_bytes() == before
    assert model.chosen == model.asked == ()


def test_your_own_diary_is_the_default(path, model, monkeypatch, capsys):
    monkeypatch.setattr(ask, "DEFAULT_DB_PATH", path)
    ask.main(["Is it slow?"])
    assert capsys.readouterr().out.startswith(f"Your diary: {path}\n")
    assert len(model.asked) == 1


def test_without_your_own_diary_yet_nothing_is_created(tmp_path, model, monkeypatch, stops):
    missing = tmp_path / "private" / "diary.db"
    monkeypatch.setattr(ask, "DEFAULT_DB_PATH", missing)
    message, _ = stops("Is it slow?")
    assert message == "You have no diary yet. Start one with: python -m gym_diary.add"
    assert not missing.parent.exists()


def test_a_locked_diary_gives_a_clear_message(path, model, stops):
    with closing(sqlite3.connect(path)) as other:
        other.execute("BEGIN EXCLUSIVE")
        message, _ = stops("Is it slow?", "--diary", path)
    assert message.startswith("Can't read the diary.")
    assert model.chosen == model.asked == ()
