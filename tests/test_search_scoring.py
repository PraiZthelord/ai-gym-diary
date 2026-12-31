"""Check the search scoring with fake searches whose right score is known."""

import json
from datetime import datetime

import pytest

from gym_diary import question_set as qs
from gym_diary import search_scoring
from gym_diary.db import connect
from gym_diary.llm import ModelUnavailable
from gym_diary.search_scoring import (
    count_found,
    load_tuning_questions,
    main,
    save_result,
    score_search,
    summary,
)
from gym_diary.trial_diary import TRIAL_PATH
from gym_diary.word_search import FoundNote

DAYS = qs.read_lines(TRIAL_PATH)
SPLIT = json.loads(qs.SPLIT_PATH.read_text(encoding="utf-8"))
ALL_QUESTIONS = [
    q for path in (qs.NOTE_PATH, qs.NUMBER_PATH, qs.NO_ANSWER_PATH) for q in qs.read_lines(path)
]
BY_ID = {q["id"]: q for q in ALL_QUESTIONS}
BY_TEXT = {q["question"]: q for q in ALL_QUESTIONS}
WRONG = ["2025-07-01", "2025-07-03", "2025-07-06", "2025-07-09", "2025-07-12"]


def found(right, returned):
    """Score one question."""
    return count_found([{"id": "x", "right_dates": right}], {"x": returned})


def counts(questions, found, right_dates, right_dates_found):
    return {
        "questions": questions,
        "found": found,
        "right_dates": right_dates,
        "right_dates_found": right_dates_found,
    }


def perfect_search(conn, question):
    return BY_TEXT[question]["right_dates"]


def test_fifth_place_counts_and_sixth_does_not():
    assert found(["2025-08-01"], [*WRONG[:4], "2025-08-01"]) == counts(1, 1, 1, 1)
    assert found(["2025-08-01"], [*WRONG, "2025-08-01"]) == counts(1, 0, 1, 0)


def test_one_of_two_right_dates_is_found_but_only_one_date_counts():
    assert found(["2025-08-01", "2025-08-02"], ["2025-08-02"]) == counts(1, 1, 2, 1)


def test_a_repeated_date_counts_once():
    assert found(["2025-08-01", "2025-08-02"], ["2025-08-01"] * 3) == counts(1, 1, 2, 1)


def test_an_empty_result_scores_nothing():
    assert found(["2025-08-01"], []) == counts(1, 0, 1, 0)


def test_a_perfect_search_finds_everything():
    result = score_search(perfect_search, {})
    # n29 has two right dates, the other nine have one.
    assert result["all_notes"] == counts(10, 10, 11, 11)
    assert result["shares_word"] == counts(5, 5, 5, 5)
    assert result["no_shared_word"] == counts(5, 5, 6, 6)
    assert result["no_answer"] == {"questions": 5, "got_notes_anyway": 0}


def test_a_search_that_finds_nothing():
    result = score_search(lambda conn, question: [], {})
    assert result["all_notes"] == counts(10, 0, 11, 0)
    assert result["no_answer"] == {"questions": 5, "got_notes_anyway": 0}
    assert result["missed"] == [q["id"] for q in load_tuning_questions()[0]]
    assert len(result["missed"]) == 10


def test_the_two_kinds_of_note_question_are_counted_apart():
    def only_shared_words(conn, question):
        q = BY_TEXT[question]
        return q["right_dates"] if q.get("shares_word") else []

    result = score_search(only_shared_words, {})
    assert result["all_notes"]["found"] == 5
    assert result["shares_word"]["found"] == 5
    assert result["no_shared_word"]["found"] == 0
    assert len(result["missed"]) == 5
    assert not any(BY_ID[i]["shares_word"] for i in result["missed"])


def test_no_answer_questions_stay_out_of_the_main_score():
    def answers_only_what_it_should_not(conn, question):
        return [] if BY_TEXT[question]["right_dates"] else WRONG

    result = score_search(answers_only_what_it_should_not, {})
    assert result["all_notes"] == counts(10, 0, 11, 0)
    assert result["no_answer"] == {"questions": 5, "got_notes_anyway": 5}


def test_only_tuning_questions_are_ever_asked():
    asked = []
    score_search(lambda conn, question: asked.append(BY_TEXT[question]["id"]) or [], {})
    # Every tuning question except the 5 about numbers, each asked once.
    assert sorted(asked) == [i for i in SPLIT["tuning"] if not i.startswith("s")]
    assert len(asked) == 15
    assert not set(asked) & set(SPLIT["held_back"])
    loaded = {q["id"] for questions in load_tuning_questions() for q in questions}
    assert loaded == set(asked)


def test_the_search_gets_the_whole_fake_diary():
    def search(conn, question):
        assert conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 60
        return []

    score_search(search, {})


def test_a_diary_not_labelled_fake_is_refused(monkeypatch):
    monkeypatch.setattr(search_scoring, "load_trial_diary", lambda: connect(":memory:"))
    asked = []
    with pytest.raises(ValueError, match="labelled as fake"):
        score_search(lambda conn, question: asked.append(question) or [], {})
    assert asked == []


@pytest.mark.parametrize("bad", ["2024-01-01", DAYS[0]["note"]])
def test_only_dates_in_the_diary_are_accepted(bad):
    with pytest.raises(ValueError, match="not in the diary") as error:
        score_search(lambda conn, question: [bad], {})
    assert bad not in str(error.value)


def test_a_saved_result_has_no_questions_or_notes(tmp_path):
    result = score_search(lambda conn, question: WRONG + ["2025-07-15"], {"version": 1})
    path = save_result(result, "fake-search", datetime(2026, 1, 2, 3, 4, 5), tmp_path)
    assert path.name == "2026-01-02T03-04-05_fake-search.json"
    text = path.read_text(encoding="utf-8")
    saved = json.loads(text)
    assert saved == result
    assert "FAKE" in saved["data"] and saved["questions"] == "tuning"
    assert saved["settings"] == {"version": 1}
    assert set(saved["returned_dates"]) <= set(SPLIT["tuning"])
    assert all(dates == WRONG for dates in saved["returned_dates"].values())  # top 5 only
    assert not [q["id"] for q in ALL_QUESTIONS if q["question"] in text]
    assert not [day["date"] for day in DAYS if day["note"] in text]


def test_an_old_result_is_never_replaced(tmp_path):
    now = datetime(2026, 1, 2, 3, 4, 5)
    path = save_result({"first": 1}, "x", now, tmp_path)
    with pytest.raises(FileExistsError):
        save_result({"second": 2}, "x", now, tmp_path)
    assert json.loads(path.read_text(encoding="utf-8")) == {"first": 1}


def test_the_summary_uses_counts():
    assert summary(score_search(perfect_search, {})).splitlines() == [
        "Tuning questions only, on the FAKE diary",
        "All note questions: found 10 of 10 (11 of 11 right notes)",
        "Shares a key word: found 5 of 5 (5 of 5 right notes)",
        "Shares no key word: found 5 of 5 (6 of 6 right notes)",
        "No-answer questions: got notes anyway 0 of 5",
    ]


def test_the_command_scores_word_search_and_lists_every_miss(tmp_path, capsys):
    main([], tmp_path)
    assert list(tmp_path.iterdir()) == []  # saves only when asked
    main(["--save"], tmp_path)
    (path,) = tmp_path.iterdir()
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["date"].replace(":", "-") == path.name.split("_")[0]
    assert "BM25" in saved["settings"]["search"]
    assert "Porter" in saved["settings"]["words"]
    assert saved["all_notes"]["found"] + len(saved["missed"]) == 10
    printed = capsys.readouterr().out
    for question_id in SPLIT["held_back"]:
        assert BY_ID[question_id]["question"] not in printed
    for question in load_tuning_questions()[0]:
        assert (question["question"] in printed) == (question["id"] in saved["missed"])


def test_there_is_no_option_for_the_held_back_questions(tmp_path):
    for arguments in (
        ["--held-back"],
        ["--save", "held_back"],
        ["--meaning", "--held-back"],
        ["--meaning", "--meaning"],
        ["--meaning", "--save", "--save"],
        ["diary.db"],
    ):
        with pytest.raises(SystemExit):
            main(arguments, tmp_path)
    assert list(tmp_path.iterdir()) == []


MODEL_ID = "0a109f422b47" + "0" * 52


@pytest.fixture
def meaning(monkeypatch):
    """A made-up meaning search that finds n29 and n10 and nothing else. Never asks Ollama."""

    class Fake:
        model_id = MODEL_ID
        fail_at = None

    fake = Fake()
    fake.asked = []

    def search(conn, question):
        question = BY_TEXT[question]
        fake.asked.append(question["id"])
        if len(fake.asked) == fake.fail_at:
            raise ModelUnavailable("can't reach Ollama")
        dates = question["right_dates"] if question["id"] in ("n10", "n29") else WRONG
        return [FoundNote(date, "private note text", 0.5) for date in dates]

    monkeypatch.setattr(search_scoring, "search_notes_by_meaning", search)
    monkeypatch.setattr(search_scoring, "embed_model_id", lambda: fake.model_id)
    return fake


def test_the_word_search_command_never_uses_the_meaning_search(meaning, tmp_path):
    main(["--save"], tmp_path)
    (path,) = tmp_path.iterdir()
    assert path.name.endswith("_word-search.json")
    assert meaning.asked == []
    saved = json.loads(path.read_text(encoding="utf-8"))
    old = json.loads(
        (search_scoring.RESULTS_FOLDER / "2026-12-31T00-53-42_word-search.json").read_text("utf-8")
    )
    assert {**saved, "date": ""} == {**old, "date": ""}


def test_the_meaning_search_is_saved_only_when_asked(meaning, tmp_path):
    main(["--meaning"], tmp_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("arguments", [["--meaning", "--save"], ["--save", "--meaning"]])
def test_the_meaning_search_is_saved_with_its_settings(meaning, tmp_path, arguments):
    main(arguments, tmp_path)
    (path,) = tmp_path.iterdir()
    assert path.name.endswith("_meaning-search.json")
    text = path.read_text(encoding="utf-8")
    saved = json.loads(text)
    assert saved["settings"] == {
        "search": "cosine similarity between vectors, no lowest score",
        "model": "nomic-embed-text:latest",
        "model_id": MODEL_ID,
        "before_a_note": "search_document: ",
        "before_a_question": "search_query: ",
    }
    assert "FAKE" in saved["data"] and saved["questions"] == "tuning" and saved["top"] == 5
    assert saved["all_notes"] == counts(10, 2, 11, 3)
    assert "private note text" not in text
    assert not [q["id"] for q in ALL_QUESTIONS if q["question"] in text]
    assert not [day["date"] for day in DAYS if day["note"] in text]


def test_only_tuning_questions_reach_the_meaning_search(meaning, tmp_path):
    main(["--meaning"], tmp_path)
    assert sorted(meaning.asked) == [i for i in SPLIT["tuning"] if not i.startswith("s")]


def test_questions_that_only_one_search_finds_are_listed(meaning, tmp_path, capsys):
    main(["--meaning", "--save"], tmp_path)
    (path,) = tmp_path.iterdir()
    compared = json.loads(path.read_text(encoding="utf-8"))["compared_with_word_search"]
    # Word search finds the five that share a word. Both find n10.
    shares_word = [q["id"] for q in load_tuning_questions()[0] if q["shares_word"]]
    assert compared == {
        "settings": search_scoring.WORD_SEARCH,
        "word_search_found": 5,
        "only_word_search": [i for i in shares_word if i != "n10"],
        "only_meaning_search": ["n29"],
    }
    printed = capsys.readouterr().out
    assert "Word search on the same questions: found 5 of 10" in printed
    assert "Only the word search finds: " + ", ".join(compared["only_word_search"]) in printed
    assert "Only the meaning search finds: n29" in printed


@pytest.mark.parametrize("model_id", ["", "1a109f422b47", "0a109f422b4"])
def test_another_version_of_the_model_is_refused_before_any_question(
    meaning, tmp_path, capsys, model_id
):
    meaning.model_id = model_id
    with pytest.raises(SystemExit, match="0a109f422b47"):
        main(["--meaning", "--save"], tmp_path)
    assert meaning.asked == []
    assert list(tmp_path.iterdir()) == []
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("fail_at", [1, 8, 15])
def test_if_the_model_fails_partway_no_score_is_shown_or_saved(meaning, tmp_path, capsys, fail_at):
    meaning.fail_at = fail_at
    with pytest.raises(SystemExit, match="can't reach Ollama.*[Nn]othing was scored or saved"):
        main(["--meaning", "--save"], tmp_path)
    assert list(tmp_path.iterdir()) == []
    assert capsys.readouterr().out == ""
