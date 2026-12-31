"""Check the scoring of the AI's answers with made-up answers. No test asks Ollama."""

import json

import pytest

from gym_diary import answer_scoring, search_scoring
from gym_diary import question_set as qs
from gym_diary.answer_scoring import main
from gym_diary.db import connect
from gym_diary.llm import ModelError, ModelUnavailable, TextTooLong
from gym_diary.search_scoring import load_tuning_questions
from gym_diary.trial_diary import TRIAL_PATH
from gym_diary.word_search import FoundNote

NOTES, NO_ANSWERS = load_tuning_questions()
BY_TEXT = {q["question"]: q for q in NOTES + NO_ANSWERS}
RIGHT = {q["id"]: q["right_dates"] for q in NOTES}
A = [q["id"] for q in NO_ANSWERS]
B = [q["id"] for q in NOTES if q["id"] != "n36"]
IDS = [q["id"] for q in NOTES + NO_ANSWERS]
WRONG = ["2025-07-01", "2025-07-03", "2025-07-06", "2025-07-09", "2025-07-12"]
SPLIT = json.loads(qs.SPLIT_PATH.read_text(encoding="utf-8"))
QWEN_ID = "9cf69da2b16d097f7def535917c4b55a95d6c7ee5700eb69ab86b01b3cfca487"
EMBED_ID = "0a109f422b47e3a30ba2b10eca18548e944e8a23073ee3f3e947efcf3c45e59f"


def text_of(question_id):
    return next(text for text, q in BY_TEXT.items() if q["id"] == question_id)


class Fake:
    """A search that finds everything but n36, and an AI that is always right at first."""

    def __init__(self):
        self.qwen_id, self.embed_id = QWEN_ID, EMBED_ID
        self.found = {i: (RIGHT.get(i, []) + WRONG)[:5] for i in IDS}
        self.found["n36"] = WRONG
        self.answers = {i: RIGHT[i] if i in B else [] for i in IDS}
        self.searched, self.asked, self.models, self.days = [], [], [], set()

    def search(self, conn, question):
        question_id = BY_TEXT[question]["id"]
        self.searched.append(question_id)
        return self._notes(self.found[question_id])

    def answer(self, conn, question, today):
        question_id = BY_TEXT[question]["id"]
        assert len(self.searched) == 15  # every search is done before the AI is asked
        self.asked.append(question_id)
        self.days.add(today.isoformat())
        return self._notes(self.answers[question_id])

    def model_id(self, name):
        self.models.append(name)
        return self.qwen_id

    @staticmethod
    def _notes(dates):
        if isinstance(dates, Exception):
            raise dates
        return [FoundNote(day, "private note text", 0.5) for day in dates]


@pytest.fixture
def fake(monkeypatch):
    fake = Fake()
    monkeypatch.setattr(answer_scoring, "search_notes_by_meaning", fake.search)
    monkeypatch.setattr(answer_scoring, "notes_that_answer", fake.answer)
    monkeypatch.setattr(answer_scoring, "installed_model_id", fake.model_id)
    monkeypatch.setattr(search_scoring, "embed_model_id", lambda: fake.embed_id)
    return fake


@pytest.fixture
def run(fake, tmp_path):
    def score():
        main([], tmp_path)
        (path,) = tmp_path.iterdir()
        return json.loads(path.read_text(encoding="utf-8"))

    return score


@pytest.fixture
def stops(fake, tmp_path, capsys):
    """Check that the run stops with this message, and shows and saves nothing."""

    def check(message):
        with pytest.raises(SystemExit, match=message) as error:
            main([], tmp_path)
        assert "Nothing was scored or saved" in str(error.value)
        assert list(tmp_path.iterdir()) == []
        assert capsys.readouterr().out == ""

    return check


def met(result):
    return {name: limit["met"] for name, limit in result["limits"].items()}


def test_perfect_answers(run, capsys):
    result = run()
    assert result["no_answer"] == {
        "questions": 5, "right": 0, "wrong": 0, "i_dont_know": 5, "broken": 0
    }  # fmt: skip
    assert result["right_note_found"] == {
        "questions": 9, "right": 9, "wrong": 0, "i_dont_know": 0, "broken": 0,
        "right_dates": 10, "right_dates_named": 10,
        "answers_with_extra_dates": 0, "extra_dates": 0,
    }  # fmt: skip
    assert result["right_note_not_found"] == {
        "questions": 1, "right": 0, "wrong": 0, "i_dont_know": 1, "broken": 0
    }  # fmt: skip
    assert result["within_limits"] is True
    printed = capsys.readouterr().out
    assert "FAKE" in printed and "uning" in printed
    assert "Within the limits: yes" in printed
    assert not [q["id"] for q in NOTES + NO_ANSWERS if q["question"] in printed]


@pytest.mark.parametrize(
    ("limit", "ids", "dates", "most"),
    [
        ("no_answer_wrong", A, WRONG[:1], 1),
        ("found_i_dont_know", B, [], 2),
        ("found_wrong", [i for i in B if i != "n29"], WRONG[:1], 1),
        ("broken", IDS, ModelError("a broken reply"), 0),
    ],
)
def test_each_limit_allows_its_maximum_and_not_one_more(fake, tmp_path, limit, ids, dates, most):
    for number, folder in ((most, tmp_path / "most"), (most + 1, tmp_path / "over")):
        fake.searched.clear()
        fake.answers.update({i: dates for i in ids[:number]})
        main([], folder)
        (path,) = folder.iterdir()
        result = json.loads(path.read_text(encoding="utf-8"))
        assert result["limits"][limit]["count"] == number
        assert result["limits"][limit]["at_most"] == most
        assert result["within_limits"] is (number == most)
        assert [name for name, ok in met(result).items() if not ok] == (
            [] if number == most else [limit]
        )


@pytest.mark.parametrize("question_id", [A[0], B[0], "n36"])
def test_a_broken_reply_is_its_own_outcome_in_every_group(fake, run, question_id, capsys):
    fake.answers[question_id] = ModelError("a broken reply")
    result = run()
    answer = result["answers"][question_id]
    assert (answer["outcome"], answer["named"]) == ("broken", [])
    assert answer["error"] == "a broken reply"
    group = result[answer["group"]]
    assert group["broken"] == 1
    assert sum(group[o] for o in ("right", "wrong", "i_dont_know", "broken")) == group["questions"]
    assert result["within_limits"] is False
    assert len(fake.asked) == 15  # the others are still asked, and this one is not asked again
    assert "Within the limits: no" in capsys.readouterr().out


def test_extra_dates_beside_a_right_one_are_right_but_shown(fake, run, capsys):
    fake.answers["n10"] = fake.found["n10"]  # the right one and four others
    fake.answers["n21"] = [*RIGHT["n21"], WRONG[0]]
    fake.answers["n27"] = WRONG[:2]  # only wrong ones, so not "extra"
    result = run()
    group = result["right_note_found"]
    assert (group["right"], group["wrong"]) == (8, 1)
    assert (group["answers_with_extra_dates"], group["extra_dates"]) == (2, 5)
    printed = capsys.readouterr().out
    assert text_of("n10") in printed and text_of("n27") in printed


def test_one_of_two_right_dates_is_right(fake, run):
    fake.answers["n29"] = RIGHT["n29"][:1]
    result = run()
    group = result["right_note_found"]
    assert result["answers"]["n29"]["outcome"] == "right"
    assert (group["right_dates_named"], group["right_dates"]) == (9, 10)


def test_only_right_dates_that_were_found_can_be_named(fake, run):
    fake.found["n29"] = [RIGHT["n29"][0], *WRONG[:4]]
    fake.answers["n29"] = RIGHT["n29"][:1]
    group = run()["right_note_found"]
    assert (group["right_dates_named"], group["right_dates"]) == (9, 9)


def test_a_wrong_answer_when_the_search_missed_has_no_limit_but_is_shown(fake, run, capsys):
    fake.answers["n36"] = WRONG[:1]
    result = run()
    assert result["answers"]["n36"]["outcome"] == "wrong"
    assert result["right_note_not_found"]["wrong"] == 1
    assert result["within_limits"] is True
    printed = capsys.readouterr().out
    assert text_of("n36") in printed
    assert "n36, whose right note was not among the 5: wrong" in printed


def test_unexpected_groups_stop_the_run_before_the_ai_is_asked(fake, stops):
    fake.found["n36"] = RIGHT["n36"]
    stops("groups")
    assert fake.asked == []


def test_another_missed_question_stops_the_run_before_the_ai_is_asked(fake, stops):
    fake.found["n36"], fake.found["n10"] = RIGHT["n36"], WRONG
    stops("groups")
    assert fake.asked == []


def test_a_date_that_the_first_search_did_not_find_stops_the_run(fake, stops):
    fake.answers["n10"] = ["2025-12-30"]
    stops("n10")


@pytest.mark.parametrize("position", [1, 8, 15])
@pytest.mark.parametrize("problem", [ModelUnavailable("Ollama is off"), TextTooLong("too long")])
def test_an_outage_is_not_a_broken_reply(fake, stops, position, problem):
    fake.answers[IDS[position - 1]] = problem
    stops(str(problem))


@pytest.mark.parametrize("problem", [ModelError("bad vectors"), ModelUnavailable("off")])
def test_any_problem_in_the_first_searches_stops_the_run(fake, stops, problem):
    fake.found[IDS[7]] = problem
    stops(str(problem))
    assert fake.asked == []


@pytest.mark.parametrize("which", ["qwen_id", "embed_id"])
def test_another_version_of_a_model_is_refused_before_any_question(fake, stops, which):
    setattr(fake, which, "f" * 64)
    stops("not version")
    assert fake.searched == fake.asked == []


def test_only_the_tuning_questions_are_asked_once_each_on_the_fixed_day(fake, run):
    run()
    tuning = [i for i in SPLIT["tuning"] if not i.startswith("s")]
    assert sorted(fake.asked) == sorted(fake.searched) == sorted(tuning)
    assert not set(fake.asked) & set(SPLIT["held_back"])
    assert fake.days == {"2025-12-30"}
    assert fake.models == ["qwen3-vl:8b"]


def test_a_diary_not_labelled_fake_is_refused(fake, stops, monkeypatch):
    monkeypatch.setattr(answer_scoring, "load_trial_diary", lambda: connect(":memory:"))
    stops("fake")
    assert fake.searched == fake.asked == []


@pytest.mark.parametrize("arguments", [["--save"], ["--held-back"], ["diary.db"], [""]])
def test_there_are_no_options(fake, tmp_path, arguments):
    with pytest.raises(SystemExit, match="no options"):
        main(arguments, tmp_path)
    assert fake.searched == []
    assert list(tmp_path.iterdir()) == []


def test_the_saved_file_has_the_settings_and_no_private_text(fake, tmp_path):
    fake.answers["n10"] = ModelError("a broken reply")
    main([], tmp_path)
    (path,) = tmp_path.iterdir()
    assert path.name.endswith("_note-answers.json")
    text = path.read_text(encoding="utf-8")
    saved = json.loads(text)
    assert "FAKE" in saved["data"]
    assert (saved["questions"], saved["top"], saved["today"]) == ("tuning", 5, "2025-12-30")
    assert saved["search_settings"]["model_id"] == EMBED_ID
    assert saved["answer_settings"] == {
        "model": "qwen3-vl:8b",
        "model_id": QWEN_ID,
        "method": "one note at a time",
        # The prompt and form written down in DECISIONS.md. Others need a new entry there.
        "prompt_sha256": "2fd82568003e5594cf1994b5f26dd4a42b3c5cfa7a5965ea4b31de4d57585ebe",
        "form_sha256": "df932634c558907df12755c69cc548403f107ed41cd171c939e0ac6080b79509",
    }
    assert set(saved["answers"]) == set(IDS)
    assert saved["answers"]["n21"].pop("seconds") >= 0
    assert saved["answers"]["n21"] == {
        "group": "right_note_found",
        "outcome": "right",
        "found": fake.found["n21"],
        "named": RIGHT["n21"],
    }
    assert "private note text" not in text
    assert not [q["id"] for q in BY_TEXT.values() if q["question"] in text]
    assert not [day["date"] for day in qs.read_lines(TRIAL_PATH) if day["note"] in text]


def test_the_printed_report_of_a_mixed_result(fake, run, capsys):
    fake.answers[A[0]] = fake.answers[A[1]] = WRONG[:1]
    fake.answers["n10"] = [*RIGHT["n10"], *WRONG[:2]]
    fake.answers["n21"] = []
    fake.answers["n29"] = RIGHT["n29"][:1]
    fake.answers["n35"] = ModelError("a broken reply")
    run()
    lines = capsys.readouterr().out.splitlines()
    for line in (
        "Named a right note: 7 of 9",
        'Said "I don\'t know" when there is no answer: 3 of 5',
        "Answered a question that has no answer: 2 of 5 (at most 1: MISSED)",
        'Said "I don\'t know" with a right note among the 5: 1 of 9 (at most 2: ok)',
        "Named only wrong notes with a right note among the 5: 0 of 9 (at most 1: ok)",
        "Broken replies: 1 of 15 (at most 0: MISSED)",
        "Within the limits: no",
        "n36, whose right note was not among the 5: I don't know",
        "Right dates named: 7 of 10",
        "Wrong dates beside a right one: 2 in 1 answers",
        f"    right: no answer in the diary; named: {WRONG[0]}",
        f"    right: {RIGHT['n10'][0]}; named: {RIGHT['n10'][0]}, {WRONG[0]}, {WRONG[1]}",
        f"    right: {RIGHT['n21'][0]}; named: nothing",
        f"    right: {', '.join(RIGHT['n29'])}; named: {RIGHT['n29'][0]}",
        f"    right: {RIGHT['n35'][0]}; named: a broken reply",
    ):
        assert line in lines
    listed = [line.split(":")[0].strip() for line in lines if line.startswith("  n")]
    assert sorted(listed) == sorted([A[0], A[1], "n10", "n21", "n29", "n35"])


def test_the_result_is_saved_before_it_is_shown(fake, tmp_path, monkeypatch, capsys):
    def full_disk(*args):
        raise OSError("disk full")

    monkeypatch.setattr(answer_scoring, "save_result", full_disk)
    with pytest.raises(OSError, match="disk full"):
        main([], tmp_path)
    assert capsys.readouterr().out == ""


def test_the_time_of_each_question_is_measured(fake, run, monkeypatch, capsys):
    # Two clock readings per question: they take 1, 2, ... 15 seconds.
    readings = [moment for n in range(1, 16) for moment in (100 * n, 101 * n)]
    monkeypatch.setattr(answer_scoring, "perf_counter", lambda: readings.pop(0))
    fake.answers[IDS[2]] = ModelError("a broken reply")  # its time counts too
    result = run()
    assert [result["answers"][i]["seconds"] for i in IDS] == list(range(1, 16))
    assert result["seconds"] == {"median": 8, "slowest": 15}
    assert "Seconds for one question: usually 8, slowest 15" in capsys.readouterr().out


def test_the_old_and_new_results_are_shown_side_by_side(fake, run, capsys):
    fake.answers[A[0]] = WRONG[:1]
    fake.answers["n21"] = []
    run()
    lines = [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]
    # The old column is the real first result: it answered everything.
    for line in (
        "Old New",
        "Named a right note 9 of 9 8 of 9",
        'Said "I don\'t know" when there is no answer 0 of 5 4 of 5',
        "Answered a question that has no answer 5 of 5 1 of 5",
        'Said "I don\'t know" with a right note among the 5 0 of 9 1 of 9',
        "Named only wrong notes with a right note among the 5 0 of 9 0 of 9",
        "Broken replies 0 of 15 0 of 15",
        "n36, whose right note was not among the 5 wrong I don't know",
        "Within the limits no yes",
        "Both had the same 5 notes for every question: no",  # the fake search differs
    ):
        assert line in lines, line


def test_the_same_five_notes_are_recognised(fake, run, capsys):
    old = json.loads(answer_scoring.OLD_RESULT.read_text(encoding="utf-8"))
    fake.found = {i: old["answers"][i]["found"] for i in IDS}
    run()
    assert "Both had the same 5 notes for every question: yes" in capsys.readouterr().out
