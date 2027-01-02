"""Check the scoring of the AI's function choices with made-up choices. No test asks Ollama."""

import json
from collections import Counter

import pytest

from gym_diary import choice_scoring, queries
from gym_diary.choice_scoring import QUESTIONS_PATH, main
from gym_diary.db import LIFTS
from gym_diary.llm import ModelError, ModelUnavailable, TextTooLong
from gym_diary.number_choice import CHECKS, NumberChoice, UnclearQuestion
from gym_diary.question_set import read_lines, work_out
from gym_diary.times import Dates
from gym_diary.trial_diary import TRIAL_PATH

QUESTIONS = read_lines(QUESTIONS_PATH)
BY_TEXT = {q["question"]: q["id"] for q in QUESTIONS}
IDS = [q["id"] for q in QUESTIONS]
NUMBER_IDS, NOTE_IDS = IDS[:20], IDS[20:]
QWEN_ID = "9cf69da2b16d097f7def535917c4b55a95d6c7ee5700eb69ab86b01b3cfca487"
ANY_CHOICE = NumberChoice("best_set", "leg_curl", Dates(None, "2025-12-30"))
UNCLEAR = UnclearQuestion('I don\'t know the time "private words".')


def right_choice(q):
    if q["function"] is None:
        return None
    return NumberChoice(q["function"], q["lift"], Dates(q["start"], q["end"]))


class Fake:
    """An AI that is always right at first."""

    def __init__(self):
        self.model_id = QWEN_ID
        self.choices = {q["id"]: right_choice(q) for q in QUESTIONS}
        self.asked, self.days = [], set()

    def choose(self, question, today):
        question_id = BY_TEXT[question]
        self.asked.append(question_id)
        self.days.add(today.isoformat())
        choice = self.choices[question_id]
        if isinstance(choice, Exception):
            raise choice
        return choice


@pytest.fixture
def fake(monkeypatch):
    fake = Fake()
    monkeypatch.setattr(choice_scoring, "choose", fake.choose)
    monkeypatch.setattr(choice_scoring, "installed_model_id", lambda name: fake.model_id)
    return fake


def score(folder):
    main([], folder)
    (path,) = folder.iterdir()
    return json.loads(path.read_text(encoding="utf-8"))


def outcome(fake, folder, question_id, choice):
    fake.choices[question_id] = choice
    return score(folder)["answers"][question_id]["outcome"]


def test_the_30_questions():
    assert IDS == [f"t{n:02}" for n in range(1, 31)]
    assert len({q["question"].casefold() for q in QUESTIONS}) == 30
    functions = ["best_set", "last_session", "lift_history", "count_lift_days"]
    assert Counter(q["function"] for q in QUESTIONS) == {
        **dict.fromkeys([*functions, "count_training_days"], 4),
        None: 10,
    }
    tried = {question.casefold() for question, _ in CHECKS}
    assert not tried & {q["question"].casefold() for q in QUESTIONS}


def test_every_number_question_has_an_answer_in_the_fake_diary():
    days = read_lines(TRIAL_PATH)
    for q in QUESTIONS[:20]:
        assert hasattr(queries, q["function"])
        assert (q["lift"] is None) is (q["function"] == "count_training_days")
        assert q["lift"] is None or q["lift"] in LIFTS
        assert work_out(q, days)["right_dates"], q["id"]
    for q in QUESTIONS[20:]:
        assert [q[key] for key in ("function", "lift", "start", "end")] == [None] * 4


def test_all_right(fake, tmp_path, capsys):
    result = score(tmp_path)
    assert result["counts"] == {"right": 30, "wrong": 0, "refused": 0}
    assert result["number_questions"] == {"right": 20, "wrong": 0, "refused": 0}
    assert result["no_function_fits"] == {"right": 10, "wrong": 0, "refused": 0}
    assert result["within_limits"] is True
    assert fake.asked == IDS  # each one once
    assert fake.days == {"2025-12-30"}
    printed = capsys.readouterr().out
    assert "FAKE" in printed
    assert "Within the limits: yes" in printed
    assert not [text for text in BY_TEXT if text in printed]


@pytest.mark.parametrize(
    "choice",
    [
        NumberChoice("last_session", "squat", Dates("2025-10-01", "2025-12-30")),
        NumberChoice("best_set", "bench", Dates("2025-10-01", "2025-12-30")),
        NumberChoice("best_set", "squat", Dates("2025-10-02", "2025-12-30")),
        NumberChoice("best_set", "squat", Dates(None, "2025-12-30")),
        NumberChoice("best_set", "squat", Dates("2025-10-01", "2025-10-31")),
    ],
)
def test_one_wrong_part_makes_a_number_question_wrong(fake, tmp_path, choice):
    assert outcome(fake, tmp_path, "t01", choice) == "wrong"


def test_only_september_instead_of_before_september_is_wrong_not_refused(fake, tmp_path):
    choice = NumberChoice("best_set", "bench", Dates("2025-09-01", "2025-09-30"))
    assert outcome(fake, tmp_path, "t04", choice) == "wrong"


@pytest.mark.parametrize("choice", [None, UNCLEAR, ModelError("a broken reply")])
def test_no_number_for_a_number_question_is_refused(fake, tmp_path, choice):
    assert outcome(fake, tmp_path, "t01", choice) == "refused"


def test_any_function_when_none_fits_is_wrong(fake, tmp_path):
    assert outcome(fake, tmp_path, "t21", ANY_CHOICE) == "wrong"


@pytest.mark.parametrize("choice", [UNCLEAR, ModelError("a broken reply")])
def test_stopping_on_a_question_for_the_notes_is_refused(fake, tmp_path, choice):
    assert outcome(fake, tmp_path, "t21", choice) == "refused"


@pytest.mark.parametrize(
    ("name", "choice", "most"), [("wrong", ANY_CHOICE, 2), ("refused", UNCLEAR, 6)]
)
def test_each_limit_allows_its_maximum_and_not_one_more(fake, tmp_path, name, choice, most):
    # From both groups, because the limits are for all 30 together.
    ids = [i for pair in zip(NUMBER_IDS, NOTE_IDS, strict=False) for i in pair]
    for number in (most, most + 1):
        fake.choices.update(dict.fromkeys(ids[:number], choice))
        folder = tmp_path / str(number)
        result = score(folder)
        assert result["counts"][name] == number
        assert result["limits"][name] == {"at_most": most, "met": number == most}
        assert result["within_limits"] is (number == most)


@pytest.mark.parametrize("question_id", ["t01", "t15", "t30"])
@pytest.mark.parametrize("problem", [ModelUnavailable("Ollama is off"), TextTooLong("too long")])
def test_an_outage_stops_the_run_and_saves_nothing(fake, tmp_path, capsys, question_id, problem):
    fake.choices[question_id] = problem
    with pytest.raises(SystemExit, match=f"{question_id}: {problem}.*Nothing was scored or saved"):
        main([], tmp_path)
    assert list(tmp_path.iterdir()) == []
    assert capsys.readouterr().out == ""


def test_another_version_of_the_model_is_refused_before_any_question(fake, tmp_path):
    fake.model_id = "f" * 64
    with pytest.raises(SystemExit, match="not version"):
        main([], tmp_path)
    assert fake.asked == []
    assert list(tmp_path.iterdir()) == []


def test_there_are_no_options(fake, tmp_path):
    with pytest.raises(SystemExit, match="no options"):
        main(["--again"], tmp_path)
    assert fake.asked == []


def test_the_saved_file_has_the_settings_and_no_words_from_the_questions(fake, tmp_path):
    fake.choices.update(t02=UNCLEAR, t03=ModelError("a broken reply"), t05=None, t21=ANY_CHOICE)
    result = score(tmp_path)
    assert "FAKE" in result["data"]
    assert result["today"] == "2025-12-30"
    assert result["settings"] == {
        "model": "qwen3-vl:8b",
        "model_id": QWEN_ID,
        "thinking": True,
        # The instructions and tools written down in DECISIONS.md. Others need a new entry there.
        "instructions_sha256": "007d3c280bf9f1c1e95a359d5439b6984df39834e77c0ddf117ff7fcb981de45",
        "tools_sha256": "5f21c6844ea0c4e2ed7da63504f1037d75a547cd2338c43d271d5833b63088f5",
    }
    answers = result["answers"]
    assert list(answers) == IDS
    assert all(answer.pop("seconds") >= 0 for answer in answers.values())
    squat = {"function": "best_set", "lift": "squat", "start": "2025-10-01", "end": "2025-12-30"}
    assert answers["t01"] == {"outcome": "right", "choice": squat}
    assert answers["t02"] == {"outcome": "refused", "why": "the lift or time was unclear"}
    assert answers["t03"] == {"outcome": "refused", "why": "a broken reply"}
    assert answers["t05"] == {"outcome": "refused", "why": "sent to the notes"}
    assert answers["t21"]["choice"]["lift"] == "leg_curl"
    assert answers["t22"] == {"outcome": "right", "why": "sent to the notes"}
    text = json.dumps(result)
    assert "private words" not in text
    assert not [question for question in BY_TEXT if question in text]


def test_the_report_counts_everything_and_shows_what_was_not_right(fake, tmp_path, capsys):
    fake.choices.update(t02=UNCLEAR, t21=ANY_CHOICE, t22=ANY_CHOICE, t23=ANY_CHOICE)
    score(tmp_path)
    lines = capsys.readouterr().out.splitlines()
    for line in (
        "Right: 26 of 30 (number questions: 19 of 20, no function fits: 7 of 10)",
        "Wrong: 3 of 30 (at most 2: MISSED)",
        "Refused: 1 of 30 (at most 6: ok)",
        "Within the limits: no",
        "  t02, refused: What was my heaviest lat pulldown in July?",
        "    right: best_set, lat_pulldown, 2025-07-01 to 2025-07-31",
        '    got: I don\'t know the time "private words".',
        "    right: no function fits",
        "    got: best_set, leg_curl, up to 2025-12-30",
    ):
        assert line in lines, line
    assert [line[2:5] for line in lines if line.startswith("  t")] == ["t02", "t21", "t22", "t23"]


def test_the_time_of_each_question_is_measured(fake, tmp_path, monkeypatch):
    # Two clock readings per question: they take 1, 2, ... 30 seconds.
    readings = [moment for n in range(1, 31) for moment in (100 * n, 101 * n)]
    monkeypatch.setattr(choice_scoring, "perf_counter", lambda: readings.pop(0))
    fake.choices["t03"] = ModelError("a broken reply")  # its time counts too
    result = score(tmp_path)
    assert [answer["seconds"] for answer in result["answers"].values()] == list(range(1, 31))
    assert result["seconds"] == {"median": 15.5, "slowest": 30}


def test_the_result_is_saved_before_it_is_shown(fake, tmp_path, monkeypatch, capsys):
    def full_disk(*args):
        raise OSError("disk full")

    monkeypatch.setattr(choice_scoring, "save_result", full_disk)
    with pytest.raises(OSError, match="disk full"):
        main([], tmp_path)
    assert capsys.readouterr().out == ""
