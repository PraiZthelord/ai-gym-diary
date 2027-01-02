"""Check how the model's choice is handled, with made-up replies and no Ollama."""

import inspect
from datetime import date

import pytest

from gym_diary import number_choice, queries
from gym_diary.llm import ModelError, ModelUnavailable
from gym_diary.number_choice import (
    INSTRUCTIONS,
    NO_FUNCTION_FITS,
    TOOLS,
    NumberChoice,
    UnclearQuestion,
    choose,
)
from gym_diary.times import Dates

TODAY = date(2025, 12, 30)
NOVEMBER = Dates("2025-11-01", "2025-11-30")
LIFT_FUNCTIONS = ["best_set", "last_session", "lift_history", "count_lift_days"]


@pytest.fixture
def model(monkeypatch):
    """A stand-in for the model. It keeps what it was sent."""

    class Fake:
        def __init__(self):
            self.calls = []
            self.sent = []

        def ask_tools(self, *sent, **options):
            self.sent.append((*sent, options))
            if isinstance(self.calls, Exception):
                raise self.calls
            return self.calls

    fake = Fake()
    monkeypatch.setattr(number_choice, "ask_tools", fake.ask_tools)
    return fake


def lift_call(lift="squat", time="last month", function="best_set"):
    return (function, {"lift": lift, "time": time})


@pytest.mark.parametrize("function", LIFT_FUNCTIONS)
def test_a_lift_function_with_its_lift_and_dates(model, function):
    model.calls = [lift_call("Squatted", "last month", function)]
    choice = choose("What have I squatted last month?", TODAY)
    assert choice == NumberChoice(function, "squat", NOVEMBER)


@pytest.mark.parametrize(
    ("question", "words", "lift"),
    [
        ("What's the heaviest I've ever deadlifted?", "deadlift", "deadlift"),
        ("Show me all my deadlifting", "deadlift", "deadlift"),
        ("How often have I squatted?", "squat", "squat"),
        ("What's the most I benched?", "bench", "bench"),
        ("What's the most I benched?", "bench press", "bench"),
        ("My best squats?", "squatting", "squat"),
        ("Best RDL?", "romanian deadlift", "romanian_deadlift"),
    ],
)
def test_another_form_of_a_lift_in_the_question_is_accepted(model, question, words, lift):
    model.calls = [lift_call(words, "")]
    assert choose(question, TODAY).lift == lift


def test_training_days_need_no_lift(model):
    model.calls = [("count_training_days", {"time": "last month"})]
    choice = choose("How many days did I train last month?", TODAY)
    assert choice == NumberChoice("count_training_days", None, NOVEMBER)


def test_empty_time_words_mean_everything_up_to_today(model):
    model.calls = [lift_call(time="")]
    assert choose("My best squat?", TODAY).dates == Dates(None, "2025-12-30")


def test_no_function_fits(model):
    model.calls = [(NO_FUNCTION_FITS, {})]
    assert choose("When did I feel tired?", TODAY) is None


def test_thinking_is_on_unless_told_otherwise(model):
    model.calls = [(NO_FUNCTION_FITS, {})]
    choose("Was I tired?", TODAY)
    assert model.sent[0][-1] == {"think": True}


def test_the_question_is_sent_as_it_is(model):
    model.calls = [(NO_FUNCTION_FITS, {})]
    choose(" Was I tired? ", TODAY, think=True)
    choose("Was I tired?", TODAY, think=False)
    assert model.sent == [
        (INSTRUCTIONS, " Was I tired? ", TOOLS, {"think": True}),
        (INSTRUCTIONS, "Was I tired?", TOOLS, {"think": False}),
    ]


@pytest.mark.parametrize(
    ("question", "lift", "time", "problem"),
    [
        ("Best front squat last month?", "front squat", "last month", 'the lift "front squat"'),
        ("Best curls last month?", "curls", "last month", 'the lift "curls"'),
        ("Best squat last summer?", "squat", "last summer", 'the time "last summer"'),
        ("Best squat in the last month?", "squat", "in the last month", 'time "in the last month"'),
        # Words the AI changed or made up, even if they mean something to the code.
        ("Best bench last month?", "squat", "last month", "lift words"),
        ("Best squat last month?", "deadlift", "last month", "lift words"),
        ("My best last month?", "squat", "last month", "lift words"),
        ("Best bench last month?", "front squat", "last month", "lift words"),
        # The question names another lift, whose name holds the AI's words.
        ("Best romanian deadlift last month?", "deadlift", "last month", "lift words"),
        ("Most I romanian deadlifted last month?", "deadlift", "last month", "lift words"),
        ("Most I incline benched last month?", "bench", "last month", "lift words"),
        ("Best squat?", "squat", "last month", "time words"),
        ("Best squat last monthly?", "squat", "last month", "time words"),
        # No lift at all.
        ("My best last month?", "", "last month", "which lift"),
        ("My best last month?", "  ", "last month", "which lift"),
    ],
)
def test_an_unclear_lift_or_time_gives_no_choice_and_says_why(model, question, lift, time, problem):
    model.calls = [lift_call(lift, time)]
    with pytest.raises(UnclearQuestion, match=problem):
        choose(question, TODAY)


def test_an_unclear_time_is_also_refused_for_training_days(model):
    model.calls = [("count_training_days", {"time": "lately"})]
    with pytest.raises(UnclearQuestion, match='the time "lately"'):
        choose("How often did I train lately?", TODAY)


@pytest.mark.parametrize(
    "calls",
    [
        [],  # an empty reply is not the same as "no function fits"
        [lift_call(), lift_call()],
        [(NO_FUNCTION_FITS, {}), lift_call()],
        [("delete_everything", {})],
        [("best_set", {})],
        [("best_set", {"lift": "squat"})],  # no time words is written as "", never left out
        [("best_set", {"time": "last month"})],
        [("best_set", {"lift": "squat", "time": None})],
        [("best_set", {"lift": None, "time": "last month"})],
        [("best_set", {"lift": ["squat"], "time": "last month"})],
        [("best_set", {"lift": "squat", "time": "last month", "weight": "100"})],
        [("count_training_days", {"lift": "squat", "time": "last month"})],
        [(NO_FUNCTION_FITS, {"time": "last month"})],
    ],
)
def test_an_unusable_reply_is_an_error(model, calls):
    model.calls = calls
    with pytest.raises(ModelError) as error:
        choose("Best squat last month?", TODAY)
    assert "squat" not in str(error.value)


def test_model_problems_are_passed_on(model):
    model.calls = ModelUnavailable("Ollama is off")
    with pytest.raises(ModelUnavailable, match="Ollama is off"):
        choose("Best squat?", TODAY)


def test_the_tools_match_the_number_functions():
    words = {}
    for tool in TOOLS:
        function = tool["function"]
        parameters = function["parameters"]
        assert list(parameters["properties"]) == parameters["required"]
        words[function["name"]] = parameters["required"]
    assert words.pop(NO_FUNCTION_FITS) == []
    assert words == {
        **{name: ["lift", "time"] for name in LIFT_FUNCTIONS},
        "count_training_days": ["time"],
    }
    for name, needed in words.items():
        found = inspect.signature(getattr(queries, name)).parameters
        assert ("lift" in found) is ("lift" in needed)
        assert {"start", "end"} <= set(found)


def test_the_throwaway_questions_cover_every_function():
    expected = [answer for _, answer in number_choice.CHECKS]
    assert {c.function for c in expected if isinstance(c, NumberChoice)} == {
        *LIFT_FUNCTIONS,
        "count_training_days",
    }
    assert None in expected
    assert UnclearQuestion in expected
