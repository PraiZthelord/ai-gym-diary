"""Check the 40 questions about the fake diary's notes, and that no test file has changed."""

import hashlib
import json
import re
from collections import Counter

import pytest

from gym_diary.trial_diary import TRIAL_PATH

NOTES = {
    day["date"]: day["note"]
    for day in map(json.loads, TRIAL_PATH.read_text(encoding="utf-8").splitlines())
}
QUESTIONS, NO_ANSWER = (
    [json.loads(line) for line in (TRIAL_PATH.parent / name).read_text("utf-8").splitlines()]
    for name in ("questions.jsonl", "no_answer_questions.jsonl")
)
# The notes, questions, right answers and split are fixed. If one of these no longer matches, undo
# the change to the file. Don't update the fingerprint without the user's OK.
FINGERPRINTS = {
    "diary.jsonl": "9b2309d7ab763eb02dc76b33f91cad836c4ba6e7a432f61ef34fabbcca8c2832",
    "questions.jsonl": "e1d83c0b2f1b65b29a220414d7a198f08ac70926255fa7e29ab13add38999fb6",
    "number_questions.jsonl": "3f8c1190708787c9f660a7ff5fbd6be4b083ede3fbfcc9c03a8d2c4b219257e5",
    "no_answer_questions.jsonl": "e17c134c0e16253df620fa07366b6d01b77b338c13b0f0980a689ed75496daf4",
    "function_questions.jsonl": "fb59b2fd07d21ff69bc73f0c532ef21c66de22131e55bc36d88c13ffd1b28a33",
    "split.json": "dcc248d508bf04f984b7250b02678bf3b1f8a9a03ca8b9bb73d81c4bf68f7db4",
}
# Words that say nothing about which note is meant. "gym" and "train" fit almost any day.
COMMON = (
    "a about after an and at did do even for from get had i in is it make me my myself no of on "
    "or out over so some that the this to up very was were what when which who why with without "
    "gym train workout exercise"
)


def stem(word):
    for ending in ("ing", "ed", "s"):
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            return word.removesuffix(ending)
    return word


def key_words(text):
    words = re.findall(r"[a-z0-9]+", text.casefold().replace("'", ""))
    return {stem(word) for word in words} - {stem(word) for word in COMMON.split()}


def test_key_words_ignore_endings_and_common_words():
    assert key_words("When did I train squats?") == key_words("the SQUAT, trained")
    assert key_words("Signed up") == key_words("sign")
    assert not key_words("breaks") & key_words("rests")


@pytest.mark.parametrize("name", FINGERPRINTS)
def test_notes_questions_and_answers_have_not_changed(name):
    text = (TRIAL_PATH.parent / name).read_text(encoding="utf-8")  # same on every system
    assert hashlib.sha256(text.encode()).hexdigest() == FINGERPRINTS[name], f"{name} changed"


def test_there_are_40_different_questions():
    numbers = [*range(1, 13), *range(16, 44)]
    assert [q["id"] for q in QUESTIONS] == [f"n{n:02}" for n in numbers]
    assert len({q["question"].casefold() for q in QUESTIONS}) == 40


def test_who_wrote_each_question_is_recorded():
    by_ai = {q["id"] for q in QUESTIONS if q["written_by"] == "ai"}
    assert by_ai == {"n01", "n03"} | {f"n{n}" for n in range(16, 44)}
    assert {q["written_by"] for q in QUESTIONS} == {"ai", "user_idea_ai_wording"}


def test_right_dates_are_days_in_the_diary():
    for q in QUESTIONS:
        assert set(q["right_dates"]) <= set(NOTES), q["id"]
        assert 1 <= len(q["right_dates"]) == len(set(q["right_dates"])) <= 3, q["id"]


def test_the_users_no_answer_questions_have_not_changed():
    assert [(q["id"], q["question"], q["right_dates"], q["written_by"]) for q in NO_ANSWER[:3]] == [
        ("n13", "When did I sprain my shoulder?", [], "user_idea_ai_wording"),
        ("n14", "Which pre-workout did I take?", [], "user_idea_ai_wording"),
        ("n15", "Who did I exchange numbers with at the gym?", [], "user_idea_ai_wording"),
    ]


@pytest.mark.parametrize("q", QUESTIONS, ids=lambda q: q["id"])
def test_shares_word_is_right(q):
    shared = [bool(key_words(q["question"]) & key_words(NOTES[d])) for d in q["right_dates"]]
    assert shared == [q["shares_word"]] * len(shared)


def test_half_share_a_key_word():
    assert Counter(q["shares_word"] for q in QUESTIONS) == {True: 20, False: 20}
