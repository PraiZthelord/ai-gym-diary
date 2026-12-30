"""Work out the right answers to the number questions, and split all the test questions.

Commands: python -m gym_diary.question_set --answers  (works the answers out again)
          python -m gym_diary.question_set --split    (makes the split again, always the same)

The answers come straight from diary.jsonl in plain Python. They never use queries.py or SQL,
because those are what the questions will test.
"""

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from gym_diary.trial_diary import TRIAL_PATH

FOLDER = TRIAL_PATH.parent
NOTE_PATH = FOLDER / "questions.jsonl"
NUMBER_PATH = FOLDER / "number_questions.jsonl"
NO_ANSWER_PATH = FOLDER / "no_answer_questions.jsonl"
SPLIT_PATH = FOLDER / "split.json"
TODAY = "2025-12-30"  # the day every question is asked, so "last month" is always November
SEED = 2026
TUNING, HELD_BACK = "tuning", "held_back"
# How many questions of each group go to tuning. The rest are held back.
NOTE_TUNING = {True: 5, False: 5}  # by shares_word
NUMBER_TUNING = {
    "best_set": 1,
    "lift_history": 1,
    "count_training_days": 1,
    "last_session": 1,
    "count_lift_days": 1,
}
NO_ANSWER_TUNING = {
    "lift_never_logged": 1,
    "outside_dates": 1,
    "near_miss": 1,
    "topic_never_mentioned": 2,
}


def read_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def work_out(question: dict, days: list[dict]) -> dict:
    """Return the right answer, and the dates of the diary entries it comes from."""
    lift, start, end = question["lift"], question["start"], question["end"]
    found = []  # (date, sets that count), oldest first
    for day in sorted(days, key=lambda day: day["date"]):
        sets = [s for s in day["sets"] if lift is None or s["lift"] == lift]
        if sets and (start or "") <= day["date"] <= (end or "9999"):
            found.append((day["date"], sets))
    if not found:
        raise ValueError(f"{question['id']}: nothing in the diary answers this")

    match question["function"]:
        case "count_training_days" | "count_lift_days":
            answer = len(found)
        case "lift_history":
            answer = _rows(found)
        case "last_session":
            found = found[-1:]
            answer = _rows(found)
        case "best_set":
            # Heaviest first, then more reps. max keeps the earliest day if both tie.
            date, best = max(
                ((date, s) for date, sets in found for s in sets),
                key=lambda pair: (pair[1]["weight_kg"], pair[1]["reps"]),
            )
            found = [(date, [best])]
            answer = {"weight_kg": best["weight_kg"], "reps": best["reps"]}
        case other:
            raise ValueError(f"{question['id']}: unknown function {other!r}")
    return {"answer": answer, "right_dates": [date for date, _ in found]}


def _rows(found: list[tuple[str, list[dict]]]) -> list[dict]:
    keys = ("set_count", "reps", "weight_kg")
    return [{"date": date} | {key: s[key] for key in keys} for date, sets in found for s in sets]


def split_questions(
    notes: list[dict], numbers: list[dict], no_answers: list[dict], seed: int = SEED
) -> dict[str, list[str]]:
    """Pick the tuning questions at random inside each group. The wording plays no part."""
    rng = random.Random(seed)
    tuning, everything = [], []
    for questions, group_by, tuning_counts in (
        (notes, "shares_word", NOTE_TUNING),
        (numbers, "function", NUMBER_TUNING),
        (no_answers, "kind", NO_ANSWER_TUNING),
    ):
        groups = defaultdict(list)
        for question in questions:
            groups[question[group_by]].append(question["id"])
        if set(groups) != set(tuning_counts):
            raise ValueError(f"expected these values of {group_by}: {list(tuning_counts)}")
        for group, count in tuning_counts.items():
            tuning += rng.sample(sorted(groups[group]), count)
            everything += groups[group]
    return {TUNING: sorted(tuning), HELD_BACK: sorted(set(everything) - set(tuning))}


def save_answers() -> None:
    days = read_lines(TRIAL_PATH)
    lines = [
        json.dumps(question | work_out(question, days), ensure_ascii=False)
        for question in read_lines(NUMBER_PATH)
    ]
    NUMBER_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def save_split() -> None:
    questions = [read_lines(path) for path in (NOTE_PATH, NUMBER_PATH, NO_ANSWER_PATH)]
    split = {"seed": SEED, **split_questions(*questions)}
    SPLIT_PATH.write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8", newline="\n")


def main(arguments: list[str]) -> None:
    if arguments == ["--answers"]:
        save_answers()
        print(f"Saved to {NUMBER_PATH}")
    elif arguments == ["--split"]:
        save_split()
        print(f"Saved to {SPLIT_PATH}")
    else:
        raise SystemExit("Choose one option: --answers or --split")


if __name__ == "__main__":
    main(sys.argv[1:])
