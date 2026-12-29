"""Score the model on the 94 notes made up by AI, in two halves.

Ideas for the prompt may only come from the tuning half. The held-back half shows whether
a change also helps on other notes, so only its counts are printed. Only sets are scored:
a wrong name in the list of other exercises doesn't count as a mistake.

Run with: python -m gym_diary.made_up          (only shows the score)
          python -m gym_diary.made_up --save   (also saves it in evals/results)
          python -m gym_diary.made_up --split  (makes the split again, always the same one)
"""

import json
import random
import sys
from collections import Counter
from collections.abc import Callable
from datetime import datetime
from itertools import product
from pathlib import Path

from gym_diary.add import (
    _reps_are_usable,
    _rpe_is_usable,
    _weight_is_usable,
    ask_about_set_counts,
)
from gym_diary.entry import FORM_SCHEMA, ReadSet, SetToConfirm, prepare_to_confirm, read_form
from gym_diary.llm import DEFAULT_MODEL, ModelUnavailable
from gym_diary.reading import INSTRUCTIONS, PROMPT_LABEL, fill_in_form
from gym_diary.scoring import (
    RESULTS_FOLDER,
    Case,
    _pair_up,
    _without_right_sets,
    load_cases,
    prompt_version,
    score,
)

FOLDER = RESULTS_FOLDER.parent / "made_up_by_ai"
NOTES_PATH, SPLIT_PATH = FOLDER / "notes.jsonl", FOLDER / "split.json"
SEED = 2026
TUNING, HELD_BACK = "tuning", "held_back"
# Field of a read set -> the field of a set on the screen, and whether its value can be saved.
_CHECKS = {
    "weight": ("weight_kg", _weight_is_usable),
    "reps": ("reps", _reps_are_usable),
    "rpe": ("rpe", _rpe_is_usable),
}


def split_notes(notes: list[dict], seed: int = SEED) -> dict[str, list[str]]:
    """Put half of each category in each half, at random. Notes that aren't scored are left out.

    If a category has an odd number of notes, the halves take turns getting the extra one.
    """
    categories = {}
    for note in notes:
        if not note["ambiguous"] and note["category"] != "pounds":
            categories.setdefault(note["category"], []).append(note["id"])
    rng = random.Random(seed)
    halves, extra_to_tuning = {TUNING: [], HELD_BACK: []}, True
    for category in sorted(categories):
        ids = sorted(categories[category])
        rng.shuffle(ids)
        middle = len(ids) // 2
        if len(ids) % 2:
            middle += extra_to_tuning
            extra_to_tuning = not extra_to_tuning
        halves[TUNING] += ids[:middle]
        halves[HELD_BACK] += ids[middle:]
    return {name: sorted(ids) for name, ids in halves.items()}


def check_note(text: str, expected: list[ReadSet], form: dict) -> tuple[list[ReadSet], list[str]]:
    """Return the sets after the set-count question, and the mistakes the app doesn't ask about.

    The question is answered the way that comes closest to the right sets.
    """
    sets = prepare_to_confirm(text, read_form(form).sets)
    questions = []
    ask_about_set_counts(sets, lambda _: "2", questions.append)
    best = min(
        (_answered(sets, answers) for answers in product("12", repeat=len(questions))),
        key=lambda kept: _distance(expected, _values(kept)),
    )
    return _values(best), silent_mistakes(expected, best)


def _answered(sets: list[SetToConfirm], answers: tuple[str, ...]) -> list[SetToConfirm]:
    left = iter(answers)
    return ask_about_set_counts(sets, lambda _: next(left), lambda _: None)


def _distance(expected: list[ReadSet], got: list[ReadSet]) -> int:
    want, have = Counter(expected), Counter(got)
    return (want - have).total() + (have - want).total()


def _values(sets: list[SetToConfirm]) -> list[ReadSet]:
    return [ReadSet(s.lift, s.weight_kg, s.reps, s.rpe) for s in sets]


def silent_mistakes(expected: list[ReadSet], sets: list[SetToConfirm]) -> list[str]:
    """List what is wrong in the sets without the app asking about it."""
    got = _values(sets)
    if got == expected:
        return []
    if Counter(got) == Counter(expected):
        return ["order of the sets"]
    left, mistakes = list(sets), []
    for right, answer in _pair_up(*_without_right_sets(expected, got)):
        if answer is None:
            mistakes.append("missing set")
            continue
        shown = next(s for s in left if _values([s]) == [answer])
        left.remove(shown)
        asked = _asked_about(shown)
        if right is None:
            # A question about a lift that is right says nothing about too many sets of it.
            if answer.lift in {s.lift for s in expected}:
                asked.discard("lift")
            if not asked:
                mistakes.append("extra set")
            continue
        for field in ("lift", *_CHECKS):
            if getattr(right, field) != getattr(answer, field) and field not in asked:
                mistakes.append(f"wrong {field}")
    return mistakes


def _asked_about(s: SetToConfirm) -> set[str]:
    asked = {"lift"} if s.lift_question else set()
    for field, (name, usable) in _CHECKS.items():
        if name in s.doubtful or not usable(getattr(s, name)):
            asked.add(field)
    return asked


def score_half(cases: list[Case], read: Callable[[str], dict], now: datetime) -> dict:
    """Score some notes. Unusable answers are never right, but not silent either."""
    version = prompt_version(PROMPT_LABEL, INSTRUCTIONS, FORM_SCHEMA)
    report = score(cases, read, DEFAULT_MODEL, version, now)
    rows = []
    for case, result in zip(cases, report.cases):
        expected, got, silent = read_form(case.expected).sets, None, []
        if result.problem is None:
            got, silent = check_note(case.text, expected, result.answer)
        rows.append(
            {
                "id": case.id,
                "text": case.text,
                "answer": result.answer,
                "problem": result.problem,
                "sets_right": got == expected,
                "silent": silent,
            }
        )
    return {
        "total": len(rows),
        "sets_right": sum(row["sets_right"] for row in rows),
        "notes_with_silent_mistakes": sum(bool(row["silent"]) for row in rows),
        "unusable": sum(row["problem"] is not None for row in rows),
        "notes": rows,
    }


def load_halves() -> dict[str, list[Case]]:
    cases = {case.id: case for case in load_cases(NOTES_PATH)}
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    return {name: [cases[i] for i in split[name]] for name in (TUNING, HELD_BACK)}


def save_split() -> None:
    lines = NOTES_PATH.read_text(encoding="utf-8").splitlines()
    split = {"seed": SEED, **split_notes([json.loads(line) for line in lines])}
    SPLIT_PATH.write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8", newline="\n")


def main(arguments: list[str], results_folder: Path = RESULTS_FOLDER) -> None:
    if arguments not in ([], ["--save"], ["--split"]):
        raise SystemExit("The only options are --save and --split")
    if arguments == ["--split"]:
        save_split()
        print(f"Saved to {SPLIT_PATH}")
        return
    now = datetime.now()
    version = prompt_version(PROMPT_LABEL, INSTRUCTIONS, FORM_SCHEMA)
    halves = {name: score_half(half, fill_in_form, now) for name, half in load_halves().items()}
    print(f"{DEFAULT_MODEL}, prompt {version}")
    for name, half in halves.items():
        print(
            f"{name}: {half['sets_right']}/{half['total']} sets right,"
            f" {half['notes_with_silent_mistakes']} with silent mistakes,"
            f" {half['unusable']} unusable"
        )
    for row in halves[TUNING]["notes"]:
        if not row["sets_right"]:
            what = row["problem"] or ", ".join(row["silent"]) or "only mistakes it asks about"
            print(f"  {row['id']}: {row['text']!r} {what}")
    if arguments:
        date = now.isoformat(timespec="seconds")
        name = f"{date}_made-up_{version}".replace(":", "-")
        path = results_folder / f"{name}.json"
        saved = {"model": DEFAULT_MODEL, "prompt_version": version, "date": date}
        saved |= {"instructions": INSTRUCTIONS, **halves}
        with path.open("x", encoding="utf-8", newline="\n") as file:
            json.dump(saved, file, indent=2, ensure_ascii=False)
            file.write("\n")
        print(f"Saved to {path}")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except ModelUnavailable as exc:
        raise SystemExit(f"No score: {exc}") from None
