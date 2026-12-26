"""Score the model on the made-up practice notes. It never opens the final test.

Run with: python -m gym_diary.practice          (only shows the score)
          python -m gym_diary.practice --save   (also saves it in evals/results)
"""

import sys
from datetime import datetime

from gym_diary.entry import FORM_SCHEMA, mentions_pounds
from gym_diary.llm import DEFAULT_MODEL, ModelUnavailable
from gym_diary.reading import INSTRUCTIONS, PROMPT_LABEL, fill_in_form
from gym_diary.scoring import (
    RESULTS_FOLDER,
    Case,
    load_cases,
    prompt_version,
    save_report,
    score,
    totals,
)

PRACTICE_PATH = RESULTS_FOLDER.parent / "practice.jsonl"
# The notes of the first score, p01 to p20. The others were added later.
FIRST_NOTES = "p"


def load_notes() -> tuple[list[Case], int]:
    """Read the practice notes, and count those skipped because they mention pounds."""
    cases = load_cases(PRACTICE_PATH, skip=mentions_pounds)
    lines = PRACTICE_PATH.read_text(encoding="utf-8").splitlines()
    return cases, sum(bool(line.strip()) for line in lines) - len(cases)


def main(arguments: list[str]) -> None:
    if arguments not in ([], ["--save"]):
        raise SystemExit("The only option is --save")
    notes, skipped = load_notes()
    version = prompt_version(PROMPT_LABEL, INSTRUCTIONS, FORM_SCHEMA)
    report = score(notes, fill_in_form, DEFAULT_MODEL, version, datetime.now(), skipped)
    print(report.summary())
    first = [case for case in report.cases if case.id.startswith(FIRST_NOTES)]
    counted = totals(first)
    print(
        f"First {len(first)} notes only: {counted['exact']}/{len(first)} exact,"
        f" {counted['invented_values']} invented, {counted['no_answer']} unusable,"
        f" {counted['lost_lifts']} lost"
    )
    for case in report.cases:
        if not case.exact:
            reasons = (
                [case.problem]
                if case.problem
                else [f"wrong {part}" for part in case.wrong] + case.invented
            )
            print(f"  {case.id}: {case.text!r} {'; '.join(reasons)}")
    if arguments:
        print(f"Saved to {save_report(report)}")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except ModelUnavailable as exc:
        raise SystemExit(f"No score: {exc}") from None
