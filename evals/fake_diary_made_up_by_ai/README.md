# FAKE diary for testing search, made up by AI

Nobody did this training or wrote these notes. Claude made up all 60 days on
2026-12-29. It is not a real diary, and it is not the demo diary in `data/demo`.

It exists to compare ways of searching the notes. `diary.jsonl` has one day per line:

- `note`: what the diary holds for that day
- `sets`: the lifts of that day, empty on days with only a note
- `topic`: a label for people reading this file. It never goes into the diary, so a
  search can't use it.

`gym_diary.trial_diary` loads it into memory, labelled as fake. The notes were
approved on 2026-12-29 and are fixed from then on, so they can't be changed to suit a
question.

## Questions about the notes

`questions.jsonl` has 40 questions, written before any search code and fixed on
2026-12-29. One question per line. The ids skip n13 to n15, which moved to the no-answer
questions.

- `right_dates`: the 1 to 3 days whose notes answer it.
- `shares_word`: whether the question shares a key word with every right note (true) or
  with none of them (false). `tests/test_questions.py` checks it, and lists the words that
  are too common to count, such as "gym" and "train".
- `written_by`: `ai` for n01, n03 and n16 to n43. `user_idea_ai_wording` for the others:
  the user's ideas, with the wording tidied by AI.

How a search will be scored, decided before any search code:

- A question counts as found if at least one of its right dates is in the top 5.
- How many of all the right dates are in the top 5 is reported next to that.

`tests/test_questions.py` fails if a question, a right answer or a note changes.

## Questions with no answer

`no_answer_questions.jsonl` has 15 questions the diary can't answer. The right reply is
"I don't know". n13 to n15 are the user's ideas, with the wording tidied by AI. AI wrote
the rest. `kind` says why there is no answer:

- `lift_never_logged` (4): the diary has no sets of that `lift`
- `outside_dates` (3): it asks about a time before the first day in the diary
- `near_miss` (3): the note on `near_date` is about the same thing but doesn't say
- `topic_never_mentioned` (5): no note is about it

Code checks the first two kinds. The other two can only be checked by reading the notes.

## Questions about numbers

`number_questions.jsonl` has 20 questions written by AI, 4 for each `function`:

- `best_set`: the heaviest set. If weights tie, more reps wins, then the earlier day.
- `lift_history`: every set of a lift
- `count_training_days`: days with at least one set. Days with only a note don't count.
- `last_session`: the sets on the latest day with that lift
- `count_lift_days`: days with at least one set of that lift

Every question is asked on 2025-12-30, so "last month" is November 2025. `start` and `end`
are both included. They are empty when the question names no time, and `end` is 2025-12-30
when the time runs up to today ("this month", "since August").

`python -m gym_diary.question_set --answers` works out `answer` and `right_dates` (the days
the answer comes from). It reads `diary.jsonl` directly, not through the app's SQL.
The app has the same five functions in `src/gym_diary/queries.py`, written separately with SQL.

## Tuning and held-back questions

`split.json` puts each of the 75 questions in one of two parts. It was made on 2026-12-30,
before any search code, with seed 2026. `python -m gym_diary.question_set --split` makes
it again.

| | Tuning | Held back |
|---|---|---|
| Notes | 10 | 30 |
| Numbers | 5 | 15 |
| No answer | 5 | 10 |

The pick is random inside each group (`shares_word`, `function` or `kind`), so both parts
have about the same mix. Settings may only be chosen with the tuning questions.

No question is in both parts, but the two parts use the same 60 days, so some days are used
by both. For the notes there are three:

| Note | Tuning | Held back |
|---|---|---|
| 2025-07-15 | n29 | n03 |
| 2025-09-15 | n35 | n53 (near miss) |
| 2025-10-13 | n10 | n52 (near miss) |

Counting the number questions too, 17 days are used by both parts.

The user approved the number questions, the no-answer questions and the split on
2026-12-30. They are fixed from then on. `tests/test_questions.py` fails if one changes.

## Questions for picking a number function

`function_questions.jsonl` has 30 more questions, written by AI on 2027-01-02, after the AI's
instructions were finished and before it was asked any of them. They are not part of the split
above. They test only whether the app picks the right function, lift and dates, not the number.

- 20 have the right `function` (4 for each), `lift`, `start` and `end`. An empty `start` means
  from the beginning. Training days need no `lift`.
- 10 have an empty `function`: no function fits, so the question should go to the notes, even if
  the notes have no answer.
- Limits, fixed before scoring: at most 2 wrong and 6 refused.
- The app doesn't know the times in t04, t16 and t17, so a refusal is likely. They were kept
  because people ask this way.
- No question has a lift the app doesn't know, such as "front squat", and no number question
  says "last month". The score says nothing about those.

Score them with `python -m gym_diary.choice_scoring`, once.
