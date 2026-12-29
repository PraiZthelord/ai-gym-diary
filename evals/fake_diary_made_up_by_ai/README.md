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
2026-12-29. They are not split into tuning and held-back questions yet. One question per
line. The ids skip n13 to n15, which moved to the no-answer questions.

- `right_dates`: the 1 to 3 days whose notes answer it.
- `shares_word`: whether the question shares a key word with every right note (true) or
  with none of them (false). `tests/test_questions.py` checks it, and lists the words that
  are too common to count, such as "gym" and "train".
- `written_by`: `ai` for n01, n03 and n16 to n43. `user_idea_ai_wording` for the others:
  the user's ideas, with the wording tidied by AI.

`no_answer_questions.jsonl` has questions the diary can't answer. It isn't finished: more
are added in step 3.2b.

How a search will be scored, decided before any search code:

- A question counts as found if at least one of its right dates is in the top 5.
- How many of all the right dates are in the top 5 is reported next to that.

`tests/test_questions.py` fails if a question, a right answer or a note changes.
