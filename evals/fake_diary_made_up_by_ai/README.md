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
