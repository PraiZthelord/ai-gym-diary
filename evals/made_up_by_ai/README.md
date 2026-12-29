# 100 training notes made up by AI

Nobody did these workouts. Claude wrote the notes and their right answers on
2026-12-29, before the model read them. They are not the 30 practice notes in
`evals/practice.jsonl`, and `python -m gym_diary.practice` doesn't use them.

- `notes.jsonl`: the notes and their right answers. 94 are scored, 3 are
  ambiguous and 3 are in pounds, which the diary refuses.
- `results.json`: one run of qwen3-vl:8b with prompt v3-bde13808 and the code of
  commit 030aa0e, with the model's answer to every note except those in pounds.

Results for the 94 scored notes:

- Sets right: 64 from the model, 70 after the question about set counts
- Notes with a mistake the app didn't ask about: 15

"After the question" means it was answered with what the note was written to mean.
The script that ran the notes isn't saved here. To count again from `results.json`:

    python -c "import json; r = [x for x in json.load(open('evals/made_up_by_ai/results.json', encoding='utf-8'))['rows'] if not x['ambiguous']]; print(len(r), sum(x['sets_right_before'] for x in r), sum(x['sets_right_after'] for x in r), sum(bool(x['silent']) for x in r))"
