# DECISIONS.md

The first part records why the reviewer works the way it does, and why it rejects the alternatives. It only covers what the reviewer's instructions say. Decisions about the app are at the end.

## Checks

### 1. Scope: does the change do what the step asked, and nothing extra?
- **Decision:** Compare the diff to the step requirements. Flag anything missing and anything added that was not asked for.
- **Why:** Extra changes are unreviewed risk. Missing parts mean the step is not done.
- **Why not "it works, so accept it":** Working code can still be outside the step. Unrequested changes get past the user's approval unless someone flags them.

### 2. Run pytest and ruff directly
- **Decision:** Run both tools and read the output. Do not rely on reported results.
- **Why:** A report of passing tests is a claim, and the reviewer assumes the work may be wrong. Running the tools is the only way to confirm the claim.
- **Why not trusting reported results:** They can be stale, partial or mistaken. They are not evidence that can be verified.
- **Why Bash is only for tests, lint and git diff/status:** Those commands are needed to verify. Anything wider would allow changing state, which conflicts with the read-only role.

### 3. Test strength: would the tests fail if the code were wrong?
- **Decision:** Ask whether each test would actually catch a bug. Name the missing cases.
- **Why:** A green run proves little if the tests assert nothing meaningful. Missing edge cases are where bugs hide.
- **Why not "tests pass, so done":** Weak or tautological tests pass on wrong code.

### 4. Reproducibility: can every reported number be reproduced by a script?
- **Decision:** A number with no script behind it counts as a problem.
- **Why:** If a figure cannot be regenerated, nobody can check it or trust it later.
- **Why not accepting numbers pasted into a report:** They cannot be audited and may be wrong or out of date.

### 5. Data leakage: is test data kept out of training and tuning?
- **Decision:** Check that test data is not used for training or for tuning.
- **Why:** Leakage inflates results. Reported performance then says nothing about new data.
- **Why not judging by the score alone:** A high score is the symptom leakage produces, so it cannot rule leakage out.

### 6. Privacy: is fake diary data labelled, and is real user data kept out of git and logs?
- **Decision:** Synthetic diary data must be clearly labelled as fake. Real user data must not appear in git or in logs.
- **Why:** Unlabelled fake data can be mistaken for real data. Real diary entries in git history are hard to remove and are a privacy harm.
- **Why not "fix it later":** Once data is committed or logged, it is hard to undo.

## Rules

### Read-only: never edit files
- **Why:** A reviewer that fixes problems is checking its own work. The author learns nothing, and the fix would escape review.
- **Why not editing to fix problems:** The review loop in CLAUDE.md has the author fix problems and call the reviewer again, so fixes get re-checked independently.

### Bash limited to tests, lint and git diff/status
- **Why:** This is enough to verify, and it keeps the reviewer unable to change anything.
- **Why not broader shell use:** It would add risk with no gain in verification.

### Verdict starts with PASS or FAIL
- **Why:** The loop needs a clear signal, and the user wants the verdict word for word.
- **Why not a softer verdict such as "mostly fine":** It hides whether to proceed. A real problem would be argued down.
- **What follows the verdict:** Each problem with file, line and why it matters. Anything that could not be checked is listed separately.

### No invented problems
- **Why:** False findings waste fix rounds. The loop allows at most 2, and false findings would erode trust in real ones.
- **Why not padding the list to look thorough:** A short honest FAIL, or a PASS, is more useful than a long list of speculation.

### No commit and no starting the next step
- **Why:** CLAUDE.md says never to commit, change requirements or start the next step without the user's OK. Those decisions belong to the user.
- **Why not continuing automatically after a PASS:** It would bypass the user's approval.

## Limits
- The reviewer cannot check anything it cannot run or read, such as external services or data it has no access to. It lists those items in its report instead of guessing.
- This part describes the review approach. It is not a record of any specific review.

# Decisions about the app

## 2026-12-29: keep prompt v3 for reading notes
- **Tried:** v4, which is v3 plus two short examples: one weight per set, and sets written out one by one.
- **Rule, set before scoring:** keep v4 only if fewer held-back notes have silent mistakes (ones the app doesn't ask about) and the 30 practice notes don't get worse.
- **Notes:** the 94 scored notes made up by AI, split at random into a tuning half and a held-back half (seed 2026). Each prompt was scored once, with qwen3-vl:8b.

| | v3 | v4 |
|---|---|---|
| Tuning half: sets right | 38/47 | 40/47 |
| Tuning half: notes with silent mistakes | 7 | 5 |
| Held-back half: sets right | 32/47 | 35/47 |
| Held-back half: notes with silent mistakes | 7 | 5 |
| Practice notes: fully right | 24/30 | 23/30 |
| Practice notes: unusable answers | 1 | 3 |

- **Decision:** keep v3. v4 had fewer silent mistakes, but the practice notes got worse. In two more of them, a tracked lift was listed as another exercise, so the app refuses the answer.
- **What this doesn't show:** that v4 is worse in general. The differences are small, and each prompt was scored only once.
- **The held-back half has now been seen.** All 100 notes and their earlier mistakes had been read before the split was made, and both prompts have now been scored on it. It can't count as unseen again: the next prompt change needs new notes.
- **Where:** the results are in `evals/results/`, dated 2026-12-29, and the v4 made-up result holds its full text. `python -m gym_diary.made_up` scores the current prompt again.

## 2026-12-31: word search, the simplest version
The user was away and asked for the simplest option wherever something was unclear. These choices were written down before the word search was scored.

- **BM25 from SQLite.** It is already built in, so there is no new dependency. Its default settings are kept.
- **One shared word is enough** for a note to be found. Asking for every word would find almost nothing, because a question has words the note doesn't.
- **Common words:** the 127 in PostgreSQL's published English list, unchanged. The list in `tests/test_questions.py` is not used, because it was written next to the questions.
- **Word endings are not trimmed**, so "belt" doesn't find "belts". The earlier plan trimmed them by default and compared four versions. The new request didn't mention either, so both are left out. "Shares a word" in the questions was decided after trimming endings, so this search can miss some of those.
- **Ties:** the newer note comes first.
- **The index is built in memory for each search**, so the diary file is never changed.
- **The scoring script takes no option for the held-back questions.** They have not been scored.

## 2026-12-31: trim word endings in the word search
- **Decision:** the user chose to trim word endings in the notes and the questions, so "sign" also finds "signed". It replaces "Word endings are not trimmed" above.
- **The user chose this after seeing the first tuning score**, where both misses in the "shares a word" group came from word endings. So the better tuning score was partly expected, and doesn't show how the search does on new questions.
- **Method:** the Porter stemmer built into SQLite. There is no new dependency, and nothing else about the search changed.

| Tuning questions found in the top 5 | Endings kept | Endings trimmed |
|---|---|---|
| Shares a word | 3/5 | 5/5 |
| Different words | 0/5 | 0/5 |
| All note questions | 3/10 | 5/10 |
| No-answer questions that got notes anyway (0 is best) | 5/5 | 5/5 |

- **Where:** both results are kept in `evals/results/`: `2026-12-31T00-45-45_word-search.json` (kept, code in commit `991e6b4`) and `2026-12-31T00-53-42_word-search.json` (trimmed).
- **The held-back questions have still not been scored.**

## 2026-12-31: meaning search, settings fixed before scoring
Written before the meaning search was run on any evaluation question.

- **Model:** `nomic-embed-text:latest`, ID `0a109f422b47`, through Ollama on this computer. The user chose it, and no other model is tried. The scoring script stops if another version is installed.
- **Special text:** `search_document: ` before a note and `search_query: ` before a question, as the model's makers say.
- **Search:** cosine similarity between the question and every note. The top 5 come back, and on a tie the newer note comes first. There is no lowest score, so notes come back even when none fits.
- **Vectors are kept in memory** and never saved.
- **The user's guess**, in their words: "My guess before scoring: meaning search finds 5 of the 5 'different words' questions."
- **Rule: score once, no adjustments.** One saved run on the 10 note questions and 5 no-answer questions of the tuning part, whatever the result. The run may be repeated only to check that it gives the same result.
- **How to read it:** the two groups are shown separately. With 10 questions, a gap of 1 or 2 could be luck. Meaning search always fills all 5 places, so all 5 no-answer questions will get notes.
- **This score doesn't decide whether to keep meaning search.** That needs at least 5 more of the 30 held-back questions than word search.
- **The held-back questions have not been scored.** They stay untouched until the user says the whole search design is finished.

## 2026-12-31: meaning search, tuning result
Scored once with the settings above, on the FAKE diary. The code was committed first (`84bf68b`).

| Tuning questions found in the top 5 | Word search | Meaning search |
|---|---|---|
| Shares a word | 5/5 | 5/5 |
| Different words | 0/5 | 4/5 |
| All note questions | 5/10 | 9/10 |
| Right notes found | 5/11 | 10/11 |
| No-answer questions that got notes anyway (0 is best) | 5/5 | 5/5 |

- **The user's guess** was 5 of the 5 "different words" questions. The result was 4.
- **Only meaning search finds** n29, n35, n37 and n39. **Only word search finds** none. Both miss n36.
- **Limits:** there are only 10 questions, AI wrote the notes and the questions, and meaning search always fills all 5 places.
- **This does not decide whether to keep meaning search.** The held-back questions have still not been scored.
- **Where:** `evals/results/2026-12-31T13-51-40_meaning-search.json`.

## 2026-12-31: don't combine word search and meaning search for now
- **Decision:** the user chose not to combine the two searches for now.
- **Why:** word search found nothing that meaning search missed.
- **How sure this is:** it rests on the 10 tuning note questions about the FAKE diary. The held-back questions have still not been scored.

## 2026-12-31: letting the AI decide which notes answer, limits fixed before scoring
Written before `note_answer.py` was run on any evaluation question. The local AI reads the 5 notes closest to a question and names the dates of those that answer it. No dates means "I don't know".

- **Why not a cut-off score:** in a one-time look at the 15 tuning questions, no single score separated the questions with an answer from those without. There is no saved result for that look.
- **Models:** `qwen3-vl:8b`, ID `9cf69da2b16d097f7def535917c4b55a95d6c7ee5700eb69ab86b01b3cfca487`, reads the notes. `nomic-embed-text:latest`, ID `0a109f422b47e3a30ba2b10eca18548e944e8a23073ee3f3e947efcf3c45e59f`, finds them.
- **Prompt:** `INSTRUCTIONS` in `note_answer.py`, SHA-256 `1843e06e9e80ea4af24b0bd1dfd4dfbe660a834437355450584f1ace77890f29`.
- **Today** is 2025-12-30 for every question.

**Groups,** worked out from the search in the same run:
- **A:** the 5 questions with no answer in the diary.
- **B:** note questions with a right note among the 5 found. 9 are expected.
- **C:** note questions without one. Only n36 is expected. If the groups differ, nothing is scored.

**Each question gets one outcome:** right (at least one right date), wrong (dates, but none right), "I don't know" (no dates) or broken (a reply the code refuses, or no answer within 120 seconds). In A, any date is wrong. The user asked for the reviewer's advice on the limits and to do what it says:

| Limit | At most |
|---|---|
| A: wrong | 1 of 5 |
| B: "I don't know" | 2 of 9 |
| B: wrong | 1 of 9 |
| Broken, all questions | 0 of 15 |

- **Shown without a limit:** wrong dates named beside a right one, how many right dates were named, and n36, where "I don't know" is the good outcome.
- **The user's guess,** given before scoring: "my guess is 4 of 5" no-answer questions correctly get "I don't know".
- **Rule: score once, no adjustments.** A repeat may only check that the result is the same. Changing the prompt or a model needs a new entry and the user's OK. If Ollama fails and no score was shown, that run doesn't count.
- **This isn't a clean test.** The tuning questions and their closest notes had been seen before the prompt was written. The groups are small, and AI wrote the notes and the questions.
- **The held-back questions are untouched.**

## 2026-12-31: letting the AI decide, tuning result: limits missed
Scored once with the rules above, on the FAKE diary. The code was committed first (`3cab38d`).

| Limit | Result | At most |
|---|---|---|
| A: wrong (answered a question that has no answer) | **5 of 5, missed** | 1 |
| B: "I don't know" | 0 of 9 | 2 |
| B: wrong | 0 of 9 | 1 |
| Broken, all questions | 0 of 15 | 0 |

- **It never said "I don't know".** The user's guess was 4 of 5 no-answer questions right. The result was 0 of 5.
- **It picks well when there is an answer:** a right note for 9 of 9, all 10 right dates, and no wrong dates beside them.
- **n36,** whose right note was not among the 5, was wrong: it named 3 dates.
- **Likely cause, a guess:** it picks the note that fits best instead of checking whether the answer is written in it. The result holds only dates, not reasons.
- **Nothing was adjusted, and the run was not repeated.** The held-back questions are untouched.
- **Where:** `evals/results/2026-12-31T14-22-31_note-answers.json`.

## 2026-12-31: asking the AI about one note at a time, settings fixed before scoring
The user approved this one new version after the first one missed its limits. This was written before the new version was run on any evaluation question.

- **What changes:** the AI sees one of the 5 notes at a time and fills in a form with 3 fields, in this order: what exact information the question asks for, what the note says about it (or "nothing"), and whether it answers (true or false). The code collects the notes with true. None means "I don't know".
- **What stays the same:** the search, both models and their IDs, today (2025-12-30), the groups, the counting rules and the limits of the first scoring above.
- **Broken:** a form with a missing, extra or wrong field, or with the fields in another order. One broken form makes the whole question broken. "Within 120 seconds" now applies to each note.
- **Prompt:** SHA-256 `2fd82568003e5594cf1994b5f26dd4a42b3c5cfa7a5965ea4b31de4d57585ebe`. **Form:** SHA-256 `df932634c558907df12755c69cc548403f107ed41cd171c939e0ac6080b79509`.
- **A form that says "nothing" but answers true** still counts as true, because only the last field decides.
- **Tried only on made-up notes,** 15 questions at a time. The prompt was never changed. The first set reused 5 notes from the first version, so the reviewer asked for a second set with only new notes. `python -m gym_diary.note_answer` runs the second set.

| Made-up questions | First set: old version | First set: new version | Second set: old version | Second set: new version |
|---|---|---|---|---|
| With an answer: as expected | 5/6 | 4/6 | 5/6 | 5/6 |
| No answer: correctly "I don't know" | 7/9 | 8/9 | 8/9 | 9/9 |
| All as expected | 12/15 | 12/15 | 13/15 | 14/15 |
| Usual time for one question | 0.7 s | 5.7 s | 0.6 s | 5.0 s |

- **These made-up questions predict little:** the first version does well on them too, but answered all 5 no-answer tuning questions.
- **Replies can change between runs,** even with the same settings: the old version got 13/15 in 1 of the reviewer's 8 runs on the second set and 14/15 in the other 7. So the two versions are about level there, and one tuning score can shift by a question.
- **The old version's numbers and the first set** come from one-time comparisons. The old code and the 5 reused notes are in commit `cc325ee`.
- **Rule: score once, no adjustments.** If it misses the limits again, stop and tell the user.
- **This isn't a clean test.** The new version was designed after seeing how the first one failed on these same 15 questions. The rule in the prompt about another person, thing, exercise or time was written knowing those failures.
- **The held-back questions are untouched.**

## 2026-12-31: one note at a time, tuning result: limits missed
Scored once with the settings above, on the FAKE diary. The code was committed first (`95c447d`). The old version is the one that saw all 5 notes at once.

| 15 tuning questions | Old | New | At most |
|---|---|---|---|
| A: wrong (answered a question that has no answer) | 5 of 5 | **2 of 5, missed** | 1 |
| B: "I don't know" | 0 of 9 | 1 of 9 | 2 |
| B: wrong | 0 of 9 | 0 of 9 | 1 |
| Broken, all questions | 0 of 15 | 0 of 15 | 0 |
| B: named a right note | 9 of 9 | 8 of 9 | no limit |
| B: right dates named | 10 of 10 | 9 of 10 | no limit |
| B: right answers with an extra wrong date | 0 | 2 | no limit |
| n36, whose right note was not among the 5 | wrong | wrong | no limit |
| Seconds for one question: usual, slowest | not timed | 6.4, 8.2 | no limit |

- **Answered without an answer in the diary:** n51 and n54. **Wrongly "I don't know":** n37. **Extra wrong date:** n28 and n29.
- **Both versions got the same 5 notes** for every question.
- **How sure this is:** the groups are small, replies can change between runs, and the new version was designed after seeing the old one fail on these questions.
- **Checked by the evaluator afterwards,** from the saved files only. All the numbers above match. It also counted fully clean answers: every right date among the 5 and no wrong one, or "I don't know" when none of the 5 is right. That is 9 of 15 for both versions. n15, n44 and n49 became clean, and n28, n29 and n37 stopped being clean. Wrong dates named in total: 8 before, 6 now.
- **The improvement could be luck:** if both versions were equally good, 3 better and 0 worse on the no-answer questions would still look this one-sided about 1 time in 4 (exact paired test, p = 0.25).
- **Where:** `evals/results/2026-12-31T15-16-13_note-answers.json`. The old result is `2026-12-31T14-22-31_note-answers.json`.

**The user's decisions:**
- **Keep the one-note-at-a-time version for now,** because it is better at saying "I don't know", but not shown to be better overall. It has **not passed**. (The reason first said "clearly better". The user agreed to correct it after the evaluator's check.)
- **No more changes based on these 15 questions.** If it is improved later, new questions are written first.
- **The answer screen,** when it is built, must always show the original note and its date under the answer.

## 2026-12-31: number questions use tool calling
- **The user's decision:** the local AI picks one of the 5 number functions, or none, and copies the lift and time words exactly from the question. Code checks the words, finds the lift and works out the dates. SQL finds the number. The AI never calculates or writes numbers.
- **If the lift or time is unclear,** it gives no number and says why. If no function fits, it searches the notes, as now.
- **The safety net** is a line above every answer: "I understood: ...". There are no lists of forbidden words.
- **Mistakes are possible,** so we measure right, wrong and refused.
- **Not approved:** a plan with fixed wordings and no AI, which the reviewer had recommended.
- **Tool calling is supported:** Ollama 0.40.3 lists it for `qwen3-vl:8b`, and 7 of 8 replies to throwaway questions were as expected. One was empty after 86 seconds. So the JSON form isn't needed.
- **The plan:** `docs/number_questions_plan.md`.

## 2027-01-02: number questions plan approved
- **Approved by the user,** including the times in part 3 of the plan.
- **Limits, fixed before anything is scored:** at most 2 wrong and 6 refused of 30 new questions.
- **One change, for step B:** `find_lift` also learns "squatted", "squatting", "benched", "benching", "deadlifted" and "deadlifting", as nicknames.

## 2027-01-02: step B, the AI picks a number function
- **"No function fits" is its own choice,** `no_function_fits`, next to the 5 number functions. So an empty reply, which gives no number, is never taken for it.
- **The AI must always fill in the time,** as an empty text if there is none. A reply that leaves it out is unusable, because "no time" means the whole diary.
- **Thinking stays on.** "Off" only means what Ollama is told: this model still thinks. Skipping it with an empty thinking block was much faster in a one-off trial (no saved script), but the choice came back as plain text, not as a tool call.
- **Tried on made-up questions, not a score.** The instructions were changed once, after the first try: "benched" was copied as "bench", and "the last time" was taken for a period. Then 5 new questions were added.

| Made-up questions | Thinking on | Thinking off |
|---|---|---|
| First try: as expected | 8 of 10 | 8 of 10 |
| After the change: the same 10 | 10 of 10 | 10 of 10 |
| After the change: the 5 new ones | 5 of 5 | 4 of 5 |
| After the change: usual and slowest time for one question | 7.9 s, 32.8 s | 8.5 s, 35.1 s |

- **The times are from one run and vary.** When the reviewer ran it again, the choices matched as often, but with thinking off the usual time was 10.7 s and one question hit the 120-second limit. A slow computer can therefore cause a refusal.
- **Every miss was a refusal,** never a choice with the wrong function, lift or dates. One or two misses in so few questions could be luck.
- **Run it again:** `python -m gym_diary.number_choice`. The first try used the older instructions, which were not committed.
- **The nicknames also work when typing a session:** a note that says "benched" no longer asks which lift it is.

## 2027-01-02: how the number function choices are scored, fixed before scoring
- **Questions:** 30 new ones in `evals/fake_diary_made_up_by_ai/function_questions.jsonl`, 20 number questions and 10 that no function fits. The user asked the reviewer to judge them. It asked for new wording in 5 (t06, t08, t09, t13 and t16), because they had two readings or were too close to the try-out questions. No right answer changed.
- **Right:** exactly the right function, lift and dates, or "no function fits" when none does.
- **Wrong:** any other choice of a function. If the AI copies only "September" from "before September", that is wrong, not refused.
- **Refused:** the lift or time is unclear, the reply is unusable or too slow, or a number question is sent to the notes.
- **Limits:** at most 2 wrong and 6 refused of all 30.
- **Three likely refusals are kept** (t04, t16, t17), because people ask this way. The code won't be changed to fit them.
- **If Ollama stops working during the run,** nothing is scored or saved. The message says at which question. A stopped run is not a score: fix the cause and run all 30 again, without changing the instructions, questions or code. If the same question stops it twice with an Ollama error while Ollama is working, stop and ask the user.
- **Settings:** `qwen3-vl:8b`, ID `9cf69da2b16d`, thinking on. Instructions: SHA-256 `007d3c280bf9f1c1e95a359d5439b6984df39834e77c0ddf117ff7fcb981de45`. Tools: SHA-256 `5f21c6844ea0c4e2ed7da63504f1037d75a547cd2338c43d271d5833b63088f5`. Both are from commit `e738d67`.
- **Rule: score once,** only after the user says so, with `python -m gym_diary.choice_scoring`.
- **What the score won't show:** lifts the app doesn't know, such as "front squat", and "last month" in a number question. Claude wrote both the instructions and the questions, so real questions may be harder.

## 2027-01-02: number function choices, result: within the limits, but only just
Scored once with the rules above, on practice questions about the FAKE diary. The code and questions were committed first (`094e418`).

| | Result | At most |
|---|---|---|
| Right | 24 of 30 | |
| Wrong | 0 of 30 | 2 |
| Refused | 6 of 30 | 6 |
| Number questions right | 15 of 20 | |
| "No function fits" right | 9 of 10 | |
| Seconds for one question: usual, slowest | 7.05, 35.0 | |

- **Refused, expected beforehand:** t04 ("before September"), t16 ("from July to September") and t17 ("last two weeks"). The code doesn't know these times.
- **Refused, not expected:** t09 and t25, because the AI's reply, including its thinking, got too long and was cut off. And t10, because the AI's lift words weren't in the question. It probably copied "deadlift" from "deadlifting", but its words weren't saved.
- **How sure this is:** one more refusal would have missed the limit, and another run could differ. If these were a random sample of real questions, the exact 95% ranges would be 0% to 12% wrong and 8% to 39% refused. Claude wrote both the instructions and the questions, so real questions may be harder.
- **Checked by the evaluator** from the saved files only, without asking the AI again. All counts match.
- **No changes based on these 30 questions** may be scored on them again. New questions are needed for that.
- **Where:** `evals/results/2027-01-02T19-34-42_function-choices.json`.

## 2027-01-02: step D, `ask` answers number questions
- **The user approved this** after seeing the score.
- **`ask` first lets the AI pick.** A number function is answered from the saved sets with SQL. If none fits, it searches the notes, as before. An unclear lift or time, or a broken reply, gives no number and doesn't search the notes.
- **"I understood"** is above every answer, with the function, lift and dates. For the notes it says so too.
- **The days used** are in every number answer, and it says when nothing was found.
- **Tried on a few made-up questions** with the FAKE demo diary, not a score. The numbers matched a separate SQL check. "What's the heaviest I've ever deadlifted?" was refused, because the AI didn't copy "deadlifted" exactly. See the next section.

## 2027-01-02: another form of a lift in the question is accepted
- **The user's decision:** the AI's lift words are fine if they mean a lift that the question also names, in any form `find_lift` knows. So "deadlift" is accepted for "deadlifted". If the question doesn't name that lift, it's still refused.
- **Why:** "deadlifted" was refused in a try-out of `ask`. In the score, t10 got the same message, probably for the same reason, but the AI's words weren't saved.
- **The longest name in the question counts.** "Romanian deadlift" and "romanian deadlifted" don't name the deadlift, and "incline benched" doesn't name the bench. This is stricter than before, when "deadlift" copied from "romanian deadlift" was accepted.
- **Still possible:** the diary doesn't know "front squat", so if the AI copies only "squat" from it, that is accepted. "I understood" above the answer is the safety net.
- **The 30 questions were not scored again.** The score of 24 right, 0 wrong and 6 refused belongs to the code before this change (`094e418`). A new score needs new questions. The AI's instructions are unchanged.
- **Tried with the real AI** on 6 throwaway questions about the FAKE demo diary, not a score: "deadlifted", "deadlifting" and "romanian deadlifted" gave the right numbers, and "front squat" was refused. "What's my best squatted weight?" and "When was the last time I benched?" got no answer, because the AI's reply was too long and was cut off, as with t09 and t25. Not fixed.
- **Found by the reviewer, not fixed:** "romanian deadlifting" is refused if the AI copies it exactly, because `find_lift` doesn't know that form. It only works if the AI writes "romanian deadlift".
