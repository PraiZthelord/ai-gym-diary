# DECISIONS.md (reviewer)

This records why the reviewer works the way it does, and why it rejects the alternatives. It only covers what the reviewer's instructions say.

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
- This file describes the review approach. It is not a record of any specific review.
