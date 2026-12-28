## Review loop
- After each step, call the reviewer subagent. Give it the full step
  requirements and the list of changed files.
- On FAIL, fix the real problems and call it again. Maximum 2 fix rounds.
- Then stop and show me: what changed, the reviewer's final verdict word
  for word, anything unresolved, and 3 questions I should be able to answer.
- Ask me the 3 questions without giving the answers. Don't start the next
  step until I've answered them.
- Never commit, change requirements or start the next step without my OK.

## Agents
- Every step: call reviewer.
- Changes to prompts, models, retrieval or predictions: call evaluator
  after reviewer passes.
- Tutor: only when I ask.
- Run agents one at a time. Only the main session edits files.
- Show me each agent's verdict word for word.

## Project plan
Goal: a private training diary that I can talk to, with honest
time-to-goal estimates for squat, bench and deadlift.

Lifts: at least 3 per body part, listed only in src/gym_diary/db.py.
- Never count one lift as another: Romanian deadlift is not deadlift,
  and leg press, incline bench and close-grip bench are not bench.
- Other exercises: save no lift, keep them in the note, and tell me when
  I confirm the entry.

Rules: free local models only (Ollama, RTX 3060 12 GB). Real user data
stays on my computer and out of git and logs. The public demo uses a
clearly labelled fake diary. No diet, injury or weight-loss advice.
SQL and code calculate the numbers, not the language model.

Parts, in order:
1. SQLite diary with sample lifts and notes
2. Type a session normally -> clean entry, which I confirm before saving
3. Ask my diary: SQL for numbers, search for notes, cites the entries
   used, says "I don't know" when the answer isn't there
4. Time to goal, for squat, bench and deadlift only: a range, not one
   date, learned from OpenPowerlifting
   (remove names), tested on hidden lifters, with an accuracy page
5. FastAPI, Docker, demo and README
Later: explain why an estimate changed; suggest a better goal.

Split each part into steps I can review in about 30 minutes.
