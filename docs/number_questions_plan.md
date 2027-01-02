# Plan for number questions (step 3.6)

`ask` only reads your notes today. This step lets it also answer questions like "What was my best squat last month?" from your saved sets. The user approved this plan on 2 January 2027, including the times in part 3.

## 1. How it works

| Step | Who | Example, asked on 30 December 2025 |
|---|---|---|
| 1. Pick one function, or none, and copy the lift and time words | AI (`qwen3-vl:8b`, tool calling) | `best_set`, "squat", "last month" |
| 2. Check that the copied words are in the question | Code | They are |
| 3. Find the lift with `find_lift`, and the dates with part 3 | Code | `squat`, 1 to 30 November 2025 |
| 4. Find the number | SQL | The heaviest squat set between those days |

The AI never calculates or writes a number. The functions are `best_set`, `last_session`, `lift_history`, `count_lift_days` and `count_training_days`, which needs no lift.

## 2. What you would see

"I understood" is always above the answer. **It is the safety net:** if the AI copies only "squat" from "front squat", you see "squat" there. The numbers here are made up.

```
I understood: best set, squat, 1 to 30 November 2025
Heaviest set: 120 kg x 3 on 2025-11-25
```

| What happens | What it does |
|---|---|
| The lift or time is unclear, or the copied words aren't in the question | No number, and it says why: I don't know the lift "front squat". |
| No sets are found | It says so, with the lift and dates |
| No function fits | It searches the notes, as now |
| The AI's reply is empty or unusable, or picks two functions | No number, and it says so. It doesn't count as "no function fits". |

Every answer shows the dates it used. Training days are days with at least one saved set, and the answer says that days with only a note aren't counted.

## 3. The times it knows

| Time words | Means |
|---|---|
| none | everything up to today |
| today, yesterday | that day |
| this week, month or year | from its first day up to today. Weeks start on Monday. |
| last week, month or year | the whole one before this one |
| in the last 30 days, in the last 2 weeks (any number from 1, up to 3650 days) | that many days, including today |
| in August, in August 2024, in 2024 | that month or year, never past today. Without a year, the latest August that has started. |
| since August, since August 2024 | from the first day of that month up to today |

Anything else is unclear, including a month that hasn't started. The "in" or "the" at the start may be missing.

## 4. Steps

Each ends with the reviewer, 3 questions and your OK. Tests come first.

- **A. Times:** code that turns the time words into dates. No AI.
- **B. Tool calling:** the AI's instructions and the code checks. Tested with made-up replies, then tried on a few throwaway questions. `find_lift` also learns "squatted", "squatting", "benched", "benching", "deadlifted" and "deadlifting", as nicknames.
- **C. Measure:** new practice questions on the fake diary, approved by you. The instructions are committed first. Score once, then the evaluator.
- **D. Connect it to `ask`,** if you're happy with the score.

## 5. How we measure it

30 new questions: 20 number questions (4 for each function) and 10 that no function fits.

| Result | Meaning |
|---|---|
| **Right** | The right function, lift and dates. Or, if no function fits, it goes to the notes. |
| **Wrong** | It gives an answer from the wrong function, lift or dates, or from any function when none fits |
| **Refused** | It gives no number for a number question, or stops on a question for the notes |

The 15 held-back questions stay untouched.

## 6. What I checked, and what to expect

- **Tool calling works.** Ollama lists it for `qwen3-vl:8b`. I tried 4 throwaway questions, each with thinking on and off. 7 of 8 replies were as expected. One, with thinking off, was empty after 86 seconds. This is too few to say how good it is.
- **It is slow:** the other replies took 7 to 18 seconds. Step B compares thinking on and off.
- **Some fair questions will be refused,** because the code only knows exact names and the times in part 3.

## 7. The user's decisions, 2 January 2027

- **Limits, fixed before scoring:** at most 2 wrong and 6 refused of 30.
- **The times in part 3** are approved.
