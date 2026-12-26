"""Read a typed training note with the local model."""

from gym_diary.db import LIFTS
from gym_diary.entry import FORM_SCHEMA
from gym_diary.llm import DEFAULT_MODEL, ask_json

PROMPT_LABEL = "v3"
INSTRUCTIONS = f"""\
Fill in the form from a strength training note.
Copy only what the note says. Use null for anything it doesn't say.

Tracked lifts: {", ".join(LIFTS)}

sets: one row for each group of equal sets, in the order they were done.
- name: the name of the lift, exactly as the note writes it
- lift: the tracked lift this is, or null if it's unclear
- weight: the number in the note
- reps: how many reps in each set
- set_count: how many equal sets, or 1 if the note gives no number of sets
  "4x6 at 90" is one row: 4 sets of 6 reps.
  "90x5, 95x3" is two rows with set_count 1: 90 for 5 reps, then 95 for 3 reps.
  "90 for 5 and 3" is also two rows with set_count 1.
- rpe: only if the note gives an RPE

other_exercises: the names of exercises that are not one of the tracked lifts, exactly as
the note writes them. They get no row in sets.
"""


def fill_in_form(text: str, model: str = DEFAULT_MODEL) -> dict:
    """Let the model fill in the form. Pass the result to read_form, which checks it."""
    return ask_json(INSTRUCTIONS, text, FORM_SCHEMA, model)
