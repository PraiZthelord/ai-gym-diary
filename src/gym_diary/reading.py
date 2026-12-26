"""Read a typed training note with the local model."""

from gym_diary.db import LIFTS
from gym_diary.entry import FORM_SCHEMA
from gym_diary.llm import DEFAULT_MODEL, ask_json

PROMPT_LABEL = "v1"
INSTRUCTIONS = f"""\
Fill in the form from a strength training note.
Copy only what the note says. Use null for anything it doesn't say.

Tracked lifts: {", ".join(LIFTS)}

sets: one row for each group of equal sets, in the order they were done.
- name: the name of the lift, exactly as the note writes it
- lift: the tracked lift this is, or null if it's unclear
- weight: the number in the note
- unit: kg, only if the note says so
- reps: how many reps in each set
- set_count: how many equal sets
- rpe: only if the note gives an RPE

other_exercises: the names of exercises that are not one of the tracked lifts, exactly as
the note writes them. They get no row in sets.
"""


def fill_in_form(text: str, model: str = DEFAULT_MODEL) -> dict:
    """Let the model fill in the form. Pass the result to read_form, which checks it."""
    return ask_json(INSTRUCTIONS, text, FORM_SCHEMA, model)
