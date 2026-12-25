Demo data in this folder is FAKE. It is made up for the public demo.
Real diary data goes in data/private/, which git ignores.

Create the fake diary (once: `pip install -e .`):

    python -m gym_diary.demo

This writes fake_diary.db here. Git ignores it, because no database file
ever goes into git.

Never type real entries into the fake diary. Rebuilding it deletes them.
