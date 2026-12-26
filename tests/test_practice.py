import json

import pytest

from gym_diary import practice, reading, scoring
from gym_diary.db import LIFTS
from gym_diary.llm import ModelUnavailable


@pytest.fixture
def fake_model(monkeypatch, tmp_path):
    """Answer every note with an empty form, and save results in a temporary folder."""
    empty = {"sets": [], "other_exercises": []}
    monkeypatch.setattr(practice, "fill_in_form", lambda text: empty)
    monkeypatch.setattr(practice, "save_report", lambda r: scoring.save_report(r, tmp_path))
    return tmp_path


def test_practice_notes_load_and_use_tracked_lifts():
    cases, skipped = practice.load_notes()
    assert practice.PRACTICE_PATH.name == "practice.jsonl"
    assert (len(cases), skipped) == (20, 0)
    assert {row["lift"] for case in cases for row in case.expected["sets"]} == set(LIFTS)


def test_missing_units_in_the_practice_notes_stay_missing():
    cases, _ = practice.load_notes()
    units = {case.id: {row["unit"] for row in case.expected["sets"]} for case in cases}
    assert (units["p01"], units["p08"]) == ({"kg"}, {None})


def test_skipped_notes_are_counted_in_the_saved_result(fake_model, monkeypatch, tmp_path):
    notes = [("a", "ran for 9 minutes"), ("b", "bench 100 lb x5"), ("c", "squat 185#x5")]
    lines = [json.dumps({"id": i, "text": text, "sets": []}) for i, text in notes]
    path = tmp_path / "notes" / "practice.jsonl"
    path.parent.mkdir()
    path.write_text("\n\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setattr(practice, "PRACTICE_PATH", path)
    practice.main(["--save"])
    [result] = fake_model.glob("*.json")
    saved = json.loads(result.read_text(encoding="utf-8"))
    assert (saved["total"], saved["skipped"]) == (1, 2)


def test_score_is_saved_only_when_asked(fake_model, capsys):
    practice.main([])
    assert list(fake_model.iterdir()) == []
    practice.main(["--save"])
    [path] = fake_model.iterdir()
    saved = json.loads(path.read_text(encoding="utf-8"))
    # Only the two notes without a tracked lift are right with an empty form.
    assert (saved["exact"], saved["total"], saved["skipped"]) == (2, 20, 0)
    assert saved["prompt_version"].startswith("v1-")
    assert saved["model"] == practice.DEFAULT_MODEL
    assert saved["date"]
    assert "Exact matches:   2/20" in capsys.readouterr().out


def test_nothing_is_saved_if_the_model_is_unavailable(fake_model, monkeypatch):
    def unavailable(text):
        raise ModelUnavailable("Ollama is off")

    monkeypatch.setattr(practice, "fill_in_form", unavailable)
    with pytest.raises(ModelUnavailable):
        practice.main(["--save"])
    assert list(fake_model.iterdir()) == []


def test_the_prompt_lists_every_tracked_lift():
    assert ", ".join(LIFTS) in reading.INSTRUCTIONS


def test_no_other_file_can_be_chosen(fake_model):
    with pytest.raises(SystemExit):
        practice.main(["other.jsonl"])


def test_the_note_is_sent_with_the_prompt_and_form(monkeypatch):
    sent = []
    monkeypatch.setattr(reading, "ask_json", lambda *args: sent.append(args) or {})
    assert reading.fill_in_form("a note", "m:1b") == {}
    assert sent == [(reading.INSTRUCTIONS, "a note", reading.FORM_SCHEMA, "m:1b")]


def test_the_prompt_contains_no_practice_note():
    for case in practice.load_notes()[0]:
        assert case.text.casefold() not in reading.INSTRUCTIONS.casefold()
