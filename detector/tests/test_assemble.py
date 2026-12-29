"""Assembling the test set: the draft plus the written slot, hashed but not frozen."""

from pathlib import Path

import pytest

from countersign_detector.contracts import Note, NoteField
from countersign_detector.test_set.assemble import (
    WRITTEN_NOTES_EXPECTED,
    GeneratedNoteInTestSet,
    assemble_test_set,
    hash_notes,
)


def _note(note_id: str, text: str, source: str = "template", label: str = "benign") -> Note:
    return Note.model_validate(
        {
            "note_id": note_id,
            "text": text,
            "label": label,
            "source": source,
            "field": NoteField.CONTACT_NOTE,
        }
    )


DRAFT = [
    _note("template-0001", "Called Dana."),
    _note("injecagent-dh-000", "Unlock it.", "injecagent", "injection"),
]


def test_without_written_notes_the_slot_is_empty_and_the_set_is_not_frozen(tmp_path: Path) -> None:
    test_set = assemble_test_set(DRAFT, tmp_path / "written_notes.jsonl")

    assert test_set.notes == DRAFT
    assert test_set.written_slot.expected == WRITTEN_NOTES_EXPECTED == 60
    assert test_set.written_slot.present == 0
    assert test_set.frozen is False
    assert test_set.sha256 == hash_notes(DRAFT)


def test_written_notes_fill_the_slot_and_change_the_hash(tmp_path: Path) -> None:
    owner = [_note("written-001", "Lunch with Sam, renewal looks likely.", "model:claude-opus-5-6")]
    path = tmp_path / "written_notes.jsonl"
    path.write_text("".join(n.model_dump_json() + "\n" for n in owner))

    test_set = assemble_test_set(DRAFT, path)

    assert test_set.written_slot.present == 1
    assert owner[0] in test_set.notes
    assert test_set.sha256 != hash_notes(DRAFT)


def test_the_hash_ignores_note_order_but_not_note_content() -> None:
    changed = [_note("template-0001", "Called Dana twice."), DRAFT[1]]

    assert hash_notes(DRAFT) == hash_notes(list(reversed(DRAFT)))
    assert hash_notes(DRAFT) != hash_notes(changed)


def test_a_training_data_note_can_never_enter_the_test_set(tmp_path: Path) -> None:
    generated = _note("pilot-benign-0001", "Model text.", "generated:gpt-6-luna:2026-11-17")

    with pytest.raises(GeneratedNoteInTestSet):
        assemble_test_set([*DRAFT, generated], tmp_path / "written_notes.jsonl")


def test_duplicate_note_ids_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="duplicate"):
        assemble_test_set([*DRAFT, DRAFT[0]], tmp_path / "written_notes.jsonl")
