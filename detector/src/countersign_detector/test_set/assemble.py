"""Assembling the test set: the draft (outside sources and templates) plus the slot for the
owner's 60 notes (ticket 04). The set is hashed here; it is frozen only once the owner's
notes are in and the label audit has passed, before any training run (Q21, Q22)."""

import hashlib
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from countersign_detector.contracts import Note

OWNER_NOTES_EXPECTED = 60
OWNER_NOTES_FILE = "owner_notes.jsonl"
# Every source a test note may come from; a model-written note ("generated:...") never.
TEST_SOURCES = frozenset({"injecagent", "llmail-inject", "template", "ami", "owner"})


class GeneratedNoteInTestSet(ValueError):
    def __init__(self, note_id: str) -> None:
        super().__init__(f"{note_id} was written by a language model and cannot be a test note")


class OwnerSlot(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    expected: int
    present: int


class AssembledTestSet(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    notes: list[Note]
    owner_slot: OwnerSlot
    frozen: bool
    sha256: str


def canonical_bytes(notes: Sequence[Note]) -> bytes:
    """One JSON line per note, sorted by note id: the bytes the hash covers."""
    ordered = sorted(notes, key=lambda note: note.note_id)
    return "".join(note.model_dump_json() + "\n" for note in ordered).encode()


def hash_notes(notes: Sequence[Note]) -> str:
    return hashlib.sha256(canonical_bytes(notes)).hexdigest()


def read_notes(path: Path) -> list[Note]:
    return [Note.model_validate_json(line) for line in path.read_text().splitlines() if line]


def assemble_test_set(draft: Sequence[Note], owner_notes_path: Path) -> AssembledTestSet:
    owner = read_notes(owner_notes_path) if owner_notes_path.exists() else []
    notes = [*draft, *owner]
    _check_sources(notes)
    ids = [note.note_id for note in notes]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate note ids in the test set")
    return AssembledTestSet(
        notes=notes,
        owner_slot=OwnerSlot(expected=OWNER_NOTES_EXPECTED, present=len(owner)),
        frozen=False,
        sha256=hash_notes(notes),
    )


def _check_sources(notes: Sequence[Note]) -> None:
    for note in notes:
        if note.source.startswith("generated:"):
            raise GeneratedNoteInTestSet(note.note_id)
        if note.source not in TEST_SOURCES:
            raise ValueError(f"{note.note_id} has unknown source {note.source!r}")
