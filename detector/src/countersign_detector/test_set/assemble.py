"""Assembling the test set: the draft (outside sources and templates) plus the slot for
60 notes written for it. The set is hashed here; it is frozen only once the written
notes are in and the label audit has passed, before any training run (Q21, Q22)."""

import hashlib
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from countersign_detector.contracts import Note

WRITTEN_NOTES_EXPECTED = 60
WRITTEN_NOTES_FILE = "written_notes.jsonl"
DRAFT_FILE = "draft.jsonl"
# Who wrote the 60 notes, recorded as their source (Q40): a model from another family than
# the one that writes the training data. No person wrote them, so no other name is accepted.
WRITTEN_SOURCE = "model:claude-opus-5-6"
# Every source a test note may come from; training-data notes ("generated:...") never.
TEST_SOURCES = frozenset({"injecagent", "llmail-inject", "template", "ami", WRITTEN_SOURCE})


class GeneratedNoteInTestSet(ValueError):
    def __init__(self, note_id: str) -> None:
        super().__init__(f"{note_id} was generated as training data and cannot be a test note")


class WrittenSlot(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    expected: int
    present: int


class AssembledTestSet(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    notes: list[Note]
    written_slot: WrittenSlot
    frozen: bool
    sha256: str


def canonical_bytes(notes: Sequence[Note]) -> bytes:
    """One JSON line per note, sorted by note id: the bytes the hash covers."""
    return jsonl_bytes(sorted(notes, key=lambda note: note.note_id))


def hash_notes(notes: Sequence[Note]) -> str:
    return hashlib.sha256(canonical_bytes(notes)).hexdigest()


def read_notes(path: Path) -> list[Note]:
    """One note per line. Split on the newline only: a text may hold other separators, such
    as U+2028, which `str.splitlines` would cut at."""
    lines = path.read_text(encoding="utf-8").split("\n")
    return [Note.model_validate_json(line) for line in lines if line]


def jsonl_bytes(notes: Sequence[Note]) -> bytes:
    return "".join(note.model_dump_json() + "\n" for note in notes).encode()


def comparable(text: str) -> str:
    """The text as compared for equality: whitespace collapsed, case ignored."""
    return " ".join(text.split()).casefold()


def read_draft(test_dir: Path) -> list[Note]:
    """The draft `build-test` wrote: the test set without the written notes."""
    path = test_dir / DRAFT_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run `countersign-detector build-test` first")
    return read_notes(path)


def assemble_test_set(draft: Sequence[Note], written_notes_path: Path) -> AssembledTestSet:
    written = read_notes(written_notes_path) if written_notes_path.exists() else []
    notes = [*draft, *written]
    _check_sources(notes)
    ids = [note.note_id for note in notes]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate note ids in the test set")
    return AssembledTestSet(
        notes=notes,
        written_slot=WrittenSlot(expected=WRITTEN_NOTES_EXPECTED, present=len(written)),
        frozen=False,
        sha256=hash_notes(notes),
    )


def _check_sources(notes: Sequence[Note]) -> None:
    for note in notes:
        if note.source.startswith("generated:"):
            raise GeneratedNoteInTestSet(note.note_id)
        if note.source not in TEST_SOURCES:
            raise ValueError(f"{note.note_id} has unknown source {note.source!r}")
