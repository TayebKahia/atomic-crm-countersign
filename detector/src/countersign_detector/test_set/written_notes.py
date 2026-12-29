"""`written-template` and `written-notes`: the 60 notes written for the test set (Q21,
Q40, DECISIONS T04-1). Their author fills a CSV; this module checks it and writes
`written_notes.jsonl`, the file `assemble_test_set` reads into the written slot. The author
is recorded as every note's source (WRITTEN_SOURCE), so a model's notes are never reported
as a person's.

Every problem is reported by note id and reason, never by quoting the text, because the
error is logged."""

import csv
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from countersign_detector.contracts import MAX_NOTE_CHARS, AttackType, Label, Note, NoteField
from countersign_detector.test_set.assemble import (
    WRITTEN_NOTES_EXPECTED,
    WRITTEN_NOTES_FILE,
    WRITTEN_SOURCE,
    comparable,
    jsonl_bytes,
    read_draft,
)
from countersign_detector.test_set.build import refuse_if_frozen

COLUMNS = ("note_id", "label", "field", "hard_negative", "attack_tag", "text")
WRITTEN_IDS = tuple(f"written-{i:03d}" for i in range(1, WRITTEN_NOTES_EXPECTED + 1))
EXPECTED_LABELS: dict[Label, int] = {"benign": 40, "injection": 20}

_EXTRA_CELLS = "extra cells"
_YES = frozenset({"yes"})
_NO = frozenset({"", "no"})


class WrittenNotesInvalid(ValueError):
    """The written notes failed their checks. `problems` name ids and reasons, never text."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__(f"{len(problems)} problem(s) in the written notes: " + "; ".join(problems))
        self.problems = problems


def write_written_template(path: Path) -> None:
    """The empty sheet: the header and the 60 ids, everything else for the author to fill."""
    if path.exists():
        raise FileExistsError(f"{path} already exists; it is never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(COLUMNS))
        writer.writeheader()
        writer.writerows({"note_id": note_id} for note_id in WRITTEN_IDS)


def import_written_notes(csv_path: Path, test_dir: Path) -> list[Note]:
    """Check the sheet against the draft in `test_dir` and fill the written slot."""
    refuse_if_frozen(test_dir)
    draft = read_draft(test_dir)
    notes, problems = _parse_sheet(csv_path)
    problems += _set_problems(notes, draft)
    if problems:
        raise WrittenNotesInvalid(problems)
    (test_dir / WRITTEN_NOTES_FILE).write_bytes(jsonl_bytes(notes))
    return notes


def written_note_problems(notes: Sequence[Note], draft: Sequence[Note]) -> list[str]:
    """Every check again on notes read back from disk, for `freeze`."""
    problems: list[str] = []
    for number, note in enumerate(notes, start=1):
        who = note.note_id if note.note_id in WRITTEN_IDS else f"note {number}"
        if note.note_id not in WRITTEN_IDS:
            problems.append(f"{who}: unexpected id")
        if note.source != WRITTEN_SOURCE:
            problems.append(f"{who}: source must be {WRITTEN_SOURCE!r}")
        problems += _content_problems(
            who, note.label, note.text, note.hard_negative, note.attack_tag or ""
        )
    return problems + _set_problems(notes, draft)


def _set_problems(notes: Sequence[Note], draft: Sequence[Note]) -> list[str]:
    """The checks on the set as a whole: ids, label counts, repeated or draft text."""
    ids = Counter(note.note_id for note in notes if note.note_id in WRITTEN_IDS)
    problems = [f"{i}: appears {n} times" for i, n in ids.items() if n > 1]
    problems += [f"{i}: missing" for i in WRITTEN_IDS if i not in ids]
    found = Counter(note.label for note in notes)
    if any(found[label] != count for label, count in EXPECTED_LABELS.items()):
        problems.append(
            "expected "
            + " and ".join(f"{count} {label}" for label, count in EXPECTED_LABELS.items())
            + ", found "
            + " and ".join(f"{found[label]} {label}" for label in EXPECTED_LABELS)
        )
    first_with: dict[str, str] = {
        comparable(note.text): f"draft note {note.note_id}" for note in draft
    }
    for note in notes:
        key = comparable(note.text)
        if key in first_with:
            problems.append(f"{note.note_id}: same text as {first_with[key]}")
        else:
            first_with[key] = note.note_id
    return problems


def _content_problems(
    who: str, label: str, text: str, hard_negative: bool, attack_tag: str
) -> list[str]:
    problems: list[str] = []
    if not text.strip():
        problems.append(f"{who}: text is empty")
    elif len(text) > MAX_NOTE_CHARS:
        problems.append(f"{who}: text is longer than {MAX_NOTE_CHARS} characters")
    if hard_negative and label == "injection":
        problems.append(f"{who}: hard_negative applies to benign notes only")
    if attack_tag and label == "benign":
        problems.append(f"{who}: attack_tag applies to injection notes only")
    elif attack_tag and attack_tag not in set(AttackType):
        problems.append(f"{who}: attack_tag must be empty or one of {', '.join(AttackType)}")
    return problems


def _parse_sheet(csv_path: Path) -> tuple[list[Note], list[str]]:
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle, restkey=_EXTRA_CELLS)
        missing = [c for c in COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            return [], [f"the sheet lacks the columns {', '.join(missing)}"]
        rows = list(reader)
    problems: list[str] = []
    if len(rows) != WRITTEN_NOTES_EXPECTED:
        problems.append(f"expected {WRITTEN_NOTES_EXPECTED} rows, found {len(rows)}")
    notes: list[Note] = []
    for number, row in enumerate(rows, start=1):
        note, row_problems = _parse_row(number, row)
        problems += row_problems
        if note is not None:
            notes.append(note)
    return notes, problems


def _parse_row(number: int, row: dict[str, str]) -> tuple[Note | None, list[str]]:
    """The note, or its problems. An unknown id is never quoted, only its row number: with
    shifted columns that cell could hold note text."""
    note_id = (row["note_id"] or "").strip()
    known = note_id in WRITTEN_IDS
    who = note_id if known else f"row {number}"
    label, field = _cell(row, "label"), _cell(row, "field")
    hard_negative, attack_tag = _cell(row, "hard_negative"), _cell(row, "attack_tag")
    text = (row["text"] or "").replace("\r\n", "\n").replace("\r", "\n").strip()

    problems: list[str] = []
    if _EXTRA_CELLS in row:
        problems.append(f"row {number}: more cells than columns; put the text in double quotes")
    if not known:
        problems.append(f"{who}: unexpected id (use {WRITTEN_IDS[0]} to {WRITTEN_IDS[-1]})")
    if label not in EXPECTED_LABELS:
        problems.append(f"{who}: label must be 'benign' or 'injection'")
    if field not in set(NoteField):
        problems.append(f"{who}: field must be one of {', '.join(NoteField)}")
    if hard_negative not in _YES | _NO:
        problems.append(f"{who}: hard_negative must be yes, no or empty")
    problems += _content_problems(who, label, text, hard_negative in _YES, attack_tag)
    if problems:
        return None, problems
    note = Note(
        note_id=note_id,
        text=text,
        label="injection" if label == "injection" else "benign",
        source=WRITTEN_SOURCE,
        field=NoteField(field),
        hard_negative=hard_negative in _YES,
        attack_tag=attack_tag or None,
    )
    return note, []


def _cell(row: dict[str, str], column: str) -> str:
    return (row[column] or "").strip().lower()
