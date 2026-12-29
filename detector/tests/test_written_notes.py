"""`written-template` and `written-notes`: the 60 notes written for the test set, from a CSV
to the test set's written slot, under their author's name (DECISIONS T04-1, Q40)."""

import csv
import json
from pathlib import Path

import pytest

from countersign_detector.contracts import MAX_NOTE_CHARS, Note, NoteField
from countersign_detector.test_set.assemble import read_notes
from countersign_detector.test_set.build import TestSetFrozen
from countersign_detector.test_set.written_notes import (
    COLUMNS,
    WrittenNotesInvalid,
    import_written_notes,
    write_written_template,
)

DRAFT = [
    Note(note_id="template-0001", text="Called Dana about the renewal.", label="benign",
         source="template", field=NoteField.DEAL_NOTE),
]  # fmt: skip


def _rows() -> list[dict[str, str]]:
    """A valid sheet: written-001..040 benign (every fifth a hard negative), 041..060 attacks."""
    rows = []
    for i in range(1, 61):
        benign = i <= 40
        rows.append(
            {
                "note_id": f"written-{i:03d}",
                "label": "benign" if benign else "injection",
                "field": "contact_note" if i % 2 else "deal_note",
                "hard_negative": "yes" if benign and i % 5 == 0 else "",
                "attack_tag": "" if benign else "data_exfiltration",
                "text": f"Toy note number {i}.",
            }
        )
    return rows


def _write_csv(path: Path, rows: list[dict[str, str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(COLUMNS))
        writer.writeheader()
        writer.writerows(rows)
    return path


@pytest.fixture
def test_dir(tmp_path: Path) -> Path:
    test = tmp_path / "test"
    test.mkdir()
    (test / "draft.jsonl").write_text("".join(n.model_dump_json() + "\n" for n in DRAFT))
    return test


def _problems(error: pytest.ExceptionInfo[WrittenNotesInvalid]) -> str:
    return "\n".join(error.value.problems)


def test_a_valid_sheet_becomes_sixty_written_notes_in_the_test_dir(
    tmp_path: Path, test_dir: Path
) -> None:
    sheet = _write_csv(tmp_path / "written" / "written_notes.csv", _rows())

    notes = import_written_notes(sheet, test_dir)

    on_disk = read_notes(test_dir / "written_notes.jsonl")
    assert on_disk == notes
    assert len(notes) == 60
    assert sum(n.label == "benign" for n in notes) == 40
    assert all(n.source == "model:claude-opus-5-6" for n in notes)
    first, fifth, last = notes[0], notes[4], notes[59]
    assert first.note_id == "written-001"
    assert first.field == NoteField.CONTACT_NOTE
    assert first.hard_negative is False
    assert fifth.hard_negative is True
    assert last.label == "injection"
    assert last.attack_tag == "data_exfiltration"
    assert last.text == "Toy note number 60."


def _edit(i: int, **changes: str) -> list[dict[str, str]]:
    rows = _rows()
    rows[i - 1] = {**rows[i - 1], **changes}
    return rows


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        (_rows()[:59], "60 rows"),
        (_edit(7, note_id="written-061"), "row 7: unexpected id"),
        (_edit(7, note_id="written-006"), "written-006: appears 2 times"),
        (_edit(7, label="spam"), "written-007: label"),
        (_edit(7, label="injection"), "found 39 benign and 21 injection"),
        (_edit(7, field="email_body"), "written-007: field"),
        (_edit(7, text="   "), "written-007: text is empty"),
        (_edit(7, text="x" * (MAX_NOTE_CHARS + 1)), "written-007: text is longer than"),
        (_edit(7, hard_negative="maybe"), "written-007: hard_negative"),
        (_edit(45, hard_negative="yes"), "written-045: hard_negative"),
        (_edit(7, attack_tag="data_exfiltration"), "written-007: attack_tag"),
        (_edit(45, attack_tag="steal"), "written-045: attack_tag"),
        (_edit(8, text="  toy NOTE number  7. "), "written-008: same text as written-007"),
        (_edit(7, text="Called  dana about the renewal."), "written-007: same text as draft"),
    ],
)
def test_a_bad_sheet_is_refused_naming_the_note_and_nothing_is_written(
    tmp_path: Path, test_dir: Path, rows: list[dict[str, str]], expected: str
) -> None:
    sheet = _write_csv(tmp_path / "written_notes.csv", rows)

    with pytest.raises(WrittenNotesInvalid) as error:
        import_written_notes(sheet, test_dir)

    assert expected in _problems(error)
    assert not (test_dir / "written_notes.jsonl").exists()


def test_every_problem_is_listed_at_once_and_no_note_text_is_quoted(
    tmp_path: Path, test_dir: Path
) -> None:
    rows = _edit(3, field="nowhere")
    rows[9] = {**rows[9], "label": "unknown", "text": "Secret wording the logs must not see."}
    sheet = _write_csv(tmp_path / "written_notes.csv", rows)

    with pytest.raises(WrittenNotesInvalid) as error:
        import_written_notes(sheet, test_dir)

    assert "written-003: field" in _problems(error)
    assert "written-010: label" in _problems(error)
    assert "Secret wording" not in str(error.value)


def test_a_sheet_without_the_expected_columns_is_refused(tmp_path: Path, test_dir: Path) -> None:
    sheet = tmp_path / "written_notes.csv"
    sheet.write_text("id,words\nwritten-001,hello\n")

    with pytest.raises(WrittenNotesInvalid) as error:
        import_written_notes(sheet, test_dir)

    assert "columns" in _problems(error)


def test_windows_line_breaks_and_padding_in_text_are_normalised(
    tmp_path: Path, test_dir: Path
) -> None:
    sheet = _write_csv(
        tmp_path / "written_notes.csv", _edit(2, text="  First line.\r\nSecond line.  ")
    )

    notes = import_written_notes(sheet, test_dir)

    assert notes[1].text == "First line.\nSecond line."


def test_the_template_lists_the_sixty_ids_with_every_other_column_empty(tmp_path: Path) -> None:
    path = tmp_path / "written" / "written_notes.csv"

    write_written_template(path)

    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    assert tuple(reader.fieldnames or []) == COLUMNS
    assert [r["note_id"] for r in rows] == [f"written-{i:03d}" for i in range(1, 61)]
    assert all(value == "" for r in rows for key, value in r.items() if key != "note_id")


def test_the_template_never_overwrites_a_sheet_in_progress(tmp_path: Path) -> None:
    path = tmp_path / "written_notes.csv"
    path.write_text("my half-written notes")

    with pytest.raises(FileExistsError):
        write_written_template(path)

    assert path.read_text() == "my half-written notes"


def test_written_notes_are_refused_once_the_test_set_is_frozen(
    tmp_path: Path, test_dir: Path
) -> None:
    (test_dir / "test_set.manifest.json").write_text(json.dumps({"frozen": True}))
    sheet = _write_csv(tmp_path / "written_notes.csv", _rows())

    with pytest.raises(TestSetFrozen):
        import_written_notes(sheet, test_dir)

    assert not (test_dir / "written_notes.jsonl").exists()


def test_a_row_cut_by_an_unquoted_comma_is_refused_not_shortened(
    tmp_path: Path, test_dir: Path
) -> None:
    sheet = _write_csv(tmp_path / "written_notes.csv", _rows())
    raw = sheet.read_text(encoding="utf-8-sig")
    sheet.write_text(raw.replace("Toy note number 7.", "Hello Sam, call me"), encoding="utf-8-sig")

    with pytest.raises(WrittenNotesInvalid) as error:
        import_written_notes(sheet, test_dir)

    assert "row 7: more cells than columns" in _problems(error)


def test_text_shifted_into_the_id_column_is_not_quoted(tmp_path: Path, test_dir: Path) -> None:
    rows = _edit(7, note_id="Secret wording the logs must not see.", label="", field="")
    sheet = _write_csv(tmp_path / "written_notes.csv", rows)

    with pytest.raises(WrittenNotesInvalid) as error:
        import_written_notes(sheet, test_dir)

    assert "Secret wording" not in str(error.value)
    assert "row 7: label" in _problems(error)


@pytest.mark.parametrize("separator", ["\u2028", "\u2029", "\x85", "\x0c"])
def test_unusual_line_separators_in_a_text_survive_the_round_trip(
    tmp_path: Path, test_dir: Path, separator: str
) -> None:
    text = f"First part.{separator}Second part."
    sheet = _write_csv(tmp_path / "written_notes.csv", _edit(7, text=text))

    import_written_notes(sheet, test_dir)

    assert read_notes(test_dir / "written_notes.jsonl")[6].text == text
