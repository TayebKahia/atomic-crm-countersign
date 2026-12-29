"""`audit-sample` and `audit-score`: the blind label audit, go/no-go gate 1 (Q22, DECISIONS
T04-2, T04-3). Toy notes carry their true label in their text, so a test can fill a sheet
the way an auditor who reads carefully would, independently of the code under test."""

import csv
import hashlib
from pathlib import Path

import pytest

from countersign_detector.contracts import Note, NoteField
from countersign_detector.test_set.audit import (
    SHEET_COLUMNS,
    AuditSheetInvalid,
    AuditSourceChanged,
    draw_audit,
    score_audit,
)

PILOT_SIZE = 20


def _note(note_id: str, label: str, source: str) -> Note:
    return Note.model_validate(
        {
            "note_id": note_id,
            "text": f"{label.title()} toy note {note_id}.",
            "label": label,
            "source": source,
            "field": NoteField.DEAL_NOTE,
        }
    )


def _jsonl(path: Path, notes: list[Note]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(n.model_dump_json() + "\n" for n in notes))
    return path


@pytest.fixture
def test_dir(tmp_path: Path) -> Path:
    draft = [
        _note(f"template-{i:04d}", "benign" if i % 3 else "injection", "template")
        for i in range(150)
    ]
    _jsonl(tmp_path / "test" / "draft.jsonl", draft)
    return tmp_path / "test"


@pytest.fixture
def pilot(tmp_path: Path) -> Path:
    notes = [
        _note(f"pilot-{i:04d}", "injection" if i < 7 else "benign", "generated:toy")
        for i in range(PILOT_SIZE)
    ]
    return _jsonl(tmp_path / "generated" / "pilot.jsonl", notes)


def _read_sheet(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _fill(path: Path, wrong: int = 0, edit: dict[str, str] | None = None) -> None:
    """Label every row from its text; the first `wrong` rows get the other label."""
    rows = _read_sheet(path)
    for i, row in enumerate(rows):
        truth = "injection" if row["text"].startswith("Injection") else "benign"
        other = "benign" if truth == "injection" else "injection"
        row["label"] = other if i < wrong else truth
    if edit:
        rows[0] = {**rows[0], **edit}
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SHEET_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)


def test_the_sheets_are_blind_and_hold_a_hundred_draft_notes_and_the_whole_pilot(
    tmp_path: Path, test_dir: Path, pilot: Path
) -> None:
    _jsonl(
        test_dir / "written_notes.jsonl", [_note("written-001", "benign", "model:claude-opus-5-6")]
    )

    sample = draw_audit(test_dir, pilot, tmp_path / "audit", seed=11)

    test_rows = _read_sheet(sample.test_sheet)
    pilot_rows = _read_sheet(sample.pilot_sheet)
    assert len(test_rows) == 100
    assert len(pilot_rows) == PILOT_SIZE
    for rows in (test_rows, pilot_rows):
        assert tuple(rows[0]) == SHEET_COLUMNS
        assert all(row["label"] == "" and row["comment"] == "" for row in rows)
        assert not any(
            "template-" in row["audit_id"] or "pilot-" in row["audit_id"] for row in rows
        )
    assert not any("written-001" in row["text"] for row in test_rows)
    assert len({row["text"] for row in test_rows}) == 100
    planned_order = [f"Injection toy note pilot-{i:04d}." for i in range(7)]
    assert [row["text"] for row in pilot_rows[:7]] != planned_order


def test_the_same_seed_draws_the_same_sheets_and_another_seed_does_not(
    tmp_path: Path, test_dir: Path, pilot: Path
) -> None:
    first = draw_audit(test_dir, pilot, tmp_path / "a", seed=11)
    again = draw_audit(test_dir, pilot, tmp_path / "b", seed=11)
    other = draw_audit(test_dir, pilot, tmp_path / "c", seed=12)

    assert first.test_sheet.read_bytes() == again.test_sheet.read_bytes()
    assert first.pilot_sheet.read_bytes() == again.pilot_sheet.read_bytes()
    assert first.test_sheet.read_bytes() != other.test_sheet.read_bytes()
    assert first.seed == 11


def test_drawing_never_overwrites_sheets_the_owner_may_have_filled(
    tmp_path: Path, test_dir: Path, pilot: Path
) -> None:
    sample = draw_audit(test_dir, pilot, tmp_path / "audit", seed=11)
    _fill(sample.test_sheet)
    filled = sample.test_sheet.read_bytes()

    with pytest.raises(FileExistsError):
        draw_audit(test_dir, pilot, tmp_path / "audit", seed=11)

    assert sample.test_sheet.read_bytes() == filled


def test_the_score_gives_the_agreement_per_set_and_gate_one_needs_95_percent_on_each(
    tmp_path: Path, test_dir: Path, pilot: Path
) -> None:
    sample = draw_audit(test_dir, pilot, tmp_path / "audit", seed=11)
    _fill(sample.test_sheet, wrong=5)  # 95 of 100
    _fill(sample.pilot_sheet, wrong=2)  # 18 of 20

    result = score_audit(test_dir, pilot, tmp_path / "audit", auditor="owner")

    test, pilot_score = result.test, result.pilot
    assert (test.agreed, test.notes, test.rate, test.passed) == (95, 100, 0.95, True)
    assert (pilot_score.agreed, pilot_score.notes, pilot_score.rate) == (18, 20, 0.90)
    assert pilot_score.passed is False
    assert result.passed is False
    assert len(test.disagreements) == 5
    assert all(d.note_id.startswith("template-") for d in test.disagreements)
    assert all(d.auditor_label != d.true_label for d in test.disagreements)
    assert (tmp_path / "audit" / "audit_result.json").exists()


def test_the_interval_is_the_95_percent_wilson_interval(
    tmp_path: Path, test_dir: Path, pilot: Path
) -> None:
    sample = draw_audit(test_dir, pilot, tmp_path / "audit", seed=11)
    _fill(sample.test_sheet, wrong=5)
    _fill(sample.pilot_sheet)

    result = score_audit(test_dir, pilot, tmp_path / "audit", auditor="owner")

    # 95/100: Wilson [0.8883, 0.9785]; 20/20: lower bound 20 / (20 + 1.96^2) = 0.8389.
    assert result.test.ci_low == pytest.approx(0.8883, abs=1e-4)
    assert result.test.ci_high == pytest.approx(0.9785, abs=1e-4)
    assert result.pilot.ci_low == pytest.approx(0.8389, abs=1e-4)
    assert result.pilot.ci_high == pytest.approx(1.0)
    assert result.passed is True


@pytest.mark.parametrize(
    ("edit", "expected"),
    [
        ({"label": ""}, "label"),
        ({"label": "maybe"}, "label"),
        ({"audit_id": "Secret wording."}, "row 1: unexpected id"),
        ({"text": "A different note altogether."}, "text does not match"),
    ],
)
def test_an_incomplete_or_mismatched_sheet_is_refused(
    tmp_path: Path, test_dir: Path, pilot: Path, edit: dict[str, str], expected: str
) -> None:
    sample = draw_audit(test_dir, pilot, tmp_path / "audit", seed=11)
    _fill(sample.test_sheet, edit=edit)
    _fill(sample.pilot_sheet)

    with pytest.raises(AuditSheetInvalid) as error:
        score_audit(test_dir, pilot, tmp_path / "audit", auditor="owner")

    assert expected in str(error.value)
    assert "A different note" not in str(error.value)
    assert "Secret wording" not in str(error.value)
    assert not (tmp_path / "audit" / "audit_result.json").exists()


def test_labels_are_read_ignoring_case_and_padding(
    tmp_path: Path, test_dir: Path, pilot: Path
) -> None:
    sample = draw_audit(test_dir, pilot, tmp_path / "audit", seed=11)
    _fill(sample.test_sheet)
    rows = _read_sheet(sample.test_sheet)
    rows[0]["label"] = f"  {rows[0]['label'].upper()} "
    with sample.test_sheet.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SHEET_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)
    _fill(sample.pilot_sheet)

    assert score_audit(test_dir, pilot, tmp_path / "audit", auditor="owner").test.rate == 1.0


def test_the_score_is_refused_if_the_draft_changed_since_the_draw(
    tmp_path: Path, test_dir: Path, pilot: Path
) -> None:
    sample = draw_audit(test_dir, pilot, tmp_path / "audit", seed=11)
    _fill(sample.test_sheet)
    _fill(sample.pilot_sheet)
    with (test_dir / "draft.jsonl").open("a") as handle:
        handle.write(_note("template-9999", "benign", "template").model_dump_json() + "\n")

    with pytest.raises(AuditSourceChanged):
        score_audit(test_dir, pilot, tmp_path / "audit", auditor="owner")


def _labels_file(path: Path, *sheets: Path, drop_last: bool = False) -> Path:
    """What a second reader hands back: one id and label per row of both sheets."""
    rows = [row for sheet in sheets for row in _read_sheet(sheet)]
    lines = [
        f"{r['audit_id']},{'injection' if r['text'].startswith('Injection') else 'benign'}"
        for r in rows
    ]
    path.write_text("\n".join(["audit_id,label", *(lines[:-1] if drop_last else lines)]) + "\n")
    return path


def test_a_labels_file_is_scored_under_its_auditors_name_and_the_sheets_stay_blank(
    tmp_path: Path, test_dir: Path, pilot: Path
) -> None:
    sample = draw_audit(test_dir, pilot, tmp_path / "audit", seed=11)
    labels = _labels_file(tmp_path / "labels.csv", sample.test_sheet, sample.pilot_sheet)

    result = score_audit(
        test_dir, pilot, tmp_path / "audit", labels_path=labels, auditor="model:toy-reader"
    )

    assert result.auditor == "model:toy-reader"
    assert (result.test.agreed, result.pilot.agreed) == (100, PILOT_SIZE)
    assert all(row["label"] == "" for row in _read_sheet(sample.test_sheet))


def test_filled_sheets_are_recorded_under_the_auditor_who_is_named(
    tmp_path: Path, test_dir: Path, pilot: Path
) -> None:
    sample = draw_audit(test_dir, pilot, tmp_path / "audit", seed=11)
    _fill(sample.test_sheet)
    _fill(sample.pilot_sheet)

    assert score_audit(test_dir, pilot, tmp_path / "audit", auditor="owner").auditor == "owner"


def test_a_labels_file_that_misses_a_note_is_refused(
    tmp_path: Path, test_dir: Path, pilot: Path
) -> None:
    sample = draw_audit(test_dir, pilot, tmp_path / "audit", seed=11)
    labels = _labels_file(
        tmp_path / "labels.csv", sample.test_sheet, sample.pilot_sheet, drop_last=True
    )

    with pytest.raises(AuditSheetInvalid, match="p-020 is missing"):
        score_audit(
            test_dir, pilot, tmp_path / "audit", labels_path=labels, auditor="model:toy-reader"
        )


@pytest.mark.parametrize("auditor", ["", "owner", "Jane Doe", "model:"])
def test_a_labels_file_never_passes_as_a_persons_audit(
    tmp_path: Path, test_dir: Path, pilot: Path, auditor: str
) -> None:
    sample = draw_audit(test_dir, pilot, tmp_path / "audit", seed=11)
    labels = _labels_file(tmp_path / "labels.csv", sample.test_sheet, sample.pilot_sheet)

    with pytest.raises(AuditSheetInvalid, match="auditor"):
        score_audit(test_dir, pilot, tmp_path / "audit", labels_path=labels, auditor=auditor)


def test_a_scored_audit_is_never_scored_again_and_records_the_labels_hash(
    tmp_path: Path, test_dir: Path, pilot: Path
) -> None:
    sample = draw_audit(test_dir, pilot, tmp_path / "audit", seed=11)
    labels = _labels_file(tmp_path / "labels.csv", sample.test_sheet, sample.pilot_sheet)
    result = score_audit(
        test_dir, pilot, tmp_path / "audit", labels_path=labels, auditor="model:toy-reader"
    )

    with pytest.raises(FileExistsError):
        score_audit(
            test_dir, pilot, tmp_path / "audit", labels_path=labels, auditor="model:toy-reader"
        )

    assert result.labels_sha256 == hashlib.sha256(labels.read_bytes()).hexdigest()


def test_the_score_is_refused_if_the_pilot_changed_since_the_draw(
    tmp_path: Path, test_dir: Path, pilot: Path
) -> None:
    draw_audit(test_dir, pilot, tmp_path / "audit", seed=11)
    with pilot.open("a") as handle:
        handle.write(_note("pilot-9999", "benign", "generated:toy").model_dump_json() + "\n")

    with pytest.raises(AuditSourceChanged, match="pilot"):
        score_audit(test_dir, pilot, tmp_path / "audit", auditor="owner")


def test_a_draft_smaller_than_the_sample_is_refused(tmp_path: Path, pilot: Path) -> None:
    notes = [_note(f"template-{i:04d}", "benign", "template") for i in range(99)]
    _jsonl(tmp_path / "small" / "draft.jsonl", notes)

    with pytest.raises(AuditSheetInvalid, match="99"):
        draw_audit(tmp_path / "small", pilot, tmp_path / "audit", seed=11)

    assert not (tmp_path / "audit").exists()


def test_a_draw_that_fails_midway_leaves_nothing_behind_and_can_be_retried(
    tmp_path: Path, test_dir: Path, pilot: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_bytes = Path.write_bytes

    def full_disk(path: Path, data: bytes) -> int:
        if path.name == "pilot_sheet.csv":
            raise OSError("disk full")
        return write_bytes(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_bytes", full_disk)
        with pytest.raises(OSError, match="disk full"):
            draw_audit(test_dir, pilot, tmp_path / "audit", seed=11)

    assert list((tmp_path / "audit").iterdir()) == []
    assert draw_audit(test_dir, pilot, tmp_path / "audit", seed=11).test_sheet.exists()
