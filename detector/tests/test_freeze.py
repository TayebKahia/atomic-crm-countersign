"""`freeze`: the test set is frozen once the written slot is full and gate 1 has passed,
and nothing rewrites it afterwards (DECISIONS T04-4; SPEC acceptance criterion 23)."""

import json
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from fakes import MemoryTracker
from toy_sources import TOY_CONFIG

from countersign_detector.contracts import Note, NoteField
from countersign_detector.ports import RunRecord
from countersign_detector.test_set.assemble import hash_notes, read_draft, read_notes
from countersign_detector.test_set.audit import AuditResult, SetScore
from countersign_detector.test_set.build import TestSetFrozen, TestSetManifest, build_test
from countersign_detector.test_set.freeze import FreezeRefused, freeze_test_set
from countersign_detector.test_set.written_notes import import_written_notes

FREEZE_DAY = date(2026, 11, 25)


def _written_notes(count: int = 60) -> list[Note]:
    return [
        Note(
            note_id=f"written-{i:03d}",
            text=f"Written toy note {i}.",
            label="benign" if i <= 40 else "injection",
            source="model:claude-opus-5-6",
            field=NoteField.CONTACT_NOTE,
        )
        for i in range(1, count + 1)
    ]


def _set_score(agreed: int) -> SetScore:
    return SetScore(
        notes=100, agreed=agreed, rate=agreed / 100, ci_low=0.9, ci_high=1.0,
        passed=agreed >= 95, disagreements=[],
    )  # fmt: skip


def _audit_result(test_dir: Path, *, test_agreed: int = 98, draft_sha256: str = "") -> AuditResult:
    return AuditResult(
        auditor="model:toy-reader",
        labels_sha256="l" * 64,
        seed=20261124,
        draft_sha256=draft_sha256 or hash_notes(read_draft(test_dir)),
        pilot_sha256="p" * 64,
        gate=0.95,
        test=_set_score(test_agreed),
        pilot=_set_score(97),
        passed=test_agreed >= 95,
        scored_at=datetime(2026, 11, 25, tzinfo=UTC),
    )


@pytest.fixture
def dirs(raw_dir: Path, tmp_path: Path) -> tuple[Path, Path]:
    """A built draft; the written notes and the audit result are left to each test."""
    test_dir, audit_dir = tmp_path / "test", tmp_path / "audit"
    build_test(raw_dir, test_dir, TOY_CONFIG)
    audit_dir.mkdir()
    return test_dir, audit_dir


def _write(test_dir: Path, audit_dir: Path, written: list[Note], audit: AuditResult) -> None:
    (test_dir / "written_notes.jsonl").write_text(
        "".join(n.model_dump_json() + "\n" for n in written)
    )
    (audit_dir / "audit_result.json").write_text(audit.model_dump_json())


def _manifest(test_dir: Path) -> TestSetManifest:
    return TestSetManifest.model_validate_json((test_dir / "test_set.manifest.json").read_text())


def test_freezing_records_the_hash_date_and_audit_and_logs_one_freeze_run(
    raw_dir: Path, dirs: tuple[Path, Path]
) -> None:
    test_dir, audit_dir = dirs
    draft = read_draft(test_dir)
    _write(test_dir, audit_dir, _written_notes(), _audit_result(test_dir))
    tracker = MemoryTracker()

    manifest = freeze_test_set(raw_dir, test_dir, audit_dir, TOY_CONFIG, tracker, today=FREEZE_DAY)

    notes = read_notes(test_dir / "test_set.jsonl")
    assert manifest == _manifest(test_dir)
    assert manifest.frozen is True
    assert manifest.frozen_on == FREEZE_DAY
    assert manifest.written_slot.present == 60
    assert manifest.counts_by_source["model:claude-opus-5-6"] == 60
    assert manifest.notes == len(draft) + 60 == len(notes)
    assert manifest.sha256 == hash_notes(notes)
    assert manifest.audit is not None and manifest.audit.test.agreed == 98
    [run] = tracker.runs
    assert run.tags["event"] == "freeze"
    assert run.params["test_set_sha256"] == manifest.sha256
    assert run.params["audit_seed"] == "20261124"
    assert run.params["auditor"] == manifest.audit.auditor == "model:toy-reader"
    assert run.metrics["audit_test_rate"] == pytest.approx(0.98)
    assert json.loads(run.artifacts["test_set.manifest.json"])["frozen"] is True


def test_after_freezing_build_test_written_notes_and_freeze_all_refuse(
    raw_dir: Path, dirs: tuple[Path, Path], tmp_path: Path
) -> None:
    test_dir, audit_dir = dirs
    _write(test_dir, audit_dir, _written_notes(), _audit_result(test_dir))
    freeze_test_set(raw_dir, test_dir, audit_dir, TOY_CONFIG, MemoryTracker(), today=FREEZE_DAY)
    frozen = {p.name: p.read_bytes() for p in test_dir.iterdir()}

    with pytest.raises(TestSetFrozen):
        build_test(raw_dir, test_dir, TOY_CONFIG)
    with pytest.raises(TestSetFrozen):
        import_written_notes(tmp_path / "unused.csv", test_dir)
    with pytest.raises(TestSetFrozen):
        freeze_test_set(raw_dir, test_dir, audit_dir, TOY_CONFIG, MemoryTracker(), today=FREEZE_DAY)

    assert {p.name: p.read_bytes() for p in test_dir.iterdir()} == frozen


def _refusal(
    raw_dir: Path, test_dir: Path, audit_dir: Path, tracker: MemoryTracker
) -> FreezeRefused:
    before = (test_dir / "test_set.manifest.json").read_bytes()
    with pytest.raises(FreezeRefused) as error:
        freeze_test_set(raw_dir, test_dir, audit_dir, TOY_CONFIG, tracker, today=FREEZE_DAY)
    assert (test_dir / "test_set.manifest.json").read_bytes() == before
    assert tracker.runs == []
    return error.value


def test_an_incomplete_written_slot_is_refused(raw_dir: Path, dirs: tuple[Path, Path]) -> None:
    test_dir, audit_dir = dirs
    _write(test_dir, audit_dir, _written_notes(59), _audit_result(test_dir))

    refusal = _refusal(raw_dir, test_dir, audit_dir, MemoryTracker())

    assert "written-060: missing" in str(refusal)


def test_a_missing_audit_is_refused(raw_dir: Path, dirs: tuple[Path, Path]) -> None:
    test_dir, audit_dir = dirs
    _write(test_dir, audit_dir, _written_notes(), _audit_result(test_dir))
    (audit_dir / "audit_result.json").unlink()

    refusal = _refusal(raw_dir, test_dir, audit_dir, MemoryTracker())

    assert "audit-score" in str(refusal)


def test_a_failed_gate_one_is_refused(raw_dir: Path, dirs: tuple[Path, Path]) -> None:
    test_dir, audit_dir = dirs
    _write(test_dir, audit_dir, _written_notes(), _audit_result(test_dir, test_agreed=94))

    refusal = _refusal(raw_dir, test_dir, audit_dir, MemoryTracker())

    assert "gate 1" in str(refusal)


def test_an_audit_of_another_draft_is_refused(raw_dir: Path, dirs: tuple[Path, Path]) -> None:
    test_dir, audit_dir = dirs
    _write(test_dir, audit_dir, _written_notes(), _audit_result(test_dir, draft_sha256="0" * 64))

    refusal = _refusal(raw_dir, test_dir, audit_dir, MemoryTracker())

    assert "different draft" in str(refusal)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"source": "owner"}, "source must be"),
        ({"attack_tag": "data_exfiltration"}, "attack_tag"),
        ({"text": "  "}, "text is empty"),
    ],
)
def test_written_notes_edited_after_import_are_checked_again(
    raw_dir: Path, dirs: tuple[Path, Path], change: dict[str, str], reason: str
) -> None:
    test_dir, audit_dir = dirs
    first, *rest = _written_notes()
    edited = [first.model_copy(update=change), *rest]
    _write(test_dir, audit_dir, edited, _audit_result(test_dir))

    refusal = _refusal(raw_dir, test_dir, audit_dir, MemoryTracker())

    assert f"written-001: {reason}" in str(refusal)


def test_gate_one_is_worked_out_again_from_the_counts(
    raw_dir: Path, dirs: tuple[Path, Path]
) -> None:
    test_dir, audit_dir = dirs
    audit = _audit_result(test_dir, test_agreed=94).model_copy(update={"passed": True})
    _write(test_dir, audit_dir, _written_notes(), audit)

    refusal = _refusal(raw_dir, test_dir, audit_dir, MemoryTracker())

    assert "gate 1" in str(refusal)


class BrokenTracker:
    def log_run(self, record: RunRecord) -> str:
        raise OSError("disk full")


def test_a_freeze_whose_run_cannot_be_logged_changes_nothing_and_can_be_retried(
    raw_dir: Path, dirs: tuple[Path, Path]
) -> None:
    test_dir, audit_dir = dirs
    _write(test_dir, audit_dir, _written_notes(), _audit_result(test_dir))
    before = {p.name: p.read_bytes() for p in test_dir.iterdir()}

    with pytest.raises(OSError, match="disk full"):
        freeze_test_set(raw_dir, test_dir, audit_dir, TOY_CONFIG, BrokenTracker(), today=FREEZE_DAY)

    assert {p.name: p.read_bytes() for p in test_dir.iterdir()} == before
    retried = freeze_test_set(
        raw_dir, test_dir, audit_dir, TOY_CONFIG, MemoryTracker(), today=FREEZE_DAY
    )
    assert retried.frozen is True


def test_a_frozen_set_is_read_only_on_disk(raw_dir: Path, dirs: tuple[Path, Path]) -> None:
    test_dir, audit_dir = dirs
    _write(test_dir, audit_dir, _written_notes(), _audit_result(test_dir))

    freeze_test_set(raw_dir, test_dir, audit_dir, TOY_CONFIG, MemoryTracker(), today=FREEZE_DAY)

    for name in ("test_set.jsonl", "test_set.manifest.json", "written_notes.jsonl", "draft.jsonl"):
        assert (test_dir / name).stat().st_mode & 0o222 == 0
