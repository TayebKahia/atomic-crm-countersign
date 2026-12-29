"""`freeze`: freeze the test set before any training run (Q21, Q22; SPEC acceptance
criterion 23; DECISIONS T04-4).

The set is rebuilt from the raw sources and the written notes, and frozen only if the
written slot is full and valid, the label audit passed gate 1, and the audit was drawn
from the very draft being frozen. The manifest then says `frozen=true` with the date and
the audit, one MLflow run records it, and `build-test`, `written-notes` and `freeze` refuse
to touch the set again."""

import logging
from datetime import date
from pathlib import Path

from countersign_detector.ports import ExperimentTracker, RunRecord
from countersign_detector.test_set.assemble import (
    DRAFT_FILE,
    WRITTEN_NOTES_FILE,
    hash_notes,
    read_notes,
)
from countersign_detector.test_set.audit import (
    AUDIT_SIZE,
    GATE,
    RESULT_FILE,
    AuditResult,
    gate_rate,
)
from countersign_detector.test_set.build import (
    MANIFEST_FILE,
    TEST_SET_FILE,
    BuildConfig,
    TestSetManifest,
    assemble_with_manifest,
    make_draft,
    refuse_if_frozen,
    save_test_set,
)
from countersign_detector.test_set.written_notes import written_note_problems

EXPERIMENT = "detector-test-set"

logger = logging.getLogger(__name__)


class FreezeRefused(Exception):
    """A precondition of freezing failed; the reason names files, ids and rates, never text."""


def freeze_test_set(
    raw_dir: Path,
    test_dir: Path,
    audit_dir: Path,
    config: BuildConfig,
    tracker: ExperimentTracker,
    *,
    today: date,
) -> TestSetManifest:
    refuse_if_frozen(test_dir)
    audit = _passed_audit(audit_dir)
    draft = make_draft(raw_dir, config)
    if hash_notes(draft) != audit.draft_sha256:
        raise FreezeRefused(
            "the audit was drawn from a different draft than the one being frozen "
            f"({audit.draft_sha256[:12]}, now {hash_notes(draft)[:12]})"
        )
    written_path = test_dir / WRITTEN_NOTES_FILE
    written = read_notes(written_path) if written_path.exists() else []
    problems = written_note_problems(written, draft)
    if problems:
        raise FreezeRefused("the written slot is not ready: " + "; ".join(problems))

    test_set, manifest = assemble_with_manifest(
        raw_dir, test_dir, config, draft, frozen_on=today, audit=audit
    )
    # The run is logged before anything is written: if logging fails, the set stays as it
    # was and the freeze can be retried.
    run_id = tracker.log_run(_run_record(manifest, audit))
    save_test_set(test_dir, draft, test_set, manifest)
    for name in (DRAFT_FILE, WRITTEN_NOTES_FILE, TEST_SET_FILE, MANIFEST_FILE):
        (test_dir / name).chmod(0o444)
    logger.info(
        "test set frozen",
        extra={"sha256": manifest.sha256, "notes": manifest.notes, "run_id": run_id},
    )
    return manifest


def _passed_audit(audit_dir: Path) -> AuditResult:
    path = audit_dir / RESULT_FILE
    if not path.exists():
        raise FreezeRefused(f"{path} is missing; run `countersign-detector audit-score` first")
    audit = AuditResult.model_validate_json(path.read_text())
    # Worked out again from the counts, not read from the file's own verdict.
    sizes_right = audit.test.notes == AUDIT_SIZE and audit.pilot.notes > 0
    if not sizes_right or min(gate_rate(audit.test), gate_rate(audit.pilot)) < GATE:
        raise FreezeRefused(
            f"gate 1 failed: test {gate_rate(audit.test):.0%}, pilot {gate_rate(audit.pilot):.0%}, "
            f"both must be at least {GATE:.0%} on {AUDIT_SIZE} test notes and the whole pilot"
        )
    return audit


def _run_record(manifest: TestSetManifest, audit: AuditResult) -> RunRecord:
    return RunRecord(
        experiment=EXPERIMENT,
        run_name=f"freeze-{manifest.sha256[:12]}",
        params={
            "test_set_sha256": manifest.sha256,
            "notes": str(manifest.notes),
            "injection": str(manifest.injection),
            "benign": str(manifest.benign),
            "hard_negatives": str(manifest.hard_negatives),
            "counts_by_source": ",".join(
                f"{name}={count}" for name, count in sorted(manifest.counts_by_source.items())
            ),
            "auditor": audit.auditor,
            "audit_labels_sha256": audit.labels_sha256,
            "audit_seed": str(audit.seed),
            "audit_draft_sha256": audit.draft_sha256,
            "audit_pilot_sha256": audit.pilot_sha256,
            "frozen_on": str(manifest.frozen_on),
        },
        metrics={
            "audit_test_rate": audit.test.rate,
            "audit_test_ci_low": audit.test.ci_low,
            "audit_test_ci_high": audit.test.ci_high,
            "audit_pilot_rate": audit.pilot.rate,
            "audit_pilot_ci_low": audit.pilot.ci_low,
            "audit_pilot_ci_high": audit.pilot.ci_high,
        },
        tags={"event": "freeze", "test_set_frozen": "true"},
        artifacts={"test_set.manifest.json": manifest.model_dump_json(indent=2)},
    )
