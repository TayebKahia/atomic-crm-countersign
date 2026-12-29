"""`evaluate`: run a Scorer over the assembled test set, compute the metrics from its
predictions, write the report and predictions, and log the run (Q32, Q34).

The test set is checked against the hash in its manifest first, so a run always says
exactly which notes it measured. Until the set is frozen (ticket 04 and the audit), every
run is tagged `test_set_frozen=false`: these are draft numbers."""

import json
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from countersign_detector.contracts import Note
from countersign_detector.evaluation.metrics import (
    Metrics,
    Prediction,
    SourceSlice,
    compute_metrics,
    slice_by_source,
)
from countersign_detector.ports import ExperimentTracker, RunRecord, Scorer
from countersign_detector.test_set.assemble import hash_notes, read_notes
from countersign_detector.test_set.build import TestSetManifest

EXPERIMENT = "detector-baselines"
# 2% is the detector's target (Q32), 1% the cascade's; 5% is the pilot gate's (Q22).
FALSE_ALARM_TARGETS = (0.0, 0.01, 0.02, 0.05)


class TestSetChanged(Exception):
    __test__ = False  # not a pytest test class

    def __init__(self, recorded: str, actual: str) -> None:
        super().__init__(f"test set hash {actual[:12]} differs from its manifest's {recorded[:12]}")


class EvaluationReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    scorer: str
    scorer_version: str
    test_set_sha256: str
    test_set_frozen: bool
    metrics: Metrics
    by_source: list[SourceSlice]
    run_id: str
    created_at: datetime


def evaluate(
    test_dir: Path,
    scorer: Scorer,
    tracker: ExperimentTracker,
    report_dir: Path,
    *,
    clock: Callable[[], float] = time.perf_counter,
) -> EvaluationReport:
    manifest = TestSetManifest.model_validate_json(
        (test_dir / "test_set.manifest.json").read_text()
    )
    notes = read_notes(test_dir / "test_set.jsonl")
    actual = hash_notes(notes)
    if actual != manifest.sha256:
        raise TestSetChanged(manifest.sha256, actual)

    predictions = predict(notes, scorer, clock)
    metrics = compute_metrics(predictions, FALSE_ALARM_TARGETS)
    by_source = slice_by_source(
        predictions, {note.note_id: note.source for note in notes}, metrics.operating_points
    )
    predictions_jsonl = "".join(p.model_dump_json() + "\n" for p in predictions)
    run_id = tracker.log_run(
        _run_record(scorer, actual, manifest.frozen, metrics, by_source, predictions_jsonl)
    )
    report = EvaluationReport(
        scorer=scorer.name,
        scorer_version=scorer.version,
        test_set_sha256=actual,
        test_set_frozen=manifest.frozen,
        metrics=metrics,
        by_source=by_source,
        run_id=run_id,
        created_at=datetime.now(UTC),
    )
    run_dir = report_dir / f"{scorer.name}-{actual[:12]}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "predictions.jsonl").write_text(predictions_jsonl)
    (run_dir / "report.json").write_text(report.model_dump_json(indent=2) + "\n")
    return report


def predict(
    notes: Sequence[Note], scorer: Scorer, clock: Callable[[], float] = time.perf_counter
) -> list[Prediction]:
    """One timed score per note. One untimed call first, so the latency measures scoring,
    not a model's first-call start-up."""
    if notes:
        scorer.score(notes[0].text)
    predictions: list[Prediction] = []
    for note in notes:
        started = clock()
        score = scorer.score(note.text)
        predictions.append(
            Prediction(
                note_id=note.note_id,
                label=note.label,
                score=score,
                hard_negative=note.hard_negative,
                latency_ms=(clock() - started) * 1000,
            )
        )
    return predictions


def _run_record(
    scorer: Scorer,
    sha256: str,
    frozen: bool,
    metrics: Metrics,
    by_source: Sequence[SourceSlice],
    predictions_jsonl: str,
) -> RunRecord:
    return RunRecord(
        experiment=EXPERIMENT,
        run_name=f"{scorer.name}-{sha256[:12]}",
        params={
            "scorer": scorer.name,
            "scorer_version": scorer.version,
            "test_set_sha256": sha256,
            "notes": str(metrics.notes),
            "injection": str(metrics.injection),
            "benign": str(metrics.benign),
        },
        metrics=_flat_metrics(metrics),
        tags={
            "test_set_frozen": str(frozen).lower(),
            "data": "frozen-test" if frozen else "frozen-test-draft",
        },
        artifacts={
            "predictions.jsonl": predictions_jsonl,
            "by_source.json": json.dumps([s.model_dump() for s in by_source], indent=2),
        },
    )


def _flat_metrics(metrics: Metrics) -> dict[str, float]:
    flat = {
        "pr_auc": metrics.pr_auc,
        "latency_p50_ms": metrics.latency_p50_ms,
        "latency_p95_ms": metrics.latency_p95_ms,
        "false_alarm_resolution": metrics.false_alarm_resolution,
    }
    for point in metrics.operating_points:
        target = point.target_false_alarm_rate
        flat[f"recall_at_far_{target}"] = point.recall
        flat[f"false_alarm_rate_at_far_{target}"] = point.false_alarm_rate
        flat[f"hard_negative_far_at_far_{target}"] = point.hard_negative_false_alarm_rate
    return flat
