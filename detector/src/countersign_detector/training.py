"""`train` and `plan-tries`: fine-tune one setup, judge it on validation, pick who meets the
frozen test (DECISIONS Q41, Q43, Q48). Nothing here reads the frozen set.

A run is judged through the exported file and the same scorer that would meet the frozen
test, so its threshold carries over. int8 is used unless it loses more than two points of
validation recall against the unquantised export."""

import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from countersign_detector.contracts import Note
from countersign_detector.evaluation.evaluate import predict
from countersign_detector.evaluation.latency import LatencyReport
from countersign_detector.evaluation.metrics import (
    OperatingPoint,
    SourceSlice,
    at_threshold,
    choose_threshold,
    compute_metrics,
    slice_by_source,
)
from countersign_detector.evaluation.tries import MAX_TRIES, Entrant
from countersign_detector.ports import (
    ExperimentTracker,
    ModelTrainer,
    RunRecord,
    Scorer,
    TrainedModel,
    TrainParams,
)
from countersign_detector.sources import sha256_of
from countersign_detector.test_set.assemble import read_notes
from countersign_detector.training_set.build import source_kind

logger = logging.getLogger(__name__)

EXPERIMENT = "detector-spike-training"
THRESHOLD_TARGET = 0.02
MAX_INT8_RECALL_LOSS = 0.02
MAX_P95_MS = 50.0

Artifact = Literal["int8", "fp32"]
type ScorerLoader = Callable[[Path, str], Scorer]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ValidationResult(_Frozen):
    artifact: Artifact
    model_sha256: str
    threshold: float
    at_threshold: OperatingPoint
    pr_auc: float
    by_source: list[SourceSlice]


class RunReport(_Frozen):
    run: str
    candidate: str
    data_sha256: str
    without: str | None
    train_notes: int
    params: TrainParams
    trained: TrainedModel
    fp32: ValidationResult
    int8: ValidationResult
    int8_recall_change: float
    chosen: ValidationResult


class NoFastModel(Exception):
    def __init__(self) -> None:
        super().__init__(f"every candidate is over {MAX_P95_MS:.0f} ms p95: gate 4 failed")


class TooFewSetups(Exception):
    def __init__(self) -> None:
        super().__init__("two tries need two trained setups; train another one first")


def train_candidate(
    candidate: str,
    params: TrainParams,
    *,
    data_dir: Path,
    data_sha256: str,
    base_dir: Path,
    models_dir: Path,
    trainer: ModelTrainer,
    load_scorer: ScorerLoader,
    tracker: ExperimentTracker,
    without: str | None = None,
) -> RunReport:
    suffix = f"-without-{without}" if without else ""
    on = "" if params.device == "cpu" else f"-{params.device}"
    setup = f"lr{params.learning_rate:g}-e{params.epochs}-b{params.batch_size}-s{params.seed}"
    run = f"{candidate}-{setup}-{data_sha256[:8]}{on}{suffix}"
    out_dir = models_dir / run
    if (out_dir / "run.json").exists():
        raise FileExistsError(f"{out_dir} holds a finished run")
    sample = read_notes(data_dir / "spike_sample.jsonl")
    train = [note for note in sample if source_kind(note) != without]
    validation = read_notes(data_dir / "validation.jsonl")

    trained = trainer.train(base_dir, train, validation, params, out_dir)
    fp32 = _judge("fp32", out_dir, candidate, validation, load_scorer)
    int8 = _judge("int8", out_dir, candidate, validation, load_scorer)
    change = int8.at_threshold.recall - fp32.at_threshold.recall
    report = RunReport(
        run=run,
        candidate=candidate,
        data_sha256=data_sha256,
        without=without,
        train_notes=len(train),
        params=params,
        trained=trained,
        fp32=fp32,
        int8=int8,
        int8_recall_change=change,
        chosen=int8 if change >= -MAX_INT8_RECALL_LOSS else fp32,
    )
    payload = report.model_dump_json(indent=2) + "\n"
    # Saved before MLflow, so a tracking failure does not cost the training again.
    (out_dir / "run.json").write_text(payload)
    tracker.log_run(_run_record(report, payload))
    logger.info(
        "training run done",
        extra={
            "run": run,
            "seconds": round(trained.seconds),
            "artifact": report.chosen.artifact,
            "validation_recall": report.chosen.at_threshold.recall,
            "int8_recall_change": change,
        },
    )
    return report


def read_runs(models_dir: Path) -> list[RunReport]:
    return [
        RunReport.model_validate_json(path.read_text())
        for path in sorted(models_dir.glob("*/run.json"))
    ]


def best_runs(reports: Sequence[RunReport]) -> dict[str, list[RunReport]]:
    """Each candidate's setups, best on validation first; leave-one-out runs never count."""
    ranked = sorted(
        (report for report in reports if report.without is None),
        key=lambda r: (-r.chosen.at_threshold.recall, -r.chosen.pr_auc, r.run),
    )
    return {
        name: [report for report in ranked if report.candidate == name]
        for name in dict.fromkeys(report.candidate for report in ranked)
    }


def latency_name(report: RunReport) -> str:
    return f"{report.candidate}:{report.chosen.artifact}"


def choose_entrants(
    reports: Sequence[RunReport], latency: LatencyReport, *, accuracy_only: bool = False
) -> list[Entrant]:
    """Try 1: the best candidate on validation among those fast enough. Try 2: the best of
    the other candidate, or the next setup of the same one when the other is too slow.

    With `accuracy_only`, candidates that all failed gate 4 are still measured, to learn
    whether the training data works (T05-5). Passing does not make them usable."""
    p95 = {model.name: model.p95_ms for model in latency.models}
    ranked = list(best_runs(reports).values())
    fast = [runs for runs in ranked if p95[latency_name(runs[0])] <= MAX_P95_MS]
    if not fast:
        if not accuracy_only:
            raise NoFastModel
        if len(ranked) < MAX_TRIES:
            raise TooFewSetups
        return [
            _entrant(runs[0], f"accuracy only: over {MAX_P95_MS:.0f} ms, so not usable")
            for runs in ranked
        ]
    if len(fast) == 1 and len(fast[0]) < MAX_TRIES:
        raise TooFewSetups
    first = fast[0][0]
    second = fast[1][0] if len(fast) > 1 else fast[0][1]
    return [
        _entrant(first, "best candidate on validation"),
        _entrant(
            second,
            "best setup of the other candidate"
            if len(fast) > 1
            else "next setup of the only candidate under 50 ms",
        ),
    ]


def _entrant(report: RunReport, reason: str) -> Entrant:
    return Entrant(
        run=report.run,
        candidate=report.candidate,
        artifact=report.chosen.artifact,
        model_sha256=report.chosen.model_sha256,
        threshold=report.chosen.threshold,
        reason=reason,
    )


def _judge(
    artifact: Artifact,
    out_dir: Path,
    candidate: str,
    validation: Sequence[Note],
    load_scorer: ScorerLoader,
) -> ValidationResult:
    predictions = predict(validation, load_scorer(out_dir / artifact, candidate))
    threshold = choose_threshold(predictions, THRESHOLD_TARGET)
    point = at_threshold(predictions, threshold)
    return ValidationResult(
        artifact=artifact,
        model_sha256=sha256_of(out_dir / artifact / "model.onnx"),
        threshold=threshold,
        at_threshold=point,
        pr_auc=compute_metrics(predictions, []).pr_auc,
        by_source=slice_by_source(
            predictions, {note.note_id: source_kind(note) for note in validation}, [point]
        ),
    )


def _run_record(report: RunReport, payload: str) -> RunRecord:
    metrics = {
        "train_seconds": report.trained.seconds,
        "best_epoch": float(report.trained.best_epoch),
        "int8_recall_change": report.int8_recall_change,
    }
    for result in (report.fp32, report.int8):
        metrics |= {
            f"{result.artifact}_validation_recall": result.at_threshold.recall,
            f"{result.artifact}_validation_far": result.at_threshold.false_alarm_rate,
            f"{result.artifact}_validation_hard_negative_far": (
                result.at_threshold.hard_negative_false_alarm_rate
            ),
            f"{result.artifact}_validation_pr_auc": result.pr_auc,
            f"{result.artifact}_threshold": result.threshold,
        }
    return RunRecord(
        experiment=EXPERIMENT,
        run_name=report.run,
        params={
            "candidate": report.candidate,
            "data_sha256": report.data_sha256,
            "without": report.without or "",
            "train_notes": str(report.train_notes),
            "stack": report.trained.stack,
            **{key: str(value) for key, value in report.params.model_dump().items()},
        },
        metrics=metrics,
        tags={"event": "training", "data": "validation"},
        artifacts={"run.json": payload},
    )
