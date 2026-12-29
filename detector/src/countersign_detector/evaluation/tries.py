"""Gate 3's two tries on the frozen test (DECISIONS Q41).

Which model runs in each try, and at which threshold, is written down before try 1. The
threshold comes from validation and is applied unchanged. A try is recorded before the
first note is scored, so a crash uses it up, and there is no third."""

import hashlib
import logging
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from countersign_detector.evaluation.evaluate import FALSE_ALARM_TARGETS, TestSetChanged, predict
from countersign_detector.evaluation.metrics import (
    Metrics,
    OperatingPoint,
    SourceSlice,
    at_threshold,
    compute_metrics,
    slice_by_source,
)
from countersign_detector.ports import ExperimentTracker, RunRecord, Scorer
from countersign_detector.test_set.assemble import hash_notes, read_notes
from countersign_detector.test_set.build import TEST_SET_FILE

logger = logging.getLogger(__name__)

EXPERIMENT = "detector-spike-frozen"
MAX_TRIES = 2
GATE_RECALL = 0.85
GATE_FALSE_ALARMS = 0.05
_OPTIMISTIC_TARGET = 0.02


class TryRefused(Exception):
    pass


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Entrant(_Frozen):
    run: str
    candidate: str
    artifact: Literal["int8", "fp32"]
    model_sha256: str
    threshold: float
    reason: str


class TryPlan(_Frozen):
    entrants: list[Entrant]


class TryResult(_Frozen):
    number: int
    entrant: Entrant
    threshold: float
    passed: bool
    at_fixed_threshold: OperatingPoint
    by_source: list[SourceSlice]
    # The best point the test set itself could have picked: flattering, shown for contrast.
    optimistic_recall_at_2_percent: float
    metrics: Metrics


class LedgerEntry(_Frozen):
    event: Literal["started", "finished"]
    number: int
    plan_sha256: str
    at: datetime
    passed: bool | None = None
    run_id: str | None = None


def plan_tries(tries_dir: Path, entrants: list[Entrant]) -> TryPlan:
    path = tries_dir / "plan.json"
    if path.exists():
        raise FileExistsError(f"{path} exists; the tries are planned once")
    if len(entrants) != MAX_TRIES:
        raise ValueError(f"{MAX_TRIES} entrants are planned, got {len(entrants)}")
    plan = TryPlan(entrants=entrants)
    tries_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(plan.model_dump_json(indent=2) + "\n")
    path.chmod(0o444)
    return plan


def read_ledger(tries_dir: Path) -> list[LedgerEntry]:
    path = tries_dir / "ledger.jsonl"
    if not path.exists():
        return []
    return [LedgerEntry.model_validate_json(line) for line in path.read_text().splitlines()]


def planned_entrant(tries_dir: Path, number: int) -> Entrant:
    if not 1 <= number <= MAX_TRIES:
        raise TryRefused("gate 3 allows two tries")
    plan = TryPlan.model_validate_json((tries_dir / "plan.json").read_text())
    return plan.entrants[number - 1]


def run_try(
    number: int,
    tries_dir: Path,
    test_dir: Path,
    frozen_sha256: str,
    scorer: Scorer,
    model_sha256: str,
    tracker: ExperimentTracker,
) -> TryResult:
    entrant = planned_entrant(tries_dir, number)
    plan_sha256 = hashlib.sha256((tries_dir / "plan.json").read_bytes()).hexdigest()
    _refuse_out_of_turn(number, read_ledger(tries_dir), plan_sha256)
    if model_sha256 != entrant.model_sha256:
        raise TryRefused("this is not the planned model for this try")
    notes = read_notes(test_dir / TEST_SET_FILE)
    actual = hash_notes(notes)
    if actual != frozen_sha256:
        raise TestSetChanged(frozen_sha256, actual)

    _record(
        tries_dir, LedgerEntry(event="started", number=number, plan_sha256=plan_sha256, at=_now())
    )
    predictions = predict(notes, scorer)
    point = at_threshold(predictions, entrant.threshold)
    metrics = compute_metrics(predictions, FALSE_ALARM_TARGETS)
    optimistic = next(
        p for p in metrics.operating_points if p.target_false_alarm_rate == _OPTIMISTIC_TARGET
    )
    result = TryResult(
        number=number,
        entrant=entrant,
        threshold=entrant.threshold,
        passed=point.recall >= GATE_RECALL and point.false_alarm_rate <= GATE_FALSE_ALARMS,
        at_fixed_threshold=point,
        by_source=slice_by_source(predictions, {n.note_id: n.source for n in notes}, [point]),
        optimistic_recall_at_2_percent=optimistic.recall,
        metrics=metrics,
    )
    # Saved before MLflow, so a tracking failure cannot lose a result that used up a try.
    payload = result.model_dump_json(indent=2) + "\n"
    predicted = "".join(p.model_dump_json() + "\n" for p in predictions)
    (tries_dir / f"try-{number}.json").write_text(payload)
    (tries_dir / f"try-{number}.predictions.jsonl").write_text(predicted)
    run_id = None
    try:
        run_id = tracker.log_run(_run_record(result, actual, scorer, payload, predicted))
    finally:
        # Also when tracking fails: a pass must always stop a second try.
        _record(
            tries_dir,
            LedgerEntry(
                event="finished",
                number=number,
                plan_sha256=plan_sha256,
                at=_now(),
                passed=result.passed,
                run_id=run_id,
            ),
        )
    logger.info(
        "gate 3 try done",
        extra={
            "try": number,
            "candidate": entrant.candidate,
            "recall": point.recall,
            "false_alarm_rate": point.false_alarm_rate,
            "passed": result.passed,
        },
    )
    return result


def _refuse_out_of_turn(number: int, ledger: list[LedgerEntry], plan_sha256: str) -> None:
    if any(entry.number == number and entry.event == "started" for entry in ledger):
        raise TryRefused(f"try {number} was already used")
    if any(entry.plan_sha256 != plan_sha256 for entry in ledger):
        raise TryRefused("the plan changed after a try")
    if any(entry.passed for entry in ledger):
        raise TryRefused("gate 3 already passed")
    if number > 1 and not any(entry.number == number - 1 for entry in ledger):
        raise TryRefused(f"try {number - 1} comes first")


def _record(tries_dir: Path, entry: LedgerEntry) -> None:
    with (tries_dir / "ledger.jsonl").open("a") as handle:
        handle.write(entry.model_dump_json() + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _run_record(
    result: TryResult, sha256: str, scorer: Scorer, payload: str, predictions: str
) -> RunRecord:
    point = result.at_fixed_threshold
    return RunRecord(
        experiment=EXPERIMENT,
        run_name=f"try-{result.number}-{result.entrant.run}",
        params={
            "candidate": result.entrant.candidate,
            "training_run": result.entrant.run,
            "artifact": result.entrant.artifact,
            "model_sha256": result.entrant.model_sha256,
            "threshold": repr(result.threshold),
            "scorer_version": scorer.version,
            "test_set_sha256": sha256,
        },
        metrics={
            "recall_at_fixed_threshold": point.recall,
            "false_alarm_rate_at_fixed_threshold": point.false_alarm_rate,
            "hard_negative_far_at_fixed_threshold": point.hard_negative_false_alarm_rate,
            "optimistic_recall_at_far_0.02": result.optimistic_recall_at_2_percent,
            "pr_auc": result.metrics.pr_auc,
        },
        tags={
            "event": "gate-3-try",
            "try": str(result.number),
            "passed": str(result.passed).lower(),
            "data": "frozen-test",
        },
        artifacts={"result.json": payload, "predictions.jsonl": predictions},
    )


def _now() -> datetime:
    return datetime.now(UTC)
