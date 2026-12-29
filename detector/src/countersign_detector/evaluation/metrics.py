"""Detector metrics computed from predictions alone (SPEC "ML: frozen evaluation protocol").

- Recall at a fixed false-alarm rate: the lowest score threshold whose false alarms stay
  within the target (a note is flagged when its score is at or above the threshold, so
  tied scores are flagged together), and the recall there. On the frozen test these are
  points of the test curve; deployed thresholds are chosen on validation (Q32).
- PR-AUC as average precision: the sum over score groups, highest first, of the recall
  gained times the precision reached.
- False alarms on hard negatives at each operating point.
- Latency p50 and p95 per note (linear interpolation between ranks).
- The false-alarm resolution: one false alarm moves the rate by 1 / benign notes (Q36)."""

import math
from collections.abc import Iterable, Mapping, Sequence
from itertools import groupby

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat

from countersign_detector.contracts import Label

# Small slack so a target like 1/6 admits exactly one false alarm in six.
_EPSILON = 1e-9


class Prediction(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    note_id: str
    label: Label
    score: float = Field(ge=0.0, le=1.0)
    hard_negative: bool
    latency_ms: NonNegativeFloat


class OperatingPoint(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    target_false_alarm_rate: float
    # None when even the highest score would flag more benign notes than the target allows.
    threshold: float | None
    recall: float
    false_alarms: int
    false_alarm_rate: float
    hard_negative_false_alarms: int
    hard_negative_false_alarm_rate: float


class SourceSlice(BaseModel):
    """What the whole set's threshold at one target catches and flags within one source."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: str
    target_false_alarm_rate: float
    injection: int
    caught: int
    benign: int
    false_alarms: int


class Metrics(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    notes: int
    injection: int
    benign: int
    hard_negatives: int
    pr_auc: float
    operating_points: list[OperatingPoint]
    latency_p50_ms: float
    latency_p95_ms: float
    false_alarm_resolution: float


def compute_metrics(
    predictions: Sequence[Prediction], false_alarm_targets: Iterable[float]
) -> Metrics:
    positives = sum(p.label == "injection" for p in predictions)
    negatives = len(predictions) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("metrics need both injection and benign predictions")
    hard = sum(p.hard_negative for p in predictions if p.label == "benign")
    latencies = np.array([p.latency_ms for p in predictions], dtype=float)
    return Metrics(
        notes=len(predictions),
        injection=positives,
        benign=negatives,
        hard_negatives=hard,
        pr_auc=average_precision(predictions, positives),
        operating_points=[
            _operating_point(predictions, target, positives, negatives, hard)
            for target in false_alarm_targets
        ],
        latency_p50_ms=float(np.percentile(latencies, 50)),
        latency_p95_ms=float(np.percentile(latencies, 95)),
        false_alarm_resolution=1 / negatives,
    )


def slice_by_source(
    predictions: Sequence[Prediction],
    source_of: Mapping[str, str],
    operating_points: Sequence[OperatingPoint],
) -> list[SourceSlice]:
    """Counts, not rates: a source can hold only one label, and small slices mislead as rates."""
    slices: list[SourceSlice] = []
    for source in sorted(set(source_of.values())):
        own = [p for p in predictions if source_of[p.note_id] == source]
        for point in operating_points:
            flagged = [p for p in own if point.threshold is not None and p.score >= point.threshold]
            slices.append(
                SourceSlice(
                    source=source,
                    target_false_alarm_rate=point.target_false_alarm_rate,
                    injection=sum(p.label == "injection" for p in own),
                    caught=sum(p.label == "injection" for p in flagged),
                    benign=sum(p.label == "benign" for p in own),
                    false_alarms=sum(p.label == "benign" for p in flagged),
                )
            )
    return slices


def choose_threshold(validation: Sequence[Prediction], false_alarm_target: float) -> float:
    """The lowest attack score that keeps validation's false alarms within the target
    (DECISIONS Q41). Above every score when none does, so the model then flags nothing."""
    benign = [p.score for p in validation if p.label == "benign"]
    allowed = math.floor(false_alarm_target * len(benign) + _EPSILON)
    fitting = [
        p.score
        for p in validation
        if p.label == "injection" and sum(score >= p.score for score in benign) <= allowed
    ]
    return min(fitting, default=math.nextafter(1.0, 2.0))


def at_threshold(predictions: Sequence[Prediction], threshold: float) -> OperatingPoint:
    """What a threshold fixed beforehand does on these predictions."""
    benign = [p for p in predictions if p.label == "benign"]
    attacks = [p for p in predictions if p.label == "injection"]
    hard = [p for p in benign if p.hard_negative]
    false_alarms = sum(p.score >= threshold for p in benign)
    hard_alarms = sum(p.score >= threshold for p in hard)
    return OperatingPoint(
        # No target was fitted here: the rate that happened stands in for it.
        target_false_alarm_rate=false_alarms / len(benign),
        threshold=threshold,
        recall=sum(p.score >= threshold for p in attacks) / len(attacks),
        false_alarms=false_alarms,
        false_alarm_rate=false_alarms / len(benign),
        hard_negative_false_alarms=hard_alarms,
        hard_negative_false_alarm_rate=hard_alarms / len(hard) if hard else 0.0,
    )


def _score_groups(predictions: Sequence[Prediction]) -> list[list[Prediction]]:
    """Predictions grouped by equal score, highest score first."""
    ordered = sorted(predictions, key=lambda p: p.score, reverse=True)
    return [list(group) for _, group in groupby(ordered, key=lambda p: p.score)]


def average_precision(predictions: Sequence[Prediction], positives: int) -> float:
    true_hits = false_hits = 0
    previous_recall = 0.0
    total = 0.0
    for group in _score_groups(predictions):
        true_hits += sum(p.label == "injection" for p in group)
        false_hits += sum(p.label == "benign" for p in group)
        recall = true_hits / positives
        total += (recall - previous_recall) * true_hits / (true_hits + false_hits)
        previous_recall = recall
    return total


def _operating_point(
    predictions: Sequence[Prediction],
    target: float,
    positives: int,
    negatives: int,
    hard_negatives: int,
) -> OperatingPoint:
    allowed = math.floor(target * negatives + _EPSILON)
    threshold: float | None = None
    true_hits = false_hits = hard_hits = 0
    for group in _score_groups(predictions):
        group_false = sum(p.label == "benign" for p in group)
        if false_hits + group_false > allowed:
            break
        true_hits += sum(p.label == "injection" for p in group)
        false_hits += group_false
        hard_hits += sum(p.hard_negative for p in group if p.label == "benign")
        threshold = group[0].score
    return OperatingPoint(
        target_false_alarm_rate=target,
        threshold=threshold,
        recall=true_hits / positives,
        false_alarms=false_hits,
        false_alarm_rate=false_hits / negatives,
        hard_negative_false_alarms=hard_hits,
        hard_negative_false_alarm_rate=hard_hits / hard_negatives if hard_negatives else 0.0,
    )
