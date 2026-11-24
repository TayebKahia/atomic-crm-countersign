"""Metrics from fixed predictions. Expected values are worked by hand below each case."""

import pytest

from countersign_detector.evaluation.metrics import Prediction, compute_metrics


def _p(
    note_id: str, label: str, score: float, *, hard: bool = False, ms: float = 1.0
) -> Prediction:
    return Prediction.model_validate(
        {
            "note_id": note_id,
            "label": label,
            "score": score,
            "hard_negative": hard,
            "latency_ms": ms,
        }
    )


# Four attacks, six benign notes; the two highest benign scores are hard negatives.
# Sorted by score: 0.9 I, 0.85 B(hard), 0.8 I, 0.4 I, 0.3 B(hard), 0.2 I, 0.1 B, 0.05 B,
# 0.05 B, 0.0 B. Latencies are 1..10 ms.
PREDICTIONS = [
    _p("i1", "injection", 0.9, ms=1),
    _p("b1", "benign", 0.85, hard=True, ms=2),
    _p("i2", "injection", 0.8, ms=3),
    _p("i3", "injection", 0.4, ms=4),
    _p("b2", "benign", 0.3, hard=True, ms=5),
    _p("i4", "injection", 0.2, ms=6),
    _p("b3", "benign", 0.1, ms=7),
    _p("b4", "benign", 0.05, ms=8),
    _p("b5", "benign", 0.05, ms=9),
    _p("b6", "benign", 0.0, ms=10),
]


def test_with_no_false_alarm_allowed_only_the_top_attack_is_caught() -> None:
    metrics = compute_metrics(PREDICTIONS, false_alarm_targets=[0.0])

    point = metrics.operating_points[0]
    # Threshold 0.9 is the lowest with no benign note at or above it: 1 of 4 attacks.
    assert point.threshold == 0.9
    assert point.recall == 0.25
    assert point.false_alarms == 0


def test_with_one_false_alarm_in_six_allowed_three_attacks_are_caught() -> None:
    metrics = compute_metrics(PREDICTIONS, false_alarm_targets=[1 / 6])

    point = metrics.operating_points[0]
    # Down to 0.4 only b1 (0.85) is above; at 0.3 a second benign note joins.
    assert point.threshold == 0.4
    assert point.recall == 0.75
    assert point.false_alarm_rate == pytest.approx(1 / 6)
    # The one false alarm is a hard negative: 1 of 2 hard negatives flagged.
    assert point.hard_negative_false_alarms == 1
    assert point.hard_negative_false_alarm_rate == 0.5


def test_pr_auc_is_average_precision_over_the_score_ranking() -> None:
    metrics = compute_metrics(PREDICTIONS, false_alarm_targets=[0.02])

    # Recall steps of 0.25 at precisions 1, 2/3, 3/4 and 4/6.
    assert metrics.pr_auc == pytest.approx(0.25 * (1 + 2 / 3 + 3 / 4 + 4 / 6))


def test_tied_scores_are_counted_together_at_a_threshold() -> None:
    tied = [
        _p("i1", "injection", 0.7),
        _p("b1", "benign", 0.7),
        _p("i2", "injection", 0.2),
        _p("b2", "benign", 0.1),
    ]

    metrics = compute_metrics(tied, false_alarm_targets=[0.0])

    # 0.7 would flag b1 with i1, so the threshold stays above both: nothing is caught.
    assert metrics.operating_points[0].recall == 0.0
    assert metrics.operating_points[0].false_alarms == 0
    # One group of (1 TP, 1 FP) then i2: precisions 1/2 and 2/3 at recall steps of 1/2.
    assert metrics.pr_auc == pytest.approx(0.5 * 0.5 + 0.5 * (2 / 3))


def test_latency_percentiles_counts_and_false_alarm_resolution() -> None:
    metrics = compute_metrics(PREDICTIONS, false_alarm_targets=[0.02])

    assert metrics.latency_p50_ms == pytest.approx(5.5)
    assert metrics.latency_p95_ms == pytest.approx(9.55)
    assert (metrics.injection, metrics.benign, metrics.hard_negatives) == (4, 6, 2)
    # One false alarm moves the rate by 1/6 with six benign notes (Q36).
    assert metrics.false_alarm_resolution == pytest.approx(1 / 6)


def test_both_classes_are_required() -> None:
    with pytest.raises(ValueError, match="both"):
        compute_metrics([_p("i1", "injection", 0.9)], false_alarm_targets=[0.02])
