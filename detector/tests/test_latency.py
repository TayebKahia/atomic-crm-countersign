"""The latency benchmark (DECISIONS Q48): validation text at the frozen set's lengths."""

import pytest

from countersign_detector.evaluation.latency import benchmark, texts_of_lengths


def test_texts_are_cut_from_the_given_notes_to_the_given_lengths() -> None:
    texts = texts_of_lengths(["alpha beta gamma. ", "delta epsilon zeta. "], [5, 50, 12], seed=1)

    assert [len(text) for text in texts] == [5, 50, 12]
    allowed = set("alpha beta gamma. delta epsilon zeta. ")
    assert all(set(text) <= allowed for text in texts)


class FixedScorer:
    name = "fixed"
    version = "1"

    def chunks(self, text: str) -> int:
        return 1 if len(text) <= 10 else 2

    def score(self, text: str) -> float:
        return 0.5


def test_the_report_gives_each_repeat_and_the_split_by_number_of_chunks() -> None:
    # Two clock reads per note: one-chunk notes take 10 ms, two-chunk notes 40 ms.
    now = 0.0
    costs = iter([0.010, 0.010, 0.010, 0.040] * 3)
    reads = 0

    def clock() -> float:
        nonlocal now, reads
        reads += 1
        if reads % 2 == 0:
            now += next(costs)
        return now

    report = benchmark(
        [FixedScorer()],
        ["a", "b", "c", "a much longer note"],
        repeats=3,
        clock=clock,
        load=lambda: 0.4,
    )

    row = report.models[0]
    assert len(row.repeats) == 3
    assert row.p50_ms == pytest.approx(10)
    assert row.p95_ms == pytest.approx(35.5)
    assert row.p95_ms_by_chunks == pytest.approx({1: 10, 2: 40})
    assert row.repeats[0].load_average == 0.4
