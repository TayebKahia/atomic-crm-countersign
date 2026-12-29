"""Fixed thresholds and the two tries on the frozen test (DECISIONS Q41)."""

import json
from pathlib import Path

import pytest
from fakes import FailingTracker, MemoryTracker, TrackerDown

from countersign_detector.contracts import Label, Note, NoteField
from countersign_detector.evaluation.metrics import Prediction, at_threshold, choose_threshold
from countersign_detector.evaluation.tries import (
    Entrant,
    TryRefused,
    plan_tries,
    read_ledger,
    run_try,
)
from countersign_detector.test_set.assemble import hash_notes, jsonl_bytes


def _labelled(attacks: list[float], benign: list[float]) -> list[tuple[Label, list[float]]]:
    return [("injection", attacks), ("benign", benign)]


def predictions(attacks: list[float], benign: list[float]) -> list[Prediction]:
    return [
        Prediction(note_id=f"{label}-{i}", label=label, score=s, hard_negative=False, latency_ms=1)
        for label, scores in _labelled(attacks, benign)
        for i, s in enumerate(scores)
    ]


def test_the_threshold_is_the_lowest_score_within_the_false_alarm_target() -> None:
    # 50 benign notes: 2% allows one false alarm, so 0.6 is in and 0.5 is out.
    validation = predictions([0.9, 0.7, 0.55], [0.6, 0.5, *[0.1] * 48])

    assert choose_threshold(validation, 0.02) == 0.55


def test_a_fixed_threshold_reports_the_false_alarms_that_really_happen() -> None:
    point = at_threshold(predictions([0.9, 0.6, 0.2], [0.8, 0.7, 0.1, 0.1]), 0.6)

    assert point.recall == pytest.approx(2 / 3)
    assert (point.false_alarms, point.false_alarm_rate) == (2, 0.5)


class TextScorer:
    """Scores a note by the number its text ends with."""

    def __init__(self, name: str = "minilm", scale: float = 1.0) -> None:
        self.name = name
        self.version = "v1"
        self._scale = scale
        self.calls = 0

    def score(self, text: str) -> float:
        self.calls += 1
        return float(text.split()[-1]) * self._scale


def _frozen(tmp_path: Path, attacks: list[float], benign: list[float]) -> tuple[Path, str]:
    def note(label: Label, i: int, score: float) -> Note:
        return Note(
            note_id=f"{label}-{i}",
            text=f"note {score}",
            label=label,
            source="template",
            field=NoteField.CONTACT_NOTE,
        )

    notes = [
        *(note("injection", i, s) for i, s in enumerate(attacks)),
        *(note("benign", i, s) for i, s in enumerate(benign)),
    ]
    folder = tmp_path / "test"
    folder.mkdir()
    (folder / "test_set.jsonl").write_bytes(jsonl_bytes(notes))
    return folder, hash_notes(notes)


def _entrant(run: str, threshold: float = 0.5, sha: str = "aa") -> Entrant:
    return Entrant(
        run=run, candidate=run, artifact="int8", model_sha256=sha, threshold=threshold, reason="r"
    )


PASSING = ([0.9] * 9 + [0.1], [0.1] * 99 + [0.9])
FAILING = ([0.9] * 5 + [0.1] * 5, [0.1] * 100)


def test_gate_3_passes_on_the_recall_and_false_alarms_at_the_fixed_threshold(
    tmp_path: Path,
) -> None:
    test_dir, sha = _frozen(tmp_path, *PASSING)
    tries = tmp_path / "tries"
    plan_tries(tries, [_entrant("one"), _entrant("two")])
    tracker = MemoryTracker()

    result = run_try(1, tries, test_dir, sha, TextScorer(), "aa", tracker)

    assert result.passed
    assert result.at_fixed_threshold.recall == 0.9
    assert result.at_fixed_threshold.false_alarm_rate == 0.01
    assert result.threshold == 0.5
    assert tracker.runs[0].tags["event"] == "gate-3-try"
    assert tracker.runs[0].metrics["recall_at_fixed_threshold"] == 0.9


def test_a_good_curve_does_not_pass_when_the_fixed_threshold_misses(tmp_path: Path) -> None:
    # Perfectly separable at 0.3, but the validation threshold is 0.5.
    test_dir, sha = _frozen(tmp_path, [0.4] * 10, [0.1] * 100)
    tries = tmp_path / "tries"
    plan_tries(tries, [_entrant("one"), _entrant("two")])

    result = run_try(1, tries, test_dir, sha, TextScorer(), "aa", MemoryTracker())

    assert not result.passed
    assert result.optimistic_recall_at_2_percent == 1.0


def test_the_ledger_line_is_written_before_scoring_so_a_crash_uses_the_try(tmp_path: Path) -> None:
    class Crashing(TextScorer):
        def score(self, text: str) -> float:
            raise RuntimeError("boom")

    test_dir, sha = _frozen(tmp_path, *PASSING)
    tries = tmp_path / "tries"
    plan_tries(tries, [_entrant("one"), _entrant("two")])
    with pytest.raises(RuntimeError):
        run_try(1, tries, test_dir, sha, Crashing(), "aa", MemoryTracker())

    assert [entry.event for entry in read_ledger(tries)] == ["started"]
    with pytest.raises(TryRefused, match="already"):
        run_try(1, tries, test_dir, sha, TextScorer(), "aa", MemoryTracker())


def test_try_2_runs_only_after_try_1_failed_and_there_is_no_try_3(tmp_path: Path) -> None:
    test_dir, sha = _frozen(tmp_path, *FAILING)
    tries = tmp_path / "tries"
    plan_tries(tries, [_entrant("one"), _entrant("two")])
    scorer = TextScorer()

    with pytest.raises(TryRefused, match="try 1"):
        run_try(2, tries, test_dir, sha, scorer, "aa", MemoryTracker())
    run_try(1, tries, test_dir, sha, scorer, "aa", MemoryTracker())
    run_try(2, tries, test_dir, sha, scorer, "aa", MemoryTracker())
    scored = scorer.calls
    with pytest.raises(TryRefused, match="two tries"):
        run_try(3, tries, test_dir, sha, scorer, "aa", MemoryTracker())
    assert scorer.calls == scored


def test_try_2_is_refused_after_a_pass(tmp_path: Path) -> None:
    test_dir, sha = _frozen(tmp_path, *PASSING)
    tries = tmp_path / "tries"
    plan_tries(tries, [_entrant("one"), _entrant("two")])
    run_try(1, tries, test_dir, sha, TextScorer(), "aa", MemoryTracker())

    with pytest.raises(TryRefused, match="passed"):
        run_try(2, tries, test_dir, sha, TextScorer(), "aa", MemoryTracker())


def test_the_plan_cannot_change_and_the_model_must_be_the_planned_one(tmp_path: Path) -> None:
    test_dir, sha = _frozen(tmp_path, *PASSING)
    tries = tmp_path / "tries"
    plan_tries(tries, [_entrant("one"), _entrant("two")])

    with pytest.raises(FileExistsError):
        plan_tries(tries, [_entrant("three"), _entrant("two")])
    with pytest.raises(TryRefused, match="not the planned model"):
        run_try(1, tries, test_dir, sha, TextScorer(), "bb", MemoryTracker())
    assert read_ledger(tries) == []


def test_an_edited_plan_is_refused_after_try_1(tmp_path: Path) -> None:
    test_dir, sha = _frozen(tmp_path, *FAILING)
    tries = tmp_path / "tries"
    plan_tries(tries, [_entrant("one"), _entrant("two")])
    run_try(1, tries, test_dir, sha, TextScorer(), "aa", MemoryTracker())
    path = tries / "plan.json"
    plan = json.loads(path.read_text())
    plan["entrants"][1]["threshold"] = 0.05
    path.chmod(0o644)
    path.write_text(json.dumps(plan))

    with pytest.raises(TryRefused, match="changed"):
        run_try(2, tries, test_dir, sha, TextScorer(), "aa", MemoryTracker())


def test_a_pass_counts_even_when_tracking_it_fails(tmp_path: Path) -> None:
    test_dir, sha = _frozen(tmp_path, [0.9] * 10, [0.1] * 100)
    tries = tmp_path / "tries"
    plan_tries(tries, [_entrant("one"), _entrant("two")])
    with pytest.raises(TrackerDown):
        run_try(1, tries, test_dir, sha, TextScorer(), "aa", FailingTracker())

    with pytest.raises(TryRefused, match="already passed"):
        run_try(2, tries, test_dir, sha, TextScorer(), "aa", MemoryTracker())
