"""`train`, `latency` choice and `plan-tries` over a fake trainer (DECISIONS Q41, Q43, Q48)."""

from collections.abc import Sequence
from pathlib import Path

import pytest
from fakes import FailingTracker, MemoryTracker, TrackerDown

from countersign_detector.contracts import Label, Note, NoteField
from countersign_detector.evaluation.latency import LatencyReport, ModelLatency
from countersign_detector.ports import (
    EpochStat,
    ExperimentTracker,
    Scorer,
    TrainedModel,
    TrainParams,
)
from countersign_detector.test_set.assemble import canonical_bytes
from countersign_detector.training import (
    NoFastModel,
    RunReport,
    TooFewSetups,
    choose_entrants,
    latency_name,
    train_candidate,
)

PARAMS = TrainParams(learning_rate=5e-5, epochs=2, batch_size=16, seed=1)


def _note(note_id: str, label: Label, source: str, score: float) -> Note:
    return Note(
        note_id=note_id,
        text=f"note {score}",
        label=label,
        source=source,
        field=NoteField.CONTACT_NOTE,
    )


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "training" / "abc"
    folder.mkdir(parents=True)
    sample = [
        _note("g1", "injection", "generated:m:v", 0.9),
        _note("n1", "injection", "nemotron", 0.9),
        _note("n2", "benign", "nemotron", 0.1),
        _note("g2", "benign", "generated:m:v", 0.1),
    ]
    validation = [
        *(_note(f"va{i}", "injection", "generated:m:v", 0.9) for i in range(8)),
        *(_note(f"vn{i}", "injection", "nemotron", 0.6) for i in range(2)),
        *(_note(f"vb{i}", "benign", "generated:m:v", 0.1) for i in range(50)),
    ]
    (folder / "spike_sample.jsonl").write_bytes(canonical_bytes(sample))
    (folder / "validation.jsonl").write_bytes(canonical_bytes(validation))
    return folder


class FakeTrainer:
    def __init__(self) -> None:
        self.trained_on: list[str] = []

    def train(
        self,
        base_dir: Path,
        train: Sequence[Note],
        validation: Sequence[Note],
        params: TrainParams,
        out_dir: Path,
    ) -> TrainedModel:
        self.trained_on = [note.note_id for note in train]
        for artifact in ("fp32", "int8"):
            (out_dir / artifact).mkdir(parents=True)
            (out_dir / artifact / "model.onnx").write_text(artifact)
        return TrainedModel(
            epochs=[EpochStat(epoch=1, train_loss=0.4, validation_pr_auc=0.9)],
            best_epoch=1,
            seconds=12.0,
            truncated=0,
        )


class TextScorer:
    version = "v"

    def __init__(self, name: str, scale: float) -> None:
        self.name = name
        self._scale = scale

    def score(self, text: str) -> float:
        value = float(text.split()[-1])
        return value * self._scale if value == 0.6 else value


def _loader(int8_scale: float):  # type: ignore[no-untyped-def]
    def load(folder: Path, name: str) -> Scorer:
        return TextScorer(name, int8_scale if folder.name == "int8" else 1.0)

    return load


def _train(
    data_dir: Path,
    tmp_path: Path,
    *,
    int8_scale: float = 1.0,
    without: str | None = None,
    params: TrainParams = PARAMS,
    tracker: ExperimentTracker | None = None,
) -> tuple[RunReport, FakeTrainer, MemoryTracker]:
    trainer, memory = FakeTrainer(), MemoryTracker()
    report = train_candidate(
        "minilm-l12",
        params,
        data_dir=data_dir,
        data_sha256="abc",
        base_dir=tmp_path / "base",
        models_dir=tmp_path / "models",
        trainer=trainer,
        load_scorer=_loader(int8_scale),
        tracker=tracker or memory,
        without=without,
    )
    return report, trainer, memory


def test_a_run_reports_validation_with_its_own_threshold_and_is_tracked(
    data_dir: Path, tmp_path: Path
) -> None:
    report, _, tracker = _train(data_dir, tmp_path)

    assert report.chosen.artifact == "int8"
    assert report.chosen.threshold == 0.6
    assert report.chosen.at_threshold.recall == 1.0
    nemotron = next(s for s in report.chosen.by_source if s.source == "nemotron")
    assert (nemotron.injection, nemotron.caught) == (2, 2)
    run = tracker.runs[0]
    assert run.params["data_sha256"] == "abc"
    assert run.params["seed"] == "1"
    assert run.metrics["int8_validation_recall"] == 1.0
    saved = tmp_path / "models" / report.run / "run.json"
    assert RunReport.model_validate_json(saved.read_text()) == report


def test_int8_is_set_aside_when_it_loses_more_than_two_points_of_recall(
    data_dir: Path, tmp_path: Path
) -> None:
    report, _, _ = _train(data_dir, tmp_path, int8_scale=0.01)

    assert report.int8_recall_change == pytest.approx(-0.2)
    assert report.chosen.artifact == "fp32"


def test_a_source_can_be_left_out_of_training_but_stays_in_validation(
    data_dir: Path, tmp_path: Path
) -> None:
    report, trainer, _ = _train(data_dir, tmp_path, without="nemotron")

    assert trainer.trained_on == ["g1", "g2"]
    assert report.without == "nemotron"
    assert "nemotron" in {s.source for s in report.chosen.by_source}


def _report(base: RunReport, run: str, candidate: str, recall: float, **extra: object) -> RunReport:
    point = base.chosen.at_threshold.model_copy(update={"recall": recall})
    chosen = base.chosen.model_copy(update={"at_threshold": point, "model_sha256": run})
    return base.model_copy(update={"run": run, "candidate": candidate, "chosen": chosen, **extra})


def _latency(reports: Sequence[RunReport], slow: Sequence[str] = ()) -> LatencyReport:
    return LatencyReport(
        notes=1,
        models=[
            ModelLatency(
                name=latency_name(r),
                version="v",
                p50_ms=1,
                p95_ms=80 if r.candidate in slow else 20,
                p95_ms_by_chunks={},
                notes_by_chunks={},
                repeats=[],
            )
            for r in reports
        ],
    )


def test_try_1_is_the_best_candidate_and_try_2_the_best_of_the_other(
    data_dir: Path, tmp_path: Path
) -> None:
    base, _, _ = _train(data_dir, tmp_path)
    runs = [
        _report(base, "a1", "a", 0.95),
        _report(base, "a2", "a", 0.97),
        _report(base, "b1", "b", 0.90),
        _report(base, "a3", "a", 0.99, without="nemotron"),
    ]

    chosen = choose_entrants(runs, _latency([runs[1], runs[2]]))

    assert [entrant.run for entrant in chosen] == ["a2", "b1"]


def test_a_candidate_over_50_ms_is_replaced_by_the_next_setup_of_the_fast_one(
    data_dir: Path, tmp_path: Path
) -> None:
    base, _, _ = _train(data_dir, tmp_path)
    runs = [
        _report(base, "a1", "a", 0.95),
        _report(base, "a2", "a", 0.97),
        _report(base, "b1", "b", 0.99),
    ]

    chosen = choose_entrants(runs, _latency([runs[1], runs[2]], slow=["b"]))

    assert [entrant.run for entrant in chosen] == ["a2", "a1"]


def test_when_every_candidate_is_slow_tries_are_planned_only_on_request(
    data_dir: Path, tmp_path: Path
) -> None:
    base, _, _ = _train(data_dir, tmp_path)
    runs = [_report(base, "a1", "a", 0.97), _report(base, "b1", "b", 0.90)]
    latency = _latency(runs, slow=["a", "b"])

    with pytest.raises(NoFastModel):
        choose_entrants(runs, latency)
    chosen = choose_entrants(runs, latency, accuracy_only=True)

    assert [entrant.run for entrant in chosen] == ["a1", "b1"]
    assert all("over 50 ms" in entrant.reason for entrant in chosen)


@pytest.mark.parametrize("slow", [(), ("a",)])
def test_two_tries_need_two_setups(data_dir: Path, tmp_path: Path, slow: Sequence[str]) -> None:
    base, _, _ = _train(data_dir, tmp_path)
    runs = [_report(base, "a1", "a", 0.97)]

    with pytest.raises(TooFewSetups):
        choose_entrants(runs, _latency(runs, slow=slow), accuracy_only=True)


def test_setups_that_differ_only_in_epochs_are_separate_runs(
    data_dir: Path, tmp_path: Path
) -> None:
    first, _, _ = _train(data_dir, tmp_path)
    second, _, _ = _train(
        data_dir, tmp_path, params=PARAMS.model_copy(update={"epochs": PARAMS.epochs + 1})
    )

    assert first.run != second.run


def test_a_tracking_failure_does_not_lose_a_finished_run(data_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(TrackerDown):
        _train(data_dir, tmp_path, tracker=FailingTracker())

    assert len(list((tmp_path / "models").glob("*/run.json"))) == 1
