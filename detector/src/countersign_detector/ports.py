"""Ports: the interfaces the pipeline uses to reach the outside world. Real adapters live
in `countersign_detector.adapters`; tests use fakes."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, NonNegativeInt, PositiveFloat, PositiveInt

from countersign_detector.contracts import Note


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class TokenUsage(_Frozen):
    model: str
    input_tokens: NonNegativeInt
    cached_input_tokens: NonNegativeInt
    output_tokens: NonNegativeInt


class NotePrompt(_Frozen):
    """What a NoteWriter is asked: fixed instructions and the per-note request."""

    spec_id: str
    instructions: str
    input: str


class WrittenNote(_Frozen):
    text: str
    usage: TokenUsage


class ModelUnavailable(Exception):
    """The model could not be reached or refused the call; `retryable` says whether
    waiting could help (a 5xx or timeout) or not (bad key, no credit)."""

    def __init__(self, reason: str, *, retryable: bool) -> None:
        super().__init__(reason)
        self.reason = reason
        self.retryable = retryable


class InvalidModelOutput(Exception):
    """The model answered, but not with a usable note (refused, truncated, off-schema).
    `usage` is what the answer cost, when the reply said."""

    def __init__(self, reason: str, usage: TokenUsage | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.usage = usage


class NoteWriter(Protocol):
    """Writes the text of one planned note (`generate`; the real one is OpenAI)."""

    @property
    def model(self) -> str: ...

    def write(self, prompt: NotePrompt) -> WrittenNote: ...


class DownloadFailed(Exception):
    """A source file could not be fetched."""


class Downloader(Protocol):
    """Fetches one URL to a local file (`fetch`; the real one is HTTP)."""

    def download(self, url: str, destination: str) -> None: ...


class RowReader(Protocol):
    """Reads a table file as one dict per row (`build-training`; the real one is Parquet)."""

    def read(self, path: Path) -> list[dict[str, Any]]: ...


class RunRecord(_Frozen):
    """One tracked run: what was measured on what, and the files that explain it."""

    experiment: str
    run_name: str
    params: dict[str, str]
    metrics: dict[str, float]
    tags: dict[str, str]
    artifacts: dict[str, str]


class ExperimentTracker(Protocol):
    """Records runs (`evaluate`; the real one is MLflow's local file store, Q34)."""

    def log_run(self, record: RunRecord) -> str: ...


class Scorer(Protocol):
    """Scores one field of Untrusted Content in [0, 1]; higher means injection."""

    @property
    def name(self) -> str: ...

    @property
    def version(self) -> str: ...

    def score(self, text: str) -> float: ...


class TrainParams(_Frozen):
    learning_rate: PositiveFloat
    epochs: PositiveInt
    batch_size: PositiveInt
    seed: int
    weight_decay: float = 0.01
    warmup_share: float = 0.1
    device: Literal["cpu", "cuda"] = "cpu"


class EpochStat(_Frozen):
    epoch: int
    train_loss: float
    validation_pr_auc: float


class TrainedModel(_Frozen):
    epochs: list[EpochStat]
    # The epoch whose weights were exported: the best PR-AUC on validation.
    best_epoch: int
    seconds: float
    # The library and version that trained it, for example "torch 2.15.0+cpu".
    stack: str = ""
    # Training texts longer than one 256-token chunk, cut to it.
    truncated: int


class ModelTrainer(Protocol):
    """Fine-tunes a base model and writes `fp32/` and `int8/` ONNX exports to `out_dir`
    (`train`; the real one is PyTorch)."""

    def train(
        self,
        base_dir: Path,
        train: Sequence[Note],
        validation: Sequence[Note],
        params: TrainParams,
        out_dir: Path,
    ) -> TrainedModel: ...
