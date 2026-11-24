"""Ports: the interfaces the pipeline uses to reach the outside world. Real adapters live
in `countersign_detector.adapters`; tests use fakes."""

from typing import Protocol

from pydantic import BaseModel, ConfigDict, NonNegativeInt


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
