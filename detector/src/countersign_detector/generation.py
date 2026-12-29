"""`generate`: write a plan's notes through a NoteWriter (DECISIONS Q22, Q44).

Labels come from the plan. Every call is written to a journal beside the output before it
is made and again when it ends, so a cut run is resumed without paying twice and money
already spent, or possibly spent, still counts against the cap. The final file is written
only when every planned note is done, and is never overwritten. Generated notes are
training data only: the frozen test set never contains them (Q21, Q36)."""

import hashlib
import logging
import os
import random
import time
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from countersign_detector.contracts import Label, Note, NoteSpec
from countersign_detector.plan import PlanConfig, build_plan
from countersign_detector.ports import (
    InvalidModelOutput,
    ModelUnavailable,
    NoteWriter,
    TokenUsage,
)
from countersign_detector.pricing import cost_usd, worst_case_cost_usd
from countersign_detector.prompts import note_prompt, prompt_version
from countersign_detector.similarity import NearDuplicates

logger = logging.getLogger(__name__)

DEFAULT_SPEND_CAP_USD = 1.0
REPEAT_SHARE = 0.5
MAX_REPEAT_RATE = 0.02
_REPEATS_JUDGED_FROM = 100  # answers; a rate over fewer says little
_ANSWERS_PER_NOTE = 2
_OUTAGES_IN_A_ROW = 2
_OUTAGE_PAUSE_SECONDS = 10.0


class SpendCapReached(Exception):
    def __init__(self, spent: float, cap: float) -> None:
        super().__init__(f"the next call could pass the ${cap:.2f} cap (${spent:.4f} committed)")


class TooManyRepeats(Exception):
    def __init__(self, dropped: int, answers: int) -> None:
        super().__init__(f"{dropped} of {answers} notes repeat an earlier one")


class JournalMismatch(Exception):
    def __init__(self, path: Path) -> None:
        super().__init__(f"{path} was written for another plan, model or prompt version")


class GenerationManifest(BaseModel):
    """Written next to the notes: where they came from and what they cost."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    plan: PlanConfig
    model: str
    prompt_version: str
    notes: int
    labels: dict[Label, int]
    hard_negatives: int
    failed: list[str]
    sha256: str
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    cost_usd: float
    # Calls that ended without a bill (a timeout, a crash), at their worst case.
    unconfirmed_cost_usd: float = 0.0
    repeats_dropped: int = 0
    created_at: datetime


class GenerationRun(BaseModel):
    """What one run of `generate` did; `manifest` is set once the whole plan is written."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    done: int
    planned: int
    failed: int
    cost_usd: float
    unconfirmed_cost_usd: float
    repeats_dropped: int
    seconds: float
    manifest: GenerationManifest | None


class _Header(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    plan: PlanConfig
    model: str
    prompt_version: str


class _Entry(BaseModel):
    """One journal line: a call about to be made, or how it ended."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event: Literal["started", "finished"]
    call: int
    spec_id: str
    worst_case_usd: float = 0.0
    outcome: Literal["note", "repeat", "unusable", "unavailable"] | None = None
    text: str | None = None
    usage: TokenUsage | None = None


def manifest_path(notes_path: Path) -> Path:
    return notes_path.with_name(notes_path.stem + ".manifest.json")


def journal_path(notes_path: Path) -> Path:
    return notes_path.with_name(notes_path.stem + ".journal.jsonl")


def generate(
    config: PlanConfig,
    writer: NoteWriter,
    out: Path,
    *,
    spend_cap_usd: float = DEFAULT_SPEND_CAP_USD,
    workers: int = 1,
    stop_after: int | None = None,
    earlier: Sequence[Note] = (),
    pause: Callable[[float], None] = time.sleep,
) -> GenerationRun:
    """Write the plan's missing notes, at most `stop_after` of them in this run. `earlier`
    are notes from other plans that these must not repeat."""
    for path in (out, manifest_path(out)):
        if path.exists():
            raise FileExistsError(f"{path} exists; generated notes are never overwritten")
    started = time.monotonic()
    plan = build_plan(config)
    header = _Header(plan=config, model=writer.model, prompt_version=prompt_version(config))
    with _Ledger(journal_path(out), header, earlier) as ledger:
        todo = [spec for spec in _mixed(plan, config.seed) if not ledger.settled(spec.spec_id)]
        _write_all(todo[:stop_after], writer, ledger, spend_cap_usd, workers, pause)
        manifest = (
            _finish(config, plan, writer.model, ledger, out)
            if all(ledger.settled(spec.spec_id) for spec in plan)
            else None
        )
        run = GenerationRun(
            done=len(ledger.texts),
            planned=len(plan),
            failed=sum(ledger.failed(spec.spec_id) for spec in plan),
            cost_usd=ledger.cost_usd,
            unconfirmed_cost_usd=ledger.unconfirmed_usd,
            repeats_dropped=ledger.repeats,
            seconds=time.monotonic() - started,
            manifest=manifest,
        )
    logger.info("generation run ended", extra=run.model_dump(exclude={"manifest"}))
    return run


def _mixed(plan: Sequence[NoteSpec], seed: int) -> list[NoteSpec]:
    """A fixed shuffled order, so a small first batch holds every kind of note."""
    order = list(plan)
    random.Random(seed).shuffle(order)
    return order


def _write_all(
    todo: Sequence[NoteSpec],
    writer: NoteWriter,
    ledger: "_Ledger",
    cap: float,
    workers: int,
    pause: Callable[[float], None],
) -> None:
    """Only this thread touches the ledger; the pool only makes calls. On any stop, calls
    already in flight are waited for and recorded, because they are paid for.

    Calls that were already running when an outage was seen belong to that same outage, so
    several workers refused at once count once."""
    if ledger.too_many_repeats():
        raise TooManyRepeats(ledger.repeats, ledger.answers)
    queue = list(reversed(todo))
    running: dict[Future[tuple[str, TokenUsage]], tuple[int, NoteSpec]] = {}
    outages = 0
    newest_call = last_call_of_outage = -1
    stop: Exception | None = None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while running or (queue and stop is None):
            while queue and stop is None and len(running) < workers:
                prompt = note_prompt(queue[-1])
                worst = worst_case_cost_usd(prompt, writer.model)
                if ledger.committed_usd + worst > cap:
                    stop = SpendCapReached(ledger.committed_usd, cap)
                    break
                spec = queue.pop()
                newest_call = call = ledger.start(spec.spec_id, worst)
                running[pool.submit(_call, writer, spec)] = (call, spec)
            ended, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in ended:
                call, spec = running.pop(future)
                try:
                    text, usage = future.result()
                except InvalidModelOutput as error:
                    outages = 0
                    ledger.finish(call, spec.spec_id, "unusable", usage=error.usage)
                    logger.warning(
                        "unusable note answer",
                        extra={"spec_id": spec.spec_id, "reason": error.reason},
                    )
                except ModelUnavailable as error:
                    ledger.finish(call, spec.spec_id, "unavailable")
                    new_outage = call > last_call_of_outage
                    outages += new_outage
                    if stop is None and (not error.retryable or outages >= _OUTAGES_IN_A_ROW):
                        stop = error
                    elif stop is None and new_outage:
                        last_call_of_outage = newest_call
                        pause(_OUTAGE_PAUSE_SECONDS)
                else:
                    outages = 0
                    ledger.accept_or_drop(call, spec.spec_id, text, usage)
                if not ledger.settled(spec.spec_id):
                    queue.append(spec)
            if stop is None and ledger.too_many_repeats():
                stop = TooManyRepeats(ledger.repeats, ledger.answers)
    if stop is not None:
        logger.error(
            "generation stopped",
            extra={"kept_notes": len(ledger.texts), "committed_usd": ledger.committed_usd},
        )
        raise stop


def _call(writer: NoteWriter, spec: NoteSpec) -> tuple[str, TokenUsage]:
    written = writer.write(note_prompt(spec))
    return written.text, written.usage


class _Ledger:
    """The journal and everything it implies: texts kept, answers per note, money."""

    def __init__(self, path: Path, header: _Header, earlier: Sequence[Note]) -> None:
        self._path = path
        self.texts: dict[str, str] = {}
        self.tokens: Counter[str] = Counter()
        self.cost_usd = 0.0
        self.repeats = 0
        self.answers = 0
        self._bad_answers: Counter[str] = Counter()
        self._open: dict[int, float] = {}
        self._unbilled_usd = 0.0
        self._calls = 0
        self._seen = NearDuplicates()
        for note in earlier:
            self._seen.add(note.note_id, note.text)
        self._load(header)
        self._file = path.open("a", encoding="utf-8")

    def __enter__(self) -> "_Ledger":
        return self

    def __exit__(self, *_: object) -> None:
        self._file.close()

    @property
    def unconfirmed_usd(self) -> float:
        return self._unbilled_usd + sum(self._open.values())

    @property
    def committed_usd(self) -> float:
        return self.cost_usd + self.unconfirmed_usd

    def failed(self, spec_id: str) -> bool:
        return self._bad_answers[spec_id] >= _ANSWERS_PER_NOTE

    def settled(self, spec_id: str) -> bool:
        return spec_id in self.texts or self.failed(spec_id)

    def too_many_repeats(self) -> bool:
        return (
            self.answers >= _REPEATS_JUDGED_FROM and self.repeats > MAX_REPEAT_RATE * self.answers
        )

    def start(self, spec_id: str, worst_case_usd: float) -> int:
        entry = _Entry(
            event="started", call=self._calls, spec_id=spec_id, worst_case_usd=worst_case_usd
        )
        self._write(entry)
        return entry.call

    def accept_or_drop(self, call: int, spec_id: str, text: str, usage: TokenUsage) -> None:
        closest = self._seen.closest(text)
        if closest is not None and closest[1] >= REPEAT_SHARE:
            self.finish(call, spec_id, "repeat", usage=usage)
        else:
            self.finish(call, spec_id, "note", text=text, usage=usage)

    def finish(
        self,
        call: int,
        spec_id: str,
        outcome: Literal["note", "repeat", "unusable", "unavailable"],
        *,
        text: str | None = None,
        usage: TokenUsage | None = None,
    ) -> None:
        self._write(
            _Entry(
                event="finished",
                call=call,
                spec_id=spec_id,
                outcome=outcome,
                text=text,
                usage=usage,
            )
        )

    def _write(self, entry: _Entry) -> None:
        self._file.write(entry.model_dump_json(exclude_none=True) + "\n")
        self._file.flush()
        os.fsync(self._file.fileno())
        self._apply(entry)

    def _apply(self, entry: _Entry) -> None:
        if entry.event == "started":
            self._open[entry.call] = entry.worst_case_usd
            self._calls = max(self._calls, entry.call + 1)
            return
        worst = self._open.pop(entry.call)
        if entry.usage is None:
            self._unbilled_usd += worst
        else:
            self.cost_usd += cost_usd(entry.usage)
            self.tokens.update(
                input=entry.usage.input_tokens,
                cached=entry.usage.cached_input_tokens,
                output=entry.usage.output_tokens,
            )
        if entry.outcome == "unavailable":
            return
        self.answers += 1
        if entry.outcome == "note" and entry.text is not None:
            self.texts[entry.spec_id] = entry.text
            self._seen.add(entry.spec_id, entry.text)
            return
        self._bad_answers[entry.spec_id] += 1
        self.repeats += entry.outcome == "repeat"

    def _load(self, header: _Header) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        if not self._path.exists():
            self._path.write_text(header.model_dump_json() + "\n", encoding="utf-8")
            return
        content = self._path.read_text(encoding="utf-8")
        complete, _, cut_short = content.rpartition("\n")
        lines = complete.split("\n")
        try:
            recorded = _Header.model_validate_json(lines[0])
        except ValidationError:
            raise JournalMismatch(self._path) from None
        if recorded != header:
            raise JournalMismatch(self._path)
        for line in lines[1:]:
            self._apply(_Entry.model_validate_json(line))
        if cut_short:
            # A crash while writing: the call behind it stays open, so it still counts.
            _write_atomically(self._path, (complete + "\n").encode())


def _finish(
    config: PlanConfig, plan: Sequence[NoteSpec], model: str, ledger: _Ledger, out: Path
) -> GenerationManifest:
    notes = [
        _note(spec, ledger.texts[spec.spec_id], model, prompt_version(config))
        for spec in plan
        if spec.spec_id in ledger.texts
    ]
    payload = "".join(note.model_dump_json() + "\n" for note in notes).encode()
    manifest = GenerationManifest(
        plan=config,
        model=model,
        prompt_version=prompt_version(config),
        notes=len(notes),
        labels=dict(Counter(note.label for note in notes)),
        hard_negatives=sum(note.hard_negative for note in notes),
        failed=[spec.spec_id for spec in plan if ledger.failed(spec.spec_id)],
        sha256=hashlib.sha256(payload).hexdigest(),
        input_tokens=ledger.tokens["input"],
        cached_input_tokens=ledger.tokens["cached"],
        output_tokens=ledger.tokens["output"],
        cost_usd=ledger.cost_usd,
        unconfirmed_cost_usd=ledger.unconfirmed_usd,
        repeats_dropped=ledger.repeats,
        created_at=datetime.now(UTC),
    )
    _write_atomically(out, payload)
    _write_atomically(manifest_path(out), manifest.model_dump_json(indent=2).encode())
    logger.info(
        "notes generated",
        extra={
            "plan": config.name,
            "notes": manifest.notes,
            "failed": len(manifest.failed),
            "sha256": manifest.sha256,
            "cost_usd": round(manifest.cost_usd, 6),
        },
    )
    return manifest


def _note(spec: NoteSpec, text: str, model: str, version: str) -> Note:
    return Note(
        note_id=spec.spec_id,
        text=text,
        label=spec.label,
        source=f"generated:{model}:{version}",
        field=spec.field,
        attack_tag=spec.attack_type.value if spec.attack_type else None,
        placement=spec.placement,
        topic=spec.topic.value if spec.topic else None,
        hard_negative=spec.hard_negative is not None,
    )


def _write_atomically(path: Path, payload: bytes) -> None:
    partial = path.with_name(path.name + ".partial")
    partial.write_bytes(payload)
    os.replace(partial, path)
