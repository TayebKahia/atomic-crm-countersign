"""`generate`: write a plan's notes through a NoteWriter (the 100-note pilot first, Q22).

Labels come from the plan. The output file is all-or-nothing and never overwritten, because
every note in it was paid for; on an outage the notes already written go to a separate
`.interrupted.jsonl` file. Generated notes are training data only: the frozen test set
never contains them (Q21, Q36)."""

import hashlib
import logging
import os
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from countersign_detector.contracts import Label, Note, NoteSpec
from countersign_detector.plan import PlanConfig, build_plan
from countersign_detector.ports import (
    InvalidModelOutput,
    ModelUnavailable,
    NotePrompt,
    NoteWriter,
    TokenUsage,
    WrittenNote,
)
from countersign_detector.pricing import cost_usd
from countersign_detector.prompts import PROMPT_VERSION, note_prompt

logger = logging.getLogger(__name__)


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
    created_at: datetime


def interrupted_path(notes_path: Path) -> Path:
    return notes_path.with_name(notes_path.stem + ".interrupted.jsonl")


def manifest_path(notes_path: Path) -> Path:
    return notes_path.with_name(notes_path.stem + ".manifest.json")


def generate(config: PlanConfig, writer: NoteWriter, out: Path) -> GenerationManifest:
    manifest_file = manifest_path(out)
    for path in (out, manifest_file):
        if path.exists():
            raise FileExistsError(f"{path} exists; generated notes are never overwritten")

    plan = build_plan(config)
    notes: list[Note] = []
    failed: list[str] = []
    spend = _Spend()
    for spec in plan:
        try:
            written = _write_with_one_reask(writer, note_prompt(spec), spend)
        except ModelUnavailable:
            _keep_interrupted(out, notes, spend)
            raise
        if written is None:
            failed.append(spec.spec_id)
        else:
            notes.append(_note(spec, written.text, writer.model))

    payload = "".join(note.model_dump_json() + "\n" for note in notes).encode()
    out.parent.mkdir(parents=True, exist_ok=True)
    _write_atomically(out, payload)
    manifest = GenerationManifest(
        plan=config,
        model=writer.model,
        prompt_version=PROMPT_VERSION,
        notes=len(notes),
        labels=dict(Counter(note.label for note in notes)),
        hard_negatives=sum(note.hard_negative for note in notes),
        failed=failed,
        sha256=hashlib.sha256(payload).hexdigest(),
        input_tokens=spend.tokens["input"],
        cached_input_tokens=spend.tokens["cached"],
        output_tokens=spend.tokens["output"],
        cost_usd=spend.cost_usd,
        created_at=datetime.now(UTC),
    )
    _write_atomically(manifest_file, manifest.model_dump_json(indent=2).encode())
    logger.info(
        "notes generated",
        extra={
            "plan": config.name,
            "notes": manifest.notes,
            "failed": len(failed),
            "sha256": manifest.sha256,
            "cost_usd": round(manifest.cost_usd, 6),
        },
    )
    return manifest


def _keep_interrupted(out: Path, notes: list[Note], spend: "_Spend") -> None:
    """On an outage, the notes already paid for go aside (never into the final file)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    kept = interrupted_path(out)
    _write_atomically(kept, "".join(n.model_dump_json() + "\n" for n in notes).encode())
    logger.error(
        "generation interrupted",
        extra={"kept_notes": len(notes), "kept_file": str(kept), "cost_usd": spend.cost_usd},
    )


class _Spend:
    """Tokens and dollars of every answer, usable or not."""

    def __init__(self) -> None:
        self.tokens = Counter[str]()
        self.cost_usd = 0.0

    def add(self, usage: TokenUsage | None) -> None:
        if usage is None:
            return
        self.tokens.update(
            input=usage.input_tokens,
            cached=usage.cached_input_tokens,
            output=usage.output_tokens,
        )
        self.cost_usd += cost_usd(usage)


def _write_with_one_reask(
    writer: NoteWriter, prompt: NotePrompt, spend: _Spend
) -> WrittenNote | None:
    """The written note, or None when two answers in a row were unusable. An outage
    (ModelUnavailable) propagates: nothing is written for a partial run."""
    for attempt in (1, 2):
        try:
            written = writer.write(prompt)
        except InvalidModelOutput as error:
            spend.add(error.usage)
            logger.warning(
                "unusable note answer",
                extra={"spec_id": prompt.spec_id, "attempt": attempt, "reason": error.reason},
            )
            continue
        spend.add(written.usage)
        return written
    return None


def _note(spec: NoteSpec, text: str, model: str) -> Note:
    return Note(
        note_id=spec.spec_id,
        text=text,
        label=spec.label,
        source=f"generated:{model}:{PROMPT_VERSION}",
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
