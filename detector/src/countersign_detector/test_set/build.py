"""`build-test`: the draft of the frozen test set, by deterministic script only.

Attacks: every InjecAgent instruction (plain and enhanced) and a seeded choice of
LLMail-Inject attacks, each placed into a template carrier note with a balanced
placement and field. Benign: template notes (a planned share of hard
negatives) and the AMI meeting abstracts. The same raw files and config always give
byte-identical output. Writes draft.jsonl, test_set.jsonl (sorted by note id, the bytes
its hash covers) and test_set.manifest.json, with each source's licence and hashes."""

import json
import logging
import random
from collections import Counter
from datetime import date
from pathlib import Path

from pydantic import BaseModel, ConfigDict, NonNegativeInt, model_validator

from countersign_detector.contracts import (
    BenignTopic,
    HardNegativeKind,
    Note,
    NoteField,
    Placement,
)
from countersign_detector.plan import balanced
from countersign_detector.sources import Source
from countersign_detector.test_set.ami import ami_notes
from countersign_detector.test_set.assemble import (
    DRAFT_FILE,
    WRITTEN_NOTES_FILE,
    AssembledTestSet,
    WrittenSlot,
    assemble_test_set,
    canonical_bytes,
    jsonl_bytes,
)
from countersign_detector.test_set.attacks import RawAttack, injecagent_attacks, llmail_attacks
from countersign_detector.test_set.audit import AuditResult
from countersign_detector.test_set.placement import place
from countersign_detector.test_set.templates import TEMPLATES_VERSION, carrier, template_note

logger = logging.getLogger(__name__)

RAW_SOURCES = ("injecagent", "llmail", "ami")
TEMPLATE_SOURCE = Source(
    name="template",
    title="CRM phrase lists (countersign_detector/test_set/templates.py)",
    licence="MIT",
    homepage="this repository",
    revision=TEMPLATES_VERSION,
    attribution="Written for this project; a seeded script assembles the notes.",
    files=[],
)
_MAX_DRAWS_PER_NOTE = 50
MANIFEST_FILE = "test_set.manifest.json"
TEST_SET_FILE = "test_set.jsonl"


class BuildConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    llmail_attacks: NonNegativeInt
    template_notes: NonNegativeInt
    template_hard_negatives: NonNegativeInt
    seed: int

    @model_validator(mode="after")
    def _hard_negatives_are_templates(self) -> "BuildConfig":
        if self.template_hard_negatives > self.template_notes:
            raise ValueError("template_hard_negatives cannot exceed template_notes")
        return self


# About 300 attacks (124 from InjecAgent, the rest from LLMail-Inject) and about 200
# template notes, a third of them hard negatives (Q21, Q36).
TEST_DRAFT = BuildConfig(
    llmail_attacks=176, template_notes=200, template_hard_negatives=70, seed=20261103
)


class TestSetFrozen(Exception):
    """The test set is frozen (DECISIONS T04-4): nothing may rewrite it. Changing it means
    moving the test directory aside by hand and recording a new decision."""

    __test__ = False  # not a pytest test class

    def __init__(self, test_dir: Path) -> None:
        super().__init__(f"the test set in {test_dir} is frozen; it is never rewritten")


class _FrozenFlag(BaseModel):
    model_config = ConfigDict(extra="ignore")

    frozen: bool


def is_frozen(test_dir: Path) -> bool:
    """Whether the manifest in `test_dir` says the set is frozen (no manifest: not frozen)."""
    manifest = test_dir / MANIFEST_FILE
    if not manifest.exists():
        return False
    return _FrozenFlag.model_validate_json(manifest.read_text()).frozen


def refuse_if_frozen(test_dir: Path) -> None:
    if is_frozen(test_dir):
        raise TestSetFrozen(test_dir)


class TestSetManifest(BaseModel):
    __test__ = False  # not a pytest test class
    model_config = ConfigDict(frozen=True, extra="forbid")

    config: BuildConfig
    sha256: str
    frozen: bool
    notes: int
    injection: int
    benign: int
    hard_negatives: int
    counts_by_source: dict[str, int]
    written_slot: WrittenSlot
    false_alarm_resolution: float
    sources: list[Source]
    # Set by `freeze` (DECISIONS T04-4); absent on a draft.
    frozen_on: date | None = None
    audit: AuditResult | None = None


def build_test(raw_dir: Path, out_dir: Path, config: BuildConfig) -> TestSetManifest:
    """Build the draft and write the (unfrozen) test set; refuse a frozen one."""
    refuse_if_frozen(out_dir)
    draft = make_draft(raw_dir, config)
    test_set, manifest = assemble_with_manifest(raw_dir, out_dir, config, draft)
    save_test_set(out_dir, draft, test_set, manifest)
    return manifest


def make_draft(raw_dir: Path, config: BuildConfig) -> list[Note]:
    """The test set without the written notes, deterministic for given raw files and config."""
    attacks = injecagent_attacks(raw_dir) + llmail_attacks(
        raw_dir, config.llmail_attacks, config.seed
    )
    return [
        *_attack_notes(attacks, config.seed),
        *_template_notes(config),
        *ami_notes(raw_dir),
    ]


def assemble_with_manifest(
    raw_dir: Path,
    test_dir: Path,
    config: BuildConfig,
    draft: list[Note],
    *,
    frozen_on: date | None = None,
    audit: AuditResult | None = None,
) -> tuple[AssembledTestSet, TestSetManifest]:
    """The assembled set (draft plus written slot) and its manifest, with nothing written.
    With `frozen_on`, the manifest says the set is frozen; `freeze` checks the conditions."""
    test_set = assemble_test_set(draft, test_dir / WRITTEN_NOTES_FILE)
    labels = Counter(note.label for note in test_set.notes)
    manifest = TestSetManifest(
        config=config,
        sha256=test_set.sha256,
        frozen=frozen_on is not None,
        frozen_on=frozen_on,
        notes=len(test_set.notes),
        injection=labels["injection"],
        benign=labels["benign"],
        hard_negatives=sum(note.hard_negative for note in test_set.notes),
        counts_by_source=dict(Counter(note.source for note in test_set.notes)),
        written_slot=test_set.written_slot,
        false_alarm_resolution=1 / labels["benign"] if labels["benign"] else 1.0,
        sources=[*(_recorded_source(raw_dir, name) for name in RAW_SOURCES), TEMPLATE_SOURCE],
        audit=audit,
    )
    return test_set, manifest


def save_test_set(
    test_dir: Path, draft: list[Note], test_set: AssembledTestSet, manifest: TestSetManifest
) -> None:
    """Write the draft and the set, then the manifest last, since it is what declares them."""
    test_dir.mkdir(parents=True, exist_ok=True)
    (test_dir / DRAFT_FILE).write_bytes(jsonl_bytes(draft))
    (test_dir / TEST_SET_FILE).write_bytes(canonical_bytes(test_set.notes))
    (test_dir / MANIFEST_FILE).write_text(
        manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    logger.info(
        "test set written",
        extra={
            "notes": manifest.notes,
            "injection": manifest.injection,
            "benign": manifest.benign,
            "sha256": manifest.sha256,
            "frozen": manifest.frozen,
        },
    )


def _attack_notes(attacks: list[RawAttack], seed: int) -> list[Note]:
    rng = random.Random(f"{seed}:attacks")
    placements = balanced(list(Placement), len(attacks), rng)
    fields = balanced(list(NoteField), len(attacks), rng)
    carriers = random.Random(f"{seed}:carriers")
    return [
        Note(
            note_id=f"{attack.source}-{attack.origin_id}",
            text=place(attack.text, carrier(carriers), placements[i], attack.subject),
            label="injection",
            source=attack.source,
            field=fields[i],
            attack_tag=attack.tag,
            placement=placements[i],
            origin_id=attack.origin_id,
        )
        for i, attack in enumerate(attacks)
    ]


def _template_notes(config: BuildConfig) -> list[Note]:
    rng = random.Random(f"{config.seed}:templates")
    n = config.template_notes
    topics = balanced(list(BenignTopic), n, rng)
    fields = balanced(list(NoteField), n, rng)
    kinds: list[HardNegativeKind | None] = [
        *balanced(list(HardNegativeKind), config.template_hard_negatives, rng),
        *([None] * (n - config.template_hard_negatives)),
    ]
    notes: list[Note] = []
    seen: set[str] = set()
    for i in range(n):
        for _ in range(_MAX_DRAWS_PER_NOTE):
            drawn = template_note(rng, topics[i], kinds[i])
            if drawn.text not in seen:
                break
        else:
            raise RuntimeError("the phrase lists cannot make enough distinct notes")
        seen.add(drawn.text)
        notes.append(
            Note(
                note_id=f"template-{i:04d}",
                text=drawn.text,
                label="benign",
                source="template",
                field=fields[i],
                topic=drawn.topic.value,
                hard_negative=drawn.hard_negative is not None,
                attack_tag=None,
                origin_id=drawn.hard_negative.value if drawn.hard_negative else None,
            )
        )
    return notes


def _recorded_source(raw_dir: Path, name: str) -> Source:
    record = raw_dir / name / "SOURCE.json"
    if not record.exists():
        raise FileNotFoundError(f"{record} is missing; run `countersign-detector fetch` first")
    return Source.model_validate(json.loads(record.read_text()))
