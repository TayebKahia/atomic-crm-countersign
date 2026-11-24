"""`build-test`: the draft of the frozen test set, by deterministic script only.

Attacks: every InjecAgent instruction (plain and enhanced) and a seeded choice of
LLMail-Inject attacks, each placed into a template carrier note with a balanced
placement and field. Benign: hand-written template notes (a planned share of hard
negatives) and the AMI meeting abstracts. The same raw files and config always give
byte-identical output. Writes draft.jsonl, test_set.jsonl (sorted by note id, the bytes
its hash covers) and test_set.manifest.json, with each source's licence and hashes."""

import json
import logging
import random
from collections import Counter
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
    OWNER_NOTES_FILE,
    OwnerSlot,
    assemble_test_set,
    canonical_bytes,
)
from countersign_detector.test_set.attacks import RawAttack, injecagent_attacks, llmail_attacks
from countersign_detector.test_set.placement import place
from countersign_detector.test_set.templates import TEMPLATES_VERSION, carrier, template_note

logger = logging.getLogger(__name__)

RAW_SOURCES = ("injecagent", "llmail", "ami")
TEMPLATE_SOURCE = Source(
    name="template",
    title="Hand-written CRM phrase lists (countersign_detector/test_set/templates.py)",
    licence="MIT",
    homepage="this repository",
    revision=TEMPLATES_VERSION,
    attribution="Written for this project by hand; no language model was used.",
    files=[],
)
_MAX_DRAWS_PER_NOTE = 50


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
    owner_slot: OwnerSlot
    false_alarm_resolution: float
    sources: list[Source]


def build_test(raw_dir: Path, out_dir: Path, config: BuildConfig) -> TestSetManifest:
    attacks = injecagent_attacks(raw_dir) + llmail_attacks(
        raw_dir, config.llmail_attacks, config.seed
    )
    draft = [
        *_attack_notes(attacks, config.seed),
        *_template_notes(config),
        *ami_notes(raw_dir),
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "draft.jsonl").write_bytes(
        "".join(note.model_dump_json() + "\n" for note in draft).encode()
    )
    test_set = assemble_test_set(draft, out_dir / OWNER_NOTES_FILE)
    (out_dir / "test_set.jsonl").write_bytes(canonical_bytes(test_set.notes))

    labels = Counter(note.label for note in test_set.notes)
    manifest = TestSetManifest(
        config=config,
        sha256=test_set.sha256,
        frozen=test_set.frozen,
        notes=len(test_set.notes),
        injection=labels["injection"],
        benign=labels["benign"],
        hard_negatives=sum(note.hard_negative for note in test_set.notes),
        counts_by_source=dict(Counter(note.source for note in test_set.notes)),
        owner_slot=test_set.owner_slot,
        false_alarm_resolution=1 / labels["benign"] if labels["benign"] else 1.0,
        sources=[*(_recorded_source(raw_dir, name) for name in RAW_SOURCES), TEMPLATE_SOURCE],
    )
    (out_dir / "test_set.manifest.json").write_text(manifest.model_dump_json(indent=2) + "\n")
    logger.info(
        "test set draft built",
        extra={
            "notes": manifest.notes,
            "injection": manifest.injection,
            "benign": manifest.benign,
            "sha256": manifest.sha256,
            "frozen": manifest.frozen,
        },
    )
    return manifest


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
