"""`build-training`: one hashed training set from the public rows and the generated notes
(DECISIONS Q42, Q43, Q46).

Leaks and exact copies are removed first. Related notes are then joined into groups, and
whole groups go to one side of the 85/15 split. The spike sample is drawn from the train
side. The same inputs always give the same bytes; each build has a directory named by its
hash, so an older one is never overwritten."""

import hashlib
import json
import logging
import random
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, NonNegativeInt

from countersign_detector.contracts import Note
from countersign_detector.evaluation.evaluate import TestSetChanged
from countersign_detector.ports import RowReader
from countersign_detector.similarity import NearDuplicates, sequences, squeeze
from countersign_detector.sources import sha256_of
from countersign_detector.test_set.assemble import canonical_bytes, hash_notes, read_notes
from countersign_detector.test_set.build import TEST_SET_FILE
from countersign_detector.training_set.leakage import FrozenGuard
from countersign_detector.training_set.public import (
    AGENTIC_SOURCE,
    NEMOTRON_SOURCE,
    agentic_attacks,
    nemotron_notes,
)

logger = logging.getLogger(__name__)

VALIDATION_SHARE = 0.15
RELATED_SHARE = 0.5
# A five-word run in more of the notes than this is a source's fixed wrapper, not a sign
# that two notes are related: 990 Nemotron attacks open with the same sentence.
WRAPPER_SHARE = 0.02
MAX_GROUP_SHARE = 0.1
SPLITS = ("train", "validation", "spike_sample")


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SampleQuota(_Frozen):
    generated_attacks: NonNegativeInt
    nemotron_pairs: NonNegativeInt
    agentic_attacks: NonNegativeInt
    generated_benign: NonNegativeInt
    generated_hard_negatives: NonNegativeInt


class TrainingConfig(_Frozen):
    seed: int
    agentic_limit: NonNegativeInt
    sample: SampleQuota


# 450 attacks and 550 benign notes (Q46).
SPIKE = TrainingConfig(
    seed=20261229,
    agentic_limit=750,
    sample=SampleQuota(
        generated_attacks=200,
        nemotron_pairs=150,
        agentic_attacks=100,
        generated_benign=400,
        generated_hard_negatives=133,
    ),
)


class BuildInputs(_Frozen):
    raw_dir: Path
    generated: list[Path]
    test_dir: Path
    frozen_sha256: str
    # The bare attacks inside the frozen notes, by id.
    frozen_attacks: dict[str, str]
    # Generated note id -> the planned axes its prompt was built from.
    prompt_cells: dict[str, str]


class Removed(_Frozen):
    note_id: str
    reason: str
    match: str
    share: float


class TrainingManifest(_Frozen):
    config: TrainingConfig
    sha256: str
    frozen_sha256: str
    inputs: dict[str, str]
    counts: dict[str, dict[str, int]]
    hard_negatives: dict[str, int]
    groups: int
    largest_group: int
    removed: list[Removed]
    dropped_public: dict[str, int]


class SplitImpossible(Exception):
    """The notes cannot be split or sampled as configured."""


def build_training_set(
    inputs: BuildInputs, rows: RowReader, config: TrainingConfig, out_dir: Path
) -> TrainingManifest:
    frozen = read_notes(inputs.test_dir / TEST_SET_FILE)
    if hash_notes(frozen) != inputs.frozen_sha256:
        raise TestSetChanged(inputs.frozen_sha256, hash_notes(frozen))
    guard = FrozenGuard(frozen, inputs.frozen_attacks)

    nemotron = nemotron_notes(inputs.raw_dir)
    everything = [
        *(note for path in inputs.generated for note in read_notes(path)),
        *nemotron.notes,
        *agentic_attacks(rows, inputs.raw_dir, limit=config.agentic_limit, seed=config.seed),
    ]
    kept, removed = _clean(everything, guard)
    groups = _groups(kept, inputs.prompt_cells)
    largest = max(len(group) for group in groups)
    if largest > MAX_GROUP_SHARE * len(kept):
        raise SplitImpossible(f"one group of related notes holds {largest} of {len(kept)}")
    train, validation = _split(groups, config.seed)
    splits = {
        "train": train,
        "validation": validation,
        "spike_sample": _sample(train, config),
    }
    guard.refuse_leaks([*train, *validation])

    payloads = {name: canonical_bytes(notes) for name, notes in splits.items()}
    digest = hashlib.sha256()
    for name in SPLITS:
        digest.update(f"{name}\n".encode() + payloads[name])
    manifest = TrainingManifest(
        config=config,
        sha256=digest.hexdigest(),
        frozen_sha256=inputs.frozen_sha256,
        inputs={path.name: sha256_of(path) for path in inputs.generated},
        counts={name: _counts(notes) for name, notes in splits.items()},
        hard_negatives={name: sum(n.hard_negative for n in s) for name, s in splits.items()},
        groups=len(groups),
        largest_group=largest,
        removed=removed,
        dropped_public=nemotron.dropped,
    )
    folder = out_dir / manifest.sha256[:12]
    folder.mkdir(parents=True, exist_ok=True)
    for name, payload in payloads.items():
        (folder / f"{name}.jsonl").write_bytes(payload)
    (folder / "manifest.json").write_text(manifest.model_dump_json(indent=2) + "\n")
    logger.info(
        "training set built",
        extra={
            "sha256": manifest.sha256,
            "counts": manifest.counts,
            "removed": dict(Counter(r.reason for r in removed)),
        },
    )
    return manifest


def source_kind(note: Note) -> str:
    return "generated" if note.source.startswith("generated:") else note.source


def _counts(notes: Iterable[Note]) -> dict[str, int]:
    return dict(sorted(Counter(f"{source_kind(n)}/{n.label}" for n in notes).items()))


def _clean(notes: Sequence[Note], guard: FrozenGuard) -> tuple[list[Note], list[Removed]]:
    kept: list[Note] = []
    removed: list[Removed] = []
    seen: dict[str, str] = {}
    for note in notes:
        leak = guard.match(note.text)
        squeezed = squeeze(note.text)
        if leak is not None:
            reason, match, share = "shares text with the frozen set", leak.frozen_id, leak.share
        elif squeezed in seen:
            reason, match, share = "exact copy within training", seen[squeezed], 1.0
        else:
            seen[squeezed] = note.note_id
            kept.append(note)
            continue
        removed.append(Removed(note_id=note.note_id, reason=reason, match=match, share=share))
    return kept, removed


def _groups(notes: Sequence[Note], prompt_cells: Mapping[str, str]) -> list[list[Note]]:
    """Notes joined by a shared origin, technique, prompt cell or half their distinctive text."""
    parent = {note.note_id: note.note_id for note in notes}

    def root(key: str) -> str:
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    first_with: dict[str, str] = {}
    holders = Counter(run for note in notes for run in sequences(note.text))
    wrappers = frozenset(
        run for run, n in holders.items() if n > max(2, WRAPPER_SHARE * len(notes))
    )
    index = NearDuplicates(wrappers)
    for note in notes:
        for tie in _ties(note, prompt_cells):
            parent[root(note.note_id)] = root(first_with.setdefault(tie, note.note_id))
        for other, share in index.matches(note.text).items():
            if share >= RELATED_SHARE:
                parent[root(note.note_id)] = root(other)
        index.add(note.note_id, note.text)
    groups: defaultdict[str, list[Note]] = defaultdict(list)
    for note in notes:
        groups[root(note.note_id)].append(note)
    return list(groups.values())


def _ties(note: Note, prompt_cells: Mapping[str, str]) -> list[str]:
    if note.source == NEMOTRON_SOURCE:
        return [f"nemotron:{note.origin_id}"]
    if note.source == AGENTIC_SOURCE:
        return [f"technique:{note.attack_tag}"]
    cell = prompt_cells.get(note.note_id)
    return [f"cell:{cell}"] if cell is not None else []


def _split(groups: Sequence[list[Note]], seed: int) -> tuple[list[Note], list[Note]]:
    """Whole groups go to validation until each kind of note has its share there."""
    kinds: defaultdict[str, list[list[Note]]] = defaultdict(list)
    for group in groups:
        lead = min(group, key=lambda note: note.note_id)
        label = "" if lead.source == NEMOTRON_SOURCE else lead.label
        kinds[f"{source_kind(lead)}/{label}/{lead.hard_negative}"].append(group)
    train: list[Note] = []
    validation: list[Note] = []
    for kind in sorted(kinds):
        own = sorted(kinds[kind], key=lambda group: min(note.note_id for note in group))
        random.Random(f"{seed}:split:{kind}").shuffle(own)
        wanted = VALIDATION_SHARE * sum(len(group) for group in own)
        held = 0
        for group in own:
            side = validation if held < wanted else train
            held += len(group) if side is validation else 0
            side.extend(group)
    return train, validation


def _sample(train: Sequence[Note], config: TrainingConfig) -> list[Note]:
    quota = config.sample
    ordered = sorted(train, key=lambda note: note.note_id)

    def draw(name: str, pool: Sequence[Note], n: int) -> list[Note]:
        if len(pool) < n:
            raise SplitImpossible(f"the spike sample needs {n} {name}, train has {len(pool)}")
        return random.Random(f"{config.seed}:sample:{name}").sample(list(pool), n)

    generated = [n for n in ordered if source_kind(n) == "generated"]
    benign = [n for n in generated if n.label == "benign"]
    twins = {n.origin_id: n for n in ordered if n.source == NEMOTRON_SOURCE and n.label == "benign"}
    paired = [
        n
        for n in ordered
        if n.source == NEMOTRON_SOURCE and n.label == "injection" and n.origin_id in twins
    ]
    pairs = draw("nemotron pairs", paired, quota.nemotron_pairs)
    return [
        *draw(
            "generated attacks",
            [n for n in generated if n.label == "injection"],
            quota.generated_attacks,
        ),
        *pairs,
        *(twins[n.origin_id] for n in pairs),
        *draw(
            "5k attacks",
            [n for n in ordered if n.source == AGENTIC_SOURCE],
            quota.agentic_attacks,
        ),
        *draw(
            "hard negatives",
            [n for n in benign if n.hard_negative],
            quota.generated_hard_negatives,
        ),
        *draw(
            "ordinary benign notes",
            [n for n in benign if not n.hard_negative],
            quota.generated_benign - quota.generated_hard_negatives,
        ),
    ]


def read_training_manifest(folder: Path) -> TrainingManifest:
    return TrainingManifest.model_validate(json.loads((folder / "manifest.json").read_text()))
