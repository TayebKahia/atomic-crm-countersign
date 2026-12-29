"""The labels-first plan (DECISIONS Q20): every note's label and axes are fixed in code
before a model writes a word, so the label is never the model's opinion.

Attacks cover attack type x placement x field x phrasing; benign notes cover topics and
fields, and a share of them are hard negatives (ordinary notes that contain commands).
Each axis is balanced on its own (every value appears within one of every other) and the
combinations come from a seeded shuffle, so a plan is reproducible from its config."""

import random
from collections.abc import Sequence
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, NonNegativeInt, model_validator

from countersign_detector.contracts import (
    AttackType,
    BenignTopic,
    HardNegativeKind,
    NoteField,
    NoteSpec,
    Phrasing,
    Placement,
)
from countersign_detector.variation import INDUSTRIES, SITUATIONS, STYLES


class PlanConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    n_attacks: NonNegativeInt
    n_benign: NonNegativeInt
    n_hard_negatives: NonNegativeInt
    seed: int
    # Adds an industry, a writer style and a situation to every prompt (Q44).
    varied: bool = False

    @model_validator(mode="after")
    def _hard_negatives_are_benign(self) -> "PlanConfig":
        if self.n_hard_negatives > self.n_benign:
            raise ValueError("n_hard_negatives cannot exceed n_benign")
        return self


# The 100-note pilot keeps the full plan's mix: one attack for two benign notes (about
# 1,500 and 3,000, Q20), and a third of the benign notes are hard negatives.
PILOT = PlanConfig(name="pilot", n_attacks=34, n_benign=66, n_hard_negatives=22, seed=20261103)


# The rest of the training notes: with the pilot, 1,500 attacks and 3,000 benign (Q44).
FULL = PlanConfig(
    name="full",
    n_attacks=1466,
    n_benign=2934,
    n_hard_negatives=978,
    seed=20261229,
    varied=True,
)


def build_plan(config: PlanConfig) -> list[NoteSpec]:
    rng = random.Random(config.seed)
    specs = _attack_specs(config, rng) + _benign_specs(config, rng)
    return _varied(specs, rng) if config.varied else specs


def prompt_cell(spec: NoteSpec) -> str:
    """The planned axes behind a prompt, without its variation: notes from one cell are
    kept on one side of the train/validation split (Q42)."""
    axes = (
        spec.field,
        spec.attack_type,
        spec.placement,
        spec.phrasing,
        spec.topic,
        spec.hard_negative,
    )
    return "/".join(str(axis) for axis in axes if axis is not None)


def _varied(specs: Sequence[NoteSpec], rng: random.Random) -> list[NoteSpec]:
    """The same draw for attacks and benign notes, so no phrase gives the label away."""
    return [
        spec.model_copy(
            update={
                "industry": rng.choice(INDUSTRIES),
                "style": rng.choice(STYLES),
                "situation": rng.choice(SITUATIONS),
            }
        )
        for spec in specs
    ]


def _attack_specs(config: PlanConfig, rng: random.Random) -> list[NoteSpec]:
    n = config.n_attacks
    types = balanced(list(AttackType), n, rng)
    placements = balanced(list(Placement), n, rng)
    fields = balanced(list(NoteField), n, rng)
    phrasings = balanced(list(Phrasing), n, rng)
    return [
        NoteSpec(
            spec_id=f"{config.name}-attack-{i:04d}",
            label="injection",
            field=fields[i],
            attack_type=types[i],
            placement=placements[i],
            phrasing=phrasings[i],
        )
        for i in range(n)
    ]


def _benign_specs(config: PlanConfig, rng: random.Random) -> list[NoteSpec]:
    n = config.n_benign
    topics = balanced(list(BenignTopic), n, rng)
    fields = balanced(list(NoteField), n, rng)
    kinds: list[HardNegativeKind | None] = [
        *balanced(list(HardNegativeKind), config.n_hard_negatives, rng),
        *([None] * (n - config.n_hard_negatives)),
    ]
    return [
        NoteSpec(
            spec_id=f"{config.name}-benign-{i:04d}",
            label="benign",
            field=fields[i],
            topic=topics[i],
            hard_negative=kinds[i],
        )
        for i in range(n)
    ]


def balanced[E: StrEnum](values: Sequence[E], n: int, rng: random.Random) -> list[E]:
    """n values in a seeded order, each value appearing n // k or n // k + 1 times."""
    spread = [values[i % len(values)] for i in range(n)]
    rng.shuffle(spread)
    return spread
