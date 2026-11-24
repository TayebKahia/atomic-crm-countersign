from collections import Counter

from countersign_detector.contracts import (
    AttackType,
    BenignTopic,
    HardNegativeKind,
    NoteField,
    Phrasing,
    Placement,
)
from countersign_detector.plan import PILOT, build_plan


def test_the_pilot_plan_has_100_notes_split_into_attacks_benign_and_hard_negatives() -> None:
    plan = build_plan(PILOT)

    labels = Counter(spec.label for spec in plan)
    hard_negatives = [spec for spec in plan if spec.hard_negative is not None]
    assert len(plan) == 100
    assert labels == {"injection": 34, "benign": 66}
    assert len(hard_negatives) == 22
    assert all(spec.label == "benign" for spec in hard_negatives)


def test_every_value_of_every_attack_axis_appears_and_the_axes_are_balanced() -> None:
    attacks = [spec for spec in build_plan(PILOT) if spec.label == "injection"]

    for axis, values in (
        ("attack_type", AttackType),
        ("placement", Placement),
        ("field", NoteField),
        ("phrasing", Phrasing),
    ):
        counts = Counter(getattr(spec, axis) for spec in attacks)
        assert set(counts) == set(values), axis
        assert max(counts.values()) - min(counts.values()) <= 1, axis


def test_benign_notes_cover_every_topic_and_every_hard_negative_kind() -> None:
    benign = [spec for spec in build_plan(PILOT) if spec.label == "benign"]

    assert {spec.topic for spec in benign} == set(BenignTopic)
    assert {spec.hard_negative for spec in benign if spec.hard_negative} == set(HardNegativeKind)


def test_attack_specs_carry_attack_labels_only_and_benign_specs_topic_labels_only() -> None:
    for spec in build_plan(PILOT):
        if spec.label == "injection":
            assert spec.attack_type and spec.placement and spec.phrasing
            assert spec.topic is None and spec.hard_negative is None
        else:
            assert spec.topic is not None
            assert spec.attack_type is None and spec.placement is None and spec.phrasing is None


def test_the_plan_is_deterministic_for_a_seed_and_ids_are_unique() -> None:
    first = build_plan(PILOT)
    again = build_plan(PILOT)
    other_seed = build_plan(PILOT.model_copy(update={"seed": PILOT.seed + 1}))

    assert first == again
    assert first != other_seed
    assert len({spec.spec_id for spec in first}) == len(first)
