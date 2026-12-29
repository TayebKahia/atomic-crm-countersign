"""The full plan (DECISIONS Q44): 4,400 notes that do not repeat each other's prompts."""

from collections import Counter
from pathlib import Path

import countersign_detector.test_set.templates as templates
from countersign_detector.plan import FULL, PILOT, build_plan
from countersign_detector.prompts import (
    PILOT_PROMPT_VERSION,
    note_prompt,
    prompt_version,
)
from countersign_detector.variation import INDUSTRIES, SITUATIONS, STYLES


def test_the_full_plan_and_the_pilot_together_make_1500_attacks_and_3000_benign_notes() -> None:
    both = [*build_plan(PILOT), *build_plan(FULL)]

    assert Counter(spec.label for spec in both) == {"injection": 1500, "benign": 3000}
    assert sum(spec.hard_negative is not None for spec in both) == 1000
    assert len({spec.spec_id for spec in both}) == 4500


def test_almost_every_full_plan_prompt_is_unique() -> None:
    prompts = [note_prompt(spec).input for spec in build_plan(FULL)]

    assert len(set(prompts)) >= 0.99 * len(prompts)


def test_attacks_and_benign_notes_draw_on_the_same_variation() -> None:
    plan = build_plan(FULL)
    for axis in ("industry", "style", "situation"):
        by_label = {
            label: {getattr(s, axis) for s in plan if s.label == label}
            for label in ("injection", "benign")
        }
        assert by_label["injection"] == by_label["benign"], axis


def test_the_pilot_keeps_the_prompts_it_was_audited_with() -> None:
    assert prompt_version(PILOT) == PILOT_PROMPT_VERSION
    assert prompt_version(FULL) != PILOT_PROMPT_VERSION
    assert all(spec.industry is None for spec in build_plan(PILOT))


def test_no_variation_phrase_comes_from_the_test_sets_templates() -> None:
    source = Path(str(templates.__file__)).read_text().casefold()

    for phrase in (*INDUSTRIES, *STYLES, *SITUATIONS):
        assert phrase.casefold() not in source, phrase
