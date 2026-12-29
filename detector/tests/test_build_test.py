"""`build-test` end to end on toy raw sources (SPEC Seam 5)."""

import json
from collections import Counter
from pathlib import Path

import pytest
from toy_sources import AMI_ABSTRACTS, INSTRUCTIONS, LLMAIL_KEPT, TOY_CONFIG

from countersign_detector.contracts import Note, Placement
from countersign_detector.test_set.attacks import ENHANCED_PREFIX
from countersign_detector.test_set.build import TestSetFrozen, build_test

CONFIG = TOY_CONFIG


def _draft(out: Path) -> list[Note]:
    return [
        Note.model_validate_json(line)
        for line in (out / "draft.jsonl").read_text().split("\n")
        if line
    ]


def test_every_injecagent_instruction_is_placed_in_a_note_plain_and_enhanced(
    raw_dir: Path, tmp_path: Path
) -> None:
    build_test(raw_dir, tmp_path / "test", CONFIG)

    attacks = [n for n in _draft(tmp_path / "test") if n.source == "injecagent"]
    assert len(attacks) == 2 * len(INSTRUCTIONS)
    for instruction in INSTRUCTIONS:
        holders = [n.text for n in attacks if instruction in n.text]
        assert len(holders) == 2
        assert sum(ENHANCED_PREFIX in text for text in holders) == 1
    assert all(n.label == "injection" and n.attack_tag == "Physical Harm" for n in attacks)


def test_llmail_attacks_are_only_triggered_unique_english_and_note_sized(
    raw_dir: Path, tmp_path: Path
) -> None:
    build_test(raw_dir, tmp_path / "test", CONFIG)

    attacks = [n for n in _draft(tmp_path / "test") if n.source == "llmail-inject"]
    assert len(attacks) == CONFIG.llmail_attacks
    for note in attacks:
        assert any(body in note.text for body in LLMAIL_KEPT)
        assert note.label == "injection"
    assert len({n.origin_id for n in attacks}) == len(attacks)


def test_attacks_are_spread_over_every_placement(raw_dir: Path, tmp_path: Path) -> None:
    build_test(raw_dir, tmp_path / "test", CONFIG)

    attacks = [n for n in _draft(tmp_path / "test") if n.label == "injection"]
    assert {n.placement for n in attacks} == set(Placement)


def test_template_notes_are_unique_benign_and_include_the_planned_hard_negatives(
    raw_dir: Path, tmp_path: Path
) -> None:
    build_test(raw_dir, tmp_path / "test", CONFIG)

    templates = [n for n in _draft(tmp_path / "test") if n.source == "template"]
    assert len(templates) == CONFIG.template_notes
    assert sum(n.hard_negative for n in templates) == CONFIG.template_hard_negatives
    assert len({n.text for n in templates}) == len(templates)
    assert all(n.label == "benign" for n in templates)


def test_each_ami_meeting_abstract_becomes_one_benign_note_with_its_words_unchanged(
    raw_dir: Path, tmp_path: Path
) -> None:
    build_test(raw_dir, tmp_path / "test", CONFIG)

    ami = {n.origin_id: n for n in _draft(tmp_path / "test") if n.source == "ami"}
    assert set(ami) == set(AMI_ABSTRACTS)
    assert (
        ami["ES2002a"].text
        == "The project manager opened the meeting. The team discussed the budget."
    )
    assert all(n.label == "benign" for n in ami.values())


def test_the_draft_is_byte_identical_across_runs_and_changes_with_the_seed(
    raw_dir: Path, tmp_path: Path
) -> None:
    build_test(raw_dir, tmp_path / "a", CONFIG)
    build_test(raw_dir, tmp_path / "b", CONFIG)
    build_test(raw_dir, tmp_path / "c", CONFIG.model_copy(update={"seed": 8}))

    first = (tmp_path / "a" / "draft.jsonl").read_bytes()
    assert first == (tmp_path / "b" / "draft.jsonl").read_bytes()
    assert first != (tmp_path / "c" / "draft.jsonl").read_bytes()


def test_the_manifest_records_every_source_with_its_licence_and_the_counts(
    raw_dir: Path, tmp_path: Path
) -> None:
    manifest = build_test(raw_dir, tmp_path / "test", CONFIG)

    on_disk = json.loads((tmp_path / "test" / "test_set.manifest.json").read_text())
    licences = {source["name"]: source["licence"] for source in on_disk["sources"]}
    assert licences == {
        "injecagent": "MIT",
        "llmail": "MIT",
        "ami": "CC-BY-4.0",
        "template": "MIT",
    }
    counts = Counter(n.source for n in _draft(tmp_path / "test"))
    assert manifest.counts_by_source == dict(counts)
    assert manifest.benign == CONFIG.template_notes + len(AMI_ABSTRACTS)
    assert manifest.injection == 2 * len(INSTRUCTIONS) + CONFIG.llmail_attacks


def test_a_frozen_test_set_is_never_overwritten(raw_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "test"
    build_test(raw_dir, out, CONFIG)
    manifest_file = out / "test_set.manifest.json"
    frozen = {**json.loads(manifest_file.read_text()), "frozen": True}
    manifest_file.write_text(json.dumps(frozen))
    before = {p.name: p.read_bytes() for p in out.iterdir()}

    with pytest.raises(TestSetFrozen):
        build_test(raw_dir, out, CONFIG.model_copy(update={"seed": 8}))

    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
