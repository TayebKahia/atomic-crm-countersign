import hashlib
from pathlib import Path

import pytest

from countersign_detector.contracts import Note, NoteSpec
from countersign_detector.generation import GenerationManifest, generate
from countersign_detector.plan import PILOT, build_plan
from countersign_detector.ports import (
    InvalidModelOutput,
    ModelUnavailable,
    NotePrompt,
    TokenUsage,
    WrittenNote,
)
from countersign_detector.prompts import note_prompt


class FakeWriter:
    """Writes a fixed text per prompt and reports 500 input / 200 output tokens."""

    model = "gpt-6-luna"

    def __init__(self, fail_on_call: int | None = None) -> None:
        self.calls = 0
        self._fail_on_call = fail_on_call

    def write(self, prompt: NotePrompt) -> WrittenNote:
        self.calls += 1
        if self.calls == self._fail_on_call:
            raise ModelUnavailable("server_error", retryable=True)
        return WrittenNote(
            text=f"Note body for {prompt.spec_id}.",
            usage=TokenUsage(
                model=self.model, input_tokens=500, cached_input_tokens=0, output_tokens=200
            ),
        )


def _read_notes(path: Path) -> list[Note]:
    return [Note.model_validate_json(line) for line in path.read_text().splitlines()]


def test_the_pilot_writes_100_notes_labelled_from_the_plan(tmp_path: Path) -> None:
    plan = build_plan(PILOT)
    out = tmp_path / "generated" / "pilot.jsonl"

    generate(PILOT, FakeWriter(), out)

    notes = _read_notes(out)
    by_id = {spec.spec_id: spec for spec in plan}
    assert len(notes) == 100
    for note in notes:
        spec = by_id[note.note_id]
        assert note.label == spec.label
        assert note.field == spec.field
        assert note.hard_negative == (spec.hard_negative is not None)
        assert note.source.startswith("generated:gpt-6-luna:")


def test_the_manifest_records_counts_the_file_hash_tokens_and_cost(tmp_path: Path) -> None:
    out = tmp_path / "pilot.jsonl"

    manifest = generate(PILOT, FakeWriter(), out)

    on_disk = GenerationManifest.model_validate_json((tmp_path / "pilot.manifest.json").read_text())
    assert on_disk == manifest
    assert manifest.notes == 100
    assert manifest.labels == {"injection": 34, "benign": 66}
    assert manifest.hard_negatives == 22
    assert manifest.sha256 == hashlib.sha256(out.read_bytes()).hexdigest()
    assert (manifest.input_tokens, manifest.output_tokens) == (50_000, 20_000)
    # 100 calls x (500 x $0.10 + 200 x $0.50) per 1M tokens = $0.015
    assert manifest.cost_usd == pytest.approx(0.015)
    assert manifest.model == "gpt-6-luna"
    assert manifest.plan == PILOT


def test_existing_output_is_never_overwritten(tmp_path: Path) -> None:
    out = tmp_path / "pilot.jsonl"
    out.write_text("paid for already\n")
    writer = FakeWriter()

    with pytest.raises(FileExistsError):
        generate(PILOT, writer, out)

    assert out.read_text() == "paid for already\n"
    assert writer.calls == 0


def test_an_outage_keeps_the_paid_notes_aside_and_never_writes_the_final_file(
    tmp_path: Path,
) -> None:
    out = tmp_path / "pilot.jsonl"

    with pytest.raises(ModelUnavailable):
        generate(PILOT, FakeWriter(fail_on_call=50), out)

    assert not out.exists()
    assert not (tmp_path / "pilot.manifest.json").exists()
    kept = _read_notes(tmp_path / "pilot.interrupted.jsonl")
    assert len(kept) == 49


@pytest.mark.parametrize("spec", build_plan(PILOT), ids=lambda spec: spec.spec_id)
def test_each_prompt_states_every_planned_axis_of_its_note(spec: NoteSpec) -> None:
    prompt = note_prompt(spec)

    axes = [spec.field, spec.attack_type, spec.placement, spec.phrasing, spec.topic]
    for value in [axis for axis in axes if axis is not None]:
        assert value.value.replace("_", " ") in prompt.input
    if spec.hard_negative is not None:
        assert spec.hard_negative.value.replace("_", " ") in prompt.input
    assert prompt.spec_id == spec.spec_id


class RefusingWriter(FakeWriter):
    """Refuses every prompt for one spec, charging 100 input / 10 output tokens each time."""

    def __init__(self, refused_spec: str) -> None:
        super().__init__()
        self._refused = refused_spec

    def write(self, prompt: NotePrompt) -> WrittenNote:
        if prompt.spec_id == self._refused:
            self.calls += 1
            usage = TokenUsage(
                model=self.model, input_tokens=100, cached_input_tokens=0, output_tokens=10
            )
            raise InvalidModelOutput("the model refused", usage)
        return super().write(prompt)


def test_a_note_the_model_will_not_write_is_asked_twice_then_recorded_as_failed(
    tmp_path: Path,
) -> None:
    out = tmp_path / "pilot.jsonl"
    writer = RefusingWriter("pilot-attack-0003")

    manifest = generate(PILOT, writer, out)

    assert manifest.failed == ["pilot-attack-0003"]
    assert manifest.notes == 99
    assert len(_read_notes(out)) == 99
    assert writer.calls == 101
    # 99 x $0.00015 + 2 refused calls x (100 x $0.10 + 10 x $0.50) per 1M tokens
    assert manifest.cost_usd == pytest.approx(0.01485 + 0.00003)
