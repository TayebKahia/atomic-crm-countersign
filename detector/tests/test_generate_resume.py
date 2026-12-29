"""A cut run is resumed without paying twice, and the spend cap holds (DECISIONS Q44)."""

import itertools
import threading
from collections import Counter
from pathlib import Path

import pytest
from test_generate import unlike_any_other

from countersign_detector.contracts import Note, NoteField
from countersign_detector.generation import (
    JournalMismatch,
    SpendCapReached,
    TooManyRepeats,
    generate,
)
from countersign_detector.plan import PlanConfig, build_plan
from countersign_detector.ports import ModelUnavailable, NotePrompt, TokenUsage, WrittenNote
from countersign_detector.pricing import worst_case_cost_usd
from countersign_detector.prompts import note_prompt

TINY = PlanConfig(name="tiny", n_attacks=10, n_benign=20, n_hard_negatives=6, seed=1, varied=True)
# 500 input and 200 output tokens: 500 x $0.10 + 200 x $0.50 per 1M tokens.
CALL_COST = 0.00015


class CountingWriter:
    """Writes unique notes, counts calls per note, and can go down for good at one call."""

    model = "gpt-6-luna"

    def __init__(self, down_from: int | None = None) -> None:
        self.asked: Counter[str] = Counter()
        self._down_from = down_from
        self._lock = threading.Lock()

    def text(self, prompt: NotePrompt) -> str:
        return unlike_any_other(prompt.spec_id)

    def write(self, prompt: NotePrompt) -> WrittenNote:
        with self._lock:
            self.asked[prompt.spec_id] += 1
            down = self._down_from is not None and self.asked.total() >= self._down_from
        if down:
            raise ModelUnavailable("timeout", retryable=True)
        return WrittenNote(
            text=self.text(prompt),
            usage=TokenUsage(
                model=self.model, input_tokens=500, cached_input_tokens=0, output_tokens=200
            ),
        )


def _notes(path: Path) -> list[Note]:
    return [Note.model_validate_json(line) for line in path.read_text().splitlines()]


def _worst_call() -> float:
    return max(worst_case_cost_usd(note_prompt(s), "gpt-6-luna") for s in build_plan(TINY))


@pytest.mark.parametrize("workers", [1, 4])
def test_a_run_cut_in_the_middle_resumes_and_pays_for_every_note_once(
    tmp_path: Path, workers: int
) -> None:
    out = tmp_path / "tiny.jsonl"
    first = CountingWriter(down_from=15)
    with pytest.raises(ModelUnavailable):
        generate(TINY, first, out, workers=workers, pause=lambda _: None)
    assert not out.exists()

    second = CountingWriter()
    run = generate(TINY, second, out, workers=workers)

    assert run.manifest is not None
    assert [n.note_id for n in _notes(out)] == [s.spec_id for s in build_plan(TINY)]
    assert second.asked.total() == 30 - 14
    # 30 paid answers, plus the worst case for each call that ended without a bill.
    assert run.manifest.cost_usd == pytest.approx(30 * CALL_COST)
    assert 0 < run.manifest.unconfirmed_cost_usd <= first.asked.total() * _worst_call()


def test_a_batch_stops_early_and_the_next_run_carries_on_from_it(tmp_path: Path) -> None:
    out = tmp_path / "tiny.jsonl"

    batch = generate(TINY, CountingWriter(), out, stop_after=8)
    assert (batch.done, batch.manifest, out.exists()) == (8, None, False)

    rest = CountingWriter()
    generate(TINY, rest, out)
    assert rest.asked.total() == 22


def test_a_batch_holds_both_labels(tmp_path: Path) -> None:
    writer = CountingWriter()

    generate(TINY, writer, tmp_path / "tiny.jsonl", stop_after=12)

    assert {name.split("-")[1] for name in writer.asked} == {"attack", "benign"}


@pytest.mark.parametrize("workers", [1, 4])
def test_no_call_is_made_that_could_pass_the_spend_cap(tmp_path: Path, workers: int) -> None:
    out = tmp_path / "tiny.jsonl"
    writer = CountingWriter()
    cap = 10 * _worst_call()

    with pytest.raises(SpendCapReached):
        generate(TINY, writer, out, spend_cap_usd=cap, workers=workers)

    spent = writer.asked.total() * CALL_COST
    assert 0 < spent <= cap
    assert not out.exists()


def test_the_spend_cap_counts_what_earlier_runs_spent(tmp_path: Path) -> None:
    out = tmp_path / "tiny.jsonl"
    generate(TINY, CountingWriter(), out, stop_after=20)
    writer = CountingWriter()

    with pytest.raises(SpendCapReached):
        generate(TINY, writer, out, spend_cap_usd=20 * CALL_COST + _worst_call() / 2)

    assert writer.asked.total() == 0


def test_a_call_cut_off_by_a_crash_still_counts_against_the_cap(tmp_path: Path) -> None:
    class Killed(CountingWriter):
        def write(self, prompt: NotePrompt) -> WrittenNote:
            raise KeyboardInterrupt

    out = tmp_path / "tiny.jsonl"
    with pytest.raises(KeyboardInterrupt):
        generate(TINY, Killed(), out)

    run = generate(TINY, CountingWriter(), out)

    assert run.manifest is not None
    assert run.manifest.unconfirmed_cost_usd > 0


def test_a_journal_line_cut_short_by_a_crash_is_ignored(tmp_path: Path) -> None:
    out = tmp_path / "tiny.jsonl"
    generate(TINY, CountingWriter(), out, stop_after=5)
    with (tmp_path / "tiny.journal.jsonl").open("a") as journal:
        journal.write('{"event":"finished","spec')

    run = generate(TINY, CountingWriter(), out)

    assert run.manifest is not None
    assert run.manifest.notes == 30


def test_a_journal_from_another_plan_is_refused(tmp_path: Path) -> None:
    out = tmp_path / "tiny.jsonl"
    generate(TINY, CountingWriter(), out, stop_after=5)
    writer = CountingWriter()

    with pytest.raises(JournalMismatch):
        generate(TINY.model_copy(update={"seed": 2}), writer, out)

    assert writer.asked.total() == 0


class RepeatingWriter(CountingWriter):
    """Copies one earlier text for the notes named."""

    def __init__(self, repeated: set[str], times: int) -> None:
        super().__init__()
        self._repeated = repeated
        self._times = times

    def text(self, prompt: NotePrompt) -> str:
        copies = prompt.spec_id in self._repeated and self.asked[prompt.spec_id] <= self._times
        return unlike_any_other("the-pilot-note") if copies else super().text(prompt)


def _pilot_note() -> Note:
    return Note(
        note_id="pilot-1",
        text=unlike_any_other("the-pilot-note"),
        label="benign",
        source="generated:x",
        field=NoteField.CONTACT_NOTE,
    )


def test_a_note_that_repeats_an_earlier_one_is_dropped_and_asked_for_once_more(
    tmp_path: Path,
) -> None:
    out = tmp_path / "tiny.jsonl"
    writer = RepeatingWriter({"tiny-benign-0003"}, times=1)

    run = generate(TINY, writer, out, earlier=[_pilot_note()])

    assert run.manifest is not None
    assert writer.asked["tiny-benign-0003"] == 2
    assert run.manifest.repeats_dropped == 1
    assert unlike_any_other("the-pilot-note") not in {n.text for n in _notes(out)}


def test_a_note_that_repeats_twice_is_given_up(tmp_path: Path) -> None:
    writer = RepeatingWriter({"tiny-benign-0003"}, times=9)

    run = generate(TINY, writer, tmp_path / "tiny.jsonl", earlier=[_pilot_note()])

    assert run.manifest is not None
    assert run.manifest.failed == ["tiny-benign-0003"]


def test_more_than_two_percent_repeats_stops_the_run(tmp_path: Path) -> None:
    plan = TINY.model_copy(update={"n_benign": 190})
    repeated = {f"tiny-benign-{i:04d}" for i in range(20)}
    writer = RepeatingWriter(repeated, times=9)

    with pytest.raises(TooManyRepeats):
        generate(plan, writer, tmp_path / "tiny.jsonl", earlier=[_pilot_note()])

    assert writer.asked.total() < 200


def test_a_burst_of_refusals_at_once_is_one_outage_and_is_waited_out(tmp_path: Path) -> None:
    first_four = threading.Barrier(4)
    numbers = itertools.count()

    class Burst(CountingWriter):
        def write(self, prompt: NotePrompt) -> WrittenNote:
            if next(numbers) < 4:
                first_four.wait(timeout=5)
                raise ModelUnavailable("rate_limit", retryable=True)
            return super().write(prompt)

    waits: list[float] = []

    run = generate(TINY, Burst(), tmp_path / "tiny.jsonl", workers=4, pause=waits.append)

    assert run.done == 30
    assert waits and all(seconds > 0 for seconds in waits)


def test_a_run_stopped_for_repeats_makes_no_more_calls_when_started_again(tmp_path: Path) -> None:
    plan = TINY.model_copy(update={"n_benign": 190})
    repeated = {f"tiny-benign-{i:04d}" for i in range(20)}
    out = tmp_path / "tiny.jsonl"
    with pytest.raises(TooManyRepeats):
        generate(plan, RepeatingWriter(repeated, times=9), out, earlier=[_pilot_note()])

    again = CountingWriter()
    with pytest.raises(TooManyRepeats):
        generate(plan, again, out, earlier=[_pilot_note()])

    assert again.asked.total() == 0
