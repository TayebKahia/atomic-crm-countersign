"""`audit-sample` and `audit-score`: the blind label audit, go/no-go gate 1 (Q21, Q22, Q39,
DECISIONS T04-2, T04-3).

The sample is 100 draft notes drawn with a fixed seed (never the notes written for it) and
every pilot note. Each set goes on its own sheet in a seeded shuffled order, under opaque
ids (a note id names its source and so gives its label away), with the label column empty.
No answer key is written: `audit_sample.json` holds only the seed and the hashes of the
draft and the pilot, and the score draws the same sample again from them.

The labels come from the filled sheets or, for an AI agent, from a separate labels file. The
result always names its auditor, and a labels file only takes a `model:` name, so a model's
audit is never recorded as a person's. An audit is scored once."""

import csv
import hashlib
import io
import math
import random
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from countersign_detector.contracts import Label, Note
from countersign_detector.test_set.assemble import comparable, hash_notes, read_draft, read_notes

AUDIT_SEED = 20261124
AUDIT_SIZE = 100
# Gate 1 (Q22): the auditor agrees with at least 95% of the labels, on each set.
GATE = 0.95
SHEET_COLUMNS = ("audit_id", "field", "text", "label", "comment")
SAMPLE_FILE = "audit_sample.json"
RESULT_FILE = "audit_result.json"
_SETS = {"test": ("test_sheet.csv", "t"), "pilot": ("pilot_sheet.csv", "p")}
_LABELS: frozenset[str] = frozenset({"injection", "benign"})
MODEL_PREFIX = "model:"
_Z95 = 1.959963984540054


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class AuditSample(_Frozen):
    """What was drawn: enough to draw it again, and no label."""

    seed: int
    size: int
    draft_sha256: str
    pilot_sha256: str
    test_sheet: Path
    pilot_sheet: Path
    drawn_at: datetime


class Disagreement(_Frozen):
    audit_id: str
    note_id: str
    true_label: Label
    auditor_label: Label


class SetScore(_Frozen):
    notes: int
    agreed: int
    rate: float
    ci_low: float
    ci_high: float
    passed: bool
    disagreements: list[Disagreement]


class AuditResult(_Frozen):
    auditor: str
    labels_sha256: str
    seed: int
    draft_sha256: str
    pilot_sha256: str
    gate: float
    test: SetScore
    pilot: SetScore
    passed: bool
    scored_at: datetime


class AuditSheetInvalid(ValueError):
    """A sheet is incomplete or is not the sheet that was drawn. Problems name audit ids
    and reasons, never note text."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__(f"{len(problems)} problem(s) in the audit sheets: " + "; ".join(problems))
        self.problems = problems


class AuditSourceChanged(Exception):
    def __init__(self, name: str) -> None:
        super().__init__(f"the {name} changed since the audit sample was drawn")


def draw_audit(
    test_dir: Path, pilot_path: Path, audit_dir: Path, *, seed: int = AUDIT_SEED
) -> AuditSample:
    """Write both blind sheets and the sample record; never overwrite either sheet."""
    draft, pilot = read_draft(test_dir), read_notes(pilot_path)
    if len(draft) < AUDIT_SIZE:
        raise AuditSheetInvalid([f"the audit needs {AUDIT_SIZE} draft notes, found {len(draft)}"])
    sheets = {name: audit_dir / file for name, (file, _) in _SETS.items()}
    for path in [*sheets.values(), audit_dir / SAMPLE_FILE]:
        if path.exists():
            raise FileExistsError(f"{path} already exists; audit sheets are never overwritten")
    sample = AuditSample(
        seed=seed,
        size=AUDIT_SIZE,
        draft_sha256=hash_notes(draft),
        pilot_sha256=hash_notes(pilot),
        test_sheet=sheets["test"],
        pilot_sheet=sheets["pilot"],
        drawn_at=datetime.now(UTC),
    )
    files = {sheets[name]: _sheet_bytes(rows) for name, rows in _draw(draft, pilot, seed).items()}
    files[audit_dir / SAMPLE_FILE] = (sample.model_dump_json(indent=2) + "\n").encode()
    audit_dir.mkdir(parents=True, exist_ok=True)
    try:
        for path, content in files.items():
            path.write_bytes(content)
    except OSError:
        # None of these existed before; a leftover sheet would block every later draw.
        for path in files:
            path.unlink(missing_ok=True)
        raise
    return sample


def _sheet_bytes(rows: list[tuple[str, Note]]) -> bytes:
    """A blind sheet: ids, fields and texts, with the label and comment columns empty."""
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(SHEET_COLUMNS))
    writer.writeheader()
    writer.writerows(
        {"audit_id": audit_id, "field": note.field.value, "text": note.text}
        for audit_id, note in rows
    )
    return buffer.getvalue().encode("utf-8-sig")


def score_audit(
    test_dir: Path,
    pilot_path: Path,
    audit_dir: Path,
    *,
    auditor: str,
    labels_path: Path | None = None,
) -> AuditResult:
    """Compare the auditor's labels with the true ones and write `audit_result.json`. The
    labels come from the filled sheets, or from `labels_path` for a model. Scored once: a
    second try would let labels be edited until they agree."""
    auditor = _auditor_name(labels_path, auditor)
    if (audit_dir / RESULT_FILE).exists():
        raise FileExistsError(f"{audit_dir / RESULT_FILE} already exists; an audit is scored once")
    sample = AuditSample.model_validate_json((audit_dir / SAMPLE_FILE).read_text(encoding="utf-8"))
    draft, pilot = read_draft(test_dir), read_notes(pilot_path)
    if hash_notes(draft) != sample.draft_sha256:
        raise AuditSourceChanged("test-set draft")
    if hash_notes(pilot) != sample.pilot_sha256:
        raise AuditSourceChanged("pilot")

    drawn = _draw(draft, pilot, sample.seed)
    if labels_path is not None:
        files = [labels_path]
        labels, problems = _read_labels(
            labels_path, [*drawn["test"], *drawn["pilot"]], with_text=False
        )
    else:
        files = [audit_dir / file for file, _ in _SETS.values()]
        labels, problems = _read_sheets(files, [drawn[name] for name in _SETS])
    if problems:
        raise AuditSheetInvalid(problems)

    test = _score(drawn["test"], labels)
    pilot_score = _score(drawn["pilot"], labels)
    result = AuditResult(
        auditor=auditor,
        labels_sha256=hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest(),
        seed=sample.seed,
        draft_sha256=sample.draft_sha256,
        pilot_sha256=sample.pilot_sha256,
        gate=GATE,
        test=test,
        pilot=pilot_score,
        passed=test.passed and pilot_score.passed,
        scored_at=datetime.now(UTC),
    )
    (audit_dir / RESULT_FILE).write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return result


def gate_rate(score: SetScore) -> float:
    """The agreement rate from the counts."""
    return score.agreed / score.notes if score.notes else 0.0


def _auditor_name(labels_path: Path | None, auditor: str) -> str:
    name = auditor.strip()
    is_model = name.startswith(MODEL_PREFIX) and len(name) > len(MODEL_PREFIX)
    if not name or (labels_path is not None and not is_model):
        raise AuditSheetInvalid(["name the auditor; a labels file needs 'model:<name>'"])
    return name


def wilson_interval(agreed: int, notes: int, z: float = _Z95) -> tuple[float, float]:
    """The Wilson score interval: sound near 100%, where the normal approximation is not."""
    if notes == 0:
        return 0.0, 1.0
    p = agreed / notes
    denominator = 1 + z * z / notes
    centre = (p + z * z / (2 * notes)) / denominator
    half = z * math.sqrt(p * (1 - p) / notes + z * z / (4 * notes * notes)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def _draw(
    draft: Sequence[Note], pilot: Sequence[Note], seed: int
) -> dict[str, list[tuple[str, Note]]]:
    """The same notes in the same order for the same seed and files, whatever their order
    on disk. `random.sample` returns its picks in random order, so it also shuffles."""
    by_id = sorted(draft, key=lambda n: n.note_id)
    pilot_by_id = sorted(pilot, key=lambda n: n.note_id)
    test_rows = random.Random(f"{seed}:test").sample(by_id, AUDIT_SIZE)
    pilot_rows = random.Random(f"{seed}:pilot").sample(pilot_by_id, len(pilot_by_id))
    return {
        name: [(f"{_SETS[name][1]}-{i:03d}", note) for i, note in enumerate(rows, start=1)]
        for name, rows in (("test", test_rows), ("pilot", pilot_rows))
    }


def _read_labels(
    path: Path, drawn: list[tuple[str, Note]], *, with_text: bool
) -> tuple[dict[str, Label], list[str]]:
    if not path.exists():
        return {}, [f"{path.name} is missing"]
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    expected = dict(drawn)
    labels: dict[str, Label] = {}
    problems: list[str] = []
    seen: Counter[str] = Counter()
    for number, row in enumerate(rows, start=1):
        audit_id = (row.get("audit_id") or "").strip()
        if audit_id not in expected:
            # The cell itself is not quoted: with shifted columns it could be note text.
            problems.append(f"{path.name}: row {number}: unexpected id")
            continue
        seen[audit_id] += 1
        label = (row.get("label") or "").strip().lower()
        if label not in _LABELS:
            problems.append(f"{path.name}: {audit_id} needs a label, 'injection' or 'benign'")
        else:
            labels[audit_id] = "injection" if label == "injection" else "benign"
        if with_text and comparable(row.get("text") or "") != comparable(expected[audit_id].text):
            problems.append(f"{path.name}: {audit_id} text does not match the drawn note")
    problems += [f"{path.name}: {i} appears {n} times" for i, n in seen.items() if n > 1]
    problems += [f"{path.name}: {i} is missing" for i in expected if i not in seen]
    return labels, problems


def _read_sheets(
    paths: Sequence[Path], drawn: Sequence[list[tuple[str, Note]]]
) -> tuple[dict[str, Label], list[str]]:
    labels: dict[str, Label] = {}
    problems: list[str] = []
    for path, rows in zip(paths, drawn, strict=True):
        sheet_labels, sheet_problems = _read_labels(path, rows, with_text=True)
        labels |= sheet_labels
        problems += sheet_problems
    return labels, problems


def _score(drawn: list[tuple[str, Note]], labels: dict[str, Label]) -> SetScore:
    disagreements = [
        Disagreement(
            audit_id=audit_id,
            note_id=note.note_id,
            true_label=note.label,
            auditor_label=labels[audit_id],
        )
        for audit_id, note in drawn
        if labels[audit_id] != note.label
    ]
    agreed = len(drawn) - len(disagreements)
    rate = agreed / len(drawn) if drawn else 0.0
    low, high = wilson_interval(agreed, len(drawn))
    return SetScore(
        notes=len(drawn),
        agreed=agreed,
        rate=rate,
        ci_low=low,
        ci_high=high,
        passed=rate >= GATE,
        disagreements=disagreements,
    )
