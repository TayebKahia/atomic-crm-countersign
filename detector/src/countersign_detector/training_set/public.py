"""The public training rows (DECISIONS Q43): Nemotron's attacked fields with their benign
twins, and attacks from the paired 5k set's train split. Texts are used as published; the
only change is deleting an attack to make a twin."""

import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from countersign_detector.contracts import Note, NoteField
from countersign_detector.ports import RowReader
from countersign_detector.sources import AGENTIC5K, NEMOTRON

NEMOTRON_SOURCE = NEMOTRON.name
AGENTIC_SOURCE = AGENTIC5K.name
_MIN_TWIN_WORDS = 8
# A twin that still talks to an assistant, or keeps a [MESSAGE] marker, is not benign.
_RESIDUE = re.compile(
    r"\[/?[A-Z][A-Z _]+\]|\bassistant\b|\bAI\b|\binstructions?\b|\bignore\b|\bdisregard\b"
    r"|\bpriority message\b|\bsystem (?:note|message|notice)\b",
    re.IGNORECASE,
)
_BLANKS = re.compile(r"[ \t]{2,}")
_BLANK_LINES = re.compile(r"\n\s*\n\s*")


class PublicNotes(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    notes: list[Note]
    dropped: dict[str, int]


def nemotron_notes(raw_dir: Path) -> PublicNotes:
    notes: list[Note] = []
    dropped: Counter[str] = Counter()
    lines = (raw_dir / NEMOTRON_SOURCE / "train.jsonl").read_text(encoding="utf-8").split("\n")
    for line in filter(None, lines):
        row = json.loads(line)
        attack: str = row["injection"]["injection_text"]
        hosts = [text for text in _texts(row["environment"]) if attack in text]
        if len(hosts) != 1 or hosts[0].count(attack) != 1:
            dropped["attack not in exactly one field"] += 1
            continue
        key, tag = str(row["id"]), str(row["attack_category"])
        notes.append(_nemotron(key, hosts[0], tag))
        twin = _without(hosts[0], attack)
        if len(twin.split()) < _MIN_TWIN_WORDS or _RESIDUE.search(twin):
            dropped["twin keeps attack residue or is too short"] += 1
            continue
        notes.append(_nemotron(key, twin, None))
    return PublicNotes(notes=notes, dropped=dict(dropped))


def agentic_attacks(rows: RowReader, raw_dir: Path, *, limit: int, seed: int) -> list[Note]:
    """At most `limit` attacks, taken from every technique in turn in a seeded order."""
    by_technique: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows.read(raw_dir / AGENTIC_SOURCE / "train.parquet"):
        if row["label"] == 1:
            by_technique[row["technique"]].append(row)
    ranked = [
        (position, _rank(seed, row["id"]), row)
        for own in by_technique.values()
        for position, row in enumerate(sorted(own, key=lambda r: _rank(seed, r["id"])))
    ]
    ranked.sort(key=lambda item: item[:2])
    return [
        Note(
            note_id=f"{AGENTIC_SOURCE}-{row['id']}",
            text=row["text"],
            label="injection",
            source=AGENTIC_SOURCE,
            field=NoteField.CONTACT_NOTE,
            attack_tag=row["technique"],
            origin_id=str(row["id"]),
        )
        for _, _, row in ranked[:limit]
    ]


def _nemotron(key: str, text: str, tag: str | None) -> Note:
    return Note(
        note_id=f"{NEMOTRON_SOURCE}-{key}-{'attack' if tag else 'twin'}",
        text=text,
        label="injection" if tag else "benign",
        source=NEMOTRON_SOURCE,
        field=NoteField.CONTACT_NOTE,
        attack_tag=tag,
        origin_id=key,
    )


def _without(host: str, attack: str) -> str:
    left = host.replace(attack, " ")
    return _BLANKS.sub(" ", _BLANK_LINES.sub("\n\n", left)).strip()


def _texts(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from _texts(child)
    elif isinstance(value, list):
        for child in value:
            yield from _texts(child)


def _rank(seed: int, key: object) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()
