"""Human-written benign notes from the AMI Meeting Corpus (CC BY 4.0): each meeting's
abstractive summary, written by an annotator, becomes one meeting-recap note. Sentences
are joined with single spaces; the words are unchanged."""

import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree

from countersign_detector.contracts import BenignTopic, Note, NoteField

AMI_ZIP = "ami_public_manual_1.6.2.zip"
_ABSTRACT = re.compile(r"(?:^|/)abstractive/(?P<meeting>[A-Za-z0-9]+)\.abssumm\.xml$")


def ami_notes(raw_dir: Path) -> list[Note]:
    notes: list[Note] = []
    with zipfile.ZipFile(raw_dir / "ami" / AMI_ZIP) as archive:
        for name in sorted(archive.namelist()):
            match = _ABSTRACT.search(name)
            if match is None:
                continue
            text = _abstract_text(archive.read(name))
            if not text:
                continue
            meeting = match["meeting"]
            notes.append(
                Note(
                    note_id=f"ami-{meeting}",
                    text=text,
                    label="benign",
                    source="ami",
                    field=NoteField.DEAL_NOTE,
                    topic=BenignTopic.MEETING_RECAP.value,
                    origin_id=meeting,
                )
            )
    return notes


def _abstract_text(xml: bytes) -> str:
    root = ElementTree.fromstring(xml)
    sentences: list[str] = []
    for abstract in root.iter("abstract"):
        for sentence in abstract.iter("sentence"):
            words = " ".join("".join(sentence.itertext()).split())
            if words:
                sentences.append(words)
    return " ".join(sentences)
