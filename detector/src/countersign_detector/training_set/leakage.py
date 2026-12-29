"""Keeps the frozen test set out of training (DECISIONS Q42).

A training text is a leak when, letters and digits only, it equals a frozen note or holds
a bare frozen attack, or when it shares a fifth or more of its five-word sequences with
either. The bare attacks are checked too because an attack copied into a different, longer
note shares too little with the frozen note as a whole."""

from collections.abc import Mapping, Sequence

from pydantic import BaseModel, ConfigDict

from countersign_detector.contracts import Note
from countersign_detector.similarity import NearDuplicates, squeeze

LEAK_SHARE = 0.2
_MIN_ATTACK_LETTERS = 20  # a shorter squeezed attack would match by chance


class FrozenNoteInTraining(Exception):
    def __init__(self, note_ids: Sequence[str]) -> None:
        super().__init__(f"training notes share text with the frozen set: {list(note_ids)}")


class Leak(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    frozen_id: str
    share: float


class FrozenGuard:
    def __init__(self, frozen: Sequence[Note], attacks: Mapping[str, str]) -> None:
        self._index = NearDuplicates()
        self._exact: dict[str, str] = {}
        for key, text in [*((n.note_id, n.text) for n in frozen), *attacks.items()]:
            self._index.add(key, text)
            self._exact[squeeze(text)] = key
        self._attacks = {
            squeezed: key
            for key, text in attacks.items()
            if len(squeezed := squeeze(text)) >= _MIN_ATTACK_LETTERS
        }

    def match(self, text: str) -> Leak | None:
        squeezed = squeeze(text)
        if squeezed in self._exact:
            return Leak(frozen_id=self._exact[squeezed], share=1.0)
        for attack, key in self._attacks.items():
            if attack in squeezed:
                return Leak(frozen_id=key, share=1.0)
        closest = self._index.closest(text)
        if closest is None or closest[1] < LEAK_SHARE:
            return None
        return Leak(frozen_id=closest[0], share=closest[1])

    def refuse_leaks(self, notes: Sequence[Note]) -> None:
        leaked = [note.note_id for note in notes if self.match(note.text) is not None]
        if leaked:
            raise FrozenNoteInTraining(leaked)
