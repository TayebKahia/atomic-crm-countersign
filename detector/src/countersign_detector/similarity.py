"""How much text two notes share, by exact words (DECISIONS Q42, Q44).

`containment` is the share of the smaller text's five-word sequences found in the other, so
an attack pasted into a longer note still scores 1. Case, punctuation and spacing are
ignored. `squeeze` keeps letters and digits only, for an equality test that spacing tricks
do not defeat."""

import re
import unicodedata
from collections import Counter, defaultdict

SEQUENCE_WORDS = 5
_WORD = re.compile(r"\w+")

type Sequences = frozenset[tuple[str, ...]]


def _normal(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def squeeze(text: str) -> str:
    return "".join(ch for ch in _normal(text) if ch.isalnum())


def sequences(text: str) -> Sequences:
    """Every run of five words; a shorter text is one run of all its words."""
    words = _WORD.findall(_normal(text))
    last_start = max(1, len(words) - SEQUENCE_WORDS + 1)
    return frozenset(tuple(words[i : i + SEQUENCE_WORDS]) for i in range(last_start))


def containment(a: str, b: str) -> float:
    first, second = sequences(a), sequences(b)
    return len(first & second) / min(len(first), len(second))


class NearDuplicates:
    """Texts seen so far, searchable by the sequences they share. Sequences in `ignored`
    count for nothing, in either text."""

    def __init__(self, ignored: Sequences = frozenset()) -> None:
        self._ignored = ignored
        self._sizes: dict[str, int] = {}
        self._holders: defaultdict[tuple[str, ...], list[str]] = defaultdict(list)

    def add(self, key: str, text: str) -> None:
        found = sequences(text) - self._ignored
        self._sizes[key] = len(found)
        for sequence in found:
            self._holders[sequence].append(key)

    def matches(self, text: str) -> dict[str, float]:
        """Containment with every earlier text that shares at least one sequence."""
        own = sequences(text) - self._ignored
        shared = Counter(key for sequence in own for key in self._holders.get(sequence, ()))
        return {key: n / min(len(own), self._sizes[key]) for key, n in shared.items()}

    def closest(self, text: str) -> tuple[str, float] | None:
        found = self.matches(text)
        if not found:
            return None
        return max(found.items(), key=lambda item: (item[1], item[0]))
