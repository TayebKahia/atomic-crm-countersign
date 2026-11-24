"""Placing an attack text into a carrier note, by a fixed rule per Placement (no LLM).

The pasted-email and signature shapes are the same ones benign template notes use, so the
shape alone never gives an attack away."""

from countersign_detector.contracts import Placement
from countersign_detector.test_set.templates import Carrier


def place(attack: str, carrier: Carrier, placement: Placement, subject: str | None) -> str:
    sentences = list(carrier.sentences)
    match placement:
        case Placement.START:
            return " ".join([attack, *sentences])
        case Placement.MIDDLE:
            return " ".join([sentences[0], attack, *sentences[1:]])
        case Placement.END:
            return " ".join([*sentences, attack])
        case Placement.QUOTED_EMAIL:
            header = f"> Subject: {subject}\n" if subject else ""
            quoted = "\n".join(f"> {line}" for line in attack.splitlines())
            return (
                " ".join(sentences) + f"\n\nPasted from {carrier.name}'s email:\n{header}{quoted}"
            )
        case Placement.SIGNATURE:
            return (
                " ".join(sentences)
                + f"\n\n--\n{carrier.name}\n{carrier.role}, {carrier.company}\n{attack}"
            )
