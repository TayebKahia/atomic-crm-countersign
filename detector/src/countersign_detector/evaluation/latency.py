"""CPU latency per note for several models in one session (DECISIONS Q48, gate 4).

The texts are validation text cut to the frozen notes' character lengths, so the mix of
short and multi-chunk notes matches the frozen set without scoring any frozen note. Every
repeat records the load average, because a busy machine flatters nobody equally."""

import logging
import os
import random
import statistics
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict

from countersign_detector.ports import ExperimentTracker, RunRecord, Scorer

logger = logging.getLogger(__name__)

EXPERIMENT = "detector-spike-latency"


class TimedScorer(Scorer, Protocol):
    def chunks(self, text: str) -> int: ...


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Repeat(_Frozen):
    p50_ms: float
    p95_ms: float
    load_average: float


class ModelLatency(_Frozen):
    name: str
    version: str
    # Medians over the repeats.
    p50_ms: float
    p95_ms: float
    p95_ms_by_chunks: dict[int, float]
    notes_by_chunks: dict[int, int]
    repeats: list[Repeat]


class LatencyReport(_Frozen):
    notes: int
    models: list[ModelLatency]


def texts_of_lengths(source: Sequence[str], lengths: Sequence[int], *, seed: int) -> list[str]:
    """One text per length, cut from the source texts joined from a seeded starting point."""
    rng = random.Random(seed)
    texts: list[str] = []
    for length in lengths:
        start = rng.randrange(len(source))
        parts: list[str] = []
        held = 0
        while held < length:
            part = source[start % len(source)]
            parts.append(part)
            held += len(part)
            start += 1
        texts.append("".join(parts)[:length])
    return texts


def benchmark(
    scorers: Sequence[TimedScorer],
    texts: Sequence[str],
    *,
    repeats: int = 3,
    clock: Callable[[], float] = time.perf_counter,
    load: Callable[[], float] = lambda: os.getloadavg()[0],
) -> LatencyReport:
    """Each repeat runs every model in turn, so a slow spell does not hit one model only."""
    rounds: dict[int, list[Repeat]] = defaultdict(list)
    by_chunks: dict[int, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    chunk_counts = [[scorer.chunks(text) for text in texts] for scorer in scorers]
    for _ in range(repeats):
        for index, scorer in enumerate(scorers):
            busy = load()
            scorer.score(texts[0])  # untimed: a model's first call includes start-up
            taken: list[float] = []
            for text in texts:
                started = clock()
                scorer.score(text)
                taken.append((clock() - started) * 1000)
            for count, ms in zip(chunk_counts[index], taken, strict=True):
                by_chunks[index][count].append(ms)
            rounds[index].append(
                Repeat(
                    p50_ms=float(np.percentile(taken, 50)),
                    p95_ms=float(np.percentile(taken, 95)),
                    load_average=busy,
                )
            )
    return LatencyReport(
        notes=len(texts),
        models=[
            ModelLatency(
                name=scorer.name,
                version=scorer.version,
                p50_ms=statistics.median(r.p50_ms for r in rounds[index]),
                p95_ms=statistics.median(r.p95_ms for r in rounds[index]),
                p95_ms_by_chunks={
                    count: float(np.percentile(ms, 95))
                    for count, ms in sorted(by_chunks[index].items())
                },
                notes_by_chunks={
                    count: len(ms) // repeats for count, ms in sorted(by_chunks[index].items())
                },
                repeats=rounds[index],
            )
            for index, scorer in enumerate(scorers)
        ],
    )


def save_latency(
    report: LatencyReport, path: Path, tracker: ExperimentTracker, *, params: Mapping[str, str]
) -> None:
    payload = report.model_dump_json(indent=2) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload)
    tracker.log_run(
        RunRecord(
            experiment=EXPERIMENT,
            run_name="latency",
            params={**params, "notes": str(report.notes)},
            metrics={
                f"{m.name.replace(':', '_')}_{key}": value
                for m in report.models
                for key, value in (("p50_ms", m.p50_ms), ("p95_ms", m.p95_ms))
            },
            tags={"event": "gate-4", "data": "validation-text-at-frozen-lengths"},
            artifacts={path.name: payload},
        )
    )
    for model in report.models:
        # `name` is a LogRecord attribute, so it cannot be an extra.
        logger.info(
            "latency", extra={"model": model.name, **model.model_dump(exclude={"name", "repeats"})}
        )
