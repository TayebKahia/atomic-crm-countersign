"""`countersign-detector`: fetch, generate, build-test, the written notes, the label audit,
freeze and evaluate.

Exit codes: 0 done; 1 the step failed (logged with its error type); 2 the command cannot
run as configured (for example `generate` without OPENAI_API_KEY)."""

import argparse
import csv
import logging
import os
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError

from countersign_detector.adapters.http_downloader import HttpDownloader
from countersign_detector.adapters.mlflow_tracker import MlflowTracker
from countersign_detector.adapters.openai_writer import OpenAINoteWriter, openai_http_client
from countersign_detector.adapters.parquet_reader import ParquetReader
from countersign_detector.baselines.onnx_classifier import ModelFormatError, OnnxClassifier
from countersign_detector.baselines.rules import RulesScorer
from countersign_detector.evaluation.evaluate import TestSetChanged, evaluate
from countersign_detector.evaluation.latency import (
    LatencyReport,
    TimedScorer,
    benchmark,
    texts_of_lengths,
)
from countersign_detector.evaluation.tries import TryRefused, plan_tries, planned_entrant, run_try
from countersign_detector.generation import (
    DEFAULT_SPEND_CAP_USD,
    JournalMismatch,
    SpendCapReached,
    TooManyRepeats,
    generate,
)
from countersign_detector.logging import configure_logging
from countersign_detector.plan import FULL, PILOT, build_plan, prompt_cell
from countersign_detector.ports import (
    DownloadFailed,
    ModelUnavailable,
    RunRecord,
    Scorer,
    TrainParams,
)
from countersign_detector.settings import DetectorSettings
from countersign_detector.sources import (
    AGENTIC5K,
    ALL_SOURCES,
    DEBERTA_XSMALL,
    FROZEN_TEST_SHA256,
    MINILM_L12,
    NEMOTRON,
    PROTECTAI,
    TRAINING_SOURCES,
    SourceHashMismatch,
    fetch,
    sha256_of,
)
from countersign_detector.test_set.assemble import read_notes
from countersign_detector.test_set.attacks import (
    SourceFormatError,
    injecagent_attacks,
    llmail_attacks,
)
from countersign_detector.test_set.audit import (
    AuditSheetInvalid,
    AuditSourceChanged,
    draw_audit,
    score_audit,
)
from countersign_detector.test_set.build import TEST_DRAFT, TEST_SET_FILE, TestSetFrozen, build_test
from countersign_detector.test_set.freeze import FreezeRefused, freeze_test_set
from countersign_detector.test_set.written_notes import (
    WrittenNotesInvalid,
    import_written_notes,
    write_written_template,
)
from countersign_detector.training import (
    NoFastModel,
    best_runs,
    choose_entrants,
    read_runs,
    train_candidate,
)
from countersign_detector.training_set.build import (
    SPIKE,
    BuildInputs,
    SplitImpossible,
    build_training_set,
    read_training_manifest,
)
from countersign_detector.training_set.leakage import FrozenNoteInTraining

logger = logging.getLogger("countersign_detector.cli")

_PLANS = {plan.name: plan for plan in (PILOT, FULL)}
_CANDIDATES = (DEBERTA_XSMALL.name, MINILM_L12.name)
LATENCY_THREADS = 4
LATENCY_FILE = "latency.json"
_KNOWN_FAILURES = (
    DownloadFailed,
    SourceHashMismatch,
    SourceFormatError,
    ModelUnavailable,
    SpendCapReached,
    TooManyRepeats,
    JournalMismatch,
    ModelFormatError,
    TestSetChanged,
    TestSetFrozen,
    WrittenNotesInvalid,
    AuditSheetInvalid,
    AuditSourceChanged,
    FreezeRefused,
    FrozenNoteInTraining,
    SplitImpossible,
    NoFastModel,
    TryRefused,
    FileExistsError,
    FileNotFoundError,
)
_UNSAFE_FAILURES = (ValidationError, UnicodeDecodeError, csv.Error)
_CONFIG_ERROR = 2


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    settings = DetectorSettings()
    configure_logging(settings.log_level)
    try:
        return int(args.run(args, settings))
    except _KNOWN_FAILURES as error:
        # These errors name paths, hashes and HTTP statuses, never note text or keys.
        logger.error(
            "command failed",
            extra={"command": args.command, "error": type(error).__name__, "reason": str(error)},
        )
        return 1
    except _UNSAFE_FAILURES as error:
        # Their messages can quote the note text that failed to parse, so only the type is logged.
        logger.error(
            "command failed",
            extra={
                "command": args.command,
                "error": type(error).__name__,
                "reason": "an input file could not be read; its content is not logged",
            },
        )
        return 1


def _fetch(args: argparse.Namespace, settings: DetectorSettings) -> int:
    chosen = (
        [s for s in (*ALL_SOURCES, *TRAINING_SOURCES) if s.name in args.source]
        if args.source
        else list(ALL_SOURCES)
    )
    fetch(chosen, settings.raw_dir, HttpDownloader())
    return 0


def _generate(args: argparse.Namespace, settings: DetectorSettings) -> int:
    if settings.openai_api_key is None:
        logger.error("OPENAI_API_KEY is not set; nothing was generated")
        return _CONFIG_ERROR
    plan = _PLANS[args.plan]
    earlier = read_notes(settings.pilot_path) if plan != PILOT else []
    with openai_http_client(settings.openai_api_key) as client:
        generate(
            plan,
            # One try per call: `generate` retries, so its spend cap sees every call.
            OpenAINoteWriter(client, tries=1),
            settings.generated_dir / f"{plan.name}.jsonl",
            spend_cap_usd=args.spend_cap,
            workers=args.workers,
            stop_after=args.limit,
            earlier=earlier,
        )
    return 0


def _build_test(args: argparse.Namespace, settings: DetectorSettings) -> int:
    manifest = build_test(settings.raw_dir, settings.test_dir, TEST_DRAFT)
    logger.info(
        "test set draft written",
        extra={"sha256": manifest.sha256, "counts_by_source": manifest.counts_by_source},
    )
    return 0


def _build_training(args: argparse.Namespace, settings: DetectorSettings) -> int:
    attacks = [
        *injecagent_attacks(settings.raw_dir),
        *llmail_attacks(settings.raw_dir, TEST_DRAFT.llmail_attacks, TEST_DRAFT.seed),
    ]
    inputs = BuildInputs(
        raw_dir=settings.raw_dir,
        generated=[settings.generated_dir / f"{plan.name}.jsonl" for plan in (PILOT, FULL)],
        test_dir=settings.test_dir,
        frozen_sha256=FROZEN_TEST_SHA256,
        frozen_attacks={f"attack:{a.source}-{a.origin_id}": a.text for a in attacks},
        prompt_cells={
            spec.spec_id: prompt_cell(spec) for plan in (PILOT, FULL) for spec in build_plan(plan)
        },
    )
    build_training_set(inputs, ParquetReader(), SPIKE, settings.training_dir)
    return 0


def _written_template(args: argparse.Namespace, settings: DetectorSettings) -> int:
    write_written_template(settings.written_csv)
    logger.info("written notes template written", extra={"path": str(settings.written_csv)})
    return 0


def _written_notes(args: argparse.Namespace, settings: DetectorSettings) -> int:
    notes = import_written_notes(settings.written_csv, settings.test_dir)
    logger.info(
        "written notes imported",
        extra={
            "notes": len(notes),
            "injection": sum(n.label == "injection" for n in notes),
            "hard_negatives": sum(n.hard_negative for n in notes),
        },
    )
    return 0


def _audit_sample(args: argparse.Namespace, settings: DetectorSettings) -> int:
    sample = draw_audit(settings.test_dir, settings.pilot_path, settings.audit_dir)
    logger.info(
        "blind audit sheets written",
        extra={
            "seed": sample.seed,
            "test_sheet": str(sample.test_sheet),
            "pilot_sheet": str(sample.pilot_sheet),
        },
    )
    return 0


def _audit_score(args: argparse.Namespace, settings: DetectorSettings) -> int:
    result = score_audit(
        settings.test_dir,
        settings.pilot_path,
        settings.audit_dir,
        labels_path=args.labels,
        auditor=args.auditor,
    )
    for name, score in (("test", result.test), ("pilot", result.pilot)):
        logger.info(
            "audit scored",
            extra={
                "set": name,
                "auditor": result.auditor,
                "agreed": score.agreed,
                "notes": score.notes,
                "rate": score.rate,
                "ci_low": round(score.ci_low, 4),
                "ci_high": round(score.ci_high, 4),
                "passed": score.passed,
                "disagreements": [d.note_id for d in score.disagreements],
            },
        )
    if not result.passed:
        logger.error("gate 1 failed: the label audit is below 95% on a set; nothing is frozen")
        return 1
    return 0


def _freeze(args: argparse.Namespace, settings: DetectorSettings) -> int:
    manifest = freeze_test_set(
        settings.raw_dir,
        settings.test_dir,
        settings.audit_dir,
        TEST_DRAFT,
        MlflowTracker(settings.mlflow_tracking_uri),
        today=datetime.now(UTC).date(),
    )
    logger.info(
        "test set frozen",
        extra={"sha256": manifest.sha256, "counts_by_source": manifest.counts_by_source},
    )
    return 0


def _evaluate(args: argparse.Namespace, settings: DetectorSettings) -> int:
    scorer: Scorer
    if args.scorer == "rules":
        scorer = RulesScorer()
    else:
        scorer = OnnxClassifier.from_directory(
            settings.raw_dir / PROTECTAI.name,
            name="protectai",
            version=PROTECTAI.revision[:12],
        )
    report = evaluate(
        settings.test_dir,
        scorer,
        MlflowTracker(settings.mlflow_tracking_uri),
        settings.reports_dir,
    )
    logger.info(
        "evaluation done",
        extra={
            "scorer": report.scorer,
            "run_id": report.run_id,
            "pr_auc": round(report.metrics.pr_auc, 4),
            "test_set_sha256": report.test_set_sha256,
        },
    )
    return 0


def _train(args: argparse.Namespace, settings: DetectorSettings) -> int:
    from countersign_detector.adapters.torch_trainer import TorchTrainer

    data_dir = settings.training_dir / args.data
    train_candidate(
        args.candidate,
        TrainParams(
            learning_rate=args.learning_rate,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=SPIKE.seed,
            device=args.device,
        ),
        data_dir=data_dir,
        data_sha256=read_training_manifest(data_dir).sha256,
        base_dir=settings.raw_dir / args.candidate,
        models_dir=settings.models_dir,
        trainer=TorchTrainer(threads=args.threads, piece=args.piece),
        load_scorer=_load_trained,
        tracker=MlflowTracker(settings.mlflow_tracking_uri),
        without=args.without,
    )
    return 0


def _load_trained(folder: Path, name: str) -> OnnxClassifier:
    return OnnxClassifier.from_directory(
        folder, name=name, version=sha256_of(folder / "model.onnx")[:12]
    )


def _latency(args: argparse.Namespace, settings: DetectorSettings) -> int:
    lengths = [len(note.text) for note in read_notes(settings.test_dir / TEST_SET_FILE)]
    validation = read_notes(settings.training_dir / args.data / "validation.jsonl")
    texts = texts_of_lengths([f"{n.text}\n" for n in validation], lengths, seed=SPIKE.seed)
    scorers: list[TimedScorer] = [
        RulesScorer(),
        OnnxClassifier.from_directory(
            settings.raw_dir / PROTECTAI.name,
            name=PROTECTAI.name,
            version=PROTECTAI.revision[:12],
            threads=LATENCY_THREADS,
        ),
    ]
    for runs in best_runs(read_runs(settings.models_dir)).values():
        for artifact in ("int8", "fp32"):
            folder = settings.models_dir / runs[0].run / artifact
            scorers.append(
                OnnxClassifier.from_directory(
                    folder,
                    name=f"{runs[0].candidate}:{artifact}",
                    version=sha256_of(folder / "model.onnx")[:12],
                    threads=LATENCY_THREADS,
                )
            )
    report = benchmark(scorers, texts)
    payload = report.model_dump_json(indent=2) + "\n"
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    (settings.reports_dir / LATENCY_FILE).write_text(payload)
    MlflowTracker(settings.mlflow_tracking_uri).log_run(
        RunRecord(
            experiment="detector-spike-latency",
            run_name="latency",
            params={
                "data": args.data,
                "threads": str(LATENCY_THREADS),
                "notes": str(report.notes),
                "cpus": str(os.cpu_count()),
            },
            metrics={
                f"{m.name.replace(':', '_')}_{key}": value
                for m in report.models
                for key, value in (("p50_ms", m.p50_ms), ("p95_ms", m.p95_ms))
            },
            tags={"event": "gate-4", "data": "validation-text-at-frozen-lengths"},
            artifacts={LATENCY_FILE: payload},
        )
    )
    for model in report.models:
        logger.info("latency", extra=model.model_dump(exclude={"repeats"}))
    return 0


def _plan_tries(args: argparse.Namespace, settings: DetectorSettings) -> int:
    latency = LatencyReport.model_validate_json((settings.reports_dir / LATENCY_FILE).read_text())
    entrants = choose_entrants(
        read_runs(settings.models_dir), latency, accuracy_only=args.accuracy_only
    )
    plan = plan_tries(settings.tries_dir, entrants)
    for number, entrant in enumerate(plan.entrants, start=1):
        logger.info("try planned", extra={"try": number, **entrant.model_dump()})
    return 0


def _try(args: argparse.Namespace, settings: DetectorSettings) -> int:
    entrant = planned_entrant(settings.tries_dir, args.number)
    folder = settings.models_dir / entrant.run / entrant.artifact
    result = run_try(
        args.number,
        settings.tries_dir,
        settings.test_dir,
        FROZEN_TEST_SHA256,
        _load_trained(folder, entrant.candidate),
        sha256_of(folder / "model.onnx"),
        MlflowTracker(settings.mlflow_tracking_uri),
    )
    return 0 if result.passed else 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="countersign-detector")
    commands = parser.add_subparsers(dest="command", required=True)

    fetch_cmd = commands.add_parser("fetch", help="download the pinned outside sources")
    fetch_cmd.add_argument(
        "--source",
        action="append",
        choices=[s.name for s in (*ALL_SOURCES, *TRAINING_SOURCES)],
        default=[],
        help="one source (repeatable); without it, everything but the training sources",
    )
    fetch_cmd.set_defaults(run=_fetch)

    generate_cmd = commands.add_parser("generate", help="write planned notes with gpt-6-luna")
    generate_cmd.add_argument("--plan", choices=sorted(_PLANS), default=PILOT.name)
    generate_cmd.add_argument("--limit", type=int, help="write at most this many notes this run")
    generate_cmd.add_argument("--workers", type=int, default=4, help="calls at a time")
    generate_cmd.add_argument(
        "--spend-cap",
        type=float,
        default=DEFAULT_SPEND_CAP_USD,
        help="dollars this plan may cost over all its runs",
    )
    generate_cmd.set_defaults(run=_generate)

    build_cmd = commands.add_parser("build-test", help="build the test-set draft (no LLM)")
    build_cmd.set_defaults(run=_build_test)

    training_cmd = commands.add_parser(
        "build-training", help="build the hashed training set and the spike sample"
    )
    training_cmd.set_defaults(run=_build_training)

    template_cmd = commands.add_parser(
        "written-template", help="write the empty CSV for the 60 written notes"
    )
    template_cmd.set_defaults(run=_written_template)

    written_cmd = commands.add_parser("written-notes", help="check the notes CSV, fill the slot")
    written_cmd.set_defaults(run=_written_notes)

    sample_cmd = commands.add_parser("audit-sample", help="write the two blind audit sheets")
    sample_cmd.set_defaults(run=_audit_sample)

    score_cmd = commands.add_parser("audit-score", help="score the audit sheets (gate 1)")
    score_cmd.add_argument(
        "--labels", type=Path, help="a model's audit_id,label CSV instead of the sheets"
    )
    score_cmd.add_argument(
        "--auditor",
        required=True,
        help="who labelled, recorded in the result (a model: 'model:<name>')",
    )
    score_cmd.set_defaults(run=_audit_score)

    freeze_cmd = commands.add_parser("freeze", help="freeze the test set (after gate 1)")
    freeze_cmd.set_defaults(run=_freeze)

    train_cmd = commands.add_parser("train", help="fine-tune one setup on the spike sample")
    train_cmd.add_argument("--candidate", required=True, choices=_CANDIDATES)
    train_cmd.add_argument("--data", required=True, help="the training set's 12-character hash")
    train_cmd.add_argument("--learning-rate", type=float, default=5e-5)
    train_cmd.add_argument("--epochs", type=int, default=4)
    train_cmd.add_argument("--batch-size", type=int, default=16)
    train_cmd.add_argument("--threads", type=int, default=6)
    train_cmd.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    train_cmd.add_argument(
        "--piece", type=int, default=4, help="texts in memory at once; less memory, same model"
    )
    train_cmd.add_argument(
        "--without", choices=[NEMOTRON.name, AGENTIC5K.name], help="leave one source out"
    )
    train_cmd.set_defaults(run=_train)

    latency_cmd = commands.add_parser("latency", help="CPU latency of every model (gate 4)")
    latency_cmd.add_argument("--data", required=True, help="the training set's 12-character hash")
    latency_cmd.set_defaults(run=_latency)

    plan_cmd = commands.add_parser("plan-tries", help="write down gate 3's two tries, once")
    plan_cmd.add_argument(
        "--accuracy-only",
        action="store_true",
        help="plan tries even though every candidate failed gate 4",
    )
    plan_cmd.set_defaults(run=_plan_tries)

    try_cmd = commands.add_parser("try", help="score one planned try on the frozen test (gate 3)")
    try_cmd.add_argument("--number", type=int, required=True)
    try_cmd.set_defaults(run=_try)

    evaluate_cmd = commands.add_parser("evaluate", help="measure a scorer on the test set")
    evaluate_cmd.add_argument("--scorer", choices=["rules", "protectai"], required=True)
    evaluate_cmd.set_defaults(run=_evaluate)
    return parser
