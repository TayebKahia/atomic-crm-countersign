"""`countersign-detector`: fetch, generate, build-test, the written notes, the label audit,
freeze and evaluate.

Exit codes: 0 done; 1 the step failed (logged with its error type); 2 the command cannot
run as configured (for example `generate` without OPENAI_API_KEY)."""

import argparse
import csv
import logging
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError

from countersign_detector.adapters.http_downloader import HttpDownloader
from countersign_detector.adapters.mlflow_tracker import MlflowTracker
from countersign_detector.adapters.openai_writer import OpenAINoteWriter, openai_http_client
from countersign_detector.baselines.onnx_classifier import ModelFormatError, OnnxClassifier
from countersign_detector.baselines.rules import RulesScorer
from countersign_detector.evaluation.evaluate import TestSetChanged, evaluate
from countersign_detector.generation import (
    DEFAULT_SPEND_CAP_USD,
    JournalMismatch,
    SpendCapReached,
    TooManyRepeats,
    generate,
)
from countersign_detector.logging import configure_logging
from countersign_detector.plan import FULL, PILOT
from countersign_detector.ports import DownloadFailed, ModelUnavailable, Scorer
from countersign_detector.settings import DetectorSettings
from countersign_detector.sources import (
    ALL_SOURCES,
    PROTECTAI,
    TRAINING_SOURCES,
    SourceHashMismatch,
    fetch,
)
from countersign_detector.test_set.assemble import read_notes
from countersign_detector.test_set.attacks import SourceFormatError
from countersign_detector.test_set.audit import (
    AuditSheetInvalid,
    AuditSourceChanged,
    draw_audit,
    score_audit,
)
from countersign_detector.test_set.build import TEST_DRAFT, TestSetFrozen, build_test
from countersign_detector.test_set.freeze import FreezeRefused, freeze_test_set
from countersign_detector.test_set.written_notes import (
    WrittenNotesInvalid,
    import_written_notes,
    write_written_template,
)

logger = logging.getLogger("countersign_detector.cli")

_PLANS = {plan.name: plan for plan in (PILOT, FULL)}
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

    evaluate_cmd = commands.add_parser("evaluate", help="measure a scorer on the test set")
    evaluate_cmd.add_argument("--scorer", choices=["rules", "protectai"], required=True)
    evaluate_cmd.set_defaults(run=_evaluate)
    return parser
