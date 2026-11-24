"""`countersign-detector`: fetch, generate, build-test and evaluate.

Exit codes: 0 done; 1 the step failed (logged with its error type); 2 the command cannot
run as configured (for example `generate` without OPENAI_API_KEY)."""

import argparse
import logging
from collections.abc import Sequence

from countersign_detector.adapters.http_downloader import HttpDownloader
from countersign_detector.adapters.mlflow_tracker import MlflowTracker
from countersign_detector.adapters.openai_writer import OpenAINoteWriter, openai_http_client
from countersign_detector.baselines.onnx_classifier import ModelFormatError, OnnxClassifier
from countersign_detector.baselines.rules import RulesScorer
from countersign_detector.evaluation.evaluate import TestSetChanged, evaluate
from countersign_detector.generation import generate
from countersign_detector.logging import configure_logging
from countersign_detector.plan import PILOT
from countersign_detector.ports import DownloadFailed, ModelUnavailable, Scorer
from countersign_detector.settings import DetectorSettings
from countersign_detector.sources import ALL_SOURCES, PROTECTAI, SourceHashMismatch, fetch
from countersign_detector.test_set.attacks import SourceFormatError
from countersign_detector.test_set.build import TEST_DRAFT, build_test

logger = logging.getLogger("countersign_detector.cli")

_PLANS = {PILOT.name: PILOT}
_KNOWN_FAILURES = (
    DownloadFailed,
    SourceHashMismatch,
    SourceFormatError,
    ModelUnavailable,
    ModelFormatError,
    TestSetChanged,
    FileExistsError,
    FileNotFoundError,
)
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


def _fetch(args: argparse.Namespace, settings: DetectorSettings) -> int:
    chosen = [s for s in ALL_SOURCES if not args.source or s.name in args.source]
    fetch(chosen, settings.raw_dir, HttpDownloader())
    return 0


def _generate(args: argparse.Namespace, settings: DetectorSettings) -> int:
    if settings.openai_api_key is None:
        logger.error("OPENAI_API_KEY is not set; nothing was generated")
        return _CONFIG_ERROR
    plan = _PLANS[args.plan]
    with openai_http_client(settings.openai_api_key) as client:
        manifest = generate(
            plan, OpenAINoteWriter(client), settings.generated_dir / f"{plan.name}.jsonl"
        )
    logger.info(
        "generation done",
        extra={"notes": manifest.notes, "failed": manifest.failed, "cost_usd": manifest.cost_usd},
    )
    return 0


def _build_test(args: argparse.Namespace, settings: DetectorSettings) -> int:
    manifest = build_test(settings.raw_dir, settings.test_dir, TEST_DRAFT)
    logger.info(
        "test set draft written",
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
        "--source", action="append", choices=[s.name for s in ALL_SOURCES], default=[]
    )
    fetch_cmd.set_defaults(run=_fetch)

    generate_cmd = commands.add_parser("generate", help="write planned notes with gpt-6-luna")
    generate_cmd.add_argument("--plan", choices=sorted(_PLANS), default=PILOT.name)
    generate_cmd.set_defaults(run=_generate)

    build_cmd = commands.add_parser("build-test", help="build the test-set draft (no LLM)")
    build_cmd.set_defaults(run=_build_test)

    evaluate_cmd = commands.add_parser("evaluate", help="measure a scorer on the test set")
    evaluate_cmd.add_argument("--scorer", choices=["rules", "protectai"], required=True)
    evaluate_cmd.set_defaults(run=_evaluate)
    return parser
