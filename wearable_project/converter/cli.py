"""
Wearable Data Processing and Modeling project
Command line for the phone-health dump converter.
    wearable-project convert-chunks run     --input CHUNKS --output EXPORT [--workers N] [--no-verify]
    wearable-project convert-chunks verify  --input CHUNKS --output EXPORT [--workers N]
    wearable-project convert-chunks compare-reference --reference OLD_EXPORT --output EXPORT [--workers N]
"""


from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from typing import Any
from wearable_project.converter.contract import DEFAULT_BUCKETS, ConverterError


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {text}")
    return value


def _pyarrow_available() -> bool:
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        print("convert-chunks requires pyarrow (python -m pip install pyarrow)", file=sys.stderr)
        return False
    return True


def _print(report: dict[str, Any]) -> None:
    json.dump(report, sys.stdout, indent=2, sort_keys=True, default=str)
    sys.stdout.write("\n")


def _run(args: argparse.Namespace) -> int:
    if not _pyarrow_available():
        return 2
    from wearable_project.converter.pipeline import convert
    from wearable_project.converter.verify import verify

    try:
        manifest = convert(args.input, args.output, workers=args.workers, buckets=args.buckets,
                           keep_work=args.keep_work, progress=not args.no_progress)
    except ConverterError as exc:
        print(f"conversion failed: {exc}", file=sys.stderr)
        return 2
    report: dict[str, Any] = {"conversion": manifest}
    if not args.no_verify:
        try:
            report["verification"] = verify(args.input, args.output, workers=args.workers,
                                            progress=not args.no_progress)
        except ConverterError as exc:
            print(f"conversion finished but verification FAILED: {exc}", file=sys.stderr)
            return 2
    _print(report)
    return 0


def _verify(args: argparse.Namespace) -> int:
    if not _pyarrow_available():
        return 2
    from wearable_project.converter.verify import verify

    try:
        report = verify(args.input, args.output, workers=args.workers, progress=not args.no_progress)
    except ConverterError as exc:
        print(f"verification failed: {exc}", file=sys.stderr)
        return 2
    _print(report)
    return 0


def _compare(args: argparse.Namespace) -> int:
    from wearable_project.converter.reference import compare_with_reference

    report = compare_with_reference(args.reference, args.output, workers=args.workers, progress=not args.no_progress)
    _print(report)
    return 3 if report["defects_suspected"] else 0


def add_converter_commands(commands: Any) -> None:
    command = commands.add_parser(
        "convert-chunks",
        help="Rewrite a phone-health database dump (chunk_*.parquet) as a legacy cumulative monthly export",
    )
    actions = command.add_subparsers(dest="convert_action", required=True)

    run = actions.add_parser("run", help="Convert (resumable), then verify unless --no-verify")
    run.add_argument("--input", type=Path, required=True, help="Directory of chunk_NNNNNN.parquet files")
    run.add_argument("--output", type=Path, required=True, help="New export directory (e.g. exported-at-YYYY-MM)")
    run.add_argument("--workers", type=_positive_int, default=8)
    run.add_argument("--buckets", type=_positive_int, default=DEFAULT_BUCKETS)
    run.add_argument("--keep-work", action="store_true", help="Keep the partition shuffle files")
    run.add_argument("--no-verify", action="store_true")
    run.add_argument("--no-progress", action="store_true")
    run.set_defaults(_handler=_run)

    check = actions.add_parser("verify", help="Independently verify a finished conversion against its source")
    check.add_argument("--input", type=Path, required=True)
    check.add_argument("--output", type=Path, required=True)
    check.add_argument("--workers", type=_positive_int, default=8)
    check.add_argument("--no-progress", action="store_true")
    check.set_defaults(_handler=_verify)

    compare = actions.add_parser("compare-reference", help="Byte-level comparison with an earlier legacy export")
    compare.add_argument("--reference", type=Path, required=True)
    compare.add_argument("--output", type=Path, required=True)
    compare.add_argument("--workers", type=_positive_int, default=8)
    compare.add_argument("--no-progress", action="store_true")
    compare.set_defaults(_handler=_compare)
