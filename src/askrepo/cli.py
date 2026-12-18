import argparse
import sys

from collections import Counter
from pathlib import Path

from .ingestion.pipeline import (
    IngestionResult,
    ingest_repository,
)
from .ingestion.repository import RepositoryCloneError
from .ingestion.documents import ContentExtractionError


def positive_int(value: str) -> int:

    number = int(value)

    if number <= 0:
        raise argparse.ArgumentTypeError(
            "Value must be a positive integer."
        )

    return number


def build_parser() -> argparse.ArgumentParser:

    parser = argparse.ArgumentParser(
        prog="askrepo",
        description="Question-answering assistant for GitHub repositories.",
    )

    subparsers = parser.add_subparsers(
        dest="command",
    )

    ingest_parser = subparsers.add_parser(
        "ingest",
        help="Download and process a GitHub repository.",
    )

    ingest_parser.add_argument(
        "url",
        help="Public GitHub repository URL.",
    )

    ingest_parser.add_argument(
        "--workspace",
        type=Path,
        default=Path("data/repositories"),
        help="Directory for downloaded repositories.",
    )

    ingest_parser.add_argument(
        "--max-file-kib",
        type=positive_int,
        default=256,
        help="Maximum selected file size in KiB (default: 256).",
    )

    return parser


# Format the ingetion report

def format_ingestion_report(
    result: IngestionResult,
) -> str:

    cloned = result.cloned
    discovery = result.discovery
    extraction = result.extraction

    languages = Counter(
        doc.language for doc in extraction.documents
    )

    acceptance_rate = (
        len(extraction.documents) / discovery.total_paths * 100
        if discovery.total_paths
        else 0.0
    )

    lines = [
        "",
        "========== AskRepo Ingestion Report ==========",
        f"Repository: {cloned.ref.full_name}",
        f"Commit SHA: {cloned.commit_sha}",
        f"Local path: {cloned.path}",
        "",
        f"Total tracked paths: {discovery.total_paths}",
        f"Selected candidates: {len(discovery.files)}",
        f"Documents: {len(extraction.documents)}",
        f"Acceptance rate: {acceptance_rate:.2f}%",
        f"Skipped during discovery: {discovery.skipped}",
        f"Skipped during extraction: {extraction.skipped}",
        "",
        f"Total lines: {extraction.total_lines}",
        f"Total bytes: {extraction.total_bytes}",
        "",
        "Language distribution:",
    ]

    for language, count in languages.most_common():
        lines.append(f"  {language}: {count}")

    lines.extend([
        "",
        "Performance:",
        f"  Cloning: {cloned.elapsed_seconds:.3f}s",
        f"  Discovery: {result.discovery_seconds:.3f}s",
        f"  Extraction: {result.extraction_seconds:.3f}s",
        f"  Total: {result.elapsed_seconds:.3f}s",
        "==============================================",
    ])

    return "\n".join(lines)



# Main CLI function

def main(argv: list[str] | None = None) -> int:

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    try:
        result = ingest_repository(
            url=args.url,
            workspace=args.workspace,
            max_file_bytes=args.max_file_kib * 1024,
        )

    except (
        ValueError,
        RepositoryCloneError,
        ContentExtractionError,
        OSError,
    ) as exc:

        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(format_ingestion_report(result))

    if not result.extraction.documents:
        print(
            "Error: No usable documents found.",
            file=sys.stderr,
        )
        return 1

    return 0