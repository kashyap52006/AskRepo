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

from .chunking.pipeline import (
    SUPPORTED_STRATEGIES,
    ChunkingConfig,
    ChunkingResult,
    prepare_chunks,
)

from .chunking.export import write_chunks_jsonl

def positive_int(value: str) -> int:

    number = int(value)

    if number <= 0:
        raise argparse.ArgumentTypeError(
            "Value must be a positive integer."
        )

    return number

def non_negative_int(value: str) -> int:

    number = int(value)

    if number < 0:
        raise argparse.ArgumentTypeError(
            "Value must be non-negative."
        )

    return number


# def build_parser() -> argparse.ArgumentParser:

#     parser = argparse.ArgumentParser(
#         prog="askrepo",
#         description="Question-answering assistant for GitHub repositories.",
#     )

#     subparsers = parser.add_subparsers(
#         dest="command",
#     )

#     ingest_parser = subparsers.add_parser(
#         "ingest",
#         help="Download and process a GitHub repository.",
#     )

#     ingest_parser.add_argument(
#         "url",
#         help="Public GitHub repository URL.",
#     )

#     ingest_parser.add_argument(
#         "--workspace",
#         type=Path,
#         default=Path("data/repositories"),
#         help="Directory for downloaded repositories.",
#     )

#     ingest_parser.add_argument(
#         "--max-file-kib",
#         type=positive_int,
#         default=256,
#         help="Maximum selected file size in KiB (default: 256).",
#     )

#     return parser
def add_repository_arguments(parser):

    parser.add_argument(
        "url",
        help="Public GitHub repository URL.",
    )

    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path("data/repositories"),
        help="Directory for downloaded repositories.",
    )

    parser.add_argument(
        "--max-file-kib",
        type=positive_int,
        default=256,
        help="Maximum selected file size in KiB.",
    )


def build_parser() -> argparse.ArgumentParser:

    parser = argparse.ArgumentParser(
        prog="askrepo",
        description=(
            "Question-answering assistant "
            "for GitHub repositories."
        ),
    )

    subparsers = parser.add_subparsers(
        dest="command",
    )

    # Existing ingestion command.
    ingest_parser = subparsers.add_parser(
        "ingest",
        help="Download and process a repository.",
    )

    add_repository_arguments(
        ingest_parser
    )

    # New chunking command.
    chunk_parser = subparsers.add_parser(
        "chunk",
        help="Ingest a repository and prepare chunks.",
    )

    add_repository_arguments(
        chunk_parser
    )

    chunk_parser.add_argument(
        "--strategy",
        choices=SUPPORTED_STRATEGIES,
        default="recursive",
    )

    chunk_parser.add_argument(
        "--max-tokens",
        type=positive_int,
        default=512,
    )

    chunk_parser.add_argument(
        "--overlap-tokens",
        type=non_negative_int,
        default=100,
    )

    chunk_parser.add_argument(
        "--max-lines",
        type=positive_int,
        default=50,
    )

    chunk_parser.add_argument(
        "--overlap-lines",
        type=non_negative_int,
        default=10,
    )

    chunk_parser.add_argument(
        "--output",
        type=Path,
        help="Export prepared chunks to a new JSONL file.",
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


def format_chunking_report(
    result: ChunkingResult,
) -> str:

    strategies = Counter(
        c.strategy for c in result.chunks
    )

    lines = [
        "",
        "========== AskRepo Chunking Report ==========",
        f"Requested strategy: {result.config.strategy}",
        f"Tokenizer: {result.config.encoding_name}",
        f"Token budget: {result.config.max_tokens}",
        f"Raw chunks: {result.raw_count}",
        f"Whitespace skipped: {result.skipped_whitespace}",
        f"Usable chunks: {len(result.chunks)}",
        f"Total tokens: {result.total_tokens}",
        f"Maximum chunk tokens: {result.max_chunk_tokens}",
        f"Chunks over budget: {result.over_budget_count}",
        f"Actual strategies: {dict(strategies)}",
        f"Chunking time: {result.elapsed_seconds:.3f}s",
        "=============================================",
    ]

    return "\n".join(lines)

# Main CLI function

def main(argv: list[str] | None = None) -> int:

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:

        parser.print_help()
        return 0

    try:

        chunking_config = None

        # Validate chunking configuration before cloning.
        if args.command == "chunk":

            chunking_config = ChunkingConfig(
                strategy=args.strategy,
                max_tokens=args.max_tokens,
                overlap_tokens=args.overlap_tokens,
                max_lines=args.max_lines,
                overlap_lines=args.overlap_lines,
            )

            if args.output and args.output.exists():

                raise FileExistsError(
                    f"Output already exists: {args.output}"
                )

        ingestion = ingest_repository(
            url=args.url,
            workspace=args.workspace,
            max_file_bytes=args.max_file_kib * 1024,
        )

        print(
            format_ingestion_report(ingestion)
        )

        if not ingestion.extraction.documents:

            print(
                "Error: No usable documents found.",
                file=sys.stderr,
            )

            return 1

        if chunking_config is not None:

            result = prepare_chunks(
                documents=ingestion.extraction.documents,
                config=chunking_config,
            )

            print(
                format_chunking_report(result)
            )

            if not result.chunks:

                print(
                    "Error: No usable chunks found.",
                    file=sys.stderr,
                )

                return 1

            if args.output:

                written = write_chunks_jsonl(
                    chunks=result.chunks,
                    output_path=args.output,
                )

                print(f"Exported chunks: {written}")
                print(f"Output: {args.output.resolve()}")

    except (
        ValueError,
        RepositoryCloneError,
        ContentExtractionError,
        OSError,
    ) as exc:

        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0