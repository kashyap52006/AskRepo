import argparse

from collections import defaultdict
from pathlib import Path
from time import perf_counter

from askrepo.ingestion.files import discover_files
from askrepo.ingestion.documents import extract_documents

from askrepo.chunking.line import (
    LineChunkConfig,
    chunk_documents,
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("repo_path", type=Path)
    parser.add_argument("repository")
    parser.add_argument("commit_sha")

    args = parser.parse_args()

    discovery = discover_files(
        args.repo_path,
        args.commit_sha,
    )

    extraction = extract_documents(
        repo_path=args.repo_path,
        repository=args.repository,
        commit_sha=args.commit_sha,
        files=discovery.files,
    )

    documents = extraction.documents
    total_lines = extraction.total_lines

    configurations = [
        (25, 0),
        (25, 5),
        (50, 0),
        (50, 10),
        (100, 0),
        (100, 20),
    ]

    print("Repository:", args.repository)
    print("Commit:", args.commit_sha)
    print("Documents:", len(documents))
    print("Original lines:", total_lines)
    print()

    for max_lines, overlap in configurations:

        config = LineChunkConfig(
            max_lines=max_lines,
            overlap_lines=overlap,
        )

        start = perf_counter()

        chunks = chunk_documents(
            documents,
            config,
        )

        elapsed = perf_counter() - start

        chunk_lines = sum(
            c.line_count for c in chunks
        )

        overhead = (
            (chunk_lines - total_lines)
            / total_lines * 100
            if total_lines
            else 0
        )

        covered = defaultdict(set)

        for chunk in chunks:

            covered[chunk.relative_path].update(
                range(
                    chunk.start_line,
                    chunk.end_line + 1,
                )
            )

        covered_lines = sum(
            len(lines)
            for lines in covered.values()
        )

        coverage = (
            covered_lines / total_lines * 100
            if total_lines
            else 0
        )

        max_chars = max(
            (len(c.content) for c in chunks),
            default=0,
        )

        print(
            f"Size: {max_lines:3} | "
            f"Overlap: {overlap:2} | "
            f"Chunks: {len(chunks):5} | "
            f"Coverage: {coverage:.2f}% | "
            f"Overhead: {overhead:.2f}% | "
            f"Max chars: {max_chars} | "
            f"Time: {elapsed:.4f}s"
        )


if __name__ == "__main__":
    main()