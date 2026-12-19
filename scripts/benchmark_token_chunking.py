import argparse
import math

from collections import defaultdict
from pathlib import Path
from time import perf_counter

from askrepo.ingestion.files import discover_files
from askrepo.ingestion.documents import extract_documents

from askrepo.chunking.line import (
    LineChunkConfig,
    chunk_documents,
)

from askrepo.chunking.token import (
    TokenChunkConfig,
    token_chunk_documents,
    count_tokens,
)
from askrepo.chunking.recursive import (
    RecursiveChunkConfig,
    recursive_chunk_documents,
)


def report(
    label,
    counts,
    original_tokens,
    elapsed,
):

    if not counts:
        print(f"{label}: No chunks")
        return

    total = sum(counts)

    sorted_counts = sorted(counts)

    p95_index = math.ceil(
        len(counts) * 0.95
    ) - 1

    p95 = sorted_counts[p95_index]

    overhead = (
        (total - original_tokens)
        / original_tokens * 100
        if original_tokens
        else 0
    )

    print(
        f"{label:18} | "
        f"Chunks: {len(counts):5} | "
        f"Tokens: {total:8} | "
        f"Avg: {total / len(counts):7.1f} | "
        f"P95: {p95:5} | "
        f"Max: {max(counts):5} | "
        f">512: {sum(n > 512 for n in counts):4} | "
        f"Overhead: {overhead:6.2f}% | "
        f"Time: {elapsed:.4f}s"
    )


def verify_content_coverage(
    documents,
    chunks,
):

    by_path = defaultdict(list)

    for chunk in chunks:
        by_path[chunk.relative_path].append(chunk)

    for document in documents:

        covered_until = 0

        for chunk in by_path[document.relative_path]:

            assert chunk.start_char <= covered_until

            assert chunk.content == document.content[
                chunk.start_char:chunk.end_char
            ]

            covered_until = max(
                covered_until,
                chunk.end_char,
            )

        assert covered_until == len(
            document.content
        )

def whole_line_rate(documents, chunks):

    sources = {
        doc.relative_path: doc.content
        for doc in documents
    }

    aligned = 0

    for chunk in chunks:

        text = sources[chunk.relative_path]

        start = chunk.start_char
        end = chunk.end_char

        starts_at_line_boundary = (
            start == 0
            or text[start - 1] == "\n"
        )

        ends_at_line_boundary = (
            end == len(text)
            or text[end - 1] == "\n"
        )

        if (
            starts_at_line_boundary
            and ends_at_line_boundary
        ):
            aligned += 1

    return (
        aligned / len(chunks) * 100
        if chunks
        else 0.0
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

    original_tokens = sum(
        count_tokens(d.content)
        for d in documents
    )

    print("Repository:", args.repository)
    print("Commit:", args.commit_sha)
    print("Documents:", len(documents))
    print("Original tokens:", original_tokens)
    print()

    # Existing line-based baseline.
    start = perf_counter()

    line_chunks = chunk_documents(
        documents,
        LineChunkConfig(
            max_lines=50,
            overlap_lines=10,
        ),
    )

    elapsed = perf_counter() - start

    line_counts = [
        count_tokens(c.content)
        for c in line_chunks
    ]

    report(
        "Line 50/10",
        line_counts,
        original_tokens,
        elapsed,
    )

    # Token-based configurations.
    configurations = [
        (256, 0),
        (256, 50),
        (512, 0),
        (512, 100),
        (1024, 0),
        (1024, 200),
    ]

    for max_tokens, overlap in configurations:

        config = TokenChunkConfig(
            max_tokens=max_tokens,
            overlap_tokens=overlap,
        )

        start = perf_counter()

        chunks = token_chunk_documents(
            documents,
            config,
        )

        elapsed = perf_counter() - start

        verify_content_coverage(
            documents,
            chunks,
        )

        counts = [
            c.token_count
            for c in chunks
        ]

        assert all(
            n <= max_tokens
            for n in counts
        )

        report(
            f"Token {max_tokens}/{overlap}",
            counts,
            original_tokens,
            elapsed,
        )
        print(
            f"    Whole-line rate: "
            f"{whole_line_rate(documents, chunks):.2f}%"
        )

    print()
    print("Recursive chunking configurations:")
    print()

    for max_tokens, overlap in configurations:

        config = RecursiveChunkConfig(
            max_tokens=max_tokens,
            overlap_tokens=overlap,
        )

        start = perf_counter()

        chunks = recursive_chunk_documents(
            documents,
            config,
        )

        elapsed = perf_counter() - start

        verify_content_coverage(
            documents,
            chunks,
        )

        counts = [
            c.token_count
            for c in chunks
        ]

        assert all(
            n <= max_tokens
            for n in counts
        )

        report(
            f"Rec {max_tokens}/{overlap}",
            counts,
            original_tokens,
            elapsed,
        )

        print(
            f"    Whole-line rate: "
            f"{whole_line_rate(documents, chunks):.2f}%"
        )

    print()
    print(
        "All token and recursive configurations "
        "preserved source content."
    )




if __name__ == "__main__":
    main()