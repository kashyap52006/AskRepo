import argparse

from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

from askrepo.ingestion.files import discover_files
from askrepo.ingestion.documents import extract_documents

from askrepo.chunking.token import (
    TokenChunkConfig,
    token_chunk_documents,
    count_tokens,
)

from askrepo.chunking.recursive import (
    RecursiveChunkConfig,
    recursive_chunk_documents,
)

from askrepo.chunking.python_ast import (
    parse_python_symbols,
    flatten_symbols,
    ast_chunk_documents,
)

from benchmark_token_chunking import (
    report,
    verify_content_coverage,
    whole_line_rate,
)


def symbol_preservation(
    documents,
    chunks,
    max_tokens,
):

    by_path = defaultdict(list)

    for chunk in chunks:

        by_path[chunk.relative_path].append(
            chunk
        )

    total = 0
    eligible = 0
    preserved = 0

    for doc in documents:

        symbols = parse_python_symbols(doc)

        if symbols is None:
            continue

        for symbol in flatten_symbols(symbols):

            total += 1

            content = doc.content[
                symbol.start_char:symbol.end_char
            ]

            if count_tokens(content) > max_tokens:
                continue

            eligible += 1

            if any(

                c.start_char <= symbol.start_char
                and c.end_char >= symbol.end_char

                for c in by_path[doc.relative_path]

            ):
                preserved += 1

    return total, eligible, preserved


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

    python_documents = [
        doc for doc in documents
        if doc.language == "python"
    ]

    parsed_count = sum(

        parse_python_symbols(doc) is not None

        for doc in python_documents
    )

    original_tokens = sum(
        count_tokens(doc.content)
        for doc in documents
    )

    print("Repository:", args.repository)
    print("Documents:", len(documents))
    print("Python documents:", len(python_documents))
    print("Successfully parsed:", parsed_count)
    print("Original tokens:", original_tokens)
    print()

    token_config = TokenChunkConfig(
        max_tokens=512,
        overlap_tokens=100,
    )

    recursive_config = RecursiveChunkConfig(
        max_tokens=512,
        overlap_tokens=100,
    )

    strategies = [
        (
            "Token",
            token_chunk_documents,
            token_config,
        ),
        (
            "Recursive",
            recursive_chunk_documents,
            recursive_config,
        ),
        (
            "AST",
            ast_chunk_documents,
            recursive_config,
        ),
    ]

    for label, chunker, config in strategies:

        start = perf_counter()

        chunks = chunker(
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
            n <= config.max_tokens
            for n in counts
        )

        report(
            label,
            counts,
            original_tokens,
            elapsed,
        )

        total, eligible, preserved = symbol_preservation(
            documents,
            chunks,
            config.max_tokens,
        )

        print("  Discovered symbols:", total)
        print("  Eligible symbols:", eligible)
        print("  Preserved symbols:", preserved)

        if eligible:

            print(
                "  Symbol preservation:",
                f"{preserved / eligible * 100:.2f}%"
            )

        else:
            print("  Symbol preservation: N/A")

        print(
            "  Whole-line rate:",
            f"{whole_line_rate(documents, chunks):.2f}%"
        )

        print(
            "  Chunk strategies:",
            dict(Counter(c.strategy for c in chunks))
        )

        print(
            "  Whitespace-only chunks:",
            sum(not c.content.strip() for c in chunks),
        )

        print()


if __name__ == "__main__":
    main()