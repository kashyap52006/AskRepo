import argparse

from pathlib import Path
from time import perf_counter

from askrepo.embeddings.local import LocalEmbedder
from askrepo.retrieval.exact import load_exact_index
from askrepo.indexing.store import load_managed_index


def search_question(
    question,
    embedder,
    index,
    top_k,
    preview_chars,
):
    start = perf_counter()

    query_vector = embedder.embed(
        [question],
        batch_size=1,
    )[0]

    embedding_time = perf_counter() - start

    start = perf_counter()

    hits = index.search(
        query_vector,
        top_k=top_k,
    )

    search_time = perf_counter() - start

    print("\n" + "=" * 75)
    print("Question:", question)
    print("Retrieved chunks:", len(hits))

    print(
        "Query embedding:",
        round(embedding_time * 1000, 3),
        "ms",
    )

    print(
        "Vector search:",
        round(search_time * 1000, 3),
        "ms",
    )

    print(
        "Total retrieval latency:",
        round(
            (embedding_time + search_time) * 1000,
            3,
        ),
        "ms",
    )

    for hit in hits:

        chunk = hit.chunk

        print("\n" + "-" * 75)

        print(
            f"Rank: {hit.rank} | "
            f"Score: {hit.score:.6f}"
        )

        print("File:", chunk.relative_path)

        print(
            f"Lines: {chunk.start_line}-{chunk.end_line}"
        )

        print("Language:", chunk.language)

        if chunk.symbol_name:
            print("Symbol:", chunk.symbol_name)

        print("Source:", chunk.source_url)

        if preview_chars > 0:

            print("\nContent preview:")
            print(chunk.content[:preview_chars])

            if len(chunk.content) > preview_chars:
                print("...")

    print("=" * 75)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "chunks",
        type=Path,
        nargs="?",
    )

    parser.add_argument(
        "embeddings",
        type=Path,
        nargs="?",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--preview-chars",
        type=int,
        default=500,
    )

    parser.add_argument(
        "--question",
        type=str,
    )

    parser.add_argument(
        "--index-id",
        type=str,
    )

    parser.add_argument(
        "--index-root",
        type=Path,
        default=Path("data/indexes"),
    )

    args = parser.parse_args()

    if args.top_k <= 0:
        parser.error("top-k must be positive.")

    if args.preview_chars < 0:
        parser.error("preview-chars cannot be negative.")

    if args.question is not None and not args.question.strip():
        parser.error("Question cannot be blank.")

    start = perf_counter()

    if args.index_id is not None:

        if args.chunks is not None or args.embeddings is not None:
            parser.error(
                "Use either an index ID or artifact paths, not both."
            )

        manifest, index = load_managed_index(
            args.index_root,
            args.index_id,
        )

        print("Index ID:", manifest["index_id"])
        print("Repository:", manifest["repository"])
        print("Commit:", manifest["commit_sha"])
        print("Integrity verification: PASSED")

    else:

        if args.chunks is None or args.embeddings is None:
            parser.error(
                "Provide --index-id or both artifact paths."
            )

        index = load_exact_index(
            args.chunks,
            args.embeddings,
        )

    print("Indexed chunks:", index.count)
    print("Dimensions:", index.dimension)
    print("Input mode:", index.input_mode)

    print(
        "Index loading and validation:",
        round(perf_counter() - start, 4),
        "seconds",
    )

    start = perf_counter()

    embedder = LocalEmbedder(
        model_name=index.model_name,
        revision=index.model_revision,
        local_files_only=True,
    )

    if embedder.dimension != index.dimension:
        raise ValueError(
            "Query model and index dimensions do not match."
        )

    print("Model:", embedder.model_name)
    print("Revision:", embedder.revision)

    print(
        "Model loading time:",
        round(perf_counter() - start, 3),
        "seconds",
    )

    if args.question:

        search_question(
            args.question.strip(),
            embedder,
            index,
            args.top_k,
            args.preview_chars,
        )

        return

    print("\nAskRepo Semantic Search")
    print("Type 'exit' to quit.")

    while True:

        try:
            question = input("\nQuestion > ").strip()

        except (EOFError, KeyboardInterrupt):
            print("\nExiting AskRepo.")
            break

        if question.lower() in {"exit", "quit"}:
            break

        if not question:
            continue

        try:
            search_question(
                question,
                embedder,
                index,
                args.top_k,
                args.preview_chars,
            )

        except ValueError as error:
            print("Error:", error)


if __name__ == "__main__":
    main()
