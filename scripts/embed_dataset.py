import argparse
import re

from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from askrepo.chunking.export import read_chunks_jsonl
from askrepo.embeddings.local import LocalEmbedder

from askrepo.embeddings.inputs import (
    SUPPORTED_INPUT_MODES,
    EmbeddingInputConfig,
    prepare_embedding_inputs,
)

from askrepo.embeddings.pipeline import (
    build_embedding_collection,
    write_collection_npz,
)


def benchmark_batches(chunks, embedder, config, args):

    sample_size = min(
        args.sample_size,
        len(chunks),
    )

    indices = np.linspace(
        0,
        len(chunks) - 1,
        num=sample_size,
        dtype=int,
    )

    sample = [
        chunks[index] for index in indices
    ]

    texts = [
        item.text
        for item in prepare_embedding_inputs(
            sample,
            config,
        )
    ]

    print("\nSample size:", sample_size)
    print("Input mode:", config.mode)
    print("Repeats:", args.repeats)

    print("Warming up model...")
    embedder.embed(texts[:1])

    reference_vectors = None
    results = []

    for batch_size in args.batch_sizes:

        timings = []
        minimum_similarity = 1.0

        for _ in range(args.repeats):

            start = perf_counter()

            vectors = embedder.embed(
                texts,
                batch_size=batch_size,
                show_progress=True,
            )

            elapsed = perf_counter() - start

            timings.append(elapsed)

            if reference_vectors is None:
                reference_vectors = vectors.copy()

            similarities = np.sum(
                vectors * reference_vectors,
                axis=1,
            )

            minimum_similarity = min(
                minimum_similarity,
                float(similarities.min()),
            )

        elapsed = median(timings)
        throughput = sample_size / elapsed

        results.append(
            (batch_size, throughput)
        )

        print(
            f"Batch: {batch_size:3} | "
            f"Time: {elapsed:8.3f}s | "
            f"Throughput: {throughput:6.2f} chunks/s | "
            f"Min cosine: {minimum_similarity:.6f} | "
            f"Estimated full time: "
            f"{len(chunks) / throughput:.2f}s"
        )

    best = max(
        results,
        key=lambda item: item[1],
    )

    print("\nFastest observed batch size:", best[0])
    print("Throughput:", round(best[1], 2))


def generate_collection(chunks, embedder, config, args):

    collection = build_embedding_collection(
        chunks,
        embedder,
        config,
        batch_size=args.batch_size,
        show_progress=True,
    )

    print("\n========== Embedding Collection ==========")

    print("Model:", collection.model_name)
    print("Revision:", collection.model_revision)
    print("Input mode:", collection.input_mode)
    print("Batch size:", collection.batch_size)
    print("Chunks:", collection.count)
    print("Dimensions:", collection.dimension)
    print("Shape:", collection.vectors.shape)
    print("Data type:", collection.vectors.dtype)

    print(
        "Embedding time:",
        round(collection.elapsed_seconds, 3),
        "seconds",
    )

    print(
        "Throughput:",
        round(collection.throughput, 2),
        "chunks/s",
    )

    print(
        "Vector memory:",
        round(collection.vectors.nbytes / 1024**2, 3),
        "MiB",
    )

    write_collection_npz(
        collection,
        args.output,
    )

    print("Output:", args.output.resolve())

    print(
        "File size:",
        round(args.output.stat().st_size / 1024**2, 3),
        "MiB",
    )

    print("==========================================")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("dataset", type=Path)

    parser.add_argument(
        "--revision",
        required=True,
    )

    parser.add_argument(
        "--input-mode",
        choices=SUPPORTED_INPUT_MODES,
        default="metadata",
    )

    operation = parser.add_mutually_exclusive_group(
        required=True,
    )

    operation.add_argument(
        "--benchmark",
        action="store_true",
    )

    operation.add_argument(
        "--output",
        type=Path,
    )

    parser.add_argument(
        "--sample-size",
        type=int,
        default=24,
    )

    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[2, 4, 8, 16],
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )

    args = parser.parse_args()

    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        parser.error("Provide an exact 40-character model revision.")

    if min(
        args.sample_size,
        args.repeats,
        args.batch_size,
        *args.batch_sizes,
    ) <= 0:
        parser.error("Sample, repeat and batch sizes must be positive.")

    if args.output and args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    chunks = read_chunks_jsonl(args.dataset)

    if not chunks:
        parser.error("Dataset contains no chunks.")

    config = EmbeddingInputConfig(
        mode=args.input_mode,
    )

    print("Dataset:", args.dataset)
    print("Total chunks:", len(chunks))

    start = perf_counter()

    embedder = LocalEmbedder(
        revision=args.revision,
        local_files_only=True,
    )

    print("Model:", embedder.model_name)
    print("Revision:", embedder.revision)
    print("Device:", embedder.device)
    print("Dimensions:", embedder.dimension)

    print(
        "Model loading time:",
        round(perf_counter() - start, 3),
    )

    if args.benchmark:
        benchmark_batches(
            chunks,
            embedder,
            config,
            args,
        )
    else:
        generate_collection(
            chunks,
            embedder,
            config,
            args,
        )


if __name__ == "__main__":
    main()