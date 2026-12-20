import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from askrepo.chunking.export import read_chunks_jsonl
from askrepo.embeddings.local import LocalEmbedder

from askrepo.embeddings.inputs import (
    SUPPORTED_INPUT_MODES,
    EmbeddingInputConfig,
    prepare_embedding_inputs,
)


def benchmark_dataset(path, embedder):
    chunks = read_chunks_jsonl(path)

    if not chunks:
        raise ValueError(f"Empty dataset: {path}")

    print("\n" + "=" * 90)
    print("Dataset:", path)
    print("Chunks:", len(chunks))
    print("Model:", embedder.model_name)
    print("Token limit:", embedder.max_input_tokens)
    print("=" * 90)

    baseline_tokens = None

    for mode in SUPPORTED_INPUT_MODES:

        start = perf_counter()

        inputs = prepare_embedding_inputs(
            chunks,
            EmbeddingInputConfig(mode=mode),
        )

        texts = [
            item.text
            for item in inputs
        ]

        preparation_time = perf_counter() - start

        start = perf_counter()

        lengths = np.array(
            embedder.token_lengths(texts)
        )

        tokenization_time = perf_counter() - start

        total_tokens = int(lengths.sum())

        if baseline_tokens is None:
            baseline_tokens = total_tokens

        overhead = (
            (total_tokens - baseline_tokens)
            / baseline_tokens
        ) * 100

        oversized = int(
            np.sum(
                lengths > embedder.max_input_tokens
            )
        )

        print(
            f"{mode:10} | "
            f"Tokens: {total_tokens:8} | "
            f"Avg: {lengths.mean():7.2f} | "
            f"P95: {np.percentile(lengths, 95):7.2f} | "
            f"Max: {lengths.max():4} | "
            f"Overhead: {overhead:6.2f}% | "
            f"Oversized: {oversized}"
        )

        print(
            f"  Preparation: {preparation_time:.4f}s | "
            f"Tokenization: {tokenization_time:.4f}s"
        )

        assert len(inputs) == len(chunks)

    # Prefer a chunk containing AST symbol information.
    example = next(
        (
            chunk for chunk in chunks
            if chunk.symbol_name
        ),
        chunks[0],
    )

    print("\nExample original chunk ID:")
    print(example.chunk_id)

    for mode in SUPPORTED_INPUT_MODES:

        item = prepare_embedding_inputs(
            [example],
            EmbeddingInputConfig(mode=mode),
        )[0]

        print(f"\n--- {mode.upper()} INPUT ---")
        print(item.text[:500])

        print("Input hash:", item.input_sha256)

        print(
            "Model tokens:",
            embedder.token_lengths([item.text])[0],
        )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "inputs",
        type=Path,
        nargs="+",
    )

    args = parser.parse_args()

    start = perf_counter()

    embedder = LocalEmbedder()

    print(
        "Model loading time:",
        round(perf_counter() - start, 3),
        "seconds",
    )

    for path in args.inputs:
        benchmark_dataset(path, embedder)


if __name__ == "__main__":
    main()