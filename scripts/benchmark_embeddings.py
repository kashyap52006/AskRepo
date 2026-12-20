import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from askrepo.chunking.export import read_chunks_jsonl
from askrepo.embeddings.local import LocalEmbedder

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("input", type=Path)
    parser.add_argument("--sample-size", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=8)

    args = parser.parse_args()

    if args.sample_size <= 0 or args.batch_size <= 0:
        parser.error("Sample size and batch size must be positive.")

    chunks = read_chunks_jsonl(args.input)

    if not chunks:
        parser.error("Dataset contains no chunks.")

    print("Dataset:", args.input)
    print("Total chunks:", len(chunks))

    start = perf_counter()

    embedder = LocalEmbedder()

    print("Model:", embedder.model_name)
    print("Device:", embedder.device)
    print("Dimensions:", embedder.dimension)
    print("Model token limit:", embedder.max_input_tokens)
    print("Model loading time:", round(perf_counter() - start, 3))

    texts = [chunk.content for chunk in chunks]

    lengths = np.array(
        embedder.token_lengths(texts)
    )

    print("\nToken compatibility:")
    print("Average:", round(float(lengths.mean()), 2))
    print("P95:", round(float(np.percentile(lengths, 95)), 2))
    print("Maximum:", int(lengths.max()))
    print(
        "Exceeding model limit:",
        int(np.sum(lengths > embedder.max_input_tokens)),
    )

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
        texts[index]
        for index in indices
    ]

    # Warm up the model before benchmarking.
    embedder.embed(sample[:1])

    start = perf_counter()

    vectors = embedder.embed(
        sample,
        batch_size=args.batch_size,
        show_progress=True,
    )

    elapsed = perf_counter() - start
    throughput = sample_size / elapsed

    norms = np.linalg.norm(vectors, axis=1)

    print("\nEmbedding report:")
    print("Sample size:", sample_size)
    print("Batch size:", args.batch_size)
    print("Shape:", vectors.shape)
    print("Data type:", vectors.dtype)
    print("Total time:", round(elapsed, 3), "seconds")
    print("Chunks per second:", round(throughput, 2))
    print("Vector memory:", vectors.nbytes, "bytes")
    print("Minimum norm:", float(norms.min()))
    print("Maximum norm:", float(norms.max()))
    print("All finite:", bool(np.isfinite(vectors).all()))

    print(
        "Estimated full dataset time:",
        round(len(chunks) / throughput, 2),
        "seconds",
    )

    print("\nFirst 10 embedding values:")
    print(vectors[0, :10])

if __name__ == "__main__":
    main()