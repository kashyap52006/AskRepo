from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import re

import numpy as np

from askrepo.chunking.models import Chunk
from askrepo.embeddings.local import LocalEmbedder

from askrepo.embeddings.inputs import (
    EmbeddingInputConfig,
    prepare_embedding_inputs,
)


@dataclass(frozen=True)
class EmbeddingCollection:
    vectors: np.ndarray
    chunk_ids: tuple[str, ...]
    input_hashes: tuple[str, ...]

    model_name: str
    model_revision: str
    input_mode: str
    batch_size: int

    elapsed_seconds: float

    @property
    def count(self) -> int:
        return len(self.chunk_ids)

    @property
    def dimension(self) -> int:
        return self.vectors.shape[1]

    @property
    def throughput(self) -> float:
        return self.count / self.elapsed_seconds


def build_embedding_collection(
    chunks: list[Chunk],
    embedder: LocalEmbedder,
    config: EmbeddingInputConfig,
    batch_size: int = 8,
    show_progress: bool = False,
) -> EmbeddingCollection:

    if not chunks:
        raise ValueError("No chunks available for embedding.")

    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    if not re.fullmatch(
        r"[0-9a-f]{40}",
        embedder.revision or "",
    ):
        raise ValueError("An exact model revision is required.")

    chunk_ids = tuple(
        chunk.chunk_id for chunk in chunks
    )

    if len(set(chunk_ids)) != len(chunk_ids):
        raise ValueError("Duplicate chunk IDs detected.")

    inputs = prepare_embedding_inputs(
        chunks,
        config,
    )

    texts = [
        item.text for item in inputs
    ]

    start = perf_counter()

    vectors = embedder.embed(
        texts,
        batch_size=batch_size,
        show_progress=show_progress,
    )

    elapsed = perf_counter() - start

    return EmbeddingCollection(
        vectors=vectors,
        chunk_ids=chunk_ids,
        input_hashes=tuple(
            item.input_sha256 for item in inputs
        ),
        model_name=embedder.model_name,
        model_revision=embedder.revision,
        input_mode=config.mode,
        batch_size=batch_size,
        elapsed_seconds=elapsed,
    )


def write_collection_npz(
    collection: EmbeddingCollection,
    output_path: Path,
) -> None:

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Exclusive creation prevents accidental overwrites.
    file = output_path.open("xb")

    try:
        with file:
            np.savez(
                file,
                format_version=1,
                vectors=collection.vectors,
                chunk_ids=np.array(
                    collection.chunk_ids,
                    dtype=str,
                ),
                input_hashes=np.array(
                    collection.input_hashes,
                    dtype=str,
                ),
                model_name=collection.model_name,
                model_revision=collection.model_revision,
                input_mode=collection.input_mode,
                batch_size=collection.batch_size,
            )

    except BaseException:
        output_path.unlink(missing_ok=True)
        raise