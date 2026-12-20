from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np

from askrepo.chunking.models import Chunk
from askrepo.chunking.export import read_chunks_jsonl

from askrepo.embeddings.inputs import (
    EmbeddingInputConfig,
    prepare_embedding_inputs,
)


@dataclass(frozen=True)
class SearchHit:
    rank: int
    score: float
    chunk: Chunk


class ExactVectorIndex:

    def __init__(
        self,
        vectors: np.ndarray,
        chunks: list[Chunk],
        *,
        model_name: str,
        model_revision: str,
        input_mode: str,
    ):
        if not chunks:
            raise ValueError("Index cannot be empty.")

        if (
            vectors.ndim != 2
            or vectors.shape[0] != len(chunks)
            or vectors.shape[1] == 0
        ):
            raise ValueError("Invalid vector matrix shape.")

        if vectors.dtype != np.float32:
            raise ValueError("Vectors must use float32.")

        if not np.isfinite(vectors).all():
            raise ValueError("Vectors must be finite.")

        norms = np.linalg.norm(vectors, axis=1)

        if not np.allclose(norms, 1.0, atol=1e-5):
            raise ValueError("Vectors must be unit normalized.")

        if len({chunk.chunk_id for chunk in chunks}) != len(chunks):
            raise ValueError("Duplicate chunk IDs.")

        if not re.fullmatch(r"[0-9a-f]{40}", model_revision):
            raise ValueError("Invalid model revision.")

        EmbeddingInputConfig(mode=input_mode)

        self.vectors = vectors.copy(order="C")
        self.vectors.setflags(write=False)

        self.chunks = tuple(chunks)
        self.model_name = model_name
        self.model_revision = model_revision
        self.input_mode = input_mode

    @property
    def count(self) -> int:
        return len(self.chunks)

    @property
    def dimension(self) -> int:
        return self.vectors.shape[1]

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
    ) -> list[SearchHit]:

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        query = np.asarray(
            query_vector,
            dtype=np.float32,
        )

        if query.shape != (self.dimension,):
            raise ValueError("Invalid query vector shape.")

        if not np.isfinite(query).all():
            raise ValueError("Query vector must be finite.")

        norm = np.linalg.norm(query)

        if not np.isfinite(norm) or norm == 0:
            raise ValueError("Invalid query vector norm.")

        query = query / norm

        # Exact cosine similarity against every vector.
        scores = self.vectors @ query

        # Protect against small floating-point errors.
        scores = np.clip(scores, -1.0, 1.0)

        k = min(top_k, self.count)

        # Highest similarity first.
        indices = np.argsort(
            -scores,
            kind="stable",
        )[:k]

        return [
            SearchHit(
                rank=rank,
                score=float(scores[index]),
                chunk=self.chunks[index],
            )
            for rank, index in enumerate(indices, start=1)
        ]


def load_exact_index(
    chunks_path: Path,
    embeddings_path: Path,
) -> ExactVectorIndex:

    chunks = read_chunks_jsonl(chunks_path)

    with np.load(embeddings_path, allow_pickle=False) as data:

        if data["format_version"].item() != 1:
            raise ValueError("Unsupported collection format.")

        vectors = data["vectors"]
        ids = data["chunk_ids"]
        hashes = data["input_hashes"]

        model_name = str(data["model_name"].item())
        model_revision = str(data["model_revision"].item())
        input_mode = str(data["input_mode"].item())

    if (
        ids.ndim != 1
        or hashes.ndim != 1
        or ids.dtype.kind != "U"
        or hashes.dtype.kind != "U"
        or len(ids) != len(hashes)
    ):
        raise ValueError("Invalid collection metadata.")

    chunk_ids = ids.tolist()
    input_hashes = hashes.tolist()

    if len(set(chunk_ids)) != len(chunk_ids):
        raise ValueError("Duplicate stored chunk IDs.")

    chunks_by_id = {
        chunk.chunk_id: chunk
        for chunk in chunks
    }

    if len(chunks_by_id) != len(chunks):
        raise ValueError("Duplicate dataset chunk IDs.")

    if set(chunk_ids) != set(chunks_by_id):
        raise ValueError(
            "Embedding collection and chunk dataset do not match."
        )

    # Reconstruct the exact order of the vector rows.
    ordered_chunks = [
        chunks_by_id[chunk_id]
        for chunk_id in chunk_ids
    ]

    config = EmbeddingInputConfig(mode=input_mode)

    expected_inputs = prepare_embedding_inputs(
        ordered_chunks,
        config,
    )

    for item, stored_hash in zip(
        expected_inputs,
        input_hashes,
    ):
        if item.input_sha256 != stored_hash:
            raise ValueError(
                f"Embedding input changed for {item.chunk_id}"
            )

    return ExactVectorIndex(
        vectors,
        ordered_chunks,
        model_name=model_name,
        model_revision=model_revision,
        input_mode=input_mode,
    )