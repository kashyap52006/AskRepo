from dataclasses import replace

import numpy as np
import pytest

from askrepo.chunking.models import Chunk
from askrepo.chunking.export import write_chunks_jsonl

from askrepo.embeddings.inputs import (
    EmbeddingInputConfig,
    prepare_embedding_inputs,
)

from askrepo.embeddings.pipeline import (
    EmbeddingCollection,
    write_collection_npz,
)

from askrepo.retrieval.exact import (
    ExactVectorIndex,
    load_exact_index,
)


@pytest.fixture
def chunks():

    first = Chunk(
        chunk_id="chunk-1",
        repository="example/repo",
        commit_sha="abc123",
        relative_path="app.py",
        blob_sha="blob123",
        language="python",
        start_line=1,
        end_line=1,
        strategy="recursive",
        content="Application routing",
        source_url="https://github.com/example/repo",
    )

    second = replace(
        first,
        chunk_id="chunk-2",
        content="Database configuration",
    )

    third = replace(
        first,
        chunk_id="chunk-3",
        content="Authentication logic",
    )

    return [first, second, third]


@pytest.fixture
def vectors():
    return np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [-1.0, 0.0],
        ],
        dtype=np.float32,
    )


@pytest.fixture
def index(chunks, vectors):

    return ExactVectorIndex(
        vectors,
        chunks,
        model_name="fake-model",
        model_revision="a" * 40,
        input_mode="metadata",
    )


def test_search_ranking(index):

    hits = index.search(
        np.array([3.0, 4.0]),
        top_k=3,
    )

    assert [
        hit.chunk.chunk_id for hit in hits
    ] == [
        "chunk-2",
        "chunk-1",
        "chunk-3",
    ]

    assert [
        hit.score for hit in hits
    ] == pytest.approx(
        [0.8, 0.6, -0.6]
    )


def test_top_k(index):

    hits = index.search(
        np.array([1.0, 0.0]),
        top_k=1,
    )

    assert len(hits) == 1
    assert hits[0].rank == 1
    assert hits[0].score == pytest.approx(1.0)


def test_top_k_exceeds_collection(index):

    hits = index.search(
        np.array([1.0, 0.0]),
        top_k=100,
    )

    assert len(hits) == 3


def test_stable_tie_order(index):

    hits = index.search(
        np.array([0.0, 1.0]),
        top_k=3,
    )

    assert [
        hit.chunk.chunk_id for hit in hits
    ] == [
        "chunk-2",
        "chunk-1",
        "chunk-3",
    ]


@pytest.mark.parametrize(
    "query",
    [
        [1.0],
        [0.0, 0.0],
        [np.nan, 0.0],
        [np.inf, 1.0],
    ],
)
def test_invalid_queries(index, query):

    with pytest.raises(ValueError):
        index.search(np.array(query))


def test_invalid_top_k(index):

    with pytest.raises(ValueError):
        index.search(
            np.array([1.0, 0.0]),
            top_k=0,
        )


def test_reject_non_normalized_vectors(chunks, vectors):

    with pytest.raises(ValueError, match="normalized"):
        ExactVectorIndex(
            vectors * 2,
            chunks,
            model_name="fake-model",
            model_revision="a" * 40,
            input_mode="metadata",
        )


@pytest.fixture
def artifacts(tmp_path, chunks, vectors):

    inputs = prepare_embedding_inputs(
        chunks,
        EmbeddingInputConfig(),
    )

    collection = EmbeddingCollection(
        vectors=vectors,
        chunk_ids=tuple(c.chunk_id for c in chunks),
        input_hashes=tuple(
            item.input_sha256 for item in inputs
        ),
        model_name="fake-model",
        model_revision="a" * 40,
        input_mode="metadata",
        batch_size=2,
        elapsed_seconds=1.0,
    )

    embeddings_path = tmp_path / "vectors.npz"

    write_collection_npz(
        collection,
        embeddings_path,
    )

    return embeddings_path


def test_load_reordered_chunks(tmp_path, chunks, artifacts):

    chunks_path = tmp_path / "chunks.jsonl"

    write_chunks_jsonl(
        list(reversed(chunks)),
        chunks_path,
    )

    index = load_exact_index(
        chunks_path,
        artifacts,
    )

    assert index.chunks[0].chunk_id == "chunk-1"

    hits = index.search(np.array([1.0, 0.0]))

    assert hits[0].chunk.chunk_id == "chunk-1"


def test_reject_missing_chunk(tmp_path, chunks, artifacts):

    chunks_path = tmp_path / "chunks.jsonl"

    write_chunks_jsonl(
        chunks[:2],
        chunks_path,
    )

    with pytest.raises(ValueError, match="do not match"):
        load_exact_index(
            chunks_path,
            artifacts,
        )


def test_reject_modified_input(tmp_path, chunks, artifacts):

    chunks_path = tmp_path / "chunks.jsonl"

    chunks[0] = replace(
        chunks[0],
        content="Modified content",
    )

    write_chunks_jsonl(
        chunks,
        chunks_path,
    )

    with pytest.raises(ValueError, match="input changed"):
        load_exact_index(
            chunks_path,
            artifacts,
        )