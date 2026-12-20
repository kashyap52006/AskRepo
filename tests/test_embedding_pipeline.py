from dataclasses import replace

import numpy as np
import pytest

from askrepo.chunking.models import Chunk
from askrepo.embeddings.inputs import EmbeddingInputConfig

from askrepo.embeddings.pipeline import (
    build_embedding_collection,
    write_collection_npz,
)


class FakeEmbedder:
    model_name = "fake-model"
    revision = "a" * 40

    def embed(self, texts, **kwargs):
        return np.eye(
            len(texts),
            3,
            dtype=np.float32,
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
        content="print('hello')",
        source_url="https://github.com/example/repo",
    )

    second = replace(
        first,
        chunk_id="chunk-2",
        relative_path="utils.py",
        content="def add(a, b): return a + b",
    )

    return [first, second]


@pytest.fixture
def collection(chunks):
    return build_embedding_collection(
        chunks,
        FakeEmbedder(),
        EmbeddingInputConfig(),
    )


def test_collection_alignment(collection):
    assert collection.count == 2
    assert collection.dimension == 3

    assert collection.chunk_ids == (
        "chunk-1",
        "chunk-2",
    )

    assert np.array_equal(
        collection.vectors[0],
        [1.0, 0.0, 0.0],
    )

    assert np.array_equal(
        collection.vectors[1],
        [0.0, 1.0, 0.0],
    )

    assert len(collection.input_hashes) == 2


def test_empty_collection():
    with pytest.raises(ValueError, match="No chunks"):
        build_embedding_collection(
            [],
            FakeEmbedder(),
            EmbeddingInputConfig(),
        )


def test_duplicate_ids(chunks):
    with pytest.raises(ValueError, match="Duplicate"):
        build_embedding_collection(
            [chunks[0], chunks[0]],
            FakeEmbedder(),
            EmbeddingInputConfig(),
        )


def test_model_revision_required(chunks):
    embedder = FakeEmbedder()
    embedder.revision = None

    with pytest.raises(ValueError, match="revision"):
        build_embedding_collection(
            chunks,
            embedder,
            EmbeddingInputConfig(),
        )


def test_npz_export(collection, tmp_path):
    path = tmp_path / "vectors.npz"

    write_collection_npz(collection, path)

    with np.load(path, allow_pickle=False) as data:
        assert np.array_equal(
            data["vectors"],
            collection.vectors,
        )

        assert data["chunk_ids"].tolist() == [
            "chunk-1",
            "chunk-2",
        ]

        assert data["model_revision"].item() == "a" * 40

        assert data["input_hashes"].tolist() == list(
            collection.input_hashes
        )


def test_no_overwrite(collection, tmp_path):
    path = tmp_path / "vectors.npz"

    write_collection_npz(collection, path)

    original = path.read_bytes()

    with pytest.raises(FileExistsError):
        write_collection_npz(collection, path)

    assert path.read_bytes() == original