from dataclasses import replace

import json
import numpy as np
import pytest

from askrepo.chunking.models import Chunk

from askrepo.chunking.export import (
    read_chunks_jsonl,
    write_chunks_jsonl,
)

from askrepo.embeddings.inputs import (
    EmbeddingInputConfig,
    prepare_embedding_inputs,
)

from askrepo.embeddings.pipeline import (
    EmbeddingCollection,
    write_collection_npz,
)

from askrepo.indexing.store import (
    register_index,
    load_managed_index,
)


@pytest.fixture
def artifacts(tmp_path):

    first = Chunk(
        chunk_id="chunk-1",
        repository="example/repo",
        commit_sha="b" * 40,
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

    chunks = [first, second]

    inputs = prepare_embedding_inputs(
        chunks,
        EmbeddingInputConfig(),
    )

    collection = EmbeddingCollection(
        vectors=np.eye(2, dtype=np.float32),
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

    chunks_path = tmp_path / "source.jsonl"
    embeddings_path = tmp_path / "source.npz"

    write_chunks_jsonl(
        chunks,
        chunks_path,
    )

    write_collection_npz(
        collection,
        embeddings_path,
    )

    return chunks_path, embeddings_path


def test_register_and_load(tmp_path, artifacts):

    root = tmp_path / "indexes"

    manifest, created = register_index(
        root,
        *artifacts,
    )

    assert created is True
    assert manifest["chunk_count"] == 2
    assert manifest["dimension"] == 2
    assert len(manifest["index_id"]) == 64

    # The bundle must not depend on the original files.
    for path in artifacts:
        path.unlink()

    loaded_manifest, index = load_managed_index(
        root,
        manifest["index_id"],
    )

    assert loaded_manifest == manifest
    assert index.count == 2


def test_register_is_idempotent(tmp_path, artifacts):

    root = tmp_path / "indexes"

    first, created = register_index(
        root,
        *artifacts,
    )

    second, created_again = register_index(
        root,
        *artifacts,
    )

    assert created is True
    assert created_again is False
    assert first == second

    assert len(list(root.iterdir())) == 1


def test_modified_file_detected(tmp_path, artifacts):

    root = tmp_path / "indexes"

    manifest, _ = register_index(
        root,
        *artifacts,
    )

    chunks_path = (
        root / manifest["index_id"] / "chunks.jsonl"
    )

    with chunks_path.open("ab") as file:
        file.write(b"\n")

    with pytest.raises(ValueError, match="checksum"):
        load_managed_index(
            root,
            manifest["index_id"],
        )


def test_modified_manifest_detected(tmp_path, artifacts):

    root = tmp_path / "indexes"

    manifest, _ = register_index(
        root,
        *artifacts,
    )

    path = (
        root / manifest["index_id"] / "manifest.json"
    )

    manifest["dimension"] = 999

    path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="metadata mismatch"):
        load_managed_index(
            root,
            manifest["index_id"],
        )


def test_invalid_index_id(tmp_path):

    with pytest.raises(ValueError, match="Invalid index ID"):
        load_managed_index(
            tmp_path,
            "../invalid",
        )


def test_incompatible_artifacts(tmp_path, artifacts):

    chunks_path, embeddings_path = artifacts

    chunks = read_chunks_jsonl(chunks_path)

    chunks[0] = replace(
        chunks[0],
        chunk_id="different-id",
    )

    modified_path = tmp_path / "modified.jsonl"

    write_chunks_jsonl(
        chunks,
        modified_path,
    )

    root = tmp_path / "indexes"

    with pytest.raises(ValueError, match="do not match"):
        register_index(
            root,
            modified_path,
            embeddings_path,
        )

    # Failed registration must not publish a bundle.
    assert list(root.iterdir()) == []


def test_different_artifact_bytes(tmp_path, artifacts):

    chunks_path, embeddings_path = artifacts

    root = tmp_path / "indexes"

    first, _ = register_index(
        root,
        *artifacts,
    )

    chunks = read_chunks_jsonl(chunks_path)

    reordered_path = tmp_path / "reordered.jsonl"

    write_chunks_jsonl(
        list(reversed(chunks)),
        reordered_path,
    )

    second, created = register_index(
        root,
        reordered_path,
        embeddings_path,
    )

    assert created is True

    assert first["index_id"] != second["index_id"]