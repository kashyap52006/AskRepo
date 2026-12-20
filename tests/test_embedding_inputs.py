from dataclasses import replace

import pytest

from askrepo.chunking.models import Chunk

from askrepo.embeddings.inputs import (
    EmbeddingInputConfig,
    format_embedding_input,
    prepare_embedding_inputs,
)


@pytest.fixture
def chunk():
    return Chunk(
        chunk_id="chunk-1",
        repository="example/repo",
        commit_sha="abc123",
        relative_path="src/auth/validator.py",
        blob_sha="blob123",
        language="python",
        start_line=10,
        end_line=11,
        strategy="ast",
        content="def validate(value):\n    return value is not None\n",
        source_url="https://github.com/example/repo",
        symbol_name="validate",
        symbol_kind="function",
        symbol_complete=True,
    )


def test_raw_input(chunk):
    result = format_embedding_input(
        chunk,
        EmbeddingInputConfig(mode="raw"),
    )

    assert result == chunk.content


def test_path_input(chunk):
    result = format_embedding_input(
        chunk,
        EmbeddingInputConfig(mode="path"),
    )

    assert result == (
        "File: src/auth/validator.py\n\n"
        + chunk.content
    )


def test_metadata_input(chunk):
    result = format_embedding_input(
        chunk,
        EmbeddingInputConfig(mode="metadata"),
    )

    assert "File: src/auth/validator.py" in result
    assert "Language: python" in result
    assert "Symbol: validate" in result
    assert "Kind: function" in result
    assert result.endswith(chunk.content)


def test_missing_symbol_metadata(chunk):
    chunk = replace(
        chunk,
        symbol_name=None,
        symbol_kind=None,
    )

    result = format_embedding_input(
        chunk,
        EmbeddingInputConfig(),
    )

    assert "Symbol:" not in result
    assert "Kind:" not in result
    assert "Language: python" in result


def test_invalid_input_mode():
    with pytest.raises(ValueError, match="Unsupported"):
        EmbeddingInputConfig(mode="unknown")


def test_reject_blank_content(chunk):
    chunk = replace(
        chunk,
        content="   \n",
    )

    with pytest.raises(ValueError, match="no usable content"):
        format_embedding_input(
            chunk,
            EmbeddingInputConfig(),
        )


def test_prepare_preserves_order(chunk):
    second = replace(
        chunk,
        chunk_id="chunk-2",
    )

    results = prepare_embedding_inputs(
        [chunk, second],
        EmbeddingInputConfig(),
    )

    assert [item.chunk_id for item in results] == [
        "chunk-1",
        "chunk-2",
    ]


def test_input_hash_is_deterministic(chunk):
    config = EmbeddingInputConfig()

    first = prepare_embedding_inputs([chunk], config)[0]
    second = prepare_embedding_inputs([chunk], config)[0]

    assert first.input_sha256 == second.input_sha256
    assert len(first.input_sha256) == 64


def test_different_modes_produce_different_hashes(chunk):
    raw = prepare_embedding_inputs(
        [chunk],
        EmbeddingInputConfig(mode="raw"),
    )[0]

    enriched = prepare_embedding_inputs(
        [chunk],
        EmbeddingInputConfig(mode="metadata"),
    )[0]

    assert raw.input_sha256 != enriched.input_sha256