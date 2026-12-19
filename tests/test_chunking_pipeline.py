from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from askrepo.cli import main

from askrepo.ingestion.documents import Document

from askrepo.chunking.pipeline import (
    ChunkingConfig,
    prepare_chunks,
)

from askrepo.chunking.export import (
    write_chunks_jsonl,
    read_chunks_jsonl,
)


def make_document(content):

    return Document(
        repository="owner/project",
        commit_sha="a" * 40,
        relative_path="src/example.py",
        blob_sha="b" * 40,
        language="python",
        size_bytes=len(content.encode("utf-8")),
        content=content,
    )


# test all 4 stategies

@pytest.mark.parametrize(
    "strategy",
    ["line", "token", "recursive", "ast"],
)
def test_strategy_routing(strategy):

    doc = make_document(
        "def work():\n"
        "    return 1\n"
    )

    result = prepare_chunks(
        [doc],
        ChunkingConfig(
            strategy=strategy,
        ),
    )

    assert len(result.chunks) == 1
    assert result.raw_count == 1

    chunk = result.chunks[0]

    assert chunk.strategy == strategy
    assert chunk.content == doc.content
    assert chunk.token_count > 0
    assert chunk.tokenizer == "cl100k_base"

    assert result.total_tokens == chunk.token_count

# test white space removal

def test_whitespace_filtering():

    doc = make_document(
        "\nhello\n"
    )

    result = prepare_chunks(
        [doc],
        ChunkingConfig(
            strategy="line",
            max_lines=1,
            overlap_lines=0,
        ),
    )

    assert result.raw_count == 2
    assert result.skipped_whitespace == 1
    assert len(result.chunks) == 1

    assert result.chunks[0].content == "hello\n"


# test token budget reporting

def test_line_over_budget():

    doc = make_document(
        "word " * 100
    )

    result = prepare_chunks(
        [doc],
        ChunkingConfig(
            strategy="line",
            max_lines=1,
            overlap_lines=0,
            max_tokens=10,
            overlap_tokens=0,
        ),
    )

    assert result.over_budget_count == 1
    assert result.max_chunk_tokens > 10


def test_unknown_strategy():

    with pytest.raises(ValueError):

        ChunkingConfig(
            strategy="unknown",
        )


def test_invalid_overlap():

    with pytest.raises(ValueError):

        ChunkingConfig(
            strategy="recursive",
            max_tokens=10,
            overlap_tokens=10,
        )

# test export and import

def test_jsonl_round_trip(tmp_path):

    doc = make_document(
        "message = 'caf\u00e9'\n"
    )

    result = prepare_chunks(
        [doc],
        ChunkingConfig(),
    )

    output = tmp_path / "chunks.jsonl"

    written = write_chunks_jsonl(
        result.chunks,
        output,
    )

    loaded = read_chunks_jsonl(output)

    assert written == 1
    assert loaded == result.chunks


def test_export_does_not_overwrite(tmp_path):

    output = tmp_path / "chunks.jsonl"

    result = prepare_chunks(
        [make_document("hello")],
        ChunkingConfig(),
    )

    write_chunks_jsonl(
        result.chunks,
        output,
    )

    original = output.read_bytes()

    with pytest.raises(FileExistsError):

        write_chunks_jsonl(
            result.chunks,
            output,
        )

    assert output.read_bytes() == original


def test_invalid_jsonl(tmp_path):

    output = tmp_path / "invalid.jsonl"

    output.write_text(
        "{invalid json}\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="line 1",
    ):

        read_chunks_jsonl(output)

# test CLI integration

def test_cli_chunk_export(
    tmp_path,
    monkeypatch,
    capsys,
):

    ingestion = SimpleNamespace(
        extraction=SimpleNamespace(
            documents=[
                make_document("hello\n")
            ]
        )
    )

    mock_ingest = Mock(
        return_value=ingestion
    )

    monkeypatch.setattr(
        "askrepo.cli.ingest_repository",
        mock_ingest,
    )

    monkeypatch.setattr(
        "askrepo.cli.format_ingestion_report",
        lambda result: "Ingestion complete",
    )

    output = tmp_path / "chunks.jsonl"

    code = main([
        "chunk",
        "https://github.com/owner/project",
        "--strategy",
        "recursive",
        "--output",
        str(output),
    ])

    assert code == 0
    assert output.exists()
    assert len(read_chunks_jsonl(output)) == 1

    assert "Exported chunks: 1" in (
        capsys.readouterr().out
    )


def test_cli_rejects_invalid_overlap(
    monkeypatch,
):

    mock_ingest = Mock()

    monkeypatch.setattr(
        "askrepo.cli.ingest_repository",
        mock_ingest,
    )

    code = main([
        "chunk",
        "https://github.com/owner/project",
        "--max-tokens",
        "10",
        "--overlap-tokens",
        "10",
    ])

    assert code == 1

    mock_ingest.assert_not_called()