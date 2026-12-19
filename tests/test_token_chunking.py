import pytest

from askrepo.ingestion.documents import Document

from askrepo.chunking.token import (
    TokenChunkConfig,
    count_tokens,
    token_chunk_document,
    token_chunk_documents,
)


def make_document(
    content,
    relative_path="src/example.py",
):

    return Document(
        repository="owner/project",
        commit_sha="a" * 40,
        relative_path=relative_path,
        blob_sha="b" * 40,
        language="python",
        size_bytes=len(content.encode("utf-8")),
        content=content,
    )


@pytest.mark.parametrize(
    "max_tokens, overlap_tokens",
    [
        (0, 0),
        (10, -1),
        (10, 10),
        (10, 11),
    ],
)
def test_invalid_config(max_tokens, overlap_tokens):

    with pytest.raises(ValueError):
        TokenChunkConfig(
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
        )


# short documents and short metadata
def test_short_document():

    doc = make_document("hello\nworld")

    chunks = token_chunk_document(
        doc,
        TokenChunkConfig(
            max_tokens=100,
            overlap_tokens=0,
        ),
    )

    assert len(chunks) == 1

    chunk = chunks[0]

    assert chunk.content == doc.content

    assert chunk.start_char == 0
    assert chunk.end_char == len(doc.content)

    assert chunk.start_line == 1
    assert chunk.end_line == 2

    assert chunk.token_count == count_tokens(
        chunk.content
    )

    assert chunk.tokenizer == "cl100k_base"
    assert chunk.strategy == "token"

    assert chunk.source_url == (
        doc.source_url + "#L1-L2"
    )


#verify unicode preservation and token budgets

def test_unicode_no_overlap():

    text = (
        "hello \U0001f600 caf\u00e9 "
        "\u4f60\u597d <|endoftext|>\n"
    ) * 20

    doc = make_document(text)

    chunks = token_chunk_document(
        doc,
        TokenChunkConfig(
            max_tokens=20,
            overlap_tokens=0,
        ),
    )

    assert len(chunks) > 1

    assert "".join(
        c.content for c in chunks
    ) == text

    for chunk in chunks:

        assert chunk.token_count <= 20

        assert chunk.token_count == count_tokens(
            chunk.content
        )

        assert chunk.content == text[
            chunk.start_char:chunk.end_char
        ]


# verify overlap and complete coverage

def test_overlap_and_coverage():

    text = (
        "one two three four five "
        "six seven eight nine ten\n"
    ) * 20

    doc = make_document(text)

    chunks = token_chunk_document(
        doc,
        TokenChunkConfig(
            max_tokens=20,
            overlap_tokens=5,
        ),
    )

    covered_until = 0

    for chunk in chunks:

        assert chunk.start_char <= covered_until
        assert chunk.end_char > covered_until

        assert chunk.content == text[
            chunk.start_char:chunk.end_char
        ]

        assert chunk.token_count <= 20

        covered_until = chunk.end_char

    assert covered_until == len(text)

    assert any(
        a.end_char > b.start_char
        for a, b in zip(chunks, chunks[1:])
    )

    for first, second in zip(
        chunks,
        chunks[1:],
    ):

        overlap = text[
            second.start_char:first.end_char
        ]

        assert count_tokens(overlap) <= 5

# test oversized single lines
def test_long_single_line():

    doc = make_document(
        "hello " * 200
    )

    chunks = token_chunk_document(
        doc,
        TokenChunkConfig(
            max_tokens=20,
            overlap_tokens=0,
        ),
    )

    assert len(chunks) > 1

    assert all(
        c.start_line == 1
        and c.end_line == 1
        for c in chunks
    )

    assert len({
        c.chunk_id for c in chunks
    }) == len(chunks)

    assert "".join(
        c.content for c in chunks
    ) == doc.content


# test edge cases 
def test_empty_document():

    assert token_chunk_document(
        make_document(""),
        TokenChunkConfig(),
    ) == []


def test_tiny_token_budget():

    doc = make_document("\U0001f600")

    assert count_tokens(doc.content) > 1

    with pytest.raises(
        ValueError,
        match="Token budget is too small",
    ):
        token_chunk_document(
            doc,
            TokenChunkConfig(
                max_tokens=1,
                overlap_tokens=0,
            ),
        )


def test_deterministic_ids():

    doc = make_document("hello world\n" * 100)

    config = TokenChunkConfig(
        max_tokens=20,
        overlap_tokens=5,
    )

    first = token_chunk_document(doc, config)
    second = token_chunk_document(doc, config)

    assert [
        c.chunk_id for c in first
    ] == [
        c.chunk_id for c in second
    ]


def test_multiple_documents():

    documents = [
        make_document("hello", "src/a.py"),
        make_document("world", "src/b.py"),
    ]

    chunks = token_chunk_documents(
        documents,
        TokenChunkConfig(),
    )

    assert len(chunks) == 2
    assert chunks[0].relative_path == "src/a.py"
    assert chunks[1].relative_path == "src/b.py"