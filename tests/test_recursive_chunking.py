import pytest

from askrepo.ingestion.documents import Document

from askrepo.chunking.recursive import (
    RecursiveChunkConfig,
    recursive_chunk_document,
    recursive_chunk_documents,
)

from askrepo.chunking.token import count_tokens


# helpers and configurations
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


def verify_coverage(doc, chunks, max_tokens):

    covered_until = 0

    for chunk in chunks:

        assert chunk.start_char <= covered_until
        assert chunk.end_char > covered_until

        assert chunk.content == doc.content[
            chunk.start_char:chunk.end_char
        ]

        assert chunk.token_count == count_tokens(
            chunk.content
        )

        assert chunk.token_count <= max_tokens

        covered_until = chunk.end_char

    assert covered_until == len(doc.content)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_tokens": 0, "overlap_tokens": 0},
        {"max_tokens": 10, "overlap_tokens": 10},
        {"separators": ("",)},
    ],
)
def test_invalid_config(kwargs):

    with pytest.raises(ValueError):
        RecursiveChunkConfig(**kwargs)


# paragraph preservation
def test_paragraph_preservation():

    first = "alpha beta gamma\n\n"
    second = "delta epsilon zeta\n\n"

    doc = make_document(first + second)

    budget = max(
        count_tokens(first),
        count_tokens(second),
    )

    config = RecursiveChunkConfig(
        max_tokens=budget,
        overlap_tokens=0,
    )

    chunks = recursive_chunk_document(
        doc,
        config,
    )

    assert [
        c.content for c in chunks
    ] == [first, second]

    verify_coverage(doc, chunks, budget)

# test fallback and linebased boundary

def test_line_preservation():

    first = "alpha beta gamma\n"
    second = "delta epsilon zeta\n"

    doc = make_document(first + second)

    budget = max(
        count_tokens(first),
        count_tokens(second),
    )

    chunks = recursive_chunk_document(
        doc,
        RecursiveChunkConfig(
            max_tokens=budget,
            overlap_tokens=0,
        ),
    )

    assert [
        c.content for c in chunks
    ] == [first, second]

    assert chunks[0].start_line == 1
    assert chunks[1].start_line == 2

    verify_coverage(doc, chunks, budget)

# test the token fallback
def test_oversized_single_unit():

    doc = make_document(
        "\U0001f600" * 100
    )

    config = RecursiveChunkConfig(
        max_tokens=10,
        overlap_tokens=0,
    )

    chunks = recursive_chunk_document(
        doc,
        config,
    )

    assert len(chunks) > 1

    assert "".join(
        c.content for c in chunks
    ) == doc.content

    verify_coverage(
        doc,
        chunks,
        config.max_tokens,
    )

#test overlap and complete coverage

def test_recursive_overlap():

    unit = "alpha beta\n\n"

    unit_tokens = count_tokens(unit)

    doc = make_document(unit * 20)

    config = RecursiveChunkConfig(
        max_tokens=unit_tokens * 3,
        overlap_tokens=unit_tokens,
    )

    chunks = recursive_chunk_document(
        doc,
        config,
    )

    verify_coverage(
        doc,
        chunks,
        config.max_tokens,
    )

    assert any(
        first.end_char > second.start_char

        for first, second
        in zip(chunks, chunks[1:])
    )

    for first, second in zip(
        chunks,
        chunks[1:],
    ):

        overlap = doc.content[
            second.start_char:first.end_char
        ]

        assert count_tokens(
            overlap
        ) <= config.overlap_tokens

# test remaining behavior 
def test_short_document():

    doc = make_document("hello\nworld")

    chunks = recursive_chunk_document(
        doc,
        RecursiveChunkConfig(),
    )

    assert len(chunks) == 1
    assert chunks[0].content == doc.content
    assert chunks[0].strategy == "recursive"

    assert chunks[0].source_url == (
        doc.source_url + "#L1-L2"
    )


def test_empty_document():

    assert recursive_chunk_document(
        make_document(""),
        RecursiveChunkConfig(),
    ) == []


def test_deterministic_ids():

    doc = make_document(
        "hello world\n\n" * 100
    )

    config = RecursiveChunkConfig(
        max_tokens=20,
        overlap_tokens=5,
    )

    first = recursive_chunk_document(doc, config)
    second = recursive_chunk_document(doc, config)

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

    chunks = recursive_chunk_documents(
        documents,
        RecursiveChunkConfig(),
    )

    assert len(chunks) == 2
    assert chunks[0].relative_path == "src/a.py"
    assert chunks[1].relative_path == "src/b.py"