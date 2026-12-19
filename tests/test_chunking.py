import pytest

from askrepo.ingestion.documents import Document

from askrepo.chunking.line import (
    LineChunkConfig,
    chunk_document,
    chunk_documents,
)

# test configuration validation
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
    "max_lines, overlap_lines",
    [
        (0, 0),
        (10, -1),
        (10, 10),
        (10, 11),
    ],
)
def test_invalid_config(max_lines, overlap_lines):

    with pytest.raises(ValueError):
        LineChunkConfig(
            max_lines=max_lines,
            overlap_lines=overlap_lines,
        )



# test short document and metadata
def test_short_document():

    doc = make_document("a\nb\nc")

    config = LineChunkConfig(
        max_lines=5,
        overlap_lines=1,
    )

    chunks = chunk_document(doc, config)

    assert len(chunks) == 1

    chunk = chunks[0]

    assert chunk.content == doc.content

    assert chunk.start_line == 1
    assert chunk.end_line == 3
    assert chunk.line_count == 3

    assert chunk.relative_path == doc.relative_path
    assert chunk.commit_sha == doc.commit_sha
    assert chunk.language == "python"

    assert chunk.source_url == (
        doc.source_url + "#L1-L3"
    )


# verify overlap and complete coverage
def test_overlapping_chunks():

    lines = [
        f"line {i}\n"
        for i in range(1, 10)
    ]

    doc = make_document("".join(lines))

    config = LineChunkConfig(
        max_lines=4,
        overlap_lines=1,
    )

    chunks = chunk_document(doc, config)

    ranges = [
        (c.start_line, c.end_line)
        for c in chunks
    ]

    assert ranges == [
        (1, 4),
        (4, 7),
        (7, 9),
    ]

    covered_lines = set()

    for chunk in chunks:

        assert chunk.line_count <= 4

        assert chunk.content == "".join(
            lines[
                chunk.start_line - 1:
                chunk.end_line
            ]
        )

        covered_lines.update(
            range(
                chunk.start_line,
                chunk.end_line + 1,
            )
        )

    assert covered_lines == set(range(1, 10))



# test boundary and edge cases
def test_exact_chunk_boundary():

    doc = make_document("a\nb\nc\nd\n")

    chunks = chunk_document(
        doc,
        LineChunkConfig(
            max_lines=4,
            overlap_lines=1,
        ),
    )

    assert len(chunks) == 1
    assert chunks[0].end_line == 4


def test_no_overlap():

    doc = make_document("a\nb\nc\nd\ne\n")

    chunks = chunk_document(
        doc,
        LineChunkConfig(
            max_lines=3,
            overlap_lines=0,
        ),
    )

    assert [
        (c.start_line, c.end_line)
        for c in chunks
    ] == [(1, 3), (4, 5)]

    assert "".join(
        c.content for c in chunks
    ) == doc.content


def test_empty_document():

    doc = make_document("")

    assert chunk_document(
        doc,
        LineChunkConfig(),
    ) == []


def test_lf_line_numbering():

    doc = make_document("a\u2028b\nc")

    chunks = chunk_document(
        doc,
        LineChunkConfig(
            max_lines=1,
            overlap_lines=0,
        ),
    )

    assert len(chunks) == 2
    assert chunks[0].content == "a\u2028b\n"
    assert chunks[1].content == "c"


# verify chunk ids and file boundaries
def test_deterministic_chunk_ids():

    doc = make_document("hello\n")

    config = LineChunkConfig()

    first = chunk_document(doc, config)
    second = chunk_document(doc, config)

    assert first[0].chunk_id == second[0].chunk_id

    another_doc = make_document(
        "hello\n",
        relative_path="src/another.py",
    )

    another = chunk_document(
        another_doc,
        config,
    )

    assert (
        first[0].chunk_id
        != another[0].chunk_id
    )


def test_multiple_documents():

    documents = [
        make_document("a\nb\n", "src/a.py"),
        make_document("c\nd\n", "src/b.py"),
    ]

    chunks = chunk_documents(
        documents,
        LineChunkConfig(),
    )

    assert len(chunks) == 2

    assert chunks[0].relative_path == "src/a.py"
    assert chunks[0].content == "a\nb\n"

    assert chunks[1].relative_path == "src/b.py"
    assert chunks[1].content == "c\nd\n"



