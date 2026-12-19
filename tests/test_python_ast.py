from askrepo.ingestion.documents import Document

from askrepo.chunking.python_ast import (
    parse_python_symbols,
    ast_chunk_document,
    ast_chunk_documents,
)

from askrepo.chunking.recursive import (
    RecursiveChunkConfig,
    recursive_chunk_document,
)

from askrepo.chunking.token import count_tokens


# test helpers
def make_document(
    content,
    language="python",
    relative_path="src/example.py",
):

    return Document(
        repository="owner/project",
        commit_sha="a" * 40,
        relative_path=relative_path,
        blob_sha="b" * 40,
        language=language,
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

        assert chunk.token_count <= max_tokens

        assert chunk.token_count == count_tokens(
            chunk.content
        )

        covered_until = chunk.end_char

    assert covered_until == len(doc.content)


# test fun and decorator extraction
def test_decorated_async_function():

    text = (
        "@decorator\n"
        "async def work():\n"
        "    return 1\n"
    )

    doc = make_document(text)

    symbols = parse_python_symbols(doc)

    assert len(symbols) == 1

    symbol = symbols[0]

    assert symbol.name == "work"
    assert symbol.kind == "async_function"

    assert text[
        symbol.start_char:symbol.end_char
    ] == text

    chunks = ast_chunk_document(
        doc,
        RecursiveChunkConfig(),
    )

    assert len(chunks) == 1
    assert chunks[0].symbol_name == "work"
    assert chunks[0].symbol_complete is True


#test small classes
def test_small_class():

    doc = make_document(
        "class Service:\n"
        "    def run(self):\n"
        "        return 1\n"
    )

    chunks = ast_chunk_document(
        doc,
        RecursiveChunkConfig(),
    )

    assert len(chunks) == 1

    assert chunks[0].symbol_name == "Service"
    assert chunks[0].symbol_kind == "class"
    assert chunks[0].symbol_complete is True
    assert chunks[0].content == doc.content


# test oversized classes
def test_large_class_split_methods():

    doc = make_document(
        "class Service:\n"
        "    def first(self):\n"
        "        return 1\n\n"
        "    def second(self):\n"
        "        return 2\n\n"
        "    def third(self):\n"
        "        return 3\n"
    )

    symbols = parse_python_symbols(doc)

    methods = symbols[0].children

    budget = max(
        count_tokens(
            doc.content[m.start_char:m.end_char]
        )

        for m in methods
    )

    config = RecursiveChunkConfig(
        max_tokens=budget,
        overlap_tokens=0,
    )

    chunks = ast_chunk_document(
        doc,
        config,
    )

    complete_symbols = {
        c.symbol_name

        for c in chunks
        if c.symbol_complete
    }

    assert complete_symbols == {
        "Service.first",
        "Service.second",
        "Service.third",
    }

    verify_coverage(doc, chunks, budget)


# test oversized funtions
def test_oversized_function():

    doc = make_document(
        "def work():\n"
        + "    print('hello')\n" * 50
    )

    config = RecursiveChunkConfig(
        max_tokens=20,
        overlap_tokens=5,
    )

    chunks = ast_chunk_document(
        doc,
        config,
    )

    assert len(chunks) > 1

    assert all(
        c.strategy == "ast_recursive"
        for c in chunks
    )

    assert all(
        c.symbol_name == "work"
        and c.symbol_complete is False

        for c in chunks
    )

    verify_coverage(
        doc,
        chunks,
        config.max_tokens,
    )


# test module context
def test_context_preservation():

    doc = make_document(
        '"""Module documentation."""\n'
        "import os\n\n"
        "# Important behavior\n"
        "def work():\n"
        "    return 1\n\n"
        "VALUE = 42\n"
    )

    config = RecursiveChunkConfig(
        max_tokens=20,
        overlap_tokens=0,
    )

    chunks = ast_chunk_document(
        doc,
        config,
    )

    verify_coverage(
        doc,
        chunks,
        config.max_tokens,
    )

    assert "".join(
        c.content for c in chunks
    ) == doc.content

def test_invalid_python_fallback():

    doc = make_document(
        "def broken(:\n"
    )

    config = RecursiveChunkConfig()

    assert parse_python_symbols(doc) is None

    assert ast_chunk_document(doc, config) == (
        recursive_chunk_document(doc, config)
    )


def test_non_python_fallback():

    doc = make_document(
        "function work() { return 1; }\n",
        language="javascript",
        relative_path="src/example.js",
    )

    config = RecursiveChunkConfig()

    assert ast_chunk_document(doc, config) == (
        recursive_chunk_document(doc, config)
    )


def test_no_definitions():

    doc = make_document(
        "import os\nVALUE = 1\n"
    )

    config = RecursiveChunkConfig()

    assert ast_chunk_document(doc, config) == (
        recursive_chunk_document(doc, config)
    )


def test_empty_document():

    assert ast_chunk_document(
        make_document(""),
        RecursiveChunkConfig(),
    ) == []


def test_deterministic_ids():

    doc = make_document(
        "def first():\n"
        "    return 1\n\n"
        "def second():\n"
        "    return 2\n"
    )

    config = RecursiveChunkConfig()

    first = ast_chunk_documents([doc], config)
    second = ast_chunk_documents([doc], config)

    assert [
        c.chunk_id for c in first
    ] == [
        c.chunk_id for c in second
    ]