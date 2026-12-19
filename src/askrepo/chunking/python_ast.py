import ast

from bisect import bisect_left
from dataclasses import dataclass

from askrepo.ingestion.documents import Document

from .line import split_lf_lines
from .models import Chunk, create_chunk
from .token import count_tokens

from .recursive import (
    RecursiveChunkConfig,
    recursive_chunk_document,
    recursive_spans,
)


@dataclass(frozen=True)
class PythonSymbol:
    name: str
    kind: str

    start_char: int
    end_char: int

    children: tuple["PythonSymbol", ...] = ()


# calculate line offset
def build_line_offsets(text: str) -> list[int]:

    offsets = [0]

    for line in split_lf_lines(text):

        offsets.append(
            offsets[-1] + len(line)
        )

    return offsets

#text = "abc\ndef\nxyz"  -> offset = [0, 4, 8, 11] ,These offsets help us convert AST line numbers into exact character ranges.

# recursively collect symbols

def collect_symbols(
    statements: list[ast.stmt],
    offsets: list[int],
    prefix: str = "",
) -> tuple[PythonSymbol, ...]:

    symbols = []

    for node in statements:

        if not isinstance(
            node,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
            ),
        ):
            continue

        name = (
            f"{prefix}.{node.name}"
            if prefix
            else node.name
        )

        # Include decorators in the source range.
        start_line = min(
            [node.lineno]
            + [
                decorator.lineno
                for decorator in node.decorator_list
            ]
        )

        if node.end_lineno is None:
            raise ValueError(
                "Symbol has no ending line."
            )

        start_char = offsets[start_line - 1]
        end_char = offsets[node.end_lineno]

        children = ()

        if isinstance(node, ast.ClassDef):

            kind = "class"

            children = collect_symbols(
                statements=node.body,
                offsets=offsets,
                prefix=name,
            )

        elif isinstance(node, ast.AsyncFunctionDef):

            kind = (
                "async_method"
                if prefix
                else "async_function"
            )

        else:

            kind = (
                "method"
                if prefix
                else "function"
            )

        symbols.append(
            PythonSymbol(
                name=name,
                kind=kind,
                start_char=start_char,
                end_char=end_char,
                children=children,
            )
        )

    return tuple(symbols)


# public parser fun

def parse_python_symbols(
    document: Document,
) -> tuple[PythonSymbol, ...] | None:

    if document.language != "python":
        return None

    # Avoid mismatched line numbering for unusual
    # carriage-return-only source files.
    if "\r" in document.content:
        return None

    try:
        tree = ast.parse(document.content)

    except (
        SyntaxError,
        ValueError,
        RecursionError,
    ):
        return None

    offsets = build_line_offsets(
        document.content
    )

    return collect_symbols(
        statements=tree.body,
        offsets=offsets,
    )

# helper to flatten symbols

def flatten_symbols(
    symbols: tuple[PythonSymbol, ...],
):
    for symbol in symbols:

        yield symbol

        yield from flatten_symbols(
            symbol.children
        )


# ast chunking

def ast_chunk_document(
    document: Document,
    config: RecursiveChunkConfig,
) -> list[Chunk]:

    text = document.content

    if not text:
        return []

    symbols = parse_python_symbols(document)

    # Unsupported language, failed parsing,
    # or no recognized definitions.
    if not symbols:

        return recursive_chunk_document(
            document,
            config,
        )

    newlines = [
        i
        for i, char in enumerate(text)
        if char == "\n"
    ]

    chunks = []

    def tokens(start, end):

        return count_tokens(
            text[start:end],
            config.encoding_name,
        )

    def emit(
        start,
        end,
        symbol=None,
        complete=None,
        strategy="ast",
    ):

        if start >= end:
            return

        chunks.append(
            create_chunk(
                document=document,
                start_line=bisect_left(newlines, start) + 1,
                end_line=bisect_left(newlines, end - 1) + 1,
                content=text[start:end],
                strategy=strategy,
                start_char=start,
                end_char=end,
                token_count=tokens(start, end),
                tokenizer=config.encoding_name,
                symbol_name=(
                    symbol.name if symbol else None
                ),
                symbol_kind=(
                    symbol.kind if symbol else None
                ),
                symbol_complete=complete,
            )
        )

    def emit_region(
        start,
        end,
        symbol=None,
        strategy="ast_context",
    ):

        if start >= end:
            return

        region = text[start:end]

        for local_start, local_end, _ in recursive_spans(
            region,
            config,
        ):

            emit(
                start=start + local_start,
                end=start + local_end,
                symbol=symbol,
                complete=False if symbol else None,
                strategy=strategy,
            )

    def process_region(
        start,
        end,
        region_symbols,
        parent=None,
    ):

        cursor = start

        for symbol in region_symbols:

            symbol_tokens = tokens(
                symbol.start_char,
                symbol.end_char,
            )

            if symbol_tokens <= config.max_tokens:

                # Preserve preceding comments or context
                # together with the symbol when possible.
                if (
                    tokens(cursor, symbol.end_char)
                    <= config.max_tokens
                ):

                    emit(
                        cursor,
                        symbol.end_char,
                        symbol=symbol,
                        complete=True,
                    )

                else:

                    emit_region(
                        cursor,
                        symbol.start_char,
                        symbol=parent,
                    )

                    emit(
                        symbol.start_char,
                        symbol.end_char,
                        symbol=symbol,
                        complete=True,
                    )

            else:

                emit_region(
                    cursor,
                    symbol.start_char,
                    symbol=parent,
                )

                # Oversized class:
                # carefully process its child definitions.
                if symbol.kind == "class" and symbol.children:

                    process_region(
                        symbol.start_char,
                        symbol.end_char,
                        symbol.children,
                        parent=symbol,
                    )

                # Oversized function or method:
                # recursively split its original source range.
                else:

                    emit_region(
                        symbol.start_char,
                        symbol.end_char,
                        symbol=symbol,
                        strategy="ast_recursive",
                    )

            cursor = symbol.end_char

        # Preserve any remaining module or class content.
        emit_region(
            cursor,
            end,
            symbol=parent,
        )

    process_region(
        0,
        len(text),
        symbols,
    )

    return chunks


#support multidocument 

def ast_chunk_documents(
    documents: list[Document],
    config: RecursiveChunkConfig,
) -> list[Chunk]:

    chunks = []

    for document in documents:

        chunks.extend(
            ast_chunk_document(
                document,
                config,
            )
        )

    return chunks