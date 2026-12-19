from bisect import bisect_left, bisect_right
from dataclasses import dataclass

import tiktoken

from askrepo.ingestion.documents import Document

from .models import Chunk, create_chunk


DEFAULT_ENCODING = "cl100k_base"


@dataclass(frozen=True)
class TokenChunkConfig:
    max_tokens: int = 512
    overlap_tokens: int = 100
    encoding_name: str = DEFAULT_ENCODING

    def __post_init__(self):

        if self.max_tokens <= 0:
            raise ValueError(
                "Maximum token size must be positive."
            )

        if not 0 <= self.overlap_tokens < self.max_tokens:
            raise ValueError(
                "Overlap must be non-negative and smaller "
                "than the maximum token size."
            )


# reusable token counter

def count_tokens(
    text: str,
    encoding_name: str = DEFAULT_ENCODING,
) -> int:

    encoding = tiktoken.get_encoding(
        encoding_name
    )

    return len(
        encoding.encode_ordinary(text)
    )

# chunker

def token_chunk_document(
    document: Document,
    config: TokenChunkConfig,
) -> list[Chunk]:

    text = document.content

    if not text:
        return []

    encoding = tiktoken.get_encoding(
        config.encoding_name
    )

    source_tokens = encoding.encode_ordinary(text)

    decoded, offsets = encoding.decode_with_offsets(
        source_tokens
    )

    if decoded != text:
        raise ValueError(
            "Tokenizer could not preserve the source text."
        )

    # Add the end-of-document character boundary.
    offsets.append(len(text))

    # Character positions of every source newline.
    newlines = [
        i
        for i, char in enumerate(text)
        if char == "\n"
    ]

    chunks = []

    start = 0
    covered_until = 0

    while start < len(text):

        # Find the token corresponding to the start character.
        start_token = bisect_right(
            offsets, start
        ) - 1

        end_token = min(
            start_token + config.max_tokens,
            len(source_tokens),
        )

        end = max(
            start + 1,
            offsets[end_token],
        )

        # Re-tokenize the actual substring.
        # Its token count may differ from the original window.
        while end > start:

            content = text[start:end]

            tokens = encoding.encode_ordinary(
                content
            )

            if len(tokens) <= config.max_tokens:
                break

            end -= 1

        if end == start:
            raise ValueError(
                "Token budget is too small to fit "
                "a source character."
            )

        # Avoid producing a chunk that adds no new content.
        if end <= covered_until:
            start = covered_until
            continue

        start_line = (
            bisect_left(newlines, start) + 1
        )

        end_line = (
            bisect_left(newlines, end - 1) + 1
        )

        chunk = create_chunk(
            document=document,
            start_line=start_line,
            end_line=end_line,
            content=content,
            strategy="token",
            start_char=start,
            end_char=end,
            token_count=len(tokens),
            tokenizer=config.encoding_name,
        )

        chunks.append(chunk)

        covered_until = end

        if end == len(text):
            break

        if config.overlap_tokens == 0:
            start = end
            continue

        # Select the desired overlap from the previous chunk.
        _, local_offsets = encoding.decode_with_offsets(
            tokens
        )

        overlap_index = max(
            0,
            len(tokens) - config.overlap_tokens,
        )

        next_start = max(
            start + 1,
            start + local_offsets[overlap_index],
        )

        # Keep the actual overlap within the token budget.
        while next_start < end:

            overlap_text = text[next_start:end]

            if (
                len(encoding.encode_ordinary(overlap_text))
                <= config.overlap_tokens
            ):
                break

            next_start += 1

        start = next_start

    return chunks


# chunk multiple documents
def token_chunk_documents(
    documents: list[Document],
    config: TokenChunkConfig,
) -> list[Chunk]:

    chunks = []

    for document in documents:

        chunks.extend(
            token_chunk_document(
                document,
                config,
            )
        )

    return chunks
