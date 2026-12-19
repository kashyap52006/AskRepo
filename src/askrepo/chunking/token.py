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


# returns start end and token count 
def token_spans(
    text: str,
    config: TokenChunkConfig,
) -> list[tuple[int, int, int]]:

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

    offsets.append(len(text))

    spans = []
    start = 0
    covered_until = 0

    while start < len(text):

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

        while end > start:

            tokens = encoding.encode_ordinary(
                text[start:end]
            )

            if len(tokens) <= config.max_tokens:
                break

            end -= 1

        if end == start:
            raise ValueError(
                "Token budget is too small to fit "
                "a source character."
            )

        if end <= covered_until:
            start = covered_until
            continue

        spans.append(
            (start, end, len(tokens))
        )

        covered_until = end

        if end == len(text):
            break

        if config.overlap_tokens == 0:
            start = end
            continue

        _, local_offsets = (
            encoding.decode_with_offsets(tokens)
        )

        overlap_index = max(
            0,
            len(tokens) - config.overlap_tokens,
        )

        next_start = max(
            start + 1,
            start + local_offsets[overlap_index],
        )

        while next_start < end:

            overlap_text = text[next_start:end]

            if (
                len(encoding.encode_ordinary(overlap_text))
                <= config.overlap_tokens
            ):
                break

            next_start += 1

        start = next_start

    return spans


def token_chunk_document(
    document: Document,
    config: TokenChunkConfig,
) -> list[Chunk]:

    text = document.content

    newlines = [
        i
        for i, char in enumerate(text)
        if char == "\n"
    ]

    chunks = []

    for start, end, token_count in token_spans(
        text, config
    ):

        chunks.append(
            create_chunk(
                document=document,
                start_line=bisect_left(newlines, start) + 1,
                end_line=bisect_left(newlines, end - 1) + 1,
                content=text[start:end],
                strategy="token",
                start_char=start,
                end_char=end,
                token_count=token_count,
                tokenizer=config.encoding_name,
            )
        )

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
