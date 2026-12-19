from bisect import bisect_left
from dataclasses import dataclass

from askrepo.ingestion.documents import Document

from .models import Chunk, create_chunk
from .token import (
    TokenChunkConfig,
    count_tokens,
    token_spans,
)


@dataclass(frozen=True)
class RecursiveChunkConfig(TokenChunkConfig):

    separators: tuple[str, ...] = (
        "\n\n",
        "\n",
        " ",
    )

    def __post_init__(self):

        super().__post_init__()

        if any(
            not separator
            for separator in self.separators
        ):
            raise ValueError(
                "Separators must not be empty strings."
            )


# split text while preserving exact character positions
def split_by_separator(
    text: str,
    start: int,
    end: int,
    separator: str,
) -> list[tuple[int, int]]:

    spans = []
    cursor = start

    while cursor < end:

        position = text.find(
            separator,
            cursor,
            end,
        )

        if position == -1:
            break

        boundary = position + len(separator)

        spans.append(
            (cursor, boundary)
        )

        cursor = boundary

    if cursor < end:
        spans.append(
            (cursor, end)
        )

    return spans


# recursive decomposition
def split_into_units(
    text: str,
    start: int,
    end: int,
    config: RecursiveChunkConfig,
    level: int = 0,
) -> list[tuple[int, int]]:

    if start >= end:
        return []

    content = text[start:end]

    if (
        count_tokens(content, config.encoding_name)
        <= config.max_tokens
    ):
        return [(start, end)]

    # Try separators in priority order.
    for index in range(
        level,
        len(config.separators),
    ):

        separator = config.separators[index]

        pieces = split_by_separator(
            text,
            start,
            end,
            separator,
        )

        # This separator did not divide the content.
        if len(pieces) <= 1:
            continue

        units = []

        for piece_start, piece_end in pieces:

            units.extend(
                split_into_units(
                    text=text,
                    start=piece_start,
                    end=piece_end,
                    config=config,
                    level=index + 1,
                )
            )

        return units

    # No suitable separator remains.
    # Fall back to exact token-budget splitting.
    fallback_config = TokenChunkConfig(
        max_tokens=config.max_tokens,
        overlap_tokens=0,
        encoding_name=config.encoding_name,
    )

    return [
        (start + local_start, start + local_end)

        for local_start, local_end, _
        in token_spans(content, fallback_config)
    ]


# merge and overlap

def recursive_spans(
    text: str,
    config: RecursiveChunkConfig,
) -> list[tuple[int, int, int]]:

    if not text:
        return []

    units = split_into_units(
        text=text,
        start=0,
        end=len(text),
        config=config,
    )


    spans = []

    start_index = 0
    first_uncovered = 0

    while first_uncovered < len(units):

        start = units[start_index][0]

        # Include at least one previously uncovered unit.
        end_index = first_uncovered + 1

        # Merge consecutive units while they fit.
        while end_index < len(units):

            candidate_end = units[end_index][1]

            candidate_content = text[
                start:candidate_end
            ]

            if (
                count_tokens(
                    candidate_content,
                    config.encoding_name,
                )
                > config.max_tokens
            ):
                break

            end_index += 1

        end = units[end_index - 1][1]

        content = text[start:end]

        token_count = count_tokens(
            content,
            config.encoding_name,
        )

        spans.append(
            (start, end, token_count)
        )

        first_uncovered = end_index

        if first_uncovered == len(units):
            break

        next_start = first_uncovered

        # Include previous whole units as overlap,
        # but leave sufficient space for new content.
        if config.overlap_tokens > 0:

            while next_start > start_index:

                candidate = next_start - 1

                overlap_start = units[candidate][0]

                overlap_content = text[
                    overlap_start:end
                ]

                if (
                    count_tokens(
                        overlap_content,
                        config.encoding_name,
                    )
                    > config.overlap_tokens
                ):
                    break

                next_unit_end = units[
                    first_uncovered
                ][1]

                combined_content = text[
                    overlap_start:next_unit_end
                ]

                if (
                    count_tokens(
                        combined_content,
                        config.encoding_name,
                    )
                    > config.max_tokens
                ):
                    break

                next_start = candidate

        start_index = next_start

    return spans


def recursive_chunk_document(
    document: Document,
    config: RecursiveChunkConfig,
) -> list[Chunk]:

    text = document.content

    newlines = [
        i
        for i, char in enumerate(text)
        if char == "\n"
    ]

    return [
        create_chunk(
            document=document,
            start_line=bisect_left(newlines, start) + 1,
            end_line=bisect_left(newlines, end - 1) + 1,
            content=text[start:end],
            strategy="recursive",
            start_char=start,
            end_char=end,
            token_count=token_count,
            tokenizer=config.encoding_name,
        )

        for start, end, token_count
        in recursive_spans(text, config)
    ]



# multiple documents
def recursive_chunk_documents(
    documents: list[Document],
    config: RecursiveChunkConfig,
) -> list[Chunk]:

    chunks = []

    for document in documents:

        chunks.extend(
            recursive_chunk_document(
                document,
                config,
            )
        )

    return chunks