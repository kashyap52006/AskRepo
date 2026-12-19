from dataclasses import dataclass

from askrepo.ingestion.documents import Document

from .models import Chunk, create_chunk


@dataclass(frozen=True)
class LineChunkConfig:
    max_lines: int = 50
    overlap_lines: int = 10

    def __post_init__(self):

        if self.max_lines <= 0:
            raise ValueError(
                "Maximum chunk size must be positive."
            )

        if not 0 <= self.overlap_lines < self.max_lines:
            raise ValueError(
                "Overlap must be non-negative and smaller "
                "than the maximum chunk size."
            )


# split content into lines, preserving line endings
def split_lf_lines(content: str) -> list[str]:

    parts = content.split("\n")

    lines = [
        part + "\n"
        for part in parts[:-1]
    ]

    if parts[-1]:
        lines.append(parts[-1])

    return lines


# chunk a single document
def chunk_document(
    document: Document,
    config: LineChunkConfig,
) -> list[Chunk]:

    lines = split_lf_lines(document.content)

    chunks = []
    start = 0

    while start < len(lines):

        end = min(
            start + config.max_lines,
            len(lines),
        )

        content = "".join(lines[start:end])

        chunk = create_chunk(
            document=document,
            start_line=start + 1,
            end_line=end,
            content=content,
            strategy="line",
        )

        chunks.append(chunk)

        if end == len(lines):
            break

        start = end - config.overlap_lines

    return chunks


# chunk entire repository
def chunk_documents(
    documents: list[Document],
    config: LineChunkConfig,
) -> list[Chunk]:

    chunks = []

    for document in documents:

        document_chunks = chunk_document(
            document=document,
            config=config,
        )

        chunks.extend(document_chunks)

    return chunks