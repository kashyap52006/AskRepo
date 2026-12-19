from dataclasses import dataclass, replace
from time import perf_counter

from askrepo.ingestion.documents import Document

from .models import Chunk

from .line import (
    LineChunkConfig,
    chunk_documents as line_chunk_documents,
)

from .token import (
    DEFAULT_ENCODING,
    TokenChunkConfig,
    count_tokens,
    token_chunk_documents,
)

from .recursive import (
    RecursiveChunkConfig,
    recursive_chunk_documents,
)

from .python_ast import ast_chunk_documents


SUPPORTED_STRATEGIES = (
    "line",
    "token",
    "recursive",
    "ast",
)


@dataclass(frozen=True)
class ChunkingConfig:

    strategy: str = "recursive"

    max_tokens: int = 512
    overlap_tokens: int = 100

    max_lines: int = 50
    overlap_lines: int = 10

    encoding_name: str = DEFAULT_ENCODING

    def __post_init__(self):

        if self.strategy not in SUPPORTED_STRATEGIES:
            raise ValueError(
                f"Unsupported strategy: {self.strategy}"
            )

        if self.max_tokens <= 0:
            raise ValueError(
                "Maximum token size must be positive."
            )

        if self.strategy == "line":

            LineChunkConfig(
                max_lines=self.max_lines,
                overlap_lines=self.overlap_lines,
            )

        else:

            TokenChunkConfig(
                max_tokens=self.max_tokens,
                overlap_tokens=self.overlap_tokens,
                encoding_name=self.encoding_name,
            )


@dataclass
class ChunkingResult:

    config: ChunkingConfig
    chunks: list[Chunk]

    raw_count: int
    skipped_whitespace: int

    elapsed_seconds: float

    @property
    def total_tokens(self) -> int:

        return sum(
            c.token_count or 0
            for c in self.chunks
        )

    @property
    def over_budget_count(self) -> int:

        return sum(
            (c.token_count or 0) > self.config.max_tokens
            for c in self.chunks
        )

    @property
    def max_chunk_tokens(self) -> int:

        return max(
            (c.token_count or 0 for c in self.chunks),
            default=0,
        )


def prepare_chunks(
    documents: list[Document],
    config: ChunkingConfig,
) -> ChunkingResult:

    start = perf_counter()

    if config.strategy == "line":

        raw_chunks = line_chunk_documents(
            documents,
            LineChunkConfig(
                max_lines=config.max_lines,
                overlap_lines=config.overlap_lines,
            ),
        )

    elif config.strategy == "token":

        raw_chunks = token_chunk_documents(
            documents,
            TokenChunkConfig(
                max_tokens=config.max_tokens,
                overlap_tokens=config.overlap_tokens,
                encoding_name=config.encoding_name,
            ),
        )

    else:

        recursive_config = RecursiveChunkConfig(
            max_tokens=config.max_tokens,
            overlap_tokens=config.overlap_tokens,
            encoding_name=config.encoding_name,
        )

        if config.strategy == "recursive":

            raw_chunks = recursive_chunk_documents(
                documents,
                recursive_config,
            )

        else:

            raw_chunks = ast_chunk_documents(
                documents,
                recursive_config,
            )

    chunks = []
    skipped_whitespace = 0

    for chunk in raw_chunks:

        # Do not embed whitespace-only content.
        if not chunk.content.strip():

            skipped_whitespace += 1
            continue

        # Measure token counts for line-based chunks.
        if (
            chunk.token_count is None
            or chunk.tokenizer != config.encoding_name
        ):

            chunk = replace(
                chunk,
                token_count=count_tokens(
                    chunk.content,
                    config.encoding_name,
                ),
                tokenizer=config.encoding_name,
            )

        # Additional consistency check.
        if (
            config.strategy != "line"
            and chunk.token_count > config.max_tokens
        ):

            raise ValueError(
                "Chunk exceeds its configured token budget."
            )

        chunks.append(chunk)

    return ChunkingResult(
        config=config,
        chunks=chunks,
        raw_count=len(raw_chunks),
        skipped_whitespace=skipped_whitespace,
        elapsed_seconds=perf_counter() - start,
    )