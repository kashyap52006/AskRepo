from dataclasses import dataclass
from hashlib import sha256

from askrepo.chunking.models import Chunk


SUPPORTED_INPUT_MODES = (
    "raw",
    "path",
    "metadata",
)


@dataclass(frozen=True)
class EmbeddingInputConfig:
    mode: str = "metadata"

    def __post_init__(self):
        if self.mode not in SUPPORTED_INPUT_MODES:
            raise ValueError(
                f"Unsupported embedding input mode: {self.mode}"
            )


@dataclass(frozen=True)
class EmbeddingInput:
    chunk_id: str
    text: str

    @property
    def input_sha256(self) -> str:
        return sha256(
            self.text.encode("utf-8")
        ).hexdigest()


def format_embedding_input(
    chunk: Chunk,
    config: EmbeddingInputConfig,
) -> str:

    if not chunk.content.strip():
        raise ValueError(
            f"Chunk {chunk.chunk_id} has no usable content."
        )

    if config.mode == "raw":
        return chunk.content

    header = [
        f"File: {chunk.relative_path}",
    ]

    if config.mode == "metadata":
        header.append(
            f"Language: {chunk.language}"
        )

        if chunk.symbol_name:
            header.append(
                f"Symbol: {chunk.symbol_name}"
            )

        if chunk.symbol_kind:
            header.append(
                f"Kind: {chunk.symbol_kind}"
            )

    return "\n".join(header) + "\n\n" + chunk.content


def prepare_embedding_inputs(
    chunks: list[Chunk],
    config: EmbeddingInputConfig,
) -> list[EmbeddingInput]:

    return [
        EmbeddingInput(
            chunk_id=chunk.chunk_id,
            text=format_embedding_input(
                chunk,
                config,
            ),
        )
        for chunk in chunks
    ]