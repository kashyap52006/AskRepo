import hashlib
import json
from dataclasses import dataclass, field

from askrepo.ingestion.documents import Document


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    repository: str
    commit_sha: str
    relative_path: str
    blob_sha: str
    language: str

    start_line: int
    end_line: int
    strategy: str

    content: str = field(repr=False)

    source_url: str

    start_char: int | None = None
    end_char: int | None = None
    token_count: int | None = None
    tokenizer: str | None = None
    symbol_name: str | None = None
    symbol_kind: str | None = None
    symbol_complete: bool | None = None

    @property
    def line_count(self) -> int:
        return self.end_line - self.start_line + 1


def create_chunk(
    document: Document,
    start_line: int,
    end_line: int,
    content: str,
    strategy: str,
    *,
    start_char: int | None = None,
    end_char: int | None = None,
    token_count: int | None = None,
    tokenizer: str | None = None,
    symbol_name: str | None = None,
    symbol_kind: str | None = None,
    symbol_complete: bool | None = None,
) -> Chunk:

    identity_parts = [
        document.repository,
        document.commit_sha,
        document.relative_path,
        document.blob_sha,
        start_line,
        end_line,
        strategy,
        content,
    ]

    if start_char is not None:
        identity_parts.extend([
            start_char,
            end_char,
            tokenizer,
        ])

    identity = json.dumps(
        identity_parts,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    chunk_id = hashlib.sha256(
        identity.encode("utf-8")
    ).hexdigest()

    return Chunk(
        chunk_id=chunk_id,
        repository=document.repository,
        commit_sha=document.commit_sha,
        relative_path=document.relative_path,
        blob_sha=document.blob_sha,
        language=document.language,
        start_line=start_line,
        end_line=end_line,
        strategy=strategy,
        content=content,
        source_url=(
            f"{document.source_url}"
            f"#L{start_line}-L{end_line}"
        ),
        start_char=start_char,
        end_char=end_char,
        token_count=token_count,
        tokenizer=tokenizer,
        symbol_name=symbol_name,
        symbol_kind=symbol_kind,
        symbol_complete=symbol_complete,
    )


#Line based chunking model

# @dataclass(frozen=True)
# class Chunk:
#     chunk_id: str
#     repository: str
#     commit_sha: str
#     relative_path: str
#     blob_sha: str
#     language: str

#     start_line: int
#     end_line: int
#     strategy: str

#     content: str = field(repr=False)

#     source_url: str

#     @property
#     def line_count(self) -> int:
#         return self.end_line - self.start_line + 1


# def create_chunk(
#     document: Document,
#     start_line: int,
#     end_line: int,
#     content: str,
#     strategy: str,
# ) -> Chunk:

#     identity = json.dumps(
#         [
#             document.repository,
#             document.commit_sha,
#             document.relative_path,
#             document.blob_sha,
#             start_line,
#             end_line,
#             strategy,
#             content,
#         ],
#         ensure_ascii=False,
#         separators=(",", ":"),
#     )

#     chunk_id = hashlib.sha256(
#         identity.encode("utf-8")
#     ).hexdigest()

#     return Chunk(
#         chunk_id=chunk_id,
#         repository=document.repository,
#         commit_sha=document.commit_sha,
#         relative_path=document.relative_path,
#         blob_sha=document.blob_sha,
#         language=document.language,
#         start_line=start_line,
#         end_line=end_line,
#         strategy=strategy,
#         content=content,
#         source_url=(
#             f"{document.source_url}"
#             f"#L{start_line}-L{end_line}"
#         ),
#     )


