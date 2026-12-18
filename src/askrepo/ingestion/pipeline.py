from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from .repository import ClonedRepository, clone_repository
from .files import (
    MAX_FILE_BYTES,
    FileDiscoveryResult,
    discover_files,
)
from .documents import (
    ExtractionResult,
    extract_documents,
)


@dataclass
class IngestionResult:
    cloned: ClonedRepository
    discovery: FileDiscoveryResult
    extraction: ExtractionResult

    discovery_seconds: float
    extraction_seconds: float
    elapsed_seconds: float


def ingest_repository(
    url: str,
    workspace: Path,
    max_file_bytes: int = MAX_FILE_BYTES,
) -> IngestionResult:

    if max_file_bytes <= 0:
        raise ValueError("Maximum file size must be positive.")

    start = perf_counter()

    # Stage 1: Clone the repository.
    cloned = clone_repository(
        url=url,
        workspace=workspace,
    )

    # Stage 2: Discover and filter files.
    discovery_start = perf_counter()

    discovery = discover_files(
        repo_path=cloned.path,
        commit_sha=cloned.commit_sha,
        max_file_bytes=max_file_bytes,
    )

    discovery_seconds = perf_counter() - discovery_start

    # Stage 3: Extract documents.
    extraction_start = perf_counter()

    extraction = extract_documents(
        repo_path=cloned.path,
        repository=cloned.ref.full_name,
        commit_sha=cloned.commit_sha,
        files=discovery.files,
    )

    extraction_seconds = perf_counter() - extraction_start

    return IngestionResult(
        cloned=cloned,
        discovery=discovery,
        extraction=extraction,
        discovery_seconds=discovery_seconds,
        extraction_seconds=extraction_seconds,
        elapsed_seconds=perf_counter() - start,
    )