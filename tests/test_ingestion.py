from unittest.mock import Mock

import pytest

from askrepo.ingestion.repository import (
    ClonedRepository,
    RepositoryRef,
    RepositoryCloneError,
)
from askrepo.ingestion.files import (
    RepositoryFile,
    FileDiscoveryResult,
)
from askrepo.ingestion.documents import (
    Document,
    ExtractionResult,
)
from askrepo.ingestion.pipeline import ingest_repository


def test_ingest_repository(tmp_path, monkeypatch):

    commit_sha = "a" * 40
    blob_sha = "b" * 40

    cloned = ClonedRepository(
        ref=RepositoryRef("owner", "project"),
        path=tmp_path,
        commit_sha=commit_sha,
        elapsed_seconds=0.1,
    )

    file = RepositoryFile(
        relative_path="README.md",
        size_bytes=6,
        blob_sha=blob_sha,
    )

    discovery = FileDiscoveryResult(
        files=[file],
        total_paths=1,
        skipped={},
    )

    document = Document(
        repository="owner/project",
        commit_sha=commit_sha,
        relative_path="README.md",
        blob_sha=blob_sha,
        language="markdown",
        size_bytes=6,
        content="Hello\n",
    )

    extraction = ExtractionResult(
        documents=[document],
        total_candidates=1,
        skipped={},
    )

    mock_clone = Mock(return_value=cloned)
    mock_discover = Mock(return_value=discovery)
    mock_extract = Mock(return_value=extraction)

    monkeypatch.setattr(
        "askrepo.ingestion.pipeline.clone_repository",
        mock_clone,
    )

    monkeypatch.setattr(
        "askrepo.ingestion.pipeline.discover_files",
        mock_discover,
    )

    monkeypatch.setattr(
        "askrepo.ingestion.pipeline.extract_documents",
        mock_extract,
    )

    url = "https://github.com/owner/project"

    result = ingest_repository(
        url=url,
        workspace=tmp_path,
        max_file_bytes=1024,
    )

    assert result.cloned == cloned
    assert result.discovery == discovery
    assert result.extraction == extraction

    assert result.elapsed_seconds >= 0
    assert result.discovery_seconds >= 0
    assert result.extraction_seconds >= 0

    mock_clone.assert_called_once_with(
        url=url,
        workspace=tmp_path,
    )

    mock_discover.assert_called_once_with(
        repo_path=tmp_path,
        commit_sha=commit_sha,
        max_file_bytes=1024,
    )

    mock_extract.assert_called_once_with(
        repo_path=tmp_path,
        repository="owner/project",
        commit_sha=commit_sha,
        files=[file],
    )


# test pipeline failures
def test_ingestion_stops_on_clone_failure(
    tmp_path,
    monkeypatch,
):

    mock_clone = Mock(
        side_effect=RepositoryCloneError("Clone failed")
    )

    mock_discover = Mock()
    mock_extract = Mock()

    monkeypatch.setattr(
        "askrepo.ingestion.pipeline.clone_repository",
        mock_clone,
    )

    monkeypatch.setattr(
        "askrepo.ingestion.pipeline.discover_files",
        mock_discover,
    )

    monkeypatch.setattr(
        "askrepo.ingestion.pipeline.extract_documents",
        mock_extract,
    )

    with pytest.raises(RepositoryCloneError):
        ingest_repository(
            "https://github.com/owner/project",
            workspace=tmp_path,
        )

    mock_discover.assert_not_called()
    mock_extract.assert_not_called()


def test_invalid_file_size_limit(tmp_path):

    with pytest.raises(ValueError):
        ingest_repository(
            "https://github.com/owner/project",
            workspace=tmp_path,
            max_file_bytes=0,
        )