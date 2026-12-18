import subprocess
from unittest.mock import Mock

import pytest

from askrepo.ingestion.repository import (
    clone_repository,
    RepositoryCloneError,
)


def test_clone_repository(tmp_path , monkeypatch):

    fake_sha = "a" * 40
    mock_run = Mock(
        side_effect=[
            subprocess.CompletedProcess(
                args=[],
                returncode=0,
                stdout="",
                stderr="",
            ),
            subprocess.CompletedProcess(
                args=[],
                returncode=0,
                stdout=fake_sha + "\n",
                stderr="",
            ),
        ]
    )

    monkeypatch.setattr(
        "askrepo.ingestion.repository.subprocess.run",
        mock_run,
    )

    result = clone_repository(
        "https://github.com/pallets/flask",
        workspace=tmp_path,
    )

    assert result.ref.full_name == "pallets/flask"
    assert result.path.is_dir()
    assert result.path.parent == tmp_path
    assert result.commit_sha == fake_sha
    assert result.elapsed_seconds >= 0

    assert mock_run.call_count == 2

    clone_command = mock_run.call_args_list[0].args[0]

    assert "--depth=1" in clone_command
    assert "--no-recurse-submodules" in clone_command
    assert "https://github.com/pallets/flask.git" in clone_command


#exception handling and cleanup behavior
@pytest.mark.parametrize(
    "error, expected_message",
    [
        (
            FileNotFoundError(),
            "Git executable was not found",
        ),
        (
            subprocess.TimeoutExpired(
                cmd=["git"],
                timeout=120,
            ),
            "timed out",
        ),
        (
            subprocess.CalledProcessError(
                returncode=128,
                cmd=["git"],
                stderr="Repository not found",
            ),
            "Repository not found",
        ),
    ],
)

def test_clone_failure(
    tmp_path,
    monkeypatch,
    error,
    expected_message,
):
    mock_run = Mock(side_effect=error)

    monkeypatch.setattr(
        "askrepo.ingestion.repository.subprocess.run",
        mock_run,
    )

    with pytest.raises(
        RepositoryCloneError,
        match=expected_message,
    ):
        clone_repository(
            "https://github.com/pallets/flask",
            workspace=tmp_path,
        )

    assert list(tmp_path.iterdir()) == []




# check invalid URL does not execute git
def test_invalid_url_does_not_execute_git(
    tmp_path,
    monkeypatch,
):
    mock_run = Mock()

    monkeypatch.setattr(
        "askrepo.ingestion.repository.subprocess.run",
        mock_run,
    )

    workspace = tmp_path / "repositories"

    with pytest.raises(ValueError):
        clone_repository(
            "https://gitlab.com/user/project",
            workspace=workspace,
        )

    mock_run.assert_not_called()

    assert not workspace.exists()