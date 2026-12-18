import subprocess
from unittest.mock import Mock

import pytest

from askrepo.ingestion.files import (
    filter_tree,
    discover_files,
)

FAKE_SHA = "a" * 40

def make_entry(
    path,
    size=50,
    mode="100644",
    object_type="blob",
):
    return (
        f"{mode} {object_type} {FAKE_SHA} "
        f"{size}\t{path}\0"
    )

@pytest.mark.parametrize(
    "path, size, mode, object_type, reason",
    [
        ("src/app.py", 50, "100644", "blob", None),

        ("tests/test_api.py", 100, "100644", "blob", None),

        ("README", 20, "100644", "blob", None),

        ("Dockerfile", 256, "100644", "blob", None),

        ("src/My File.PY", 1, "100644", "blob", None),

        ("node_modules/pkg/index.js", 20, "100644",
         "blob", "excluded_directory"),

        (".env", 20, "100644",
         "blob", "sensitive_file"),

        ("package-lock.json", 20, "100644",
         "blob", "excluded_filename"),

        ("assets/logo.png", 20, "100644",
         "blob", "unsupported_type"),

        ("src/large.py", 257, "100644",
         "blob", "file_too_large"),

        ("src/empty.py", 0, "100644",
         "blob", "empty_file"),

        ("src/link.py", 12, "120000",
         "blob", "non_regular_file"),

        ("vendor/lib", "-", "160000",
         "commit", "non_regular_file"),

        ("../escape.py", 20, "100644",
         "blob", "unsafe_path"),
    ],
)
def test_filter_tree(
    path,
    size,
    mode,
    object_type,
    reason,
):

    tree = make_entry(
        path=path,
        size=size,
        mode=mode,
        object_type=object_type,
    )

    result = filter_tree(
        tree,
        max_file_bytes=256,
    )

    assert result.total_paths == 1

    if reason is None:

        assert len(result.files) == 1
        assert result.files[0].relative_path == path
        assert result.files[0].blob_sha == FAKE_SHA
        assert result.total_selected_bytes == size
        assert result.skipped == {}

    else:

        assert result.files == []
        assert result.skipped == {reason: 1}
        assert result.total_selected_bytes == 0



def test_discover_files(tmp_path, monkeypatch):

    tree = (
        make_entry("src/app.py", size=100)
        + make_entry("README.md", size=50)
        + make_entry("image.png", size=200)
        + make_entry(".env", size=20)
    )

    mock_git = Mock(
        return_value=subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout=tree,
            stderr="",
        )
    )

    monkeypatch.setattr(
        "askrepo.ingestion.files._run_git",
        mock_git,
    )

    result = discover_files(
        repo_path=tmp_path,
        commit_sha=FAKE_SHA,
    )

    assert result.total_paths == 4
    assert len(result.files) == 2
    assert result.total_selected_bytes == 150

    assert result.skipped == {
        "unsupported_type": 1,
        "sensitive_file": 1,
    }

    assert result.total_paths == (
        len(result.files) + sum(result.skipped.values())
    )

    mock_git.assert_called_once()