import subprocess
from unittest.mock import Mock

import pytest

from askrepo.ingestion.files import RepositoryFile
from askrepo.ingestion.documents import (
    MAX_TOTAL_BYTES,
    ContentExtractionError,
    RejectedContent,
    decode_blob,
    parse_batch_output,
    read_blobs,
    extract_documents,
)


SHA = "a" * 40

# test decoding 

@pytest.mark.parametrize(
    "raw, expected",
    [
        (b"hello", "hello"),
        (b"\xef\xbb\xbfhello\r\n", "hello\n"),
        ("caf\u00e9".encode("utf-8"), "caf\u00e9"),
    ],
)
def test_decode_blob(raw, expected):
    assert decode_blob(raw) == expected


@pytest.mark.parametrize(
    "raw, reason",
    [
        (b"hello\x00world", "binary_content"),
        (b"\xff", "unsupported_encoding"),
        (b"hello\x01world", "binary_content"),
        (b"  \n\t", "whitespace_only"),
        (
            b"version https://git-lfs.github.com/spec/v1\n",
            "lfs_pointer",
        ),
    ],
)
def test_rejected_content(raw, reason):

    with pytest.raises(
        RejectedContent,
        match=reason,
    ):
        decode_blob(raw)


# test batch output parsing
def test_parse_batch_output():

    first_sha = "a" * 40
    second_sha = "b" * 40

    first_content = b"hello\nworld"
    second_content = b"binary\x00data"

    output = (
        f"{first_sha} blob {len(first_content)}\n".encode()
        + first_content
        + b"\n"
        + f"{second_sha} blob {len(second_content)}\n".encode()
        + second_content
        + b"\n"
    )

    expected = {
        first_sha: len(first_content),
        second_sha: len(second_content),
    }

    result = parse_batch_output(output, expected)

    assert result[first_sha] == first_content
    assert result[second_sha] == second_content


@pytest.mark.parametrize(
    "output",
    [
        f"{SHA} missing\n".encode(),
        f"{SHA} blob 3\n".encode() + b"ab",
        f"{SHA} blob 3\n".encode() + b"abc\nextra",
    ],
)
def test_invalid_batch_output(output):

    with pytest.raises(ContentExtractionError):
        parse_batch_output(
            output,
            expected={SHA: 3},
        )



# test document creation
def test_extract_documents(tmp_path, monkeypatch):

    valid_sha = "a" * 40
    invalid_sha = "b" * 40

    valid_content = b"first\r\nsecond\n"
    invalid_content = b"bad\x00"

    mock_read = Mock(
        return_value={
            valid_sha: valid_content,
            invalid_sha: invalid_content,
        }
    )

    monkeypatch.setattr(
        "askrepo.ingestion.documents.read_blobs",
        mock_read,
    )

    files = [
        RepositoryFile(
            relative_path="src/my file.py",
            size_bytes=len(valid_content),
            blob_sha=valid_sha,
        ),
        RepositoryFile(
            relative_path="src/bad.py",
            size_bytes=len(invalid_content),
            blob_sha=invalid_sha,
        ),
    ]

    commit_sha = "c" * 40

    result = extract_documents(
        repo_path=tmp_path,
        repository="owner/project",
        commit_sha=commit_sha,
        files=files,
    )

    assert result.total_candidates == 2
    assert len(result.documents) == 1
    assert result.skipped == {"binary_content": 1}

    doc = result.documents[0]

    assert doc.language == "python"
    assert doc.content == "first\nsecond\n"
    assert doc.line_count == 2
    assert result.total_lines == 2
    assert result.total_bytes == len(valid_content)

    assert doc.source_url == (
        f"https://github.com/owner/project/blob/"
        f"{commit_sha}/src/my%20file.py"
    )


# test aggregate source limits

def test_content_size_limit(tmp_path):

    files = [
        RepositoryFile(
            relative_path="large.py",
            size_bytes=MAX_TOTAL_BYTES + 1,
            blob_sha=SHA,
        )
    ]

    with pytest.raises(
        ContentExtractionError,
        match="content size limit",
    ):
        read_blobs(tmp_path, files)


# local git integration test

def test_real_git_batch(tmp_path):

    subprocess.run(
        [
            "git",
            "-C",
            str(tmp_path),
            "init",
            "-q",
            "-b",
            "main",
        ],
        check=True,
        capture_output=True,
    )

    raw_content = b"hello\r\nworld\n"

    result = subprocess.run(
        [
            "git",
            "-C",
            str(tmp_path),
            "hash-object",
            "-w",
            "--stdin",
        ],
        input=raw_content,
        capture_output=True,
        check=True,
    )

    blob_sha = result.stdout.decode("ascii").strip()

    files = [
        RepositoryFile(
            relative_path="example.txt",
            size_bytes=len(raw_content),
            blob_sha=blob_sha,
        )
    ]

    blobs = read_blobs(tmp_path, files)

    assert blobs[blob_sha] == raw_content