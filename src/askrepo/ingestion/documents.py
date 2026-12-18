import io
import re
import subprocess

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from urllib.parse import quote

from .files import RepositoryFile


MAX_TOTAL_BYTES = 32 * 1024 * 1024
MAX_FILES = 5000


@dataclass(frozen=True)
class Document:
    repository: str
    commit_sha: str
    relative_path: str
    blob_sha: str
    language: str
    size_bytes: int
    content: str = field(repr=False)

    @property
    def line_count(self) -> int :
        if not self.content:
            return 0
        return self.content.count("\n") + (not self.content.endswith("\n"))

    @property
    def source_url(self) -> str:
        encoded_path = quote(self.relative_path , safe="/")

        return (
            f"https://github.com/{self.repository}/blob/"
            f"{self.commit_sha}/{encoded_path}"
        )


@dataclass
class ExtractionResult:
    documents: list[Document]
    total_candidates: int
    skipped: dict[str, int]

    @property
    def total_lines(self) -> int:
        return sum(doc.line_count for doc in self.documents)

    @property
    def total_bytes(self) -> int:
        return sum(doc.size_bytes for doc in self.documents)



class ContentExtractionError(Exception):
    """Raised when repository content cannot be extracted."""


class RejectedContent(ValueError):
    """Raised when a file's content is unsuitable for indexing."""

# parse git batch output
def parse_batch_output(
    output: bytes,
    expected: dict[str, int],
) -> dict[str, bytes]:

    stream = io.BytesIO(output)
    blobs = {}

    for sha, size in expected.items():

        expected_header = (
            f"{sha} blob {size}\n".encode("ascii")
        )

        actual_header = stream.readline()

        if actual_header != expected_header:
            raise ContentExtractionError(
                f"Unexpected Git object header for {sha}."
            )

        content = stream.read(size)

        if len(content) != size:
            raise ContentExtractionError(
                f"Incomplete blob content for {sha}."
            )

        if stream.read(1) != b"\n":
            raise ContentExtractionError(
                f"Missing blob separator for {sha}."
            )

        blobs[sha] = content

    if stream.read(1):
        raise ContentExtractionError(
            "Unexpected trailing batch output."
        )

    return blobs



#batch reading
def read_blobs(
    repo_path: Path,
    files: list[RepositoryFile],
    timeout: float = 60,
) -> dict[str, bytes]:

    if not files:
        return {}

    if len(files) > MAX_FILES:
        raise ContentExtractionError(
            "Repository exceeds the selected file count limit."
        )

    if sum(file.size_bytes for file in files) > MAX_TOTAL_BYTES:
        raise ContentExtractionError(
            "Repository exceeds the selected content size limit."
        )

    expected = {}

    for file in files:

        if not re.fullmatch(
            r"[0-9a-f]{40}|[0-9a-f]{64}",
            file.blob_sha,
        ):
            raise ContentExtractionError(
                "Invalid blob identifier."
            )

        if file.size_bytes <= 0:
            raise ContentExtractionError(
                "Invalid blob size."
            )

        previous_size = expected.setdefault(
            file.blob_sha,
            file.size_bytes,
        )

        if previous_size != file.size_bytes:
            raise ContentExtractionError(
                "Conflicting sizes for the same blob."
            )

    batch_input = (
        "\n".join(expected.keys()) + "\n"
    ).encode("ascii")

    try:
        result = subprocess.run(
            [
                "git",
                "-C",
                str(repo_path),
                "cat-file",
                "--batch",
            ],
            input=batch_input,
            capture_output=True,
            check=True,
            timeout=timeout,
            shell=False,
        )

    except (OSError, subprocess.SubprocessError) as exc:
        raise ContentExtractionError(
            "Git could not read the requested blobs."
        ) from exc

    return parse_batch_output(
        result.stdout,
        expected,
    )


# strict UTF-8 decoding with support for UTF-8 BOM
def decode_blob(data: bytes) -> str:

    if b"\x00" in data:
        raise RejectedContent("binary_content")

    try:
        content = data.decode("utf-8-sig")

    except UnicodeDecodeError as exc:
        raise RejectedContent(
            "unsupported_encoding"
        ) from exc

    if any(
        (ord(char) < 32 and char not in "\n\r\t\f")
        or ord(char) == 127
        for char in content
    ):
        raise RejectedContent("binary_content")

    # Normalize Windows-style line endings.
    content = content.replace("\r\n", "\n")

    if content.startswith(
        "version https://git-lfs.github.com/spec/v1\n"
    ):
        raise RejectedContent("lfs_pointer")

    if not content.strip():
        raise RejectedContent("whitespace_only")

    return content

# Languages

LANGUAGE_MAP = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".java": "java",
    ".go": "go",
    ".rs": "rust",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".cs": "csharp",
    ".rb": "ruby",
    ".php": "php",
    ".kt": "kotlin",
    ".swift": "swift",
    ".sh": "shell",
    ".ps1": "powershell",
    ".md": "markdown",
    ".rst": "restructuredtext",
    ".yml": "yaml",
    ".yml": "yaml",
    ".yaml": "yaml",
    ".toml": "toml",
    ".json": "json",
    ".txt": "text",
}


SPECIAL_LANGUAGES = {
    "dockerfile": "dockerfile",
    "makefile": "makefile",
    "gemfile": "ruby",
    "pipfile": "toml",
}

# detect language

def detect_language(relative_path: str) -> str:

    path = PurePosixPath(relative_path)

    filename = path.name.lower()
    extension = path.suffix.lower()

    if filename in SPECIAL_LANGUAGES:
        return SPECIAL_LANGUAGES[filename]

    return LANGUAGE_MAP.get(
        extension,
        extension.removeprefix(".") or "text",
    )



# Extract Document

def extract_documents(
    repo_path: Path,
    repository: str,
    commit_sha: str,
    files: list[RepositoryFile],
) -> ExtractionResult:

    blobs = read_blobs(
        repo_path=repo_path,
        files=files,
    )

    documents = []
    skipped = Counter()

    for file in files:

        data = blobs[file.blob_sha]

        try:
            content = decode_blob(data)

        except RejectedContent as exc:
            skipped[str(exc)] += 1
            continue

        document = Document(
            repository=repository,
            commit_sha=commit_sha,
            relative_path=file.relative_path,
            blob_sha=file.blob_sha,
            language=detect_language(file.relative_path),
            size_bytes=file.size_bytes,
            content=content,
        )

        documents.append(document)

    return ExtractionResult(
        documents=documents,
        total_candidates=len(files),
        skipped=dict(skipped),
    )