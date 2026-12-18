from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .repository import _run_git

MAX_FILE_BYTES = 256 * 1024

# using set because of frequent searching from these
ALLOWED_EXTENSIONS = {
    # Programming languages
    ".py", ".js", ".jsx", ".ts", ".tsx",
    ".java", ".go", ".rs", ".c", ".cpp",
    ".h", ".hpp", ".cs", ".rb", ".php",
    ".kt", ".swift",

    # Scripts
    ".sh", ".ps1", ".sql",

    # Web
    ".html", ".css", ".scss",
    ".vue", ".svelte",

    # Documentation
    ".md", ".rst", ".txt",

    # Configuration
    ".json", ".yaml", ".yml", ".toml",
    ".ini", ".cfg", ".xml",
}


ALLOWED_FILENAMES = {
    "readme",
    "license",
    "dockerfile",
    "makefile",
    "gemfile",
    "pipfile",
}


EXCLUDED_DIRECTORIES = {
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "dist",
    "build",
    "vendor",
    ".pytest_cache",
    ".next",
}


EXCLUDED_FILENAMES = {
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "poetry.lock",
    "uv.lock",
    "pipfile.lock",
    "cargo.lock",
    "composer.lock",
    "go.sum",
}


SENSITIVE_FILENAMES = {
    "credentials.json",
    "secrets.json",
}


@dataclass(frozen=True)
class RepositoryFile:
    relative_path: str
    size_bytes: int
    blob_sha: str


@dataclass
class FileDiscoveryResult:
    files: list[RepositoryFile]
    total_paths: int
    skipped: dict[str, int]

    @property
    def total_selected_bytes(self) -> int:
        return sum(file.size_bytes for file in self.files)


# filtering logic
def filter_tree(
    tree_output: str,
    max_file_bytes: int = MAX_FILE_BYTES,
) -> FileDiscoveryResult:

    if max_file_bytes <= 0:
        raise ValueError("Maximum file size must be positive.")

    files = []
    skipped = Counter()
    total_paths = 0

    for entry in tree_output.split("\0"):

        if not entry:
            continue

        total_paths += 1

        metadata, raw_path = entry.split("\t", 1)

        mode, object_type, blob_sha, raw_size = metadata.split()

        path = PurePosixPath(raw_path)
        filename = path.name.lower()
        extension = path.suffix.lower()

        # 1. Reject symbolic links, submodules, etc.
        if (
            mode not in {"100644", "100755"}
            or object_type != "blob"
        ):
            skipped["non_regular_file"] += 1
            continue

        # 2. Reject unsafe or unsupported path formats
        if (
            any(part in ("", ".", "..") for part in raw_path.split("/"))
            or "\\" in raw_path
            or ":" in raw_path
            or "\ufffd" in raw_path
            or any(ord(char) < 32 for char in raw_path)
        ):
            skipped["unsafe_path"] += 1
            continue

        # 3. Reject unwanted directories
        if any(
            part.lower() in EXCLUDED_DIRECTORIES
            for part in path.parts[:-1]
        ):
            skipped["excluded_directory"] += 1
            continue

        # 4. Reject potentially sensitive files
        if (
            filename == ".env"
            or filename.startswith(".env.")
            or filename in SENSITIVE_FILENAMES
        ):
            skipped["sensitive_file"] += 1
            continue

        # 5. Reject dependency lockfiles
        if filename in EXCLUDED_FILENAMES:
            skipped["excluded_filename"] += 1
            continue

        # 6. Check supported file types
        if (
            extension not in ALLOWED_EXTENSIONS
            and filename not in ALLOWED_FILENAMES
        ):
            skipped["unsupported_type"] += 1
            continue

        # 7. Check file size
        size_bytes = int(raw_size)

        if size_bytes == 0:
            skipped["empty_file"] += 1
            continue

        if size_bytes > max_file_bytes:
            skipped["file_too_large"] += 1
            continue

        files.append(
            RepositoryFile(
                relative_path=raw_path,
                size_bytes=size_bytes,
                blob_sha=blob_sha,
            )
        )

    return FileDiscoveryResult(
        files=files,
        total_paths=total_paths,
        skipped=dict(skipped),
    )


#connect filtering functon to git 
def discover_files(
    repo_path: Path,
    commit_sha: str,
    max_file_bytes: int = MAX_FILE_BYTES,
) -> FileDiscoveryResult:

    result = _run_git(
        [
            "-C",
            str(repo_path),
            "ls-tree",
            "-r",
            "-l",
            "-z",
            "--full-tree",
            commit_sha,
        ],
        timeout=30,
    )

    return filter_tree(
        tree_output=result.stdout,
        max_file_bytes=max_file_bytes,
    )