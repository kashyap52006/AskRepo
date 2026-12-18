from dataclasses import dataclass
from urllib.parse import urlsplit
import re

import os
import shutil
import subprocess
import tempfile

from pathlib import Path
from time import perf_counter

@dataclass(frozen=True)
class RepositoryRef:
    owner : str
    name : str

    @property
    def full_name(self) -> str:
        return f"{self.owner}/{self.name}"

    @property
    def clone_url(self) -> str:
        return f"https://github.com/{self.full_name}.git"


@dataclass(frozen=True)
class ClonedRepository:
    ref: RepositoryRef
    path : Path
    commit_sha : str
    elapsed_seconds : float
    
class RepositoryCloneError(Exception):
    """Raised when a repository cannot be cloned or inspected."""


# GitHub URL parsing
def parse_github_url(url: str) -> RepositoryRef:
    url = url.strip()

    if any(char.isspace() or ord(char) < 32 for char in url):
        raise ValueError("URL contains invalid characters.")
    
    if "?" in url or "#" in url:
        raise ValueError("Query parameters and fragments are unsupported.")

    parsed = urlsplit(url)

    if parsed.scheme != "https":
        raise ValueError("Only HTTPS repository URLs are supported.")

    if parsed.netloc.lower() != "github.com":
        raise ValueError("Only github.com repository URLs are supported.")

    path = parsed.path.removeprefix("/").removesuffix("/")
    parts = path.split("/")

    if len(parts) != 2:
        raise ValueError(
            "Expected a repository URL in the format "
            "https://github.com/owner/repository"
        )

    owner, name = parts

    name = name.removesuffix(".git")

    if not re.fullmatch(
        r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?",
        owner,
    ):
        raise ValueError("Invalid repository owner.")

    if name in (".", "..") or not re.fullmatch(
        r"[A-Za-z0-9_.-]{1,100}", name
    ):
        raise ValueError("Invalid repository name.")

    return RepositoryRef(owner=owner, name=name)


# Git command helper
def _run_git(
    args: list[str],
    timeout: float,
) -> subprocess.CompletedProcess[str]:

    env = os.environ.copy()

    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_LFS_SKIP_SMUDGE"] = "1"

    env.pop("GIT_ASKPASS", None)
    env.pop("SSH_ASKPASS", None)

    try:
        return subprocess.run(
            ["git", *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
            timeout=timeout,
            shell=False,
            env=env,
        )

    except FileNotFoundError as exc:
        raise RepositoryCloneError(
            "Git executable was not found."
        ) from exc

    except subprocess.TimeoutExpired as exc:
        raise RepositoryCloneError(
            f"Git operation timed out after {timeout} seconds."
        ) from exc

    except subprocess.CalledProcessError as exc:
        details = (exc.stderr or "").strip()

        raise RepositoryCloneError(
            f"Git operation failed: {details}"
        ) from exc


def clone_repository(
        url : str,
        workspace : Path,
        timeout : float = 120,
)-> ClonedRepository:

    ref = parse_github_url(url)

    workspace = workspace.resolve()
    workspace.mkdir(parents=True, exist_ok=True)

    repo_path = Path(
        tempfile.mkdtemp(
            prefix="repo-",
            dir=workspace,
        )
    )

    start_time = perf_counter()

    try:
        _run_git(
            [
                "-c", "credential.helper=",
                "-c", "http.followRedirects=false",
                "clone",
                "--depth=1",
                "--single-branch",
                "--no-tags",
                "--no-recurse-submodules",
                "--",
                ref.clone_url,
                str(repo_path),
            ],
            timeout=timeout,
        )

        commit_sha = _run_git(
            [
                "-C",
                str(repo_path),
                "rev-parse",
                "--verify",
                "HEAD",
            ],
            timeout=15,
        ).stdout.strip()

    except RepositoryCloneError:
        shutil.rmtree(repo_path, ignore_errors=True)
        raise

    elapsed_seconds = perf_counter() - start_time

    return ClonedRepository(
        ref=ref,
        path=repo_path,
        commit_sha=commit_sha,
        elapsed_seconds=elapsed_seconds,
    )

