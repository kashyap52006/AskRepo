from dataclasses import dataclass
from urllib.parse import urlsplit
import re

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
