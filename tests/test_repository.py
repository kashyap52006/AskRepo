import pytest

from askrepo.ingestion.repository import parse_github_url


@pytest.mark.parametrize(
    "url, expected_owner, expected_name",
    [
        (
            "https://github.com/pallets/flask",
            "pallets",
            "flask",
        ),
        (
            "https://github.com/pallets/flask.git",
            "pallets",
            "flask",
        ),
        (
            "https://github.com/pallets/flask/",
            "pallets",
            "flask",
        ),
        (
            "  https://github.com/my-org/my_repo.v2  ",
            "my-org",
            "my_repo.v2",
        ),
    ],
)
def test_valid_github_urls(url, expected_owner, expected_name):
    repo = parse_github_url(url)

    assert repo.owner == expected_owner
    assert repo.name == expected_name
    assert repo.full_name == f"{expected_owner}/{expected_name}"
    assert repo.clone_url == (
        f"https://github.com/{expected_owner}/{expected_name}.git"
    )


@pytest.mark.parametrize(
    "url",
    [
        "",
        "not-a-url",
        "http://github.com/a/b",
        "https://gitlab.com/a/b",
        "https://github.com.evil.example/a/b",
        "https://user@github.com/a/b",
        "https://github.com:443/a/b",
        "https://github.com/a/b/tree/main",
        "https://github.com/a/b?x=1",
        "https://github.com/a/b#readme",
        "https://github.com/a/..",
        "https://github.com/a/%2e%2e",
        "https://github.com/a",
        "git@github.com:a/b.git",
    ],
)
def test_invalid_github_urls(url):
    with pytest.raises(ValueError):
        parse_github_url(url)