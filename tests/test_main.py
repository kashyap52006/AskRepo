import pytest

from askrepo.cli import main


def test_main_no_args(capsys):

    assert main([]) == 0

    captured = capsys.readouterr()

    assert "usage:" in captured.out
    assert "ingest" in captured.out


def test_invalid_repository_url(tmp_path, capsys):

    code = main([
        "ingest",
        "https://gitlab.com/owner/project",
        "--workspace",
        str(tmp_path),
    ])

    captured = capsys.readouterr()

    assert code == 1
    assert "Only github.com" in captured.err


def test_invalid_max_file_size(capsys):

    with pytest.raises(SystemExit) as exc:

        main([
            "ingest",
            "https://github.com/owner/project",
            "--max-file-kib",
            "0",
        ])

    assert exc.value.code == 2

    captured = capsys.readouterr()

    assert "positive integer" in captured.err