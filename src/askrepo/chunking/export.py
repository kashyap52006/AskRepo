import json

from dataclasses import asdict
from pathlib import Path

from .models import Chunk


def write_chunks_jsonl(
    chunks: list[Chunk],
    output_path: Path,
) -> int:

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "x",
        encoding="utf-8",
        newline="\n",
    ) as file:

        for chunk in chunks:

            record = asdict(chunk)

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                ) + "\n"
            )

    return len(chunks)


def read_chunks_jsonl(
    input_path: Path,
) -> list[Chunk]:

    chunks = []

    with input_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        for line_number, line in enumerate(
            file,
            start=1,
        ):

            try:
                record = json.loads(line)

                chunks.append(
                    Chunk(**record)
                )

            except (ValueError, TypeError) as exc:

                raise ValueError(
                    "Invalid chunk record "
                    f"at line {line_number}."
                ) from exc

    return chunks