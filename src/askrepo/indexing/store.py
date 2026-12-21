from collections import Counter
from hashlib import sha256
from pathlib import Path

import json
import re
import shutil
import tempfile

from askrepo.retrieval.exact import (
    ExactVectorIndex,
    load_exact_index,
)


SCHEMA_VERSION = 1

CHUNKS_FILE = "chunks.jsonl"
EMBEDDINGS_FILE = "embeddings.npz"
MANIFEST_FILE = "manifest.json"


def file_record(path: Path) -> dict:

    digest = sha256()
    total_bytes = 0

    with path.open("rb") as file:

        while block := file.read(1024 * 1024):

            digest.update(block)
            total_bytes += len(block)

    return {
        "sha256": digest.hexdigest(),
        "size_bytes": total_bytes,
    }


def collect_file_records(folder: Path) -> dict:

    return {
        CHUNKS_FILE: file_record(folder / CHUNKS_FILE),
        EMBEDDINGS_FILE: file_record(folder / EMBEDDINGS_FILE),
    }


def generate_index_id(records: dict) -> str:

    identity = (
        f"askrepo-index-v{SCHEMA_VERSION}\n"
        f"{records[CHUNKS_FILE]['sha256']}\n"
        f"{records[EMBEDDINGS_FILE]['sha256']}"
    )

    return sha256(
        identity.encode("utf-8")
    ).hexdigest()


def build_manifest(
    index: ExactVectorIndex,
    records: dict,
) -> dict:

    snapshots = {
        (chunk.repository, chunk.commit_sha)
        for chunk in index.chunks
    }

    if len(snapshots) != 1:
        raise ValueError(
            "An index must contain exactly one repository snapshot."
        )

    repository, commit_sha = next(iter(snapshots))

    strategies = Counter(
        chunk.strategy for chunk in index.chunks
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "index_id": generate_index_id(records),
        "repository": repository,
        "commit_sha": commit_sha,
        "model_name": index.model_name,
        "model_revision": index.model_revision,
        "input_mode": index.input_mode,
        "chunk_count": index.count,
        "dimension": index.dimension,
        "vector_dtype": str(index.vectors.dtype),
        "actual_chunk_strategies": dict(
            sorted(strategies.items())
        ),
        "files": records,
    }


def load_managed_index(
    root: Path,
    index_id: str,
) -> tuple[dict, ExactVectorIndex]:

    if not re.fullmatch(r"[0-9a-f]{64}", index_id):
        raise ValueError("Invalid index ID.")

    folder = root / index_id

    manifest = json.loads(
        (folder / MANIFEST_FILE).read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(manifest, dict):
        raise ValueError("Invalid manifest.")

    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported index schema.")

    if manifest.get("index_id") != index_id:
        raise ValueError("Manifest index ID mismatch.")

    records = collect_file_records(folder)

    if (
        records != manifest.get("files")
        or generate_index_id(records) != index_id
    ):
        raise ValueError("Index checksum mismatch.")

    index = load_exact_index(
        folder / CHUNKS_FILE,
        folder / EMBEDDINGS_FILE,
    )

    expected_manifest = build_manifest(
        index,
        records,
    )

    if manifest != expected_manifest:
        raise ValueError("Manifest metadata mismatch.")

    return manifest, index


def register_index(
    root: Path,
    chunks_path: Path,
    embeddings_path: Path,
) -> tuple[dict, bool]:

    root.mkdir(
        parents=True,
        exist_ok=True,
    )

    staging = Path(
        tempfile.mkdtemp(
            prefix=".staging-",
            dir=root,
        )
    )

    try:

        # Build a self-contained copy of the index.
        shutil.copyfile(
            chunks_path,
            staging / CHUNKS_FILE,
        )

        shutil.copyfile(
            embeddings_path,
            staging / EMBEDDINGS_FILE,
        )

        records = collect_file_records(staging)

        index = load_exact_index(
            staging / CHUNKS_FILE,
            staging / EMBEDDINGS_FILE,
        )

        manifest = build_manifest(
            index,
            records,
        )

        index_id = manifest["index_id"]
        destination = root / index_id

        if destination.exists():

            existing_manifest, _ = load_managed_index(
                root,
                index_id,
            )

            return existing_manifest, False

        manifest_path = staging / MANIFEST_FILE

        manifest_path.write_text(
            json.dumps(
                manifest,
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
            ) + "\n",
            encoding="utf-8",
        )

        # Publish only after the staged index is valid.
        staging.rename(destination)

        return manifest, True

    finally:

        shutil.rmtree(
            staging,
            ignore_errors=True,
        )