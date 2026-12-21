import argparse
import json
import re

from pathlib import Path
from time import perf_counter

from askrepo.indexing.store import (
    MANIFEST_FILE,
    register_index,
    load_managed_index,
)


def list_indexes(root: Path):

    if not root.exists():
        print("No stored indexes.")
        return

    folders = [
        folder
        for folder in sorted(root.iterdir())
        if folder.is_dir()
        and re.fullmatch(r"[0-9a-f]{64}", folder.name)
    ]

    if not folders:
        print("No stored indexes.")
        return

    print("Stored indexes:", len(folders))

    for folder in folders:

        try:

            manifest = json.loads(
                (folder / MANIFEST_FILE).read_text(
                    encoding="utf-8"
                )
            )

            print("\nIndex ID:", folder.name)
            print("Repository:", manifest["repository"])
            print("Commit:", manifest["commit_sha"])
            print("Chunks:", manifest["chunk_count"])
            print("Dimensions:", manifest["dimension"])
            print("Model:", manifest["model_name"])
            print("Mode:", manifest["input_mode"])
            print("Integrity: not verified by list")

        except (OSError, ValueError, KeyError, TypeError):
            print("\nInvalid manifest:", folder)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/indexes"),
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    register = subparsers.add_parser("register")

    register.add_argument(
        "chunks",
        type=Path,
    )

    register.add_argument(
        "embeddings",
        type=Path,
    )

    subparsers.add_parser("list")

    inspect = subparsers.add_parser("inspect")

    inspect.add_argument("index_id")

    args = parser.parse_args()

    start = perf_counter()

    try:

        if args.command == "register":

            manifest, created = register_index(
                args.root,
                args.chunks,
                args.embeddings,
            )

            print("Index ID:", manifest["index_id"])

            print(
                "Status:",
                "Created" if created else "Reused",
            )

            print("Repository:", manifest["repository"])
            print("Commit:", manifest["commit_sha"])
            print("Chunks:", manifest["chunk_count"])
            print("Dimensions:", manifest["dimension"])

            print(
                "Path:",
                (
                    args.root / manifest["index_id"]
                ).resolve(),
            )

        elif args.command == "list":

            list_indexes(args.root)

        elif args.command == "inspect":

            manifest, index = load_managed_index(
                args.root,
                args.index_id,
            )

            print(
                json.dumps(
                    manifest,
                    indent=2,
                )
            )

            print("\nIntegrity verification: PASSED")
            print("Loaded vectors:", index.vectors.shape)

    except (OSError, ValueError, KeyError) as error:

        parser.exit(
            1,
            f"Error: {error}\n",
        )

    print(
        "\nElapsed:",
        round(perf_counter() - start, 4),
        "seconds",
    )


if __name__ == "__main__":
    main()