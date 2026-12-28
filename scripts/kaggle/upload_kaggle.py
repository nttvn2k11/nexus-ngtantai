#!/usr/bin/env python3
"""Upload a model file/folder to Kaggle Datasets using Kaggle API.

Usage:
    python scripts/upload_kaggle.py --slug <username/dataset-slug> --file <path-to-gguf> [--title "Title"] [--license "CC0-1.0"]
"""

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi


def main():
    parser = argparse.ArgumentParser(description="Upload model to Kaggle Datasets")
    parser.add_argument(
        "--slug", required=True, help="Kaggle dataset slug (e.g., user/nexus-3b-chat-q4)"
    )
    parser.add_argument("--file", required=True, help="Path to model file to upload")
    parser.add_argument("--title", default=None, help="Dataset title (default: derived from slug)")
    parser.add_argument("--license", default="CC0-1.0", help="License name (default: CC0-1.0)")
    parser.add_argument(
        "--version-notes", default="Initial upload", help="Version notes for new version"
    )
    args = parser.parse_args()

    file_path = Path(args.file)
    if not file_path.exists():
        print(f"Error: {file_path} does not exist", file=sys.stderr)
        sys.exit(1)

    slug = args.slug
    if "/" not in slug:
        print("Error: slug must be in format 'username/dataset-slug'", file=sys.stderr)
        sys.exit(1)

    title = args.title or slug.split("/")[-1].replace("-", " ").title()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        destination = tmp_path / file_path.name
        if file_path.is_dir():
            shutil.copytree(str(file_path), str(destination))
        else:
            shutil.copy2(str(file_path), str(destination))

        metadata = {
            "id": slug,
            "licenses": [{"name": args.license}],
            "title": title,
        }
        metadata_path = tmp_path / "dataset-metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

        api = KaggleApi()
        api.authenticate()

        print(f"Uploading {file_path.name} to Kaggle dataset: {slug}")
        print(f"Metadata: {metadata_path}")

        try:
            api.dataset_create_version(
                folder=str(tmp_path),
                version_notes=args.version_notes,
                dir_mode="zip" if file_path.is_dir() else "skip",
                convert_to_csv=False,
                delete_old_versions=False,
            )
        except Exception as exc:
            if "404" in str(exc) or "not found" in str(exc).lower():
                api.dataset_create_new(
                    folder=str(tmp_path),
                    dir_mode="zip" if file_path.is_dir() else "skip",
                    convert_to_csv=False,
                )
            else:
                raise

        print(f"Done! View at: https://www.kaggle.com/datasets/{slug}")


if __name__ == "__main__":
    main()
