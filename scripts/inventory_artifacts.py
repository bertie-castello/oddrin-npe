#!/usr/bin/env python3
"""Create a SHA-256 manifest for large data and experiment artifacts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCOPES = (
    ROOT / "data", ROOT / "artifacts", ROOT / "outputs",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "manifest.csv")
    parser.add_argument("--no-hash", action="store_true", help="record sizes only")
    args = parser.parse_args()

    excluded = {
        args.output.resolve(),
        (ROOT / "artifacts" / "manifest_summary.json").resolve(),
    }
    files = []
    for scope in DEFAULT_SCOPES:
        if not scope.exists():
            continue
        for path in scope.rglob("*"):
            if (not path.is_file() or path.is_symlink()
                    or path.name == ".DS_Store" or path.resolve() in excluded):
                continue
            relative = path.relative_to(ROOT)
            in_model_view = relative.parts[:2] == ("outputs", "models")
            # Generated scorecards/links under ``models`` are views of the
            # canonical artifacts and must not be counted twice.  Run
            # artifacts, however, are canonical and belong in the manifest.
            if (
                in_model_view
                and "raw" not in relative.parts
                and "runs" not in relative.parts
            ):
                continue
            files.append(path)
    files = sorted(set(files))
    rows = []
    for index, path in enumerate(files, 1):
        stat = path.stat()
        rows.append({
            "path": str(path.relative_to(ROOT)),
            "bytes": stat.st_size,
            "sha256": "" if args.no_hash else _sha256(path),
        })
        if index % 250 == 0:
            print(f"inventoried {index}/{len(files)}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=("path", "bytes", "sha256"), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "files": len(rows),
        "bytes": sum(row["bytes"] for row in rows),
        "hash_algorithm": None if args.no_hash else "sha256",
        "manifest": str(args.output.relative_to(ROOT)),
    }
    (ROOT / "artifacts" / "manifest_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
