#!/usr/bin/env python3
"""Download, verify and safely extract ODDRIN NPE GitHub Release assets."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path

from oddrin_npe.core.config import PROJECT_ROOT


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    with urllib.request.urlopen(url) as response, temporary.open("wb") as stream:
        while block := response.read(8 << 20):
            stream.write(block)
    temporary.replace(destination)


def _safe_extract(archive_path: Path, destination: Path) -> None:
    destination = destination.resolve()
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive.getmembers():
            target = (destination / member.name).resolve()
            if destination != target and destination not in target.parents:
                raise ValueError(f"unsafe archive member: {member.name}")
            if member.issym() or member.islnk():
                raise ValueError(f"links are not permitted in release assets: {member.name}")
        extract_options = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
        archive.extractall(destination, **extract_options)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", required=True, help="GitHub OWNER/REPOSITORY")
    parser.add_argument("--tag", default="artifacts-v0.2.0")
    parser.add_argument("--group", action="append", default=[])
    parser.add_argument("--cache", type=Path, default=PROJECT_ROOT / "release" / "downloads")
    parser.add_argument("--destination", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--no-extract", action="store_true")
    args = parser.parse_args(argv)

    base = f"https://github.com/{args.repository}/releases/download/{args.tag}"
    manifest_path = args.cache / args.tag / "artifact-manifest.json"
    _download(f"{base}/artifact-manifest.json", manifest_path)
    manifest = json.loads(manifest_path.read_text())
    selected = [
        asset
        for asset in manifest["assets"]
        if not args.group or asset["group"] in set(args.group)
    ]
    if not selected:
        raise SystemExit("no assets match the selected group(s)")

    for asset in selected:
        destination = manifest_path.parent / asset["name"]
        if not destination.is_file() or _sha256(destination) != asset["sha256"]:
            print(f"downloading {asset['name']}", flush=True)
            _download(f"{base}/{asset['name']}", destination)
        actual = _sha256(destination)
        if actual != asset["sha256"]:
            raise SystemExit(f"checksum mismatch for {asset['name']}")
        print(f"verified {asset['name']}")
        if not args.no_extract:
            _safe_extract(destination, args.destination)
            print(f"extracted {asset['name']} into {args.destination}")


if __name__ == "__main__":
    main()
