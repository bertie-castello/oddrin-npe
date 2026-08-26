#!/usr/bin/env python3
"""Publish a verified local asset set to a GitHub Release using ``gh``."""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import shutil
import subprocess
from pathlib import Path

from oddrin_npe.core.config import PROJECT_ROOT


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", required=True, help="GitHub OWNER/REPOSITORY")
    parser.add_argument("--dist", type=Path, default=PROJECT_ROOT / "release" / "dist")
    parser.add_argument("--notes", type=Path, default=PROJECT_ROOT / "release" / "notes.md")
    parser.add_argument("--replace", action="store_true", help="replace assets on an existing release")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if shutil.which("gh") is None:
        raise SystemExit("GitHub CLI 'gh' is required")
    manifest_path = args.dist / "artifact-manifest.json"
    if not manifest_path.is_file():
        raise SystemExit("build release assets before publishing: artifact-manifest.json is missing")
    manifest = json.loads(manifest_path.read_text())
    paths = [manifest_path]
    for asset in manifest["assets"]:
        path = args.dist / asset["name"]
        if not path.is_file():
            raise SystemExit(f"release asset is missing: {path}")
        if _sha256(path) != asset["sha256"]:
            raise SystemExit(f"release asset checksum mismatch: {path}")
        paths.append(path)

    tag = manifest["release_tag"]
    if args.dry_run:
        if args.replace:
            command = [
                "gh", "release", "upload", tag,
                *(str(path) for path in paths),
                "--repo", args.repository, "--clobber",
            ]
        else:
            command = [
                "gh", "release", "create", tag,
                *(str(path) for path in paths),
                "--repo", args.repository,
                "--title", f"ODDRIN NPE artifacts {tag}",
                "--notes-file", str(args.notes),
            ]
        print(shlex.join(command))
        return

    view = subprocess.run(
        ["gh", "release", "view", tag, "--repo", args.repository],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if view.returncode == 0:
        if not args.replace:
            raise SystemExit(
                f"release {tag!r} already exists; pass --replace to update its assets"
            )
        command = [
            "gh",
            "release",
            "upload",
            tag,
            *(str(path) for path in paths),
            "--repo",
            args.repository,
            "--clobber",
        ]
    else:
        command = [
            "gh",
            "release",
            "create",
            tag,
            *(str(path) for path in paths),
            "--repo",
            args.repository,
            "--title",
            f"ODDRIN NPE artifacts {tag}",
            "--notes-file",
            str(args.notes),
        ]
    print(shlex.join(command))
    subprocess.run(command, check=True, cwd=PROJECT_ROOT)


if __name__ == "__main__":
    main()
