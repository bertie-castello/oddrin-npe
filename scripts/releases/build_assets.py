#!/usr/bin/env python3
"""Build deterministic GitHub Release assets and their checksum manifest."""

from __future__ import annotations

import argparse
import fnmatch
import gzip
import hashlib
import json
import sys
import tarfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


SOURCE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SOURCE_ROOT))

from oddrin_npe.core.config import PROJECT_ROOT
from scripts.verify_banks import audit as audit_banks


@dataclass(frozen=True)
class SourceFile:
    path: Path
    archive_name: str
    size: int


@dataclass(frozen=True)
class AssetPlan:
    group: str
    name: str
    files: tuple[SourceFile, ...]

    @property
    def size(self) -> int:
        return sum(item.size for item in self.files)


def _slug(value: str) -> str:
    value = value.strip("_-. ").lower().replace("_", "-")
    return value or "gaussian"


def _selected(relative: str, include: list[str], exclude: list[str]) -> bool:
    included = any(fnmatch.fnmatch(relative, pattern) for pattern in include)
    excluded = any(fnmatch.fnmatch(relative, pattern) for pattern in exclude)
    return included and not excluded


def _files_under(directory: Path, root: Path) -> tuple[SourceFile, ...]:
    files = []
    for path in sorted(directory.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        files.append(SourceFile(path, path.relative_to(root).as_posix(), path.stat().st_size))
    return tuple(files)


def _chunked(files: list[SourceFile], limit: int) -> list[tuple[SourceFile, ...]]:
    chunks: list[list[SourceFile]] = []
    current: list[SourceFile] = []
    current_size = 0
    for item in files:
        if current and current_size + item.size > limit:
            chunks.append(current)
            current, current_size = [], 0
        current.append(item)
        current_size += item.size
    if current:
        chunks.append(current)
    return [tuple(chunk) for chunk in chunks]


def build_plan(spec: dict, root: Path) -> tuple[list[AssetPlan], list[str]]:
    plans: list[AssetPlan] = []
    missing: list[str] = []
    suffix = spec.get("archive_format", "tar.gz")

    for item in spec.get("directory_assets", []):
        matches = sorted(root.glob(item["glob"]))
        if not matches:
            missing.append(item["glob"])
        for directory in matches:
            if not directory.is_dir():
                target = f" -> {directory.readlink()}" if directory.is_symlink() else ""
                missing.append(f"{directory.relative_to(root)}{target}")
                continue
            stem = directory.name.removeprefix("simbank")
            files = _files_under(directory, root)
            if not files:
                missing.append(str(directory.relative_to(root)))
                continue
            limit = int(item.get("max_uncompressed_bytes", 1_500_000_000))
            chunks = _chunked(list(files), limit)
            for index, chunk in enumerate(chunks, start=1):
                part = f"-part{index:02d}" if len(chunks) > 1 else ""
                name = f"{item['asset_prefix']}-{_slug(stem)}{part}.{suffix}"
                plans.append(AssetPlan(item["group"], name, chunk))

    for item in spec.get("file_assets", []):
        files: list[SourceFile] = []
        include = item.get("include", ["**/*"])
        exclude = item.get("exclude", [])
        for root_name in item["roots"]:
            source_root = root / root_name
            if not source_root.is_dir():
                missing.append(root_name)
                continue
            for path in sorted(source_root.rglob("*")):
                if path.is_symlink() or not path.is_file():
                    continue
                relative_to_source = path.relative_to(source_root).as_posix()
                if _selected(relative_to_source, include, exclude):
                    files.append(
                        SourceFile(path, path.relative_to(root).as_posix(), path.stat().st_size)
                    )
        limit = int(item.get("max_uncompressed_bytes", 750_000_000))
        for index, chunk in enumerate(_chunked(files, limit), start=1):
            name = f"{item['asset_prefix']}-{index:02d}.{suffix}"
            plans.append(AssetPlan(item["group"], name, chunk))
    return plans, missing


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_archive(plan: AssetPlan, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    with temporary.open("wb") as raw:
        with gzip.GzipFile(
            filename="", mode="wb", fileobj=raw, compresslevel=1, mtime=0
        ) as compressed:
            with tarfile.open(fileobj=compressed, mode="w") as archive:
                for source in plan.files:
                    info = archive.gettarinfo(str(source.path), arcname=source.archive_name)
                    info.uid = info.gid = 0
                    info.uname = info.gname = ""
                    info.mtime = 0
                    info.mode = 0o644
                    with source.path.open("rb") as stream:
                        archive.addfile(info, stream)
    temporary.replace(destination)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=PROJECT_ROOT / "release" / "assets.json")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "release" / "dist")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="show an incomplete dry-run plan while a declared bank is offloaded",
    )
    args = parser.parse_args(argv)
    if args.allow_missing and not args.dry_run:
        parser.error("--allow-missing is only permitted with --dry-run")
    _, bank_summary = audit_banks(full_hash=False)
    if bank_summary["failed"] or (bank_summary["missing"] and not args.allow_missing):
        raise SystemExit(
            "simulation-bank verification is incomplete; run "
            "scripts/verify_banks.py for details"
        )
    spec = json.loads(args.spec.read_text())
    plans, missing = build_plan(spec, PROJECT_ROOT)

    for plan in plans:
        print(
            f"{plan.group:18} {plan.name:48} "
            f"{len(plan.files):5d} files {plan.size / (1 << 20):9.1f} MiB"
        )
    if missing:
        print("missing or unavailable sources:")
        for path in missing:
            print(f"  - {path}")
        if not args.allow_missing:
            raise SystemExit("release plan is incomplete; restore or regenerate missing sources")
    if args.dry_run:
        return

    assets = []
    for plan in plans:
        destination = args.output / plan.name
        print(f"building {destination}", flush=True)
        _write_archive(plan, destination)
        assets.append(
            {
                "group": plan.group,
                "name": plan.name,
                "bytes": destination.stat().st_size,
                "sha256": _sha256(destination),
                "source_bytes": plan.size,
                "source_files": len(plan.files),
            }
        )

    manifest = {
        "schema_version": 1,
        "release_tag": spec["release_tag"],
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "assets": assets,
    }
    manifest_path = args.output / "artifact-manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"wrote {manifest_path}")


if __name__ == "__main__":
    main()
