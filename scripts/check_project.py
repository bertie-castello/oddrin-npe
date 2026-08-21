#!/usr/bin/env python3
"""Fail-fast portability and integrity checks for a shared NPE checkout."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
REQUIRED_FILES = (
    "configs/models.json",
    "data/processed/oddrin/event_meta_mv.feather",
    "data/processed/oddrin/subnatImpacts.json",
    "data/reference/abc_smc_reference.rds",
    "outputs/comparison/all_models.csv",
    "outputs/comparison/metric_definitions.csv",
)
REQUIRED_LINKS = {
    "npe_oddrin": "shared",
    "ODDobjects_feather": "data/processed/oddrin",
    "EventObjects 1": "data/raw/event_objects",
    "cache": "artifacts/cache/local",
    "cache_cuda": "artifacts/cache/cuda",
    "outputs_cuda": "outputs/legacy_cuda",
}
ACTIVE_SUFFIXES = {".py", ".r", ".sh", ".toml", ".txt"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _active_files():
    for folder in (ROOT / "shared", ROOT / "scripts", ROOT / "configs"):
        for path in folder.rglob("*"):
            if path.is_file() and not path.is_symlink() and path.suffix.lower() in ACTIVE_SUFFIXES:
                yield path
    for name in ("pyproject.toml", "requirements.txt", "requirements-dev.txt", "Makefile"):
        path = ROOT / name
        if path.is_file():
            yield path


def _portable_path_failures() -> list[str]:
    # Assemble signatures so this validator does not flag its own source.
    signatures = (
        "/" + "Users" + "/",
        "/" + "home" + "/",
        "/" + "workspace" + "/NPE",
    )
    failures = []
    for path in _active_files():
        try:
            text = path.read_text(errors="replace")
        except OSError as exc:
            failures.append(f"cannot read {path.relative_to(ROOT)}: {exc}")
            continue
        for signature in signatures:
            if signature in text:
                failures.append(
                    f"machine-specific path {signature!r} in {path.relative_to(ROOT)}")
    return failures


def _manifest_failures(path: Path) -> list[str]:
    failures = []
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for index, row in enumerate(rows, 1):
        target = ROOT / row["path"]
        if not target.is_file():
            failures.append(f"manifest target missing: {row['path']}")
            continue
        if target.stat().st_size != int(row["bytes"]):
            failures.append(f"manifest size mismatch: {row['path']}")
            continue
        expected = row.get("sha256", "")
        if expected and _sha256(target) != expected:
            failures.append(f"manifest hash mismatch: {row['path']}")
        if index % 250 == 0:
            print(f"verified manifest {index}/{len(rows)}", flush=True)
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tests", action="store_true", help="also run unit tests")
    parser.add_argument(
        "--full-hash", action="store_true",
        help="rehash every file listed in artifacts/manifest.csv")
    args = parser.parse_args()

    failures: list[str] = []
    warnings: list[str] = []
    for relative in REQUIRED_FILES:
        if not (ROOT / relative).is_file():
            failures.append(f"required file missing: {relative}")

    for relative, target in REQUIRED_LINKS.items():
        path = ROOT / relative
        if not path.is_symlink():
            failures.append(f"compatibility link missing: {relative}")
        elif Path(os.readlink(path)) != Path(target):
            failures.append(
                f"compatibility link {relative!r} targets {os.readlink(path)!r}, expected {target!r}")

    models = []
    try:
        registry = json.loads((ROOT / "configs" / "models.json").read_text())
        models = registry.get("models", [])
        identifiers = [model.get("id") for model in models]
        if not models or len(identifiers) != len(set(identifiers)) or None in identifiers:
            failures.append("model registry is empty or has missing/duplicate ids")
    except (OSError, json.JSONDecodeError) as exc:
        failures.append(f"invalid model registry: {exc}")

    failures.extend(_portable_path_failures())

    for path in ROOT.rglob("*"):
        if path.is_symlink() and not path.exists():
            relative = path.relative_to(ROOT)
            if relative.parts[:3] == ("artifacts", "cache", "local"):
                warnings.append(f"preserved legacy broken cache link: {relative}")
            else:
                failures.append(f"broken symlink: {relative}")

    # Prove that config path overrides work in a fresh location without writes
    # leaking into the checkout.
    with tempfile.TemporaryDirectory(prefix="oddrin-portability-") as temporary:
        environment = os.environ.copy()
        environment.update({
            "ODDRIN_OUTPUT_DIR": str(Path(temporary) / "out"),
            "ODDRIN_CACHE_DIR": str(Path(temporary) / "cache"),
        })
        process = subprocess.run(
            [sys.executable, "-c", (
                "from shared.config import OUTPUT_DIR,CACHE_DIR;"
                "assert OUTPUT_DIR.name=='out';assert CACHE_DIR.name=='cache'"
            )],
            cwd=ROOT, env=environment, capture_output=True, text=True)
        if process.returncode:
            failures.append(f"environment override import failed: {process.stderr.strip()}")

    if args.full_hash:
        manifest = ROOT / "artifacts" / "manifest.csv"
        if manifest.is_file():
            failures.extend(_manifest_failures(manifest))
        else:
            failures.append("--full-hash requested but artifacts/manifest.csv is missing")

    if args.tests:
        process = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
            cwd=ROOT)
        if process.returncode:
            failures.append("unit test suite failed")

    for warning in warnings:
        print(f"WARNING: {warning}")
    if failures:
        for failure in failures:
            print(f"ERROR: {failure}")
        raise SystemExit(f"project verification failed with {len(failures)} error(s)")
    print(
        f"project verification passed: {len(REQUIRED_FILES)} required files, "
        f"{len(REQUIRED_LINKS)} compatibility links, {len(models)} registered models; "
        f"{len(warnings)} preserved-cache warning(s)")


if __name__ == "__main__":
    main()
