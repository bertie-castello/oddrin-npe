#!/usr/bin/env python3
"""Validate simulation-bank layout and any retained per-chunk checksums."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from oddrin_npe.core.config import CACHE_DIR, COMPARISON_DIR  # noqa: E402


AUDIT_FIELDS = (
    "bank",
    "path",
    "status",
    "chunks",
    "rows",
    "bytes",
    "expected_manifest",
    "expected_manifest_sha256",
    "verified_record_list_sha256",
    "full_hash",
    "failures",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def expected_manifests() -> dict[str, dict]:
    """Collect non-conflicting bank manifests embedded in historical outputs."""
    manifests = {}
    for path in sorted((ROOT / "outputs" / "legacy").glob("*_bank.json")):
        try:
            payload = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        manifest = payload.get("manifest")
        if not isinstance(manifest, dict) or not manifest.get("directory"):
            continue
        bank_name = Path(manifest["directory"]).name
        existing = manifests.get(bank_name)
        if existing and existing.get("manifest_sha256") != manifest.get("manifest_sha256"):
            raise ValueError(f"conflicting historical manifests for {bank_name}")
        manifests[bank_name] = manifest
    return manifests


def _load_chunk(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except TypeError:  # mmap was added after the oldest supported PyTorch.
        return torch.load(path, map_location="cpu", weights_only=True)


def _display_path(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def audit_bank(directory: Path, expected: dict | None, *, full_hash: bool) -> dict:
    failures = []
    if not directory.is_dir():
        return {
            "bank": directory.name,
            "path": _display_path(directory),
            "status": "MISSING",
            "chunks": 0,
            "rows": 0,
            "bytes": 0,
            "expected_manifest": bool(expected),
            "expected_manifest_sha256": (expected or {}).get("manifest_sha256", ""),
            "verified_record_list_sha256": "",
            "full_hash": full_hash,
            "failures": "directory unavailable",
        }

    chunks = sorted(directory.glob("chunk_*.pt"))
    expected_names = [f"chunk_{index:04d}.pt" for index in range(len(chunks))]
    if [path.name for path in chunks] != expected_names:
        failures.append("chunk names are not a contiguous zero-based sequence")
    rows = 0
    for path in chunks:
        try:
            payload = _load_chunk(path)
        except Exception as exc:  # noqa: BLE001 - report corrupt serialization.
            failures.append(f"{path.name} cannot be loaded: {exc}")
            continue
        schemas = (
            {"theta", "total", "poly"},
            {"total2", "poly2"},  # paired simulator draws used by GBI
        )
        required = next(
            (schema for schema in schemas if isinstance(payload, dict) and schema <= set(payload)),
            None,
        )
        if required is None:
            failures.append(f"{path.name} has an unrecognized bank schema")
            continue
        lengths = {int(payload[key].shape[0]) for key in required}
        if len(lengths) != 1:
            failures.append(f"{path.name} tensors disagree on row count")
            continue
        rows += lengths.pop()
    if not chunks:
        failures.append("no chunk_*.pt files")

    expected_digest = expected.get("manifest_sha256") if expected else None
    verified_manifest_digest = None
    if expected:
        if len(chunks) != int(expected.get("n_chunks", -1)):
            failures.append("chunk count disagrees with retained bank manifest")
        if rows != int(expected.get("n_rows", -1)):
            failures.append("row count disagrees with retained bank manifest")
        expected_records = {record["name"]: record for record in expected.get("records", [])}
        if set(expected_records) != {path.name for path in chunks}:
            failures.append("chunk membership disagrees with retained bank manifest")
        for path in chunks:
            record = expected_records.get(path.name)
            if record and path.stat().st_size != int(record["bytes"]):
                failures.append(f"{path.name} size disagrees with retained manifest")
            if full_hash and record and _sha256(path) != record["sha256"]:
                failures.append(f"{path.name} SHA-256 disagrees with retained manifest")
        if full_hash and not failures:
            canonical = json.dumps(
                expected.get("records", []), sort_keys=True, separators=(",", ":")
            ).encode()
            verified_manifest_digest = hashlib.sha256(canonical).hexdigest()
            if verified_manifest_digest != expected_digest:
                failures.append("retained record list does not match its manifest SHA-256")

    return {
        "bank": directory.name,
        "path": _display_path(directory),
        "status": "PASS" if not failures else "FAIL",
        "chunks": len(chunks),
        "rows": rows,
        "bytes": sum(path.stat().st_size for path in chunks),
        "expected_manifest": bool(expected),
        "expected_manifest_sha256": expected_digest or "",
        "verified_record_list_sha256": verified_manifest_digest or "",
        "full_hash": full_hash,
        "failures": " | ".join(failures),
    }


def audit(*, full_hash: bool) -> tuple[list[dict], dict]:
    manifests = expected_manifests()
    paths = {path.name: path for path in CACHE_DIR.glob("simbank*")}
    rows = [
        audit_bank(paths[name], manifests.get(name), full_hash=full_hash)
        for name in sorted(paths)
    ]
    summary = {
        "schema_version": 1,
        "banks": len(rows),
        "passed": sum(row["status"] == "PASS" for row in rows),
        "failed": sum(row["status"] == "FAIL" for row in rows),
        "missing": sum(row["status"] == "MISSING" for row in rows),
        "chunks": sum(row["chunks"] for row in rows),
        "rows": sum(row["rows"] for row in rows),
        "bytes": sum(row["bytes"] for row in rows),
        "full_hash": full_hash,
    }
    return rows, summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-hash", action="store_true")
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="report preserved broken/offloaded bank links without failing",
    )
    args = parser.parse_args(argv)
    rows, summary = audit(full_hash=args.full_hash)
    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
    with (COMPARISON_DIR / "simulation_bank_audit.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=AUDIT_FIELDS, lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    (COMPARISON_DIR / "simulation_bank_audit.json").write_text(
        json.dumps({"summary": summary, "banks": rows}, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    if summary["failed"] or (summary["missing"] and not args.allow_missing):
        raise SystemExit("simulation-bank audit did not pass")


if __name__ == "__main__":
    main()
