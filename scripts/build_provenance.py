#!/usr/bin/env python3
"""Build a checksum-backed provenance record for every registered model.

Historical outputs predate the public runner's ``run.json`` manifests.  This
utility bridges that gap without rewriting them: it links each model's stable
id and reproduction recipe to the canonical preserved artifacts in
``outputs/artifact_index.csv`` and their SHA-256 entries in
``artifacts/manifest.csv``.  New runs retain their richer per-run manifest.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from oddrin_npe.core.config import COMPARISON_DIR, MODEL_OUTPUT_DIR  # noqa: E402
from oddrin_npe.core.model_registry import load_registry  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _view_matches_source(view: Path, source: Path) -> bool:
    return (
        view.is_symlink()
        and not view.is_dir()
        and view.resolve() == source.resolve()
    )


def build() -> tuple[list[dict], dict]:
    registry_path = ROOT / "configs" / "models.json"
    index_path = ROOT / "outputs" / "artifact_index.csv"
    manifest_path = ROOT / "artifacts" / "manifest.csv"
    registry = load_registry()
    index = _rows(index_path)
    manifest = {row["path"]: row for row in _rows(manifest_path)}
    index_by_model: dict[str, list[dict[str, str]]] = {
        model["id"]: [] for model in registry["models"]
    }
    for row in index:
        index_by_model.setdefault(row["model_id"], []).append(row)

    audit_rows: list[dict] = []
    for model in registry["models"]:
        model_id = model["id"]
        failures: list[str] = []
        artifacts = []
        for row in sorted(index_by_model.get(model_id, []), key=lambda item: item["view_path"]):
            source_path = ROOT / row["source_path"]
            view_path = ROOT / row["view_path"]
            manifest_row = manifest.get(row["source_path"])
            if manifest_row is None:
                failures.append(f"artifact absent from manifest: {row['source_path']}")
                digest = None
            else:
                digest = manifest_row["sha256"] or None
                if int(row["bytes"]) != int(manifest_row["bytes"]):
                    failures.append(f"artifact size disagrees with manifest: {row['source_path']}")
            if not source_path.is_file():
                failures.append(f"canonical artifact missing: {row['source_path']}")
            if not _view_matches_source(view_path, source_path):
                failures.append(f"model view does not resolve to source: {row['view_path']}")
            artifacts.append({
                "category": row["category"],
                "view_path": row["view_path"],
                "source_path": row["source_path"],
                "bytes": int(row["bytes"]),
                "sha256": digest,
            })

        implementation = model.get("implementation")
        implementation_record = None
        if implementation:
            implementation_path = ROOT / implementation
            if not implementation_path.is_file():
                failures.append(f"implementation missing: {implementation}")
            else:
                implementation_record = {
                    "path": implementation,
                    "sha256": _sha256(implementation_path),
                }

        if model_id == "abc_smc":
            reproduction = model.get("reproduction") or {}
            reproduction_type = reproduction.get("type", "")
            if reproduction_type != "upstream-reference":
                failures.append("ABC-SMC lacks its pinned upstream reference")
        else:
            reproduction = {"type": "local-command", "commands": model.get("commands", {})}
            reproduction_type = "local-command"
            if "all" not in model.get("commands", {}):
                failures.append("local model lacks an all-stage command")

        metrics_path = MODEL_OUTPUT_DIR / model_id / "metrics" / "standardized_metrics.csv"
        scorecard_path = MODEL_OUTPUT_DIR / model_id / "plots" / "standardized" / "scorecard.png"
        for label, path in (("standardized metrics", metrics_path), ("scorecard", scorecard_path)):
            if not path.is_file():
                failures.append(f"{label} missing: {path.relative_to(ROOT)}")
        evidence = {
            "standardized_metrics": {
                "path": metrics_path.relative_to(ROOT).as_posix(),
                "sha256": _sha256(metrics_path) if metrics_path.is_file() else None,
            },
            "standardized_scorecard": {
                "path": scorecard_path.relative_to(ROOT).as_posix(),
                "sha256": _sha256(scorecard_path) if scorecard_path.is_file() else None,
            },
        }
        if not artifacts:
            failures.append("no preserved historical artifacts are indexed")

        categories = Counter(artifact["category"] for artifact in artifacts)
        record = {
            "schema_version": 1,
            "model": {
                key: model.get(key)
                for key in (
                    "id", "canonical_id", "label", "scope", "family", "status",
                    "n_parameters", "simulation_budget", "notes",
                )
                if model.get(key) is not None
            },
            "registry": {
                "path": registry_path.relative_to(ROOT).as_posix(),
                "sha256": _sha256(registry_path),
            },
            "implementation": implementation_record,
            "reproduction": reproduction,
            "preserved_artifacts": {
                "count": len(artifacts),
                "bytes": sum(artifact["bytes"] for artifact in artifacts),
                "categories": dict(sorted(categories.items())),
                "records": artifacts,
            },
            "standardized_evidence": evidence,
            "verification": {
                "status": "PASS" if not failures else "FAIL",
                "failures": failures,
                "note": (
                    "Artifact hashes are copied from artifacts/manifest.csv; run "
                    "scripts/check_project.py --full-hash to rehash file contents."
                ),
            },
        }
        destination = MODEL_OUTPUT_DIR / model_id / "metadata" / "provenance.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")

        audit_rows.append({
            "model_id": model_id,
            "scope": model["scope"],
            "family": model["family"],
            "scientific_status": model["status"],
            "reproduction_type": reproduction_type,
            "runnable_stages": ",".join(sorted(model.get("commands", {}))),
            "implementation": implementation or "",
            "implementation_sha256": (
                implementation_record["sha256"] if implementation_record else ""
            ),
            "preserved_artifacts": len(artifacts),
            "preserved_bytes": sum(artifact["bytes"] for artifact in artifacts),
            "artifact_categories": ",".join(sorted(categories)),
            "manifest_entries_complete": all(artifact["sha256"] for artifact in artifacts),
            "model_views_resolve": all(
                _view_matches_source(ROOT / artifact["view_path"], ROOT / artifact["source_path"])
                for artifact in artifacts
            ),
            "standardized_metrics_sha256": evidence["standardized_metrics"]["sha256"] or "",
            "scorecard_sha256": evidence["standardized_scorecard"]["sha256"] or "",
            "provenance_path": destination.relative_to(ROOT).as_posix(),
            "provenance_status": record["verification"]["status"],
            "failures": " | ".join(failures),
        })

    summary = {
        "schema_version": 1,
        "models": len(audit_rows),
        "passed": sum(row["provenance_status"] == "PASS" for row in audit_rows),
        "failed": sum(row["provenance_status"] == "FAIL" for row in audit_rows),
        "preserved_artifact_links": sum(row["preserved_artifacts"] for row in audit_rows),
        "unique_preserved_sources": len({row["source_path"] for row in index}),
        "registry_sha256": _sha256(registry_path),
        "artifact_manifest": manifest_path.relative_to(ROOT).as_posix(),
    }
    return audit_rows, summary


def main() -> None:
    rows, summary = build()
    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = COMPARISON_DIR / "reproduction_audit.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=tuple(rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    (COMPARISON_DIR / "reproduction_audit.json").write_text(
        json.dumps({"summary": summary, "models": rows}, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    if summary["failed"]:
        failed = ", ".join(row["model_id"] for row in rows if row["provenance_status"] == "FAIL")
        raise SystemExit(f"provenance audit failed: {failed}")


if __name__ == "__main__":
    main()
