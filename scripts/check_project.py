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
sys.path.insert(0, str(ROOT))

from oddrin_npe.core.config import (  # noqa: E402
    ABCSMC_FILE, CACHE_DIR, COMPARISON_DIR, DATA_DIR, MODEL_OUTPUT_DIR, OUTPUT_DIR,
)


PROJECT_REQUIRED_FILES = (
    "pyproject.toml",
    "requirements-lock.txt",
    "requirements-gpu-cu128.txt",
    "configs/models.json",
    "src/oddrin_npe/__init__.py",
    "src/oddrin_npe/models/core.py",
    "src/oddrin_npe/pipelines/runner.py",
    "scripts/core_models/run_univariate_gaussian.py",
    "scripts/core_models/run_multivariate_student_t.py",
    "scripts/build_provenance.py",
    "scripts/check_entrypoints.py",
    "scripts/execute_reproducibly.py",
    "scripts/recover_gpu_banks.py",
    "scripts/verify_banks.py",
    "scripts/verify_models.py",
    "release/assets.json",
)
RUNTIME_REQUIRED_FILES = (
    DATA_DIR / "event_meta_mv.feather",
    DATA_DIR / "subnatImpacts.json",
    ABCSMC_FILE,
    COMPARISON_DIR / "all_models.csv",
    COMPARISON_DIR / "metric_definitions.csv",
    COMPARISON_DIR / "model_registry_audit.csv",
    COMPARISON_DIR / "reproduction_audit.csv",
    COMPARISON_DIR / "reproduction_audit.json",
    COMPARISON_DIR / "execution_smoke_audit.csv",
    COMPARISON_DIR / "execution_smoke_audit.json",
    COMPARISON_DIR / "simulation_bank_audit.csv",
    COMPARISON_DIR / "simulation_bank_audit.json",
)
REQUIRED_LINKS = {
    "npe_oddrin": "src/oddrin_npe/_legacy",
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
    for folder in (ROOT / "src", ROOT / "scripts", ROOT / "legacy", ROOT / "configs"):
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
    parser.add_argument(
        "--portable", action="store_true",
        help="validate a clean checkout using environment-provided runtime paths")
    parser.add_argument(
        "--source-only",
        action="store_true",
        help="validate the installable source tree without downloaded Release assets",
    )
    args = parser.parse_args()

    failures: list[str] = []
    warnings: list[str] = []
    for relative in PROJECT_REQUIRED_FILES:
        if not (ROOT / relative).is_file():
            failures.append(f"required file missing: {relative}")
    runtime_required = () if args.source_only else RUNTIME_REQUIRED_FILES
    for path in runtime_required:
        if not path.is_file():
            failures.append(f"required runtime file missing: {path}")

    required_links = (
        {"npe_oddrin": "src/oddrin_npe/_legacy"}
        if args.portable or args.source_only
        else REQUIRED_LINKS
    )
    for relative, target in required_links.items():
        path = ROOT / relative
        if not path.is_symlink():
            failures.append(f"compatibility link missing: {relative}")
        elif Path(os.readlink(path)) != Path(target):
            failures.append(
                f"compatibility link {relative!r} targets {os.readlink(path)!r}, "
                f"expected {target!r}")

    models = []
    try:
        registry = json.loads((ROOT / "configs" / "models.json").read_text())
        models = registry.get("models", [])
        identifiers = [model.get("id") for model in models]
        if not models or len(identifiers) != len(set(identifiers)) or None in identifiers:
            failures.append("model registry is empty or has missing/duplicate ids")
    except (OSError, json.JSONDecodeError) as exc:
        failures.append(f"invalid model registry: {exc}")

    if models and not args.source_only:
        expected = {model["id"] for model in models}
        metric_models = {
            path.parent.parent.name
            for path in MODEL_OUTPUT_DIR.glob("*/metrics/standardized_metrics.csv")
        }
        scorecard_models = {
            path.parents[2].name
            for path in MODEL_OUTPUT_DIR.glob("*/plots/standardized/scorecard.png")
        }
        if metric_models != expected:
            failures.append(
                "per-model standardized metric coverage mismatch: "
                f"missing={sorted(expected - metric_models)}, "
                f"extra={sorted(metric_models - expected)}")
        if scorecard_models != expected:
            failures.append(
                "per-model scorecard coverage mismatch: "
                f"missing={sorted(expected - scorecard_models)}, "
                f"extra={sorted(scorecard_models - expected)}")
        provenance_paths = {
            path.parent.parent.name
            for path in MODEL_OUTPUT_DIR.glob("*/metadata/provenance.json")
        }
        if provenance_paths != expected:
            failures.append(
                "per-model provenance coverage mismatch: "
                f"missing={sorted(expected - provenance_paths)}, "
                f"extra={sorted(provenance_paths - expected)}")
        for provenance_path in MODEL_OUTPUT_DIR.glob("*/metadata/provenance.json"):
            try:
                provenance_record = json.loads(provenance_path.read_text())
            except (OSError, json.JSONDecodeError) as exc:
                failures.append(f"invalid provenance file {provenance_path}: {exc}")
                continue
            model_id = provenance_path.parent.parent.name
            if provenance_record.get("verification", {}).get("status") != "PASS":
                failures.append(f"model provenance is not PASS: {model_id}")
            for evidence in provenance_record.get("standardized_evidence", {}).values():
                evidence_path = ROOT / evidence["path"]
                if not evidence_path.is_file():
                    failures.append(f"provenance evidence missing: {evidence['path']}")
                elif _sha256(evidence_path) != evidence.get("sha256"):
                    failures.append(f"provenance evidence hash mismatch: {evidence['path']}")
        reproduction_audit = COMPARISON_DIR / "reproduction_audit.csv"
        if reproduction_audit.is_file():
            with reproduction_audit.open(newline="") as stream:
                provenance_rows = list(csv.DictReader(stream))
            provenance_models = {row["model_id"] for row in provenance_rows}
            failed_provenance = [
                row["model_id"] for row in provenance_rows
                if row.get("provenance_status") != "PASS"
            ]
            if provenance_models != expected or len(provenance_rows) != len(expected):
                failures.append("reproduction audit does not cover every model exactly once")
            if failed_provenance:
                failures.append(
                    f"failed model provenance rows: {', '.join(sorted(failed_provenance))}")

        execution_audit = COMPARISON_DIR / "execution_smoke_audit.csv"
        if execution_audit.is_file():
            with execution_audit.open(newline="") as stream:
                execution_rows = list(csv.DictReader(stream))
            execution_models = {row["model_id"] for row in execution_rows}
            failed_execution = [
                row["model_id"] for row in execution_rows
                if row.get("verification_status") != "PASS"
            ]
            replayed_core = sum(row.get("core_seed_replay") == "PASS" for row in execution_rows)
            if execution_models != expected or len(execution_rows) != len(expected):
                failures.append("execution smoke audit does not cover every model exactly once")
            if failed_execution:
                failures.append(
                    f"failed model execution rows: {', '.join(sorted(failed_execution))}")
            if replayed_core != 4:
                failures.append(
                    f"execution smoke audit replays {replayed_core} core models; expected 4")

        artifact_index = OUTPUT_DIR / "artifact_index.csv"
        if artifact_index.is_file():
            with artifact_index.open(newline="") as stream:
                index_rows = list(csv.DictReader(stream))
            view_keys = [(row["model_id"], row["view_path"]) for row in index_rows]
            if len(view_keys) != len(set(view_keys)):
                failures.append("artifact index contains duplicate model/view mappings")

        bank_audit = COMPARISON_DIR / "simulation_bank_audit.csv"
        if bank_audit.is_file():
            with bank_audit.open(newline="") as stream:
                bank_rows = list(csv.DictReader(stream))
            failed_banks = [row["bank"] for row in bank_rows if row["status"] == "FAIL"]
            reported_missing = {row["bank"] for row in bank_rows if row["status"] == "MISSING"}
            actual_missing = {
                path.name for path in CACHE_DIR.glob("simbank*")
                if path.is_symlink() and not path.exists()
            }
            if failed_banks:
                failures.append(f"failed simulation banks: {', '.join(sorted(failed_banks))}")
            if reported_missing != actual_missing:
                failures.append(
                    "simulation-bank audit missing set disagrees with the current cache: "
                    f"reported={sorted(reported_missing)}, actual={sorted(actual_missing)}")

    failures.extend(_portable_path_failures())

    for path in ROOT.rglob("*"):
        if path.is_symlink() and not path.exists():
            relative = path.relative_to(ROOT)
            if args.source_only:
                continue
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
                "from oddrin_npe.core.config import OUTPUT_DIR,CACHE_DIR;"
                "assert OUTPUT_DIR.name=='out';assert CACHE_DIR.name=='cache'"
            )],
            cwd=ROOT, env=environment, capture_output=True, text=True)
        if process.returncode:
            failures.append(f"environment override import failed: {process.stderr.strip()}")

    if args.full_hash and (args.portable or args.source_only):
        failures.append("--full-hash requires the complete local artifact tree")
    elif args.full_hash:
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
        f"project verification passed: "
        f"{len(PROJECT_REQUIRED_FILES) + len(runtime_required)} required files, "
        f"{len(required_links)} compatibility links, {len(models)} registered models; "
        f"{len(warnings)} preserved-cache warning(s)")


if __name__ == "__main__":
    main()
