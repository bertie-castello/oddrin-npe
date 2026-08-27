#!/usr/bin/env python3
"""Inventory script roles and reject byte-identical active duplicates."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from oddrin_npe.core.config import COMPARISON_DIR  # noqa: E402
from oddrin_npe.core.model_registry import load_registry  # noqa: E402


PUBLIC_ENTRY_POINTS = {
    "scripts/run_model.py",
    "scripts/evaluate_models.py",
    "scripts/plot_models.py",
    "scripts/organize_outputs.py",
    "scripts/audit_registry.py",
    "scripts/audit_scripts.py",
    "scripts/check_project.py",
    "scripts/inventory_artifacts.py",
    "scripts/device_check.py",
    "scripts/build_bank.py",
    "scripts/benchmark_core_models.py",
    "scripts/summarize_core_model_seeds.py",
    "scripts/bootstrap_core_model_comparison.py",
    "scripts/build_provenance.py",
    "scripts/check_entrypoints.py",
    "scripts/recover_gpu_banks.py",
    "scripts/verify_banks.py",
    "scripts/verify_models.py",
    "scripts/upload_pod.sh",
    "scripts/download_pod.sh",
}
SCRIPT_SUFFIXES = {".py", ".sh", ".r"}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit() -> tuple[pd.DataFrame, dict]:
    registry = load_registry()
    implementation_models: dict[str, list[str]] = defaultdict(list)
    command_models: dict[str, list[str]] = defaultdict(list)
    for model in registry["models"]:
        if model.get("implementation"):
            implementation_models[Path(model["implementation"]).as_posix()].append(model["id"])
        for commands in model.get("commands", {}).values():
            for command in commands:
                for token in command[1:]:
                    if str(token).endswith((".py", ".sh", ".R")):
                        command_models[Path(str(token)).as_posix()].append(model["id"])

    records = []
    hashes: dict[str, list[str]] = defaultdict(list)
    paths = list((ROOT / "scripts").rglob("*")) + list((ROOT / "legacy").rglob("*"))
    for path in sorted(paths):
        if (
            not path.is_file()
            or path.name.startswith((".DS_Store", "."))
            or path.suffix.lower() not in SCRIPT_SUFFIXES
        ):
            continue
        relative = path.relative_to(ROOT).as_posix()
        digest = _sha256(path)
        hashes[digest].append(relative)
        model_ids = sorted(set(
            implementation_models.get(relative, []) + command_models.get(relative, [])))
        if relative.startswith("legacy/") and model_ids:
            role = "frozen-registered-model-implementation"
        elif relative.startswith("legacy/"):
            role = "frozen-experiment"
        elif relative in PUBLIC_ENTRY_POINTS or any(
            relative.startswith(prefix)
            for prefix in (
                "scripts/core_models/",
                "scripts/modifications/",
                "scripts/alternative_strategies/",
                "scripts/diagnostics/",
            )
        ):
            role = "public-entry-point"
        elif model_ids:
            role = "registered-model-implementation"
        elif path.name.startswith("phase") or path.name.startswith("run_phase"):
            role = "frozen-experiment"
        elif path.name.startswith("_") or relative.startswith("scripts/releases/"):
            role = "shared-script-support"
        else:
            role = "specialized-utility"
        records.append({
            "script": relative,
            "role": role,
            "registry_models": ",".join(model_ids),
            "bytes": path.stat().st_size,
            "sha256": digest,
            "exact_duplicate_count": 0,
            "exact_duplicates": "",
        })

    for record in records:
        siblings = sorted(
            name for name in hashes[record["sha256"]]
            if name != record["script"]
        )
        record["exact_duplicate_count"] = len(siblings)
        record["exact_duplicates"] = ",".join(siblings)

    frame = pd.DataFrame(records)
    active = frame["role"].isin({
        "public-entry-point", "registered-model-implementation",
        "shared-script-support", "specialized-utility",
    })
    active_duplicates = int((active & frame["exact_duplicate_count"].gt(0)).sum())
    summary = {
        "schema_version": 1,
        "scripts": len(frame),
        "public_entry_points": int(frame["role"].eq("public-entry-point").sum()),
        "registered_model_implementations": int(
            frame["role"].eq("registered-model-implementation").sum()),
        "frozen_registered_model_implementations": int(
            frame["role"].eq("frozen-registered-model-implementation").sum()),
        "frozen_experiments": int(
            frame["role"].isin({
                "frozen-experiment", "frozen-registered-model-implementation",
            }).sum()),
        "active_exact_duplicate_rows": active_duplicates,
    }
    return frame, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail on active duplicates")
    args = parser.parse_args()
    frame, summary = audit()
    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(COMPARISON_DIR / "script_inventory.csv", index=False)
    (COMPARISON_DIR / "script_inventory_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    if args.check and summary["active_exact_duplicate_rows"]:
        raise SystemExit("active byte-identical script duplicates found")


if __name__ == "__main__":
    main()
