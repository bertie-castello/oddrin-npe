#!/usr/bin/env python3
"""Audit every registered model against runners, metrics, and artifacts."""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.evaluate_models import _prediction_candidates  # noqa: E402
from oddrin_npe.core.config import ABCSMC_FILE, COMPARISON_DIR, OUTPUT_DIR  # noqa: E402
from oddrin_npe.core.model_registry import load_registry, model_output_dir  # noqa: E402


def _command_target(command: list[str]) -> Path | None:
    for token in command[1:]:
        rendered = str(token)
        if rendered.endswith((".py", ".sh", ".R")):
            return ROOT / rendered
    return None


def _prediction_files(model: dict) -> list[Path]:
    prediction = model.get("prediction") or {}
    files: list[Path] = []
    if prediction.get("abc_smc_reference"):
        if ABCSMC_FILE.is_file():
            files.append(ABCSMC_FILE)
        files.extend(
            model_output_dir(model["id"]).glob(
                "raw/abc_smc_mortality_predictive_*.pt"
            )
        )
    for key in ("counts_glob", "total", "polygon"):
        specification = prediction.get(key)
        if not specification:
            continue
        candidates = _prediction_candidates(model, specification)
        if key == "counts_glob":
            matches = []
            for candidate in candidates:
                matches.extend(Path(path) for path in glob.glob(str(candidate)))
            files.extend(sorted(set(matches)))
        else:
            files.extend(path for path in candidates if path.is_file())
    return sorted(set(files))


def audit() -> tuple[pd.DataFrame, dict]:
    registry = load_registry()
    metrics = pd.read_csv(COMPARISON_DIR / "all_models.csv")
    index = pd.read_csv(OUTPUT_DIR / "artifact_index.csv")
    provenance = pd.read_csv(COMPARISON_DIR / "reproduction_audit.csv")
    metric_counts = metrics["model_id"].value_counts()
    artifact_counts = index["model_id"].value_counts()
    provenance_by_id = provenance.set_index("model_id")
    rows = []

    for model in registry["models"]:
        model_id = model["id"]
        commands = model.get("commands", {})
        command_targets = [
            target
            for stage_commands in commands.values()
            for command in stage_commands
            if (target := _command_target(command)) is not None
        ]
        implementation = ROOT / model["implementation"] if model.get("implementation") else None
        reproduction = model.get("reproduction") or {}
        prediction_files = _prediction_files(model)
        declared_prediction = bool(model.get("prediction"))
        metric_rows = int(metric_counts.get(model_id, 0))
        artifact_rows = int(artifact_counts.get(model_id, 0))
        provenance_row = (
            provenance_by_id.loc[model_id]
            if model_id in provenance_by_id.index else None
        )
        provenance_ok = bool(
            provenance_row is not None
            and provenance_row["provenance_status"] == "PASS"
        )
        row_metric = metrics.loc[metrics["model_id"] == model_id]
        metric_source = (
            str(row_metric.iloc[0]["metric_source"]) if metric_rows == 1 else "missing")

        implementation_ok = implementation is None or implementation.is_file()
        command_targets_ok = all(path.is_file() for path in command_targets)
        reproduction_ok = bool(commands) or (
            reproduction.get("type") == "upstream-reference"
            and bool(reproduction.get("repository"))
            and bool(reproduction.get("commit"))
            and bool(reproduction.get("entrypoint"))
        )
        prediction_ok = not declared_prediction or bool(prediction_files)
        model_directory_ok = model_output_dir(model_id).is_dir()
        audit_pass = all((
            implementation_ok,
            command_targets_ok,
            reproduction_ok,
            prediction_ok,
            model_directory_ok,
            metric_rows == 1,
            metric_source != "not available",
            artifact_rows > 0,
            provenance_ok,
        ))
        rows.append({
            "model_id": model_id,
            "scope": model["scope"],
            "scientific_status": model["status"],
            "runner_contract": (
                "runnable" if commands
                else reproduction.get("type", "artifact-only")
            ),
            "runnable_stages": ",".join(sorted(commands)),
            "implementation": model.get("implementation", ""),
            "implementation_exists": implementation_ok,
            "command_targets_exist": command_targets_ok,
            "reproduction_contract_valid": reproduction_ok,
            "prediction_declared": declared_prediction,
            "prediction_artifacts_found": len(prediction_files),
            "prediction_artifacts_available": prediction_ok,
            "comparison_rows": metric_rows,
            "metric_source": metric_source,
            "indexed_artifacts": artifact_rows,
            "provenance_available": provenance_row is not None,
            "provenance_status": (
                provenance_row["provenance_status"]
                if provenance_row is not None else "MISSING"
            ),
            "model_directory_exists": model_directory_ok,
            "audit_status": "PASS" if audit_pass else "FAIL",
        })

    frame = pd.DataFrame(rows)
    summary = {
        "schema_version": 1,
        "models": len(frame),
        "passed": int(frame["audit_status"].eq("PASS").sum()),
        "failed": int(frame["audit_status"].eq("FAIL").sum()),
        "runnable": int(frame["runner_contract"].eq("runnable").sum()),
        "artifact_only": int(frame["runner_contract"].eq("artifact-only").sum()),
        "upstream_references": int(
            frame["runner_contract"].eq("upstream-reference").sum()),
        "declared_predictions": int(frame["prediction_declared"].sum()),
        "available_declared_predictions": int(
            (frame["prediction_declared"] & frame["prediction_artifacts_available"]).sum()),
    }
    return frame, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="exit nonzero on any failed row")
    args = parser.parse_args()
    frame, summary = audit()
    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(COMPARISON_DIR / "model_registry_audit.csv", index=False)
    (COMPARISON_DIR / "model_registry_audit.json").write_text(
        json.dumps({"summary": summary, "models": frame.to_dict("records")},
                   indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    if args.check and summary["failed"]:
        failed = ", ".join(frame.loc[frame.audit_status.eq("FAIL"), "model_id"])
        raise SystemExit(f"registry audit failed: {failed}")


if __name__ == "__main__":
    main()
