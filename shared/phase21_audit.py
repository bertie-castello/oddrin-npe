"""Read-only completion audit for the frozen Phase21 v3 protocol.

The inventory and forecast paths never import or load the outcome cache.  The
explicit score-recomputation entry point is guarded by ``allow_outcomes=True``
and first proves that every forecast in the 18-cell grid predates every score.
No function in this module writes an artifact.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Mapping

import numpy as np

from .phase21_crosssplit import (
    AGGREGATE_SCHEMA, MODEL_SEEDS, N_FOLDS, N_REPEATS, PLAN_SCHEMA,
    SCORE_SCHEMA, aggregate_score_reports, apply_fold_flags,
    bank_standardization, compare_scores, event_score_rows,
    extract_heldout_observations, file_sha256, fold_axes, json_sha256,
    load_forecast, monte_carlo_diagnostics, paired_bootstrap,
    validate_design_against_plan, validate_forecast_pair, validate_plan,
)


AUDIT_SCHEMA = "phase21-completion-audit-v1"
FROZEN_PLAN_SHA256 = (
    "2ff008846a203066103b6a127f955d000446e61f07ef703f8317847e04db4b2b"
)
PREFIX = "phase21v3"
ROLES = ("reference", "candidate")


class AuditError(RuntimeError):
    """A fail-closed Phase21 audit failure."""


def grid_cells() -> tuple[tuple[int, int, int], ...]:
    return tuple(product(range(N_REPEATS), range(N_FOLDS), MODEL_SEEDS))


def cell_prefix(cell: tuple[int, int, int]) -> str:
    repeat, fold, seed = cell
    return f"{PREFIX}_r{repeat}_f{fold}_s{seed}"


def cell_paths(output_dir: Path, cache_dir: Path,
               cell: tuple[int, int, int]) -> dict[str, Path]:
    prefix = cell_prefix(cell)
    paths = {"gate": output_dir / f"{prefix}_pre_outcome_gate.json",
             "score": output_dir / f"{prefix}_score.json"}
    for role in ROLES:
        paths[f"{role}_checkpoint"] = cache_dir / f"{prefix}_{role}.pt"
        paths[f"{role}_counts"] = output_dir / f"{prefix}_{role}_predictive_counts.pt"
        paths[f"{role}_posterior"] = output_dir / f"{prefix}_{role}_posterior.pt"
        paths[f"{role}_meta"] = output_dir / f"{prefix}_{role}_meta.json"
    return paths


FORECAST_KEYS = ("gate", *(
    f"{role}_{suffix}" for role in ROLES
    for suffix in ("checkpoint", "counts", "posterior", "meta")))


@dataclass(frozen=True)
class Inventory:
    cells: dict[tuple[int, int, int], dict]
    unexpected: tuple[str, ...]
    forecast_files: tuple[Path, ...]
    score_files: tuple[Path, ...]
    aggregate_path: Path

    @property
    def complete_forecasts(self) -> tuple[tuple[int, int, int], ...]:
        return tuple(cell for cell, row in self.cells.items()
                     if row["forecast_complete"])

    @property
    def complete_scores(self) -> tuple[tuple[int, int, int], ...]:
        return tuple(cell for cell, row in self.cells.items() if row["score_exists"])


def scan_inventory(output_dir: Path | str, cache_dir: Path | str,
                   aggregate_path: Path | str) -> Inventory:
    output_dir, cache_dir = Path(output_dir), Path(cache_dir)
    aggregate_path = Path(aggregate_path)
    expected_output, expected_cache = set(), set()
    cells = {}
    forecast_files, score_files = [], []
    for cell in grid_cells():
        paths = cell_paths(output_dir, cache_dir, cell)
        expected_output.update(path.resolve() for key, path in paths.items()
                               if key != "score" and path.parent == output_dir)
        expected_cache.update(path.resolve() for key, path in paths.items()
                              if key != "score" and path.parent == cache_dir)
        expected_output.add(paths["score"].resolve())
        present = {key: path.is_file() for key, path in paths.items()}
        forecast_complete = all(present[key] for key in FORECAST_KEYS)
        score_exists = present["score"]
        if score_exists:
            score_files.append(paths["score"])
        forecast_files.extend(paths[key] for key in FORECAST_KEYS if present[key])
        if score_exists:
            status = "scored" if forecast_complete else "early_score"
        elif forecast_complete:
            status = "forecast_complete"
        elif not any(present.values()):
            status = "no_artifact"
        elif present["gate"] and sum(present[key] for key in FORECAST_KEYS) == 1:
            status = "gate_only"
        else:
            status = "partial_forecast"
        cells[cell] = {
            "status": status, "forecast_complete": forecast_complete,
            "score_exists": score_exists,
            "present_forecast_files": int(sum(present[key] for key in FORECAST_KEYS)),
            "missing_forecast_keys": [key for key in FORECAST_KEYS if not present[key]],
        }

    unexpected = []
    if output_dir.is_dir():
        for path in output_dir.glob(f"{PREFIX}_*"):
            if path.is_file() and path.resolve() not in expected_output:
                unexpected.append(str(path.resolve()))
    if cache_dir.is_dir():
        for path in cache_dir.glob(f"{PREFIX}_*"):
            if path.is_file() and path.resolve() not in expected_cache:
                unexpected.append(str(path.resolve()))
    return Inventory(cells=cells, unexpected=tuple(sorted(unexpected)),
                     forecast_files=tuple(forecast_files),
                     score_files=tuple(score_files), aggregate_path=aggregate_path)


def validate_inventory(inventory: Inventory, stage: str) -> dict:
    """Validate progress, forecast unlock, score, or aggregate inventory."""

    if stage not in ("progress", "forecast", "scores", "aggregate"):
        raise ValueError(stage)
    if inventory.unexpected:
        raise AuditError(f"unexpected Phase21 artifacts: {inventory.unexpected}")
    n_forecast = len(inventory.complete_forecasts)
    n_scores = len(inventory.complete_scores)
    expected = len(grid_cells())
    if n_scores and n_forecast != expected:
        raise AuditError("a score exists before all 18 forecasts are complete")
    if inventory.aggregate_path.exists() and n_scores != expected:
        raise AuditError("aggregate exists before all 18 scores")
    if stage == "forecast" and n_scores:
        raise AuditError("forecast-unlock audit requires zero score artifacts")
    if stage in ("forecast", "scores", "aggregate") and n_forecast != expected:
        raise AuditError(f"only {n_forecast}/18 forecasts are complete")
    if stage in ("scores", "aggregate") and n_scores != expected:
        raise AuditError(f"only {n_scores}/18 score reports exist")
    if stage == "forecast" and inventory.aggregate_path.exists():
        raise AuditError("aggregate exists during forecast-only phase")
    if n_scores:
        latest_forecast = max(path.stat().st_mtime_ns
                              for path in inventory.forecast_files)
        earliest_score = min(path.stat().st_mtime_ns for path in inventory.score_files)
        if latest_forecast >= earliest_score:
            raise AuditError("global forecast-before-score mtime firewall failed")
    if inventory.aggregate_path.exists() and n_scores:
        if max(path.stat().st_mtime_ns for path in inventory.score_files) >= \
                inventory.aggregate_path.stat().st_mtime_ns:
            raise AuditError("aggregate does not postdate every score report")
    return {
        "expected_cells": expected, "complete_forecasts": n_forecast,
        "complete_scores": n_scores,
        "aggregate_exists": inventory.aggregate_path.is_file(),
        "status_counts": {
            status: sum(row["status"] == status for row in inventory.cells.values())
            for status in sorted({row["status"] for row in inventory.cells.values()})
        },
    }


def load_frozen_plan(plan_path: Path | str, root: Path | str) -> tuple[dict, str]:
    plan_path, root = Path(plan_path).resolve(), Path(root).resolve()
    plan_hash = file_sha256(plan_path)
    if plan_hash != FROZEN_PLAN_SHA256:
        raise AuditError(f"wrong frozen Phase21 plan SHA256: {plan_hash}")
    plan = json.loads(plan_path.read_text())
    if plan.get("schema") != PLAN_SCHEMA:
        raise AuditError("wrong frozen Phase21 plan schema")
    validate_plan(plan)
    source = plan.get("source_sha256", {})
    current = {}
    for relative in source:
        path = root / relative
        if not path.is_file():
            raise AuditError(f"frozen source is missing: {relative}")
        current[relative] = file_sha256(path)
    if current != source:
        changed = [key for key in source if source[key] != current.get(key)]
        raise AuditError(f"frozen Phase21 source drift: {changed}")
    redacted = plan.get("redacted_design_artifact", {})
    redacted_path = Path(str(redacted.get("path", "")))
    if not redacted_path.is_absolute():
        redacted_path = plan_path.parent / redacted_path
    if not redacted_path.is_file() \
            or file_sha256(redacted_path) != redacted.get("sha256"):
        raise AuditError("redacted design artifact is missing or changed")
    return plan, plan_hash


def _resolve_recorded(path_value: str, metadata_path: Path) -> Path:
    path = Path(path_value).expanduser()
    if path.is_file():
        return path.resolve()
    path = (metadata_path.parent / path).resolve()
    if path.is_file():
        return path
    raise AuditError(f"recorded artifact does not resolve: {path_value}")


def _validate_role_metadata(metadata: Mapping, role: str, plan: Mapping,
                            plan_path: Path, plan_hash: str,
                            expected: Mapping[str, Path]) -> None:
    if metadata.get("source_sha256") != plan["source_sha256"]:
        raise AuditError(f"{role} forecast source bundle differs from plan")
    if metadata.get("simulation_device") != "cuda" \
            or metadata.get("training_device") != "cuda":
        raise AuditError(f"{role} forecast was not trained/simulated on CUDA")
    if metadata.get("plan", {}).get("sha256") != plan_hash:
        raise AuditError(f"{role} forecast plan hash mismatch")
    recorded_plan = Path(str(metadata["plan"].get("path", ""))).expanduser()
    if recorded_plan.resolve() != plan_path.resolve():
        raise AuditError(f"{role} forecast points to a different plan path")
    training = metadata.get("training", {})
    required = (
        training.get("learning_gate_passed") is True
        and training.get("context_dependence_gate", {}).get("passed") is True
        and training.get("fresh_recovery_sbc_gate", {}).get("passed") is True
        and training.get("all_simulation_only_gates_passed") is True)
    if not required:
        raise AuditError(f"{role} simulation-only gates are not all passing")
    records = {
        "gate": metadata.get("pre_outcome_gate", {}).get("path"),
        "checkpoint": metadata.get("checkpoint", {}).get("path"),
        "counts": metadata.get("artifacts", {}).get(
            "predictive_counts", {}).get("path"),
        "posterior": metadata.get("artifacts", {}).get("posterior", {}).get("path"),
    }
    for key, value in records.items():
        expected_key = "gate" if key == "gate" else f"{role}_{key}"
        if _resolve_recorded(str(value or ""), expected[f"{role}_meta"]) \
                != expected[expected_key].resolve():
            raise AuditError(f"{role} metadata redirects its {key} artifact")


def _mtime_cell_order(paths: Mapping[str, Path]) -> None:
    gate = paths["gate"].stat().st_mtime_ns
    checkpoints = [paths[f"{role}_checkpoint"].stat().st_mtime_ns for role in ROLES]
    raw = [paths[f"{role}_{kind}"].stat().st_mtime_ns
           for role in ROLES for kind in ("counts", "posterior")]
    metadata = [paths[f"{role}_meta"].stat().st_mtime_ns for role in ROLES]
    if gate > min(checkpoints) or max(checkpoints) > min(raw) \
            or max(raw) > min(metadata):
        raise AuditError("per-cell gate/checkpoint/raw/metadata mtime order failed")


def audit_forecasts(*, plan_path: Path | str, root: Path | str,
                    output_dir: Path | str, cache_dir: Path | str,
                    aggregate_path: Path | str, stage: str) -> dict:
    """Audit progress or all forecast artifacts without importing outcomes."""

    plan, plan_hash = load_frozen_plan(plan_path, root)
    plan_path = Path(plan_path).resolve()
    output_dir, cache_dir = Path(output_dir), Path(cache_dir)
    inventory = scan_inventory(output_dir, cache_dir, aggregate_path)
    summary = validate_inventory(inventory, stage)
    checked = []
    for cell in inventory.complete_forecasts:
        repeat, fold, seed = cell
        paths = cell_paths(output_dir, cache_dir, cell)
        artifacts = {}
        for role in ROLES:
            meta_path = paths[f"{role}_meta"]
            artifact = load_forecast(
                meta_path, plan=plan, plan_sha256=plan_hash, role=role,
                repeat=repeat, fold=fold, model_seed=seed)
            _validate_role_metadata(artifact.metadata, role, plan, plan_path,
                                    plan_hash, paths)
            artifacts[role] = artifact
        validate_forecast_pair(artifacts["candidate"], artifacts["reference"])
        candidate_gate = artifacts["candidate"].metadata["pre_outcome_gate"]
        reference_gate = artifacts["reference"].metadata["pre_outcome_gate"]
        if candidate_gate != reference_gate:
            raise AuditError("candidate/reference gate provenance differs")
        gate = json.loads(paths["gate"].read_text())
        if gate.get("source_sha256") != plan["source_sha256"] \
                or gate.get("all_roles_passed") is not True:
            raise AuditError("pre-outcome gate source/pass provenance is invalid")
        _mtime_cell_order(paths)
        checked.append({"repeat": repeat, "fold": fold, "model_seed": seed,
                        "gate_sha256": file_sha256(paths["gate"]),
                        "reference_metadata_sha256": file_sha256(
                            paths["reference_meta"]),
                        "candidate_metadata_sha256": file_sha256(
                            paths["candidate_meta"])})
    return {"schema": AUDIT_SCHEMA, "mode": stage,
            "plan_sha256": plan_hash, "inventory": summary,
            "validated_forecast_cells": checked,
            "outcome_cache_imported_or_loaded": False, "passed": (
                stage == "progress" or len(checked) == len(grid_cells()))}


def _require_json_equal(actual, expected, label: str) -> None:
    if json_sha256(actual) != json_sha256(expected):
        raise AuditError(f"exact recomputation mismatch: {label}")


def audit_scores_exact(*, allow_outcomes: bool, plan_path: Path | str,
                       root: Path | str, output_dir: Path | str,
                       cache_dir: Path | str, aggregate_path: Path | str,
                       student_bank: Path | str) -> dict:
    """Recompute every score from raw forecasts; explicitly outcome-reading."""

    if allow_outcomes is not True:
        raise AuditError("score audit requires explicit allow_outcomes=True")
    forecast_audit = audit_forecasts(
        plan_path=plan_path, root=root, output_dir=output_dir,
        cache_dir=cache_dir, aggregate_path=aggregate_path, stage="scores")

    # Outcome-bearing imports are intentionally below the explicit guard and
    # the global 18-forecast mtime/hash validation above.
    from npe_oddrin.data import load_events_cached
    from npe_oddrin.simbank import load as load_bank
    from scripts.phase21_crosssplit import _load_redacted, _validate_bank

    plan, plan_hash = load_frozen_plan(plan_path, root)
    design = _load_redacted(plan, Path(plan_path))
    bank = load_bank(61_440, bank_dir=student_bank)
    bank_provenance = _validate_bank(Path(student_bank), bank)
    outcomes = load_events_cached()
    validate_design_against_plan(outcomes, plan)
    reports = []
    for repeat in range(N_REPEATS):
        for fold in range(N_FOLDS):
            apply_fold_flags(design, plan, repeat, fold)
            axes = fold_axes(design, plan, repeat, fold)
            standardization = bank_standardization(bank["total"], bank["poly"], axes)
            observations = extract_heldout_observations(outcomes, plan, repeat, fold)
            for seed in MODEL_SEEDS:
                cell = (repeat, fold, seed)
                paths = cell_paths(Path(output_dir), Path(cache_dir), cell)
                reference = load_forecast(
                    paths["reference_meta"], plan=plan, plan_sha256=plan_hash,
                    role="reference", repeat=repeat, fold=fold, model_seed=seed)
                candidate = load_forecast(
                    paths["candidate_meta"], plan=plan, plan_sha256=plan_hash,
                    role="candidate", repeat=repeat, fold=fold, model_seed=seed)
                validate_forecast_pair(candidate, reference)
                comparison = compare_scores(candidate, reference, observations,
                                            standardization)
                expected_rows = event_score_rows(
                    comparison, observations, plan["design"]["records"])
                bootstrap_seed = 26_214_001 + repeat * 10_000 + fold * 1_000 + seed
                expected_bootstrap = paired_bootstrap(comparison, seed=bootstrap_seed)
                expected_mc = monte_carlo_diagnostics(
                    candidate, reference, observations, standardization, comparison)
                report = json.loads(paths["score"].read_text())
                header = {
                    "schema": SCORE_SCHEMA, "repeat": repeat, "fold": fold,
                    "model_seed": seed,
                    "plan": {"path": str(Path(plan_path).resolve()),
                             "sha256": plan_hash},
                    "assignment_sha256": plan["repeats"][repeat]["diagnostics"][
                        "assignment_sha256"],
                    "forecasts_validated_before_fold_labels_loaded": True,
                    "bank_standardization_completed_before_fold_labels_loaded": True,
                    "fit_only_conditioning": True,
                    "raw_integer_joint_counts_used": True,
                    "structurally_empty_polygons_excluded": True,
                    "tail_score": "proper twCRPS at 100 on log(y+10), every held-out unit",
                    "score_definition": (
                        "C=.5 total CRPS + .5 event-equal polygon CRPS; S=C+T+.25Z"),
                    "candidate": {
                        "metadata_path": str(candidate.metadata_path),
                        "metadata_sha256": candidate.metadata_sha256,
                        "counts_path": str(candidate.count_path),
                        "counts_sha256": candidate.count_sha256},
                    "reference": {
                        "metadata_path": str(reference.metadata_path),
                        "metadata_sha256": reference.metadata_sha256,
                        "counts_path": str(reference.count_path),
                        "counts_sha256": reference.count_sha256},
                    "bank": bank_provenance,
                    "standardization": standardization.provenance,
                    "zero_metrics_used_for_selection": False,
                    "source_sha256": plan["source_sha256"],
                }
                for key, value in header.items():
                    _require_json_equal(report.get(key), value,
                                        f"{cell} report header {key}")
                _require_json_equal(report.get("event_score_rows"), expected_rows,
                                    f"{cell} event score rows")
                _require_json_equal(report.get("paired_event_bootstrap"),
                                    expected_bootstrap, f"{cell} bootstrap")
                _require_json_equal(report.get("monte_carlo"), expected_mc,
                                    f"{cell} Monte Carlo diagnostics")
                reports.append({"repeat": repeat, "fold": fold,
                                "model_seed": seed,
                                "score_sha256": file_sha256(paths["score"]),
                                "n_events": len(expected_rows)})
    return {"schema": AUDIT_SCHEMA, "mode": "scores-exact",
            "plan_sha256": plan_hash,
            "forecast_audit_sha256": json_sha256(forecast_audit),
            "validated_score_cells": reports,
            "outcome_cache_imported_and_loaded": True, "passed": True}


def audit_aggregate(*, plan_path: Path | str, root: Path | str,
                    output_dir: Path | str, cache_dir: Path | str,
                    aggregate_path: Path | str) -> dict:
    """Exactly recompute the aggregate from 18 immutable score reports."""

    forecast_audit = audit_forecasts(
        plan_path=plan_path, root=root, output_dir=output_dir,
        cache_dir=cache_dir, aggregate_path=aggregate_path, stage="aggregate")
    plan, plan_hash = load_frozen_plan(plan_path, root)
    reports, inputs = [], []
    for cell in grid_cells():
        path = cell_paths(Path(output_dir), Path(cache_dir), cell)["score"]
        report = json.loads(path.read_text())
        if report.get("schema") != SCORE_SCHEMA \
                or report.get("plan", {}).get("sha256") != plan_hash \
                or report.get("source_sha256") != plan["source_sha256"]:
            raise AuditError(f"score provenance mismatch: {cell}")
        reports.append(report)
        inputs.append({"path": str(path.resolve()), "sha256": file_sha256(path)})
    expected = aggregate_score_reports(reports, plan)
    aggregate_path = Path(aggregate_path)
    aggregate = json.loads(aggregate_path.read_text())
    for key, value in expected.items():
        _require_json_equal(aggregate.get(key), value, f"aggregate {key}")
    appended = {
        "plan": {"path": str(Path(plan_path).resolve()), "sha256": plan_hash},
        "input_score_reports": inputs,
        "source_sha256": plan["source_sha256"],
        "outcomes_loaded_by_aggregate_process": False,
    }
    for key, value in appended.items():
        _require_json_equal(aggregate.get(key), value, f"aggregate {key}")
    if aggregate.get("schema") != AGGREGATE_SCHEMA:
        raise AuditError("aggregate schema mismatch")
    return {"schema": AUDIT_SCHEMA, "mode": "aggregate-exact",
            "plan_sha256": plan_hash,
            "forecast_audit_sha256": json_sha256(forecast_audit),
            "aggregate_sha256": file_sha256(aggregate_path),
            "input_score_reports": len(inputs),
            "decision": aggregate.get("decision"), "passed": True}
