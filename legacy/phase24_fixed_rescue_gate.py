#!/usr/bin/env python3
"""Phase24 stage 3: global-lock, train-only proper-score fixed-p0 gate.

Every Phase24 and frozen Phase16 reference forecast is hash-validated before a
global lock is atomically written.  Only after that lock exists are the 113
training labels loaded and scored.  Selection uses one paired event bootstrap
and a simultaneous max-T upper bound across candidates, references, and the
total/polygon blocks.  Test numeric outcomes are never referenced or unlocked.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from npe_oddrin.calpit import (
    IDENTITY_BETA_MAP, atomic_json, event_equal_compound_score,
)
from npe_oddrin.config import OUTPUT_DIR
from npe_oddrin.data import load_events_cached
from npe_oddrin.eventmask import file_sha256
from npe_oddrin.fixedrescue24 import (
    P0_GRID, P0_GRID_ARRAY, fixed_grid_max_t_gate,
)


FROZEN_FORECAST_SEED = 24_160
FROZEN_DRAWS = 2_000
FROZEN_BOOTSTRAP_SEED = 240_815
FROZEN_BOOTSTRAP_REPLICATES = 10_000


def _source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parent.parent
    paths = {
        "trainer": Path(__file__).with_name("phase24_fixed_rescue_train.py"),
        "forecast": Path(__file__).with_name(
            "phase24_fixed_rescue_forecast.py"),
        "gate": Path(__file__).resolve(),
        "fixedrescue24": root / "npe_oddrin/fixedrescue24.py",
        "rescue18": root / "npe_oddrin/rescue18.py",
        "eventmask": root / "npe_oddrin/eventmask.py",
        "calpit": root / "npe_oddrin/calpit.py",
        "flows": root / "npe_oddrin/flows.py",
        "robust_sim": root / "npe_oddrin/robust_sim.py",
        "simulator": root / "npe_oddrin/simulator.py",
        "simbank": root / "npe_oddrin/simbank.py",
        "summaries": root / "npe_oddrin/summaries.py",
        "data": root / "npe_oddrin/data.py",
        "config": root / "npe_oddrin/config.py",
    }
    return {f"{name}_sha256": file_sha256(path)
            for name, path in paths.items()}


def _bundle_sha256(value: dict[str, str]) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def _phase24_manifest(name: str) -> tuple[Path, dict]:
    directory = OUTPUT_DIR / "phase24_fixed_rescue_loo" / (
        f"{name}_forecastseed{FROZEN_FORECAST_SEED}_draws{FROZEN_DRAWS}")
    path = directory / "manifest.json"
    if not path.is_file():
        raise RuntimeError(f"missing Phase24 forecast manifest: {path}")
    value = json.loads(path.read_text())
    current = _source_hashes()
    if not value.get("complete") or value.get("n_events") != 113 \
            or not value.get("gate_authorized") \
            or value.get("test_outcome_access_authorized") \
            or value.get("p0_grid") != list(P0_GRID) \
            or value.get("draws") != FROZEN_DRAWS \
            or value.get("source_hashes") != current \
            or value.get("source_bundle_sha256") != _bundle_sha256(current) \
            or value.get("outcome_firewall", {}).get(
                "heldout_numeric_labels_released_or_scored_in_this_process") \
            or value.get("outcome_firewall", {}).get(
                "test_numeric_outcome_fields_referenced"):
        raise RuntimeError("Phase24 forecast manifest failed provenance gates")
    checkpoint = Path(value["checkpoint"]["path"])
    stage1 = Path(value["stage1_report"]["path"])
    redacted = Path(value["redacted_design_artifact"]["path"])
    for item, record in (
            (checkpoint, value["checkpoint"]),
            (stage1, value["stage1_report"]),
            (redacted, value["redacted_design_artifact"])):
        if not item.is_file() or file_sha256(item) != record.get("sha256"):
            raise RuntimeError(f"Phase24 locked dependency changed: {item}")
    return path, value


def _validate_phase24_forecasts(manifest: dict) -> list[dict]:
    rows = sorted(manifest["rows"], key=lambda row: row[
        "heldout_train_local"])
    if [row["heldout_train_local"] for row in rows] != list(range(113)) \
            or len({row["event_id"] for row in rows}) != 113:
        raise RuntimeError("Phase24 manifest does not cover 113 events exactly")
    output = []
    for row in rows:
        path = Path(row["forecast_path"])
        if not path.is_file() or file_sha256(path) != row["forecast_sha256"] \
                or not row.get("all_candidates_persisted"):
            raise RuntimeError("Phase24 forecast hash/completeness failure")
        with np.load(path, allow_pickle=False) as value:
            required = {
                "heldout_train_local", "event_id", "fold", "p0_grid",
                "candidate_complete", "requested_draws", "checkpoint_sha256",
                "stage1_report_sha256", "stage2_source_bundle_sha256",
                "forecast_complete", "total_predictive_count",
                "polygon_predictive_count", "heldout_numeric_label_referenced",
                "test_outcome_fields_referenced",
            }
            if not required.issubset(value.files):
                raise RuntimeError("Phase24 forecast provenance fields are absent")
            total = value["total_predictive_count"]
            polygon = value["polygon_predictive_count"]
            complete = value["candidate_complete"]
            if int(value["heldout_train_local"]) != row[
                    "heldout_train_local"] \
                    or int(value["event_id"]) != row["event_id"] \
                    or int(value["fold"]) != row["fold"] \
                    or int(value["requested_draws"]) != FROZEN_DRAWS \
                    or str(value["checkpoint_sha256"].item()) != manifest[
                        "checkpoint"]["sha256"] \
                    or str(value["stage1_report_sha256"].item()) != manifest[
                        "stage1_report"]["sha256"] \
                    or str(value["stage2_source_bundle_sha256"].item()) \
                    != manifest["source_bundle_sha256"] \
                    or not np.array_equal(value["p0_grid"], P0_GRID_ARRAY) \
                    or complete.shape != (len(P0_GRID),) \
                    or not np.issubdtype(complete.dtype, np.bool_) \
                    or not bool(complete.all()) \
                    or not bool(value["forecast_complete"].item()) \
                    or bool(value["heldout_numeric_label_referenced"].item()) \
                    or bool(value["test_outcome_fields_referenced"].item()) \
                    or total.shape != (len(P0_GRID), FROZEN_DRAWS) \
                    or polygon.ndim != 3 \
                    or polygon.shape[:2] != (len(P0_GRID), FROZEN_DRAWS) \
                    or not np.issubdtype(total.dtype, np.integer) \
                    or not np.issubdtype(polygon.dtype, np.integer) \
                    or np.any(total < 0) or np.any(polygon < 0):
                raise RuntimeError("Phase24 forecast content validation failed")
            output.append({
                **row, "total_predictive_count": total.copy(),
                "polygon_predictive_count": polygon.copy(),
                "polygon_count": int(polygon.shape[2]),
            })
    return output


def _phase16_reference_manifest(path: Path) -> tuple[dict, str]:
    if not path.is_file():
        raise RuntimeError(f"frozen Phase16 LOO manifest is absent: {path}")
    value = json.loads(path.read_text())
    if not value.get("complete") or value.get("n_events") != 113 \
            or value.get("configuration", {}).get("draws") != FROZEN_DRAWS \
            or value.get("configuration", {}).get(
                "simulator_outputs") != "raw counts via log_scale=False" \
            or value.get("outcome_firewall", {}).get(
                "test_outcome_fields_referenced"):
        raise RuntimeError("Phase16 reference manifest is not eligible")
    for key in ("checkpoint", "stage1_report"):
        record = value.get(key, {})
        dependency = Path(record.get("path", ""))
        if not dependency.is_file() \
                or file_sha256(dependency) != record.get("sha256"):
            raise RuntimeError(f"Phase16 reference {key} changed")
    return value, file_sha256(path)


def _validate_phase16_forecasts(manifest: dict) -> list[dict]:
    rows = sorted(manifest["rows"], key=lambda row: row[
        "heldout_train_local"])
    if [row["heldout_train_local"] for row in rows] != list(range(113)):
        raise RuntimeError("Phase16 reference does not cover 113 events")
    output = []
    for row in rows:
        path = Path(row["forecast_path"])
        if not path.is_file() or file_sha256(path) != row["forecast_sha256"]:
            raise RuntimeError("Phase16 reference forecast hash mismatch")
        with np.load(path, allow_pickle=False) as value:
            required = {
                "heldout_train_local", "event_id", "fold", "requested_draws",
                "checkpoint_sha256", "stage1_report_sha256",
                "stage2_source_bundle_sha256", "forecast_complete",
                "total_predictive_count", "polygon_predictive_count",
            }
            if not required.issubset(value.files):
                raise RuntimeError(
                    "Phase16 reference forecast provenance fields are absent")
            total = value["total_predictive_count"]
            polygon = value["polygon_predictive_count"]
            if int(value["heldout_train_local"]) != row[
                    "heldout_train_local"] \
                    or int(value["event_id"]) != row["event_id"] \
                    or int(value["fold"]) != row["fold"] \
                    or int(value["requested_draws"]) != FROZEN_DRAWS \
                    or str(value["checkpoint_sha256"].item()) != manifest[
                        "checkpoint"]["sha256"] \
                    or str(value["stage1_report_sha256"].item()) != manifest[
                        "stage1_report"]["sha256"] \
                    or str(value["stage2_source_bundle_sha256"].item()) \
                    != manifest["source_bundle_sha256"] \
                    or not bool(value["forecast_complete"].item()) \
                    or total.shape != (FROZEN_DRAWS,) \
                    or polygon.ndim != 2 \
                    or polygon.shape[0] != FROZEN_DRAWS \
                    or not np.issubdtype(total.dtype, np.integer) \
                    or not np.issubdtype(polygon.dtype, np.integer) \
                    or np.any(total < 0) or np.any(polygon < 0):
                raise RuntimeError("Phase16 reference forecast content failure")
            output.append({
                **row, "total_predictive_count": total.copy(),
                "polygon_predictive_count": polygon.copy(),
                "polygon_count": int(polygon.shape[1]),
            })
    return output


def _write_global_lock(
        directory: Path, phase24_path: Path, phase24: dict,
        phase24_rows: list[dict], phase16_path: Path, phase16_sha: str,
        phase16_rows: list[dict],
) -> tuple[Path, dict]:
    lock = {
        "phase": 24, "stage": "global all-forecast-before-label lock",
        "phase24_manifest": {"path": str(phase24_path),
                             "sha256": file_sha256(phase24_path)},
        "phase16_reference_manifest": {"path": str(phase16_path),
                                        "sha256": phase16_sha},
        "n_events": 113, "p0_grid": list(P0_GRID),
        "phase24_forecast_sha256": [
            row["forecast_sha256"] for row in phase24_rows],
        "phase16_forecast_sha256": [
            row["forecast_sha256"] for row in phase16_rows],
        "all_phase24_candidates_validated": True,
        "all_113_phase24_forecasts_validated": True,
        "all_113_phase16_reference_forecasts_validated": True,
        "numeric_train_labels_referenced_in_this_gate_process_before_lock": False,
        "stage2_other_event_labels_were_valid_loo_context": True,
        "no_train_label_was_scored_as_target_before_all_forecasts_locked": True,
        "numeric_test_outcomes_referenced": False,
        "source_hashes": _source_hashes(),
    }
    path = directory / "global_forecast_before_label.lock.json"
    atomic_json(path, lock)
    persisted = json.loads(path.read_text())
    if persisted != lock:
        raise RuntimeError("global forecast lock did not persist exactly")
    return path, lock


def _count_labels(event) -> tuple[int, np.ndarray]:
    total = float(event.total_mort)
    polygon = torch.as_tensor(event.poly_obs).detach().cpu().numpy().copy()
    total_count = int(round(total))
    polygon_count = np.rint(polygon).astype(np.int64)
    if total_count < 0 or np.any(polygon_count < 0) \
            or abs(total - total_count) > 1e-6 \
            or len(polygon_count) != len(event.poly_cell_idx) \
            or np.max(np.abs(polygon - polygon_count), initial=0) > 1e-6:
        raise RuntimeError("train outcome is not a nonnegative integer count")
    return total_count, polygon_count


def production(args) -> dict:
    if int(args.bootstrap_seed) != FROZEN_BOOTSTRAP_SEED \
            or int(args.bootstrap_replicates) != FROZEN_BOOTSTRAP_REPLICATES:
        raise RuntimeError(
            "Phase24 max-T bootstrap seed/replicates are frozen at "
            f"{FROZEN_BOOTSTRAP_SEED}/{FROZEN_BOOTSTRAP_REPLICATES}")
    phase24_path, phase24_manifest = _phase24_manifest(args.name)
    phase24_rows = _validate_phase24_forecasts(phase24_manifest)
    phase16_manifest, phase16_sha = _phase16_reference_manifest(
        args.phase16_manifest)
    phase16_rows = _validate_phase16_forecasts(phase16_manifest)
    for current, reference in zip(phase24_rows, phase16_rows):
        if (current["heldout_train_local"], current["event_id"],
                current["fold"], current["polygon_count"]) != (
                reference["heldout_train_local"], reference["event_id"],
                reference["fold"], reference["polygon_count"]):
            raise RuntimeError("Phase24/Phase16 LOO reference rows are misaligned")
    lock_path, lock = _write_global_lock(
        phase24_path.parent, phase24_path, phase24_manifest,
        phase24_rows, args.phase16_manifest, phase16_sha, phase16_rows)

    # First numeric target references in this process occur only after every
    # forecast artifact and the global lock have been validated and persisted.
    events = load_events_cached()
    train_events = [event for event in events if event.flag == "Train"]
    if len(train_events) != 113:
        raise RuntimeError("Phase24 gate requires exactly 113 train events")
    event_results = []
    for local, (event, candidate, reference) in enumerate(zip(
            train_events, phase24_rows, phase16_rows)):
        if int(event.event_id) != candidate["event_id"]:
            raise RuntimeError("Phase24 forecast/outcome identity mismatch")
        total_observed, polygon_observed = _count_labels(event)
        keep = (~event.poly_empty).detach().cpu().numpy()
        if not keep.any():
            raise RuntimeError("Phase24 score event has no nonempty polygon")
        scores = [event_equal_compound_score(
            candidate["total_predictive_count"][grid_index],
            candidate["polygon_predictive_count"][grid_index],
            total_observed, polygon_observed,
            total_mapping=IDENTITY_BETA_MAP,
            polygon_mapping=IDENTITY_BETA_MAP, polygon_keep=keep)
            for grid_index in range(len(P0_GRID))]
        established = event_equal_compound_score(
            reference["total_predictive_count"],
            reference["polygon_predictive_count"],
            total_observed, polygon_observed,
            total_mapping=IDENTITY_BETA_MAP,
            polygon_mapping=IDENTITY_BETA_MAP, polygon_keep=keep)
        event_results.append({
            "train_event_local": local, "event_id": int(event.event_id),
            "fold": int(candidate["fold"]), "scores": scores,
            "established_reference": established,
            "n_scored_polygons": int(keep.sum()),
        })
    gate = fixed_grid_max_t_gate(
        event_results, bootstrap_seed=args.bootstrap_seed,
        bootstrap_replicates=args.bootstrap_replicates)
    positive = gate["positive_rescue_selected"]
    report = {
        "phase": 24,
        "stage": "train-only fixed-p0 simultaneous proper-score gate",
        "global_forecast_lock": {"path": str(lock_path),
                                 "sha256": file_sha256(lock_path)},
        "global_lock_contents": lock,
        "phase24_manifest": {"path": str(phase24_path),
                             "sha256": file_sha256(phase24_path)},
        "phase16_reference_manifest": {
            "path": str(args.phase16_manifest), "sha256": phase16_sha},
        "proper_score": {
            "marginal": "CRPS + twCRPS@100 + 0.25*Brier(Y=0)",
            "crps_scale": "log(count+10)",
            "polygon_weighting": (
                "mean over structurally nonempty polygons within each event"),
            "event_weighting": "113 train events equally weighted",
            "blocks": ["event total", "within-event polygon mean"],
        },
        "gate": gate, "event_results": event_results,
        "positive_rescue_selected": positive,
        "selected_p0": gate["selected_p0"],
        "identity_fallback": gate["identity_fallback"],
        "authorized_method": (
            f"phase24_fixed_p0_{gate['selected_p0']:.2f}"
            if positive else "frozen_phase16_identity_reference"),
        "next_stage_authorized": positive,
        "next_stage_scope": (
            "separately reviewed full-train posterior/joint forecast; no test "
            "outcome access is authorized by this script" if positive else
            "none; retain the frozen Phase16 identity reference"),
        "outcome_provenance": {
            "all_forecasts_and_global_lock_persisted_before_numeric_train_scoring": True,
            "numeric_train_outcomes_used_only_for_this_gate": True,
            "numeric_test_outcomes_referenced": False,
            "test_outcome_access_authorized": False,
        },
        "source_hashes": _source_hashes(),
        "test_outcome_access_authorized": False,
    }
    output = phase24_path.parent / "fixed_p0_train_gate.json"
    atomic_json(output, report)
    return {**report, "report_path": str(output),
            "report_sha256": file_sha256(output)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="phase24_fixed_rescue_student_s0")
    parser.add_argument("--phase16-manifest", type=Path, default=OUTPUT_DIR /
                        "phase16_loo/phase16_eventmask_student_s0_"
                        "forecastseed16160_draws2000/manifest.json")
    parser.add_argument("--bootstrap-seed", type=int,
                        default=FROZEN_BOOTSTRAP_SEED)
    parser.add_argument("--bootstrap-replicates", type=int,
                        default=FROZEN_BOOTSTRAP_REPLICATES)
    args = parser.parse_args()
    result = production(args)
    print(json.dumps({
        "positive_rescue_selected": result["positive_rescue_selected"],
        "selected_p0": result["selected_p0"],
        "identity_fallback": result["identity_fallback"],
        "test_outcome_access_authorized": False,
        "report_path": result["report_path"],
        "report_sha256": result["report_sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
