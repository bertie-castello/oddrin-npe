#!/usr/bin/env python3
"""Phase-16 stage 2b: five-fold bounded-beta Cal-PIT proper-score gate.

This process reads only the 113 train-event LOO artifacts and their train-label
score companions.  Each held-out fold is transformed by maps fitted on the
other four design-only folds. Selection uses the preregistered marginal score
CRPS + twCRPS@100 + 0.25*Brier(Y=0), an equal total/polygon event block, and
paired whole-event bootstrap conditions. Otherwise identity is frozen. No test
outcome is loaded or referenced by this script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from npe_oddrin.calpit import (
    IDENTITY_BETA_MAP,
    atomic_json,
    event_equal_compound_score,
    file_sha256,
    fit_beta_map,
    preregistered_event_gate,
)
from npe_oddrin.config import CACHE_DIR, OUTPUT_DIR


FROZEN_BOOTSTRAP_SEED = 260_815
FROZEN_BOOTSTRAP_REPLICATES = 10_000
FROZEN_FORECAST_SEED = 16_160
FROZEN_FORECAST_DRAWS = 2_000


def _source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parent.parent
    paths = {
        "gate": Path(__file__).resolve(),
        "forecast": Path(__file__).resolve().with_name("phase16_loo_forecast.py"),
        "calpit": root / "npe_oddrin" / "calpit.py",
        "eventmask": root / "npe_oddrin" / "eventmask.py",
        "flows": root / "npe_oddrin" / "flows.py",
        "robust_sim": root / "npe_oddrin" / "robust_sim.py",
        "simulator": root / "npe_oddrin" / "simulator.py",
        "summaries": root / "npe_oddrin" / "summaries.py",
        "data": root / "npe_oddrin" / "data.py",
        "config": root / "npe_oddrin" / "config.py",
    }
    return {f"{name}_sha256": file_sha256(path) for name, path in paths.items()}


def _bundle_sha256(source_hashes: dict[str, str]) -> str:
    # Forecast manifests do not contain the gate script itself.
    forecast_sources = {key: value for key, value in source_hashes.items()
                        if key != "gate_sha256"}
    encoded = json.dumps(
        forecast_sources, sort_keys=True,
        separators=(",", ":")).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def _load_manifest(name: str, forecast_seed: int, draws: int) -> tuple[Path, dict]:
    directory = OUTPUT_DIR / "phase16_loo" / (
        f"{name}_forecastseed{forecast_seed}_draws{draws}")
    path = directory / "manifest.json"
    if not path.is_file():
        raise RuntimeError(f"missing LOO manifest: {path}")
    manifest = json.loads(path.read_text())
    if not manifest.get("complete") or manifest.get("n_events") != 113 \
            or not manifest.get("calpit_gate_authorized"):
        raise RuntimeError("LOO manifest is incomplete or not gate-authorized")
    if manifest.get("final_test_access_authorized"):
        raise RuntimeError("LOO manifest unexpectedly claims early test authorization")
    if manifest["outcome_firewall"].get("test_outcome_fields_referenced"):
        raise RuntimeError("LOO manifest reports test-outcome access")
    expected_configuration = {
        "name": name, "forecast_seed": int(forecast_seed),
        "draws": int(draws), "posterior_device": "cuda",
        "simulator_device": "cuda",
        "simulator_outputs": "raw counts via log_scale=False"}
    if manifest.get("configuration") != expected_configuration:
        raise RuntimeError("LOO manifest configuration mismatch")
    sources = _source_hashes()
    manifest_sources = manifest.get("source_hashes", {})
    current_forecast_sources = {
        key: value for key, value in sources.items() if key != "gate_sha256"}
    if manifest_sources != current_forecast_sources \
            or manifest.get("source_bundle_sha256") != _bundle_sha256(sources):
        raise RuntimeError("LOO forecast source drift or source-bundle mismatch")
    checkpoint = CACHE_DIR / f"{name}.pt"
    if file_sha256(checkpoint) != manifest["checkpoint"]["sha256"]:
        raise RuntimeError("LOO checkpoint changed after forecast generation")
    stage1 = manifest.get("stage1_report", {})
    stage1_path = Path(stage1.get("path", ""))
    if not stage1_path.is_file() or file_sha256(stage1_path) != stage1.get("sha256"):
        raise RuntimeError("stage-1 gate report changed after forecast generation")
    redacted = manifest.get("redacted_design_artifact", {})
    redacted_path = Path(redacted.get("path", ""))
    if not redacted_path.is_file() \
            or file_sha256(redacted_path) != redacted.get("sha256") \
            or redacted.get("contains_finite_numeric_outcomes") is not False:
        raise RuntimeError("redacted design artifact is missing or changed")
    redacted_value = torch.load(
        redacted_path, map_location="cpu", weights_only=False)
    redacted_events = redacted_value.get("events", [])
    if redacted_value.get("kind") != "phase16_stage2_redacted_design" \
            or redacted_value.get("layout_sha256") != redacted.get("layout_sha256") \
            or len(redacted_events) == 0 \
            or not all(np.isnan(event.total_mort)
                       and bool(torch.isnan(event.poly_obs).all())
                       for event in redacted_events):
        raise RuntimeError("redacted design artifact contains an outcome or wrong layout")
    del redacted_value, redacted_events
    return path, manifest


def _event_equal_polygon_fit_data(records, selected):
    values, weights = [], []
    n_events = len(selected)
    for index in selected:
        pit = records[index]["polygon_pit"]
        keep = records[index]["polygon_keep"]
        retained = pit[keep]
        if not len(retained):
            raise ValueError("calibration event has no nonempty polygons")
        values.append(retained)
        weights.append(np.full(len(retained), 1 / n_events / len(retained)))
    return np.concatenate(values), np.concatenate(weights)


def production(args) -> dict:
    if int(args.forecast_seed) != FROZEN_FORECAST_SEED \
            or int(args.draws) != FROZEN_FORECAST_DRAWS:
        raise RuntimeError(
            "forecast seed/draw count are frozen at preregistration: "
            f"{FROZEN_FORECAST_SEED}/{FROZEN_FORECAST_DRAWS}")
    if int(args.bootstrap_seed) != FROZEN_BOOTSTRAP_SEED \
            or int(args.bootstrap_replicates) != FROZEN_BOOTSTRAP_REPLICATES:
        raise RuntimeError(
            "bootstrap seed/replicate count are frozen at preregistration: "
            f"{FROZEN_BOOTSTRAP_SEED}/{FROZEN_BOOTSTRAP_REPLICATES}")
    manifest_path, manifest = _load_manifest(
        args.name, args.forecast_seed, args.draws)
    rows = sorted(manifest["rows"], key=lambda row: row["heldout_train_local"])
    if [row["heldout_train_local"] for row in rows] != list(range(113)):
        raise RuntimeError("LOO manifest does not contain each train event exactly once")
    records = []
    for row in rows:
        forecast_path, score_path = Path(row["forecast_path"]), Path(row["score_path"])
        if file_sha256(forecast_path) != row["forecast_sha256"] \
                or file_sha256(score_path) != row["score_sha256"]:
            raise RuntimeError("LOO artifact hash mismatch")
        with np.load(forecast_path, allow_pickle=False) as forecast:
            forecast_value = {key: forecast[key] for key in (
                "total_predictive_count", "polygon_predictive_count",
                "fold", "event_id",
                "heldout_train_local", "checkpoint_sha256", "requested_draws",
                "stage1_report_sha256", "stage2_source_bundle_sha256",
                "forecast_complete")}
        with np.load(score_path, allow_pickle=False) as score:
            if not bool(score["forecast_persisted_before_label_read"].item()) \
                    or bool(score["test_outcome_fields_referenced"].item()):
                raise RuntimeError("artifact firewall invariant failed")
            score_value = {key: score[key] for key in (
                "heldout_train_local", "event_id", "fold",
                "checkpoint_sha256", "forecast_sha256",
                "total_observed_count", "polygon_observed_count", "polygon_keep",
                "total_pit", "polygon_pit", "identity_compound_crps",
                "identity_total_block", "identity_polygon_block",
                "stage2_source_bundle_sha256")}
        if int(forecast_value["heldout_train_local"]) != row["heldout_train_local"] \
                or int(forecast_value["event_id"]) != row["event_id"] \
                or int(forecast_value["fold"]) != row["fold"] \
                or int(forecast_value["requested_draws"]) != args.draws \
                or not bool(forecast_value["forecast_complete"].item()) \
                or str(forecast_value["checkpoint_sha256"].item()) != manifest[
                    "checkpoint"]["sha256"] \
                or str(forecast_value["stage1_report_sha256"].item()) != manifest[
                    "stage1_report"]["sha256"] \
                or str(forecast_value["stage2_source_bundle_sha256"].item()) \
                != manifest["source_bundle_sha256"]:
            raise RuntimeError("LOO manifest/artifact identity mismatch")
        if int(score_value["heldout_train_local"]) != row["heldout_train_local"] \
                or int(score_value["event_id"]) != row["event_id"] \
                or int(score_value["fold"]) != row["fold"] \
                or str(score_value["checkpoint_sha256"].item()) != manifest[
                    "checkpoint"]["sha256"] \
                or str(score_value["forecast_sha256"].item()) != row[
                    "forecast_sha256"] \
                or str(score_value["stage2_source_bundle_sha256"].item()) \
                != manifest["source_bundle_sha256"]:
            raise RuntimeError("LOO score-companion identity mismatch")
        total_predictive = forecast_value["total_predictive_count"]
        polygon_predictive = forecast_value["polygon_predictive_count"]
        total_observed = score_value["total_observed_count"]
        polygon_observed = score_value["polygon_observed_count"]
        polygon_keep = score_value["polygon_keep"]
        total_pit = score_value["total_pit"]
        polygon_pit = score_value["polygon_pit"]
        if total_predictive.shape != (args.draws,) \
                or polygon_predictive.ndim != 2 \
                or polygon_predictive.shape[0] != args.draws \
                or total_observed.shape != () \
                or polygon_predictive.shape[1:] != polygon_observed.shape \
                or polygon_keep.shape != polygon_observed.shape \
                or total_pit.shape != (1,) \
                or polygon_pit.shape != polygon_observed.shape \
                or not np.issubdtype(total_predictive.dtype, np.integer) \
                or not np.issubdtype(polygon_predictive.dtype, np.integer) \
                or not np.issubdtype(total_observed.dtype, np.integer) \
                or not np.issubdtype(polygon_observed.dtype, np.integer) \
                or not np.issubdtype(polygon_keep.dtype, np.bool_) \
                or int(total_observed) < 0 \
                or np.any(total_predictive < 0) \
                or np.any(polygon_predictive < 0) \
                or np.any(polygon_observed < 0) \
                or not polygon_keep.any() \
                or not np.isfinite(total_pit).all() \
                or not np.isfinite(polygon_pit).all() \
                or np.any(total_pit <= 0) or np.any(total_pit >= 1) \
                or np.any(polygon_pit <= 0) or np.any(polygon_pit >= 1):
            raise RuntimeError("LOO forecast/score count arrays are invalid")
        records.append({**forecast_value, **score_value,
                        "fold": int(forecast_value["fold"]),
                        "event_id": int(forecast_value["event_id"])})

    crossfit_maps, results = [], [None] * 113
    all_indices = np.arange(113)
    for fold in range(5):
        fit_indices = all_indices[np.asarray([record["fold"] for record in records]) != fold]
        evaluation_indices = all_indices[
            np.asarray([record["fold"] for record in records]) == fold]
        if not len(evaluation_indices) or np.intersect1d(
                fit_indices, evaluation_indices).size:
            raise AssertionError("invalid Cal-PIT cross-fit split")
        total_pits = np.asarray([
            float(records[index]["total_pit"].reshape(-1)[0])
            for index in fit_indices])
        total_map = fit_beta_map(total_pits)
        polygon_pits, polygon_weights = _event_equal_polygon_fit_data(
            records, fit_indices)
        polygon_map = fit_beta_map(polygon_pits, polygon_weights)
        crossfit_maps.append({
            "heldout_fold": fold,
            "fit_train_event_local_indices": fit_indices.tolist(),
            "evaluation_train_event_local_indices": evaluation_indices.tolist(),
            "total_map": total_map, "polygon_map": polygon_map,
            "polygon_fit_weights_event_equal": True,
        })
        for index in evaluation_indices:
            record = records[index]
            calibrated = event_equal_compound_score(
                record["total_predictive_count"],
                record["polygon_predictive_count"],
                float(record["total_observed_count"]),
                record["polygon_observed_count"], total_mapping=total_map,
                polygon_mapping=polygon_map, polygon_keep=record["polygon_keep"])
            identity = event_equal_compound_score(
                record["total_predictive_count"],
                record["polygon_predictive_count"],
                float(record["total_observed_count"]),
                record["polygon_observed_count"], total_mapping=IDENTITY_BETA_MAP,
                polygon_mapping=IDENTITY_BETA_MAP,
                polygon_keep=record["polygon_keep"])
            if abs(identity["compound"] - float(
                    record["identity_compound_crps"])) > 1e-8:
                raise RuntimeError("stored and recomputed identity CRPS differ")
            if abs(identity["total_component"]["compound"] - float(
                    record["identity_total_block"])) > 1e-8 \
                    or abs(identity["mean_polygon_component"]["compound"] - float(
                        record["identity_polygon_block"])) > 1e-8:
                raise RuntimeError("stored and recomputed identity score blocks differ")
            results[index] = {
                "train_event_local": int(index),
                "event_id": record["event_id"], "fold": fold,
                "identity": identity, "crossfit_beta": calibrated,
                "delta_beta_minus_identity": float(
                    calibrated["compound"] - identity["compound"]),
                "total_block_delta": float(
                    calibrated["total_component"]["compound"]
                    - identity["total_component"]["compound"]),
                "polygon_block_delta": float(
                    calibrated["mean_polygon_component"]["compound"]
                    - identity["mean_polygon_component"]["compound"]),
            }
    if any(result is None for result in results):
        raise AssertionError("not every event received an honest cross-fit map")
    gate = preregistered_event_gate(
        results, bootstrap_seed=args.bootstrap_seed,
        bootstrap_replicates=args.bootstrap_replicates)
    beta_selected = gate["beta_selected"]

    all_total_pits = np.asarray([
        float(record["total_pit"].reshape(-1)[0]) for record in records])
    all_polygon_pits, all_polygon_weights = _event_equal_polygon_fit_data(
        records, all_indices)
    full_total_map = fit_beta_map(all_total_pits)
    full_polygon_map = fit_beta_map(all_polygon_pits, all_polygon_weights)
    selected_maps = ({"total": full_total_map, "polygon": full_polygon_map}
                     if beta_selected else
                     {"total": IDENTITY_BETA_MAP, "polygon": IDENTITY_BETA_MAP})
    report = {
        "phase": 16, "stage": "five-fold train-only bounded-beta Cal-PIT gate",
        "manifest": {"path": str(manifest_path),
                     "sha256": file_sha256(manifest_path)},
        "checkpoint_sha256": manifest["checkpoint"]["sha256"],
        "n_train_events": 113, "fold_sha256": manifest["fold_sha256"],
        "crossfit_maps": crossfit_maps, "event_results": results,
        "proper_score": {
            "name": "event-equal marginal compound CRPS",
            "scale": "CRPS on log(deaths+10); zero event on integer count scale",
            "within_marginal": "CRPS + twCRPS@100 + 0.25*Brier(Y=0)",
            "within_event": (
                "0.5 * total block + 0.5 * mean structurally-nonempty-polygon block"),
            "across_events": "unweighted mean over 113 events",
            "weights_fixed_before_outcome_scoring": True,
            "strictness_caveat": (
                "strict for the scored marginal distributions, not for their joint copula"),
        },
        "event_cluster_bootstrap": gate["event_cluster_bootstrap"],
        "point_constraints": gate["point_constraints"],
        "selection_conditions": gate["selection_conditions"],
        "selection_rule": (
            "select beta iff both block upper-90% paired event-bootstrap bounds <0, "
            "total and polygon CRPS are non-worse, polygon zero-Brier is strictly "
            "lower, and mean total/polygon twCRPS is strictly lower"),
        "beta_selected": beta_selected,
        "identity_fallback": not beta_selected,
        "authorized_final_method": (
            "bounded_beta" if beta_selected else "identity"),
        "full_train_beta_maps_diagnostic": {
            "total": full_total_map, "polygon": full_polygon_map},
        "selected_final_maps": selected_maps,
        "test_outcomes_accessed_for_fit_or_selection": False,
        "source_hashes": _source_hashes(),
        "bootstrap_preregistration": {
            "seed": FROZEN_BOOTSTRAP_SEED,
            "replicates": FROZEN_BOOTSTRAP_REPLICATES,
            "runtime_override_permitted": False},
        "final_test_access_authorized": True,
        "final_test_access_scope": (
            "one preregistered evaluation using selected_final_maps; no retuning"),
    }
    output = manifest_path.parent / "calpit_gate.json"
    atomic_json(output, report)
    return {**report, "report_path": str(output),
            "report_sha256": file_sha256(output)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="phase16_eventmask_student_s0")
    parser.add_argument("--forecast-seed", type=int, default=FROZEN_FORECAST_SEED)
    parser.add_argument("--draws", type=int, default=FROZEN_FORECAST_DRAWS)
    parser.add_argument("--bootstrap-seed", type=int, default=FROZEN_BOOTSTRAP_SEED)
    parser.add_argument("--bootstrap-replicates", type=int,
                        default=FROZEN_BOOTSTRAP_REPLICATES)
    args = parser.parse_args()
    result = production(args)
    print(json.dumps({
        "beta_selected": result["beta_selected"],
        "identity_fallback": result["identity_fallback"],
        "mean_beta_minus_identity": result["event_cluster_bootstrap"][
            "mean_beta_minus_identity"],
        "total_upper_90": result["event_cluster_bootstrap"][
            "total_block_one_sided_90_percent_upper"],
        "polygon_upper_90": result["event_cluster_bootstrap"][
            "polygon_block_one_sided_90_percent_upper"],
        "final_test_access_authorized": result["final_test_access_authorized"],
        "report_path": result["report_path"],
        "report_sha256": result["report_sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
