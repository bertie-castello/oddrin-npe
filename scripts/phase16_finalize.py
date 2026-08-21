#!/usr/bin/env python3
"""Phase-16 stage 3: one-shot full posterior, joint forecast, and test audit.

The 113 train outcomes are reconstructed from the already gated LOO score
companions.  Static event design comes from stage 2 with NaN outcome sentinels.
The full-mask posterior and raw/recalibrated joint predictive are atomically
persisted and verified before this process deserializes or directly references
any test numeric outcome.  A persistent exclusive unlock marker prevents an
accidental second final evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch

from npe_oddrin.calpit import (
    IDENTITY_BETA_MAP,
    atomic_json,
    atomic_npz,
    beta_cdf,
    event_equal_compound_score,
    file_sha256,
    preregistered_event_gate,
    transformed_crps,
)
from npe_oddrin.config import CACHE_DIR, LOG_OFFSET, OUTPUT_DIR
from npe_oddrin.data import load_events_cached
from npe_oddrin.eventmask import load_eventmask_model
from npe_oddrin.finalize16 import (
    array_sha256,
    beta_rank_weights,
    central_coverage,
    integer_counts,
    paired_event_bootstrap,
    rank_remap,
    weighted_quantile,
    weighted_randomized_pit,
)
from npe_oddrin.robust_sim import StudentTSimulator


FROZEN_REFERENCE_POLY_SHA256 = (
    "88eceb93cb5bba72babc5956cbb48bd8944c5d07719f386fc26040e0f626a0a3")
FROZEN_REFERENCE_TOTAL_SHA256 = (
    "3a880b54ab20d187132f3d0703de57cd0ce7ec46023266324192a7447938c4ce")


def _json(path: Path) -> dict:
    if not path.is_file():
        raise RuntimeError(f"required artifact is absent: {path}")
    return json.loads(path.read_text())


def _bundle_sha(value: dict) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":")).encode("ascii")).hexdigest()


def _phase2_layout_sha(events) -> str:
    """Layout hash used by the frozen jointly generated Student reference."""
    payload = {
        "event_ids": [int(event.event_id) for event in events],
        "event_names": [event.name for event in events],
        "event_flags": [event.flag for event in events],
        "polygons_per_event": [int(event.n_poly) for event in events],
    }
    return hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _read_vector_parquet(path: Path) -> np.ndarray:
    frame = pd.read_parquet(path)
    if frame.empty:
        raise RuntimeError(f"frozen reference is empty: {path}")
    if frame.shape[1] == 1:
        cells = frame.iloc[:, 0].tolist()
        if not all(isinstance(cell, (list, tuple, np.ndarray)) for cell in cells):
            raise RuntimeError(f"frozen reference is not a vector-row table: {path}")
        sizes = {np.asarray(cell).size for cell in cells}
        if len(sizes) != 1:
            raise RuntimeError(f"frozen reference has ragged rows: {path}")
        value = np.stack([
            np.asarray(cell, dtype=np.float64).reshape(-1) for cell in cells])
    else:
        value = frame.to_numpy(dtype=np.float64)
    if value.ndim != 2 or not np.isfinite(value).all():
        raise RuntimeError(f"frozen reference shape/finiteness failure: {path}")
    return value


def _load_frozen_reference(args, design_events) -> tuple[dict, dict]:
    """Load and hash-lock the paired standard forecast without outcomes."""
    poly_path = Path(args.reference_poly)
    total_path = Path(args.reference_total)
    meta_path = Path(args.reference_meta)
    for path in (poly_path, total_path, meta_path):
        if not path.is_file():
            raise RuntimeError(f"frozen paired standard reference is absent: {path}")
    poly_sha, total_sha = file_sha256(poly_path), file_sha256(total_path)
    if poly_sha != FROZEN_REFERENCE_POLY_SHA256 \
            or total_sha != FROZEN_REFERENCE_TOTAL_SHA256:
        raise RuntimeError("frozen paired standard reference hash mismatch")
    meta = _json(meta_path)
    if meta.get("predictive_poly", {}).get("sha256") != poly_sha \
            or meta.get("predictive_total", {}).get("sha256") != total_sha \
            or not meta.get("predictive_row_alignment") \
            or int(meta.get("predictive_draws", -1)) != 1_000 \
            or meta.get("variant") != "t" \
            or meta.get("data_layout_sha256") != _phase2_layout_sha(design_events):
        raise RuntimeError("frozen paired standard reference sidecar mismatch")
    polygon_log = _read_vector_parquet(poly_path)
    total_log = _read_vector_parquet(total_path)
    expected_polygon = sum(len(event.poly_cell_idx) for event in design_events)
    if polygon_log.shape != (1_000, expected_polygon) \
            or total_log.shape != (1_000, len(design_events)) \
            or meta["predictive_poly"].get("shape") != list(polygon_log.shape) \
            or meta["predictive_total"].get("shape") != list(total_log.shape):
        raise RuntimeError("frozen paired standard reference dimension mismatch")
    minimum_log = math.log(LOG_OFFSET)
    if np.any(polygon_log < minimum_log - 1e-6) \
            or np.any(total_log < minimum_log - 1e-6):
        raise RuntimeError("frozen paired standard reference contains negative counts")
    provenance = {
        "label": "frozen_phase11_student_standard",
        "polygon_path": str(poly_path), "polygon_sha256": poly_sha,
        "total_path": str(total_path), "total_sha256": total_sha,
        "meta_path": str(meta_path), "meta_sha256": file_sha256(meta_path),
        "draws": 1_000,
        "data_layout_sha256": meta["data_layout_sha256"],
        "joint_row_pairing": meta["predictive_row_alignment"],
        "loaded_and_hash_verified_before_test_unlock": True,
        "numeric_outcomes_referenced_while_loading": False,
    }
    return {"polygon_log": polygon_log, "total_log": total_log}, provenance


def _source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parent.parent
    paths = {
        "finalizer": Path(__file__).resolve(),
        "finalize16": root / "npe_oddrin" / "finalize16.py",
        "calpit": root / "npe_oddrin" / "calpit.py",
        "calpit_gate": root / "scripts" / "phase16_calpit_gate.py",
        "loo_forecast": root / "scripts" / "phase16_loo_forecast.py",
        "eventmask": root / "npe_oddrin" / "eventmask.py",
        "flows": root / "npe_oddrin" / "flows.py",
        "robust_sim": root / "npe_oddrin" / "robust_sim.py",
        "simulator": root / "npe_oddrin" / "simulator.py",
        "summaries": root / "npe_oddrin" / "summaries.py",
        "data": root / "npe_oddrin" / "data.py",
        "config": root / "npe_oddrin" / "config.py",
    }
    return {f"{name}_sha256": file_sha256(path) for name, path in paths.items()}


def _maps_close(first: dict, second: dict) -> bool:
    return (first.get("family") == second.get("family")
            and abs(float(first["a"]) - float(second["a"])) < 1e-12
            and abs(float(first["b"]) - float(second["b"])) < 1e-12)


def _verify_upstream(args) -> tuple[dict, dict, dict, Path, Path]:
    stage1_path = OUTPUT_DIR / f"{args.name}_stage1.json"
    stage1 = _json(stage1_path)
    if not stage1.get("downstream_authorized") \
            or not stage1.get("all_stage1_gates_pass") \
            or not stage1.get("both_simulation_sbc_gates_pass"):
        raise RuntimeError("stage 1 is not downstream-authorized")
    checkpoint = CACHE_DIR / f"{args.name}.pt"
    if file_sha256(checkpoint) != stage1["checkpoint"]["sha256"]:
        raise RuntimeError("stage-1 checkpoint hash mismatch")

    directory = OUTPUT_DIR / "phase16_loo" / (
        f"{args.name}_forecastseed{args.forecast_seed}_draws{args.loo_draws}")
    manifest_path = directory / "manifest.json"
    gate_path = directory / "calpit_gate.json"
    manifest, gate = _json(manifest_path), _json(gate_path)
    if not manifest.get("complete") or manifest.get("n_events") != 113:
        raise RuntimeError("LOO manifest is incomplete")
    if not gate.get("final_test_access_authorized") \
            or gate.get("test_outcomes_accessed_for_fit_or_selection"):
        raise RuntimeError("Cal-PIT gate does not authorize a final evaluation")
    if gate["manifest"]["sha256"] != file_sha256(manifest_path):
        raise RuntimeError("Cal-PIT gate is not bound to the current LOO manifest")
    if gate["checkpoint_sha256"] != stage1["checkpoint"]["sha256"] \
            or manifest["checkpoint"]["sha256"] != stage1["checkpoint"]["sha256"]:
        raise RuntimeError("stage checkpoint identities disagree")

    current = _source_hashes()
    shared_stage1 = {
        "eventmask_sha256": "eventmask_sha256",
        "flows_sha256": "flows_sha256", "robust_sim_sha256": "robust_sim_sha256",
        "simulator_sha256": "simulator_sha256",
        "summaries_sha256": "summaries_sha256", "data_sha256": "data_sha256",
        "config_sha256": "config_sha256",
    }
    for locked, now in shared_stage1.items():
        if stage1.get("source_hashes", {}).get(locked) != current[now]:
            raise RuntimeError(f"current source differs from stage-1 lock: {locked}")
    stage2_sources = manifest.get("source_hashes")
    if not isinstance(stage2_sources, dict):
        raise RuntimeError("LOO manifest lacks its current-source lock")
    stage2_map = {
        "forecast_sha256": "loo_forecast_sha256",
        "calpit_sha256": "calpit_sha256", "eventmask_sha256": "eventmask_sha256",
        "flows_sha256": "flows_sha256", "robust_sim_sha256": "robust_sim_sha256",
        "simulator_sha256": "simulator_sha256",
        "summaries_sha256": "summaries_sha256", "data_sha256": "data_sha256",
        "config_sha256": "config_sha256",
    }
    for locked, now in stage2_map.items():
        if stage2_sources.get(locked) != current[now]:
            raise RuntimeError(f"current source differs from LOO lock: {locked}")
    gate_sources = gate.get("source_hashes")
    gate_map = {
        "gate_sha256": "calpit_gate_sha256",
        "forecast_sha256": "loo_forecast_sha256",
        "calpit_sha256": "calpit_sha256",
        "eventmask_sha256": "eventmask_sha256",
        "flows_sha256": "flows_sha256",
        "robust_sim_sha256": "robust_sim_sha256",
        "simulator_sha256": "simulator_sha256",
        "summaries_sha256": "summaries_sha256",
        "data_sha256": "data_sha256", "config_sha256": "config_sha256",
    }
    if not isinstance(gate_sources, dict):
        raise RuntimeError("Cal-PIT gate lacks its current-source lock")
    for locked, now in gate_map.items():
        if gate_sources.get(locked) != current[now]:
            raise RuntimeError(f"current source differs from Cal-PIT lock: {locked}")

    recomputed_gate = preregistered_event_gate(
        gate["event_results"], bootstrap_seed=gate["event_cluster_bootstrap"]["seed"],
        bootstrap_replicates=gate["event_cluster_bootstrap"]["replicates"])
    if recomputed_gate["beta_selected"] != gate["beta_selected"] \
            or recomputed_gate["selection_conditions"] != gate["selection_conditions"]:
        raise RuntimeError("current code does not reproduce the frozen Cal-PIT decision")
    expected_maps = (gate["full_train_beta_maps_diagnostic"]
                     if gate["beta_selected"] else
                     {"total": IDENTITY_BETA_MAP, "polygon": IDENTITY_BETA_MAP})
    if not _maps_close(expected_maps["total"], gate["selected_final_maps"]["total"]) \
            or not _maps_close(
                expected_maps["polygon"], gate["selected_final_maps"]["polygon"]):
        raise RuntimeError("selected final map is inconsistent with identity fallback")
    return stage1, manifest, gate, checkpoint, directory


def _load_redacted_design(manifest: dict, stage1: dict):
    record = manifest.get("redacted_design_artifact")
    if not record:
        raise RuntimeError("LOO manifest lacks the redacted design artifact")
    path = Path(record["path"])
    if file_sha256(path) != record["sha256"]:
        raise RuntimeError("redacted design artifact hash mismatch")
    artifact = torch.load(path, map_location="cpu", weights_only=False)
    if artifact.get("kind") != "phase16_stage2_redacted_design":
        raise RuntimeError("unexpected redacted design artifact kind")
    events = artifact["events"]
    if artifact.get("layout_sha256") != record.get("layout_sha256") \
            or artifact.get("layout_sha256") != stage1.get("layout_sha256") \
            or len(events) != 170 \
            or sum(event.flag == "Train" for event in events) != 113 \
            or sum(event.flag == "Test" for event in events) != 57 \
            or len({int(event.event_id) for event in events}) != 170:
        raise RuntimeError("redacted design layout/partition mismatch")
    if any(math.isfinite(float(event.total_mort))
           or bool(torch.isfinite(event.poly_obs).any()) for event in events):
        raise RuntimeError("redacted design artifact contains a finite outcome")
    if any(len(event.poly_obs) != len(event.poly_cell_idx)
           or tuple(event.poly_empty.shape) != (len(event.poly_cell_idx),)
           for event in events):
        raise RuntimeError("redacted design polygon mapping is inconsistent")
    return events, record


def _train_context_from_loo(
        manifest: dict, design_events,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    rows = sorted(manifest["rows"], key=lambda row: row["heldout_train_local"])
    train_design = [event for event in design_events if event.flag == "Train"]
    if not (len(rows) == len(train_design) == 113):
        raise RuntimeError("train context does not contain 113 events")
    if [int(row["heldout_train_local"]) for row in rows] != list(range(113)):
        raise RuntimeError("LOO manifest does not cover each train event exactly once")
    total, polygon, hashes = [], [], []
    for local, (row, event) in enumerate(zip(rows, train_design)):
        if int(row.get("event_id", -1)) != int(event.event_id):
            raise RuntimeError("LOO manifest/design event identity mismatch")
        score_path = Path(row["score_path"])
        score_sha = file_sha256(score_path)
        if score_sha != row["score_sha256"]:
            raise RuntimeError("LOO score companion hash mismatch")
        with np.load(score_path, allow_pickle=False) as score:
            if int(score["heldout_train_local"]) != local \
                    or int(score["event_id"]) != int(event.event_id) \
                    or bool(score["test_outcome_fields_referenced"].item()):
                raise RuntimeError("LOO score companion identity/firewall mismatch")
            raw_total_count = score["total_observed_count"]
            if raw_total_count.shape != ():
                raise RuntimeError("LOO total outcome is not scalar")
            try:
                total_count = int(integer_counts(raw_total_count).item())
                polygon_count = integer_counts(score["polygon_observed_count"])
            except ValueError as exc:
                raise RuntimeError(
                    "LOO score companion has invalid count outcomes") from exc
        if len(polygon_count) != len(event.poly_cell_idx):
            raise RuntimeError("train polygon outcome/design length mismatch")
        total.append(total_count); polygon.append(polygon_count)
        hashes.append(score_sha)
    total_count = np.asarray(total, dtype=np.int64)
    polygon_count = np.concatenate(polygon)
    total_log = torch.from_numpy(np.log(total_count + LOG_OFFSET)).float()
    polygon_log = torch.from_numpy(np.log(polygon_count + LOG_OFFSET)).float()
    observed = torch.ones(113, dtype=torch.bool)
    return polygon_log, total_log, observed, {
        "source": "113 train-only LOO score companions",
        "score_companion_hashes": hashes,
        "total_count_sha256": array_sha256(total_count),
        "polygon_count_sha256": array_sha256(polygon_count),
        "test_numeric_outcomes_deserialized_or_referenced": False,
    }


def _validate_joint_forecast(
        path: Path, *, draws: int, n_events: int, n_polygons: int,
        checkpoint_sha: str, stage1_sha: str, manifest_sha: str,
        gate_sha: str, design_sha: str, source_bundle: str,
        posterior_seed: int, predictive_seed: int, maps: dict,
        polygon_context_sha: str, total_context_sha: str,
        expected_event_ids: np.ndarray, expected_event_flags: np.ndarray,
        expected_polygons_per_event: np.ndarray, reference: dict,
) -> dict:
    with np.load(path, allow_pickle=False) as value:
        required = {
            "posterior", "raw_total_count", "raw_polygon_count",
            "selected_total_count", "selected_polygon_count",
            "total_rank_weight", "polygon_rank_weight", "requested_draws",
            "checkpoint_sha256", "calpit_gate_sha256", "source_bundle_sha256",
            "stage1_report_sha256", "loo_manifest_sha256",
            "redacted_design_sha256", "posterior_seed", "predictive_seed",
            "selected_total_map_a", "selected_total_map_b",
            "selected_polygon_map_a", "selected_polygon_map_b",
            "train_polygon_context_sha256", "train_total_context_sha256",
            "joint_predictive_complete", "test_numeric_outcomes_referenced",
            "event_ids", "event_flags", "polygons_per_event",
            "joint_rows_share_posterior_and_simulator_noise",
            "stable_row_index_is_discrete_tie_breaker",
            "reference_polygon_sha256", "reference_total_sha256",
            "reference_meta_sha256",
        }
        if not required.issubset(value.files):
            raise RuntimeError("joint predictive lacks required provenance")
        shapes = {
            "posterior": (draws, 13), "raw_total_count": (draws, n_events),
            "raw_polygon_count": (draws, n_polygons),
            "selected_total_count": (draws, n_events),
            "selected_polygon_count": (draws, n_polygons),
            "total_rank_weight": (draws,), "polygon_rank_weight": (draws,),
        }
        for key, shape in shapes.items():
            if value[key].shape != shape or not np.isfinite(value[key]).all():
                raise RuntimeError(f"joint predictive {key} shape/finiteness failure")
        for key in ("raw_total_count", "raw_polygon_count",
                    "selected_total_count", "selected_polygon_count"):
            if not np.issubdtype(value[key].dtype, np.integer) or np.any(value[key] < 0):
                raise RuntimeError(f"joint predictive {key} is not count-valued")
        if int(value["requested_draws"]) != draws \
                or str(value["checkpoint_sha256"].item()) != checkpoint_sha \
                or str(value["stage1_report_sha256"].item()) != stage1_sha \
                or str(value["loo_manifest_sha256"].item()) != manifest_sha \
                or str(value["calpit_gate_sha256"].item()) != gate_sha \
                or str(value["redacted_design_sha256"].item()) != design_sha \
                or str(value["source_bundle_sha256"].item()) != source_bundle \
                or int(value["posterior_seed"]) != int(posterior_seed) \
                or int(value["predictive_seed"]) != int(predictive_seed) \
                or str(value["train_polygon_context_sha256"].item()) \
                != polygon_context_sha \
                or str(value["train_total_context_sha256"].item()) \
                != total_context_sha \
                or not bool(value["joint_predictive_complete"].item()) \
                or bool(value["test_numeric_outcomes_referenced"].item()) \
                or not bool(value[
                    "joint_rows_share_posterior_and_simulator_noise"].item()) \
                or not bool(value[
                    "stable_row_index_is_discrete_tie_breaker"].item()) \
                or str(value["reference_polygon_sha256"].item()) \
                != reference["polygon_sha256"] \
                or str(value["reference_total_sha256"].item()) \
                != reference["total_sha256"] \
                or str(value["reference_meta_sha256"].item()) \
                != reference["meta_sha256"]:
            raise RuntimeError("joint predictive provenance/firewall mismatch")
        if not np.array_equal(value["event_ids"], expected_event_ids) \
                or not np.array_equal(value["event_flags"], expected_event_flags) \
                or not np.array_equal(
                    value["polygons_per_event"], expected_polygons_per_event):
            raise RuntimeError("joint predictive event/polygon layout mismatch")
        saved_maps = {
            "total": {"a": float(value["selected_total_map_a"]),
                      "b": float(value["selected_total_map_b"])},
            "polygon": {"a": float(value["selected_polygon_map_a"]),
                        "b": float(value["selected_polygon_map_b"])},
        }
        if any(abs(saved_maps[k][p] - float(maps[k][p])) > 1e-12
               for k in ("total", "polygon") for p in ("a", "b")):
            raise RuntimeError("joint predictive selected-map mismatch")
        for domain in ("total", "polygon"):
            raw = value[f"raw_{domain}_count"]
            selected = value[f"selected_{domain}_count"]
            expected_weight = beta_rank_weights(draws, maps[domain])
            if not np.array_equal(value[f"{domain}_rank_weight"], expected_weight):
                raise RuntimeError(
                    f"serialized {domain} rank weights differ from frozen map")
            expected_selected = rank_remap(raw, maps[domain])
            if not np.array_equal(selected, expected_selected):
                raise RuntimeError(
                    f"serialized {domain} transport differs from frozen map")
            if float(maps[domain]["a"]) == 1.0 \
                    and float(maps[domain]["b"]) == 1.0 \
                    and not np.array_equal(selected, raw):
                raise RuntimeError(f"identity {domain} transport is not bit-exact")
        return {key: value[key].copy() for key in shapes}


def _mean_score(rows, root: str) -> dict:
    return {
        "compound": float(np.mean([row[root]["compound"] for row in rows])),
        "total_component": {key: float(np.mean([
            row[root]["total_component"][key] for row in rows]))
            for key in ("compound", "crps", "twcrps_at_100", "brier_y_equals_zero")},
        "mean_polygon_component": {key: float(np.mean([
            row[root]["mean_polygon_component"][key] for row in rows]))
            for key in ("compound", "crps", "twcrps_at_100", "brier_y_equals_zero")},
    }


def _reference_marginal_score(log_predictive: np.ndarray,
                              observed_count: int) -> dict:
    """The preregistered score evaluated directly on saved log predictions.

    Direct log scoring avoids pretending that float32 ``log(count+10)`` can
    be inverted bit-exactly for very large counts.  Count inversion is needed
    only for the zero indicator, where rounding is exact and unambiguous.
    """
    log_value = np.asarray(log_predictive, dtype=np.float64).reshape(-1)
    observed_log = math.log(int(observed_count) + LOG_OFFSET)
    crps = transformed_crps(log_value, observed_log, IDENTITY_BETA_MAP)
    threshold = math.log(100 + LOG_OFFSET)
    twcrps = transformed_crps(
        np.maximum(log_value, threshold), max(observed_log, threshold),
        IDENTITY_BETA_MAP)
    recovered = np.rint(np.exp(log_value) - LOG_OFFSET)
    if not np.isfinite(recovered).all() or np.any(recovered < 0):
        raise RuntimeError("frozen reference log predictions are invalid counts")
    probability_zero = float(np.mean(recovered == 0))
    brier = float((probability_zero - float(observed_count == 0)) ** 2)
    return {
        "compound": float(crps + twcrps + 0.25 * brier),
        "crps": float(crps), "twcrps_at_100": float(twcrps),
        "brier_y_equals_zero": brier,
        "fixed_weights": {"crps": 1.0, "twcrps_at_100": 1.0,
                          "brier_y_equals_zero": 0.25},
    }


def _reference_event_score(
        total_log: np.ndarray, polygon_log: np.ndarray, total_observed: int,
        polygon_observed: np.ndarray, polygon_keep: np.ndarray,
) -> dict:
    total = _reference_marginal_score(total_log, total_observed)
    polygon = [_reference_marginal_score(
        polygon_log[:, column], int(polygon_observed[column]))
        for column in np.flatnonzero(polygon_keep)]
    mean_polygon = {key: float(np.mean([row[key] for row in polygon]))
                    for key in ("compound", "crps", "twcrps_at_100",
                                "brier_y_equals_zero")}
    return {
        "compound": float(0.5 * total["compound"]
                          + 0.5 * mean_polygon["compound"]),
        "total_component": total,
        "mean_polygon_component": mean_polygon,
        "fixed_total_polygon_weights": {
            "total": 0.5, "within_event_nonempty_polygon_mean": 0.5},
        "marginal_score": "CRPS + twCRPS@100 + 0.25*Brier(Y=0)",
        "crps_scale": "log(deaths+10)", "twcrps_threshold_count": 100,
        "n_scored_polygons": int(np.sum(polygon_keep)),
    }


def _test_audit(
        design_events, outcome_events, predictive: dict, maps: dict,
        reference_predictive: dict,
        *, pit_seed: int, bootstrap_seed: int, bootstrap_replicates: int,
) -> dict:
    test_design = [event for event in design_events if event.flag == "Test"]
    test_outcomes = [event for event in outcome_events if event.flag == "Test"]
    if not (len(test_design) == len(test_outcomes) == 57):
        raise RuntimeError("expected 57 final test events")
    if [event.event_id for event in test_design] != [
            event.event_id for event in test_outcomes]:
        raise RuntimeError("test design/outcome event order mismatch")
    event_keep = np.asarray([event.flag == "Test" for event in design_events])
    polygon_keep_global = np.concatenate([
        np.full(len(event.poly_cell_idx), event.flag == "Test", dtype=bool)
        for event in design_events])
    raw_total = predictive["raw_total_count"][:, event_keep]
    raw_polygon = predictive["raw_polygon_count"][:, polygon_keep_global]
    reference_total = reference_predictive["total_log"][:, event_keep]
    reference_polygon = reference_predictive["polygon_log"][:, polygon_keep_global]
    uniform = np.full(len(raw_total), 1 / len(raw_total))
    total_weight = predictive["total_rank_weight"]
    polygon_weight = predictive["polygon_rank_weight"]
    # Common random tie variables make identity-vs-identity PIT diagnostics
    # exactly equal rather than adding irrelevant Monte Carlo contrast noise.
    pit_identity_generator = np.random.default_rng(int(pit_seed))
    pit_selected_generator = np.random.default_rng(int(pit_seed))
    rows, polygon_offset = [], 0
    observed_total_for_hash, observed_polygon_for_hash = [], []
    large_residual = {"identity": [], "selected": [], "reference": []}
    for local, (design, outcome) in enumerate(zip(test_design, test_outcomes)):
        # First direct references to these test numeric fields occur here,
        # after the joint predictive has been atomically persisted and locked.
        total_y = float(outcome.total_mort)
        polygon_y = outcome.poly_obs.detach().cpu().numpy().astype(np.float64)
        if not np.isfinite(total_y) or total_y < 0 \
                or not np.isfinite(polygon_y).all() or np.any(polygon_y < 0):
            raise RuntimeError("test outcomes are not finite nonnegative counts")
        total_count = int(round(total_y))
        polygon_count = np.rint(polygon_y).astype(np.int64)
        if abs(total_y - total_count) > 1e-6 \
                or np.max(np.abs(polygon_y - polygon_count), initial=0) > 1e-6:
            raise RuntimeError("test outcomes are not integer death counts")
        observed_total_for_hash.append(total_count)
        observed_polygon_for_hash.append(polygon_count)
        n_polygon = len(design.poly_cell_idx)
        polygon_x = raw_polygon[:, polygon_offset:polygon_offset + n_polygon]
        reference_polygon_x = reference_polygon[
            :, polygon_offset:polygon_offset + n_polygon]
        polygon_offset += n_polygon
        keep = (~design.poly_empty).numpy()
        identity = event_equal_compound_score(
            raw_total[:, local], polygon_x, total_count, polygon_count,
            total_mapping=IDENTITY_BETA_MAP, polygon_mapping=IDENTITY_BETA_MAP,
            polygon_keep=keep)
        selected = event_equal_compound_score(
            raw_total[:, local], polygon_x, total_count, polygon_count,
            total_mapping=maps["total"], polygon_mapping=maps["polygon"],
            polygon_keep=keep)
        reference = _reference_event_score(
            reference_total[:, local], reference_polygon_x, total_count,
            polygon_count, keep)
        total_coverage_identity = central_coverage(
            raw_total[:, local], total_count, uniform)
        total_coverage_selected = central_coverage(
            raw_total[:, local], total_count, total_weight)
        polygon_coverage_identity, polygon_coverage_selected = {}, {}
        for level in (0.5, 0.8, 0.9, 0.95):
            key = f"central_{int(level * 100)}"
            values_identity, values_selected = [], []
            for column in np.flatnonzero(keep):
                values_identity.append(central_coverage(
                    polygon_x[:, column], polygon_count[column], uniform,
                    (level,))[key])
                values_selected.append(central_coverage(
                    polygon_x[:, column], polygon_count[column], polygon_weight,
                    (level,))[key])
            polygon_coverage_identity[key] = float(np.mean(values_identity))
            polygon_coverage_selected[key] = float(np.mean(values_selected))
        total_pit_identity = weighted_randomized_pit(
            raw_total[:, local], total_count, uniform, pit_identity_generator)
        total_pit_selected = weighted_randomized_pit(
            raw_total[:, local], total_count, total_weight,
            pit_selected_generator)
        polygon_pit_identity, polygon_pit_selected = [], []
        for column in np.flatnonzero(keep):
            polygon_pit_identity.append(weighted_randomized_pit(
                polygon_x[:, column], polygon_count[column], uniform,
                pit_identity_generator))
            polygon_pit_selected.append(weighted_randomized_pit(
                polygon_x[:, column], polygon_count[column], polygon_weight,
                pit_selected_generator))
        if total_count >= 100:
            observed_log = math.log(total_count + LOG_OFFSET)
            large_residual["identity"].append(observed_log - math.log(
                weighted_quantile(raw_total[:, local], 0.5, uniform)
                + LOG_OFFSET))
            large_residual["selected"].append(observed_log - math.log(
                weighted_quantile(raw_total[:, local], 0.5, total_weight)
                + LOG_OFFSET))
            large_residual["reference"].append(
                observed_log - weighted_quantile(
                    reference_total[:, local], 0.5,
                    np.full(len(reference_total), 1 / len(reference_total))))
        rows.append({
            "test_event_local": local, "event_id": int(design.event_id),
            "identity": identity, "selected": selected, "reference": reference,
            "total_coverage_identity": total_coverage_identity,
            "total_coverage_selected": total_coverage_selected,
            "polygon_coverage_identity": polygon_coverage_identity,
            "polygon_coverage_selected": polygon_coverage_selected,
            "total_pit_identity": total_pit_identity,
            "total_pit_selected": total_pit_selected,
            "mean_polygon_pit_identity": float(np.mean(polygon_pit_identity)),
            "mean_polygon_pit_selected": float(np.mean(polygon_pit_selected)),
            "n_nonempty_polygons": int(keep.sum()),
        })
    if polygon_offset != raw_polygon.shape[1]:
        raise AssertionError("test polygon scoring did not consume every test column")
    paths = {
        "compound": ("compound",),
        "total_block": ("total_component", "compound"),
        "total_crps": ("total_component", "crps"),
        "total_twcrps100": ("total_component", "twcrps_at_100"),
        "total_brier0": ("total_component", "brier_y_equals_zero"),
        "polygon_block": ("mean_polygon_component", "compound"),
        "polygon_crps": ("mean_polygon_component", "crps"),
        "polygon_twcrps100": ("mean_polygon_component", "twcrps_at_100"),
        "polygon_brier0": ("mean_polygon_component", "brier_y_equals_zero"),
    }
    coverage = {}
    for key in ("central_50", "central_80", "central_90", "central_95"):
        coverage[key] = {
            "total_identity": float(np.mean([
                row["total_coverage_identity"][key] for row in rows])),
            "total_selected": float(np.mean([
                row["total_coverage_selected"][key] for row in rows])),
            "event_equal_polygon_identity": float(np.mean([
                row["polygon_coverage_identity"][key] for row in rows])),
            "event_equal_polygon_selected": float(np.mean([
                row["polygon_coverage_selected"][key] for row in rows])),
        }
    return {
        "n_test_events": 57, "event_rows": rows,
        "proper_score_means": {
            "identity": _mean_score(rows, "identity"),
            "selected": _mean_score(rows, "selected"),
            "frozen_student_reference": _mean_score(rows, "reference")},
        "proper_score_paired_event_bootstrap": {
            "selected_minus_identity": paired_event_bootstrap(
                rows, paths, seed=bootstrap_seed,
                replicates=bootstrap_replicates),
            "selected_minus_frozen_student_reference": paired_event_bootstrap(
                rows, paths, seed=bootstrap_seed,
                replicates=bootstrap_replicates,
                minuend_root="selected", subtrahend_root="reference"),
        },
        "coverage": coverage,
        "pit": {
            "tie_seed": int(pit_seed),
            "mean_total_identity": float(np.mean([
                row["total_pit_identity"] for row in rows])),
            "mean_total_selected": float(np.mean([
                row["total_pit_selected"] for row in rows])),
            "event_equal_mean_polygon_identity": float(np.mean([
                row["mean_polygon_pit_identity"] for row in rows])),
            "event_equal_mean_polygon_selected": float(np.mean([
                row["mean_polygon_pit_selected"] for row in rows])),
        },
        "historical_outcome_selected_large_event_total_log_residual": {
            "selection": "observed test total death count >= 100",
            "residual_definition": "log(observed+10) - log(predictive_median+10)",
            "interpretation": (
                "descriptive outcome-selected diagnostic; not a bias estimate, "
                "not calibrated against zero, and no inferential CI is reported"),
            "n_events": len(large_residual["identity"]),
            "identity_mean": (float(np.mean(large_residual["identity"]))
                              if large_residual["identity"] else None),
            "selected_mean": (float(np.mean(large_residual["selected"]))
                              if large_residual["selected"] else None),
            "frozen_student_reference_mean": (
                float(np.mean(large_residual["reference"]))
                if large_residual["reference"] else None),
        },
        "test_outcome_hashes": {
            "total_count_sha256": array_sha256(np.asarray(
                observed_total_for_hash, dtype=np.int64)),
            "polygon_count_sha256": array_sha256(np.concatenate(
                observed_polygon_for_hash)),
        },
    }


def cpu_smoke() -> dict:
    generator = np.random.default_rng(16)
    matrix = generator.integers(0, 20, size=(101, 7), dtype=np.int64)
    identity = rank_remap(matrix, IDENTITY_BETA_MAP)
    if not np.array_equal(identity, matrix):
        raise AssertionError("identity rank remap changed the joint forecast")
    mapping = {"a": 0.7, "b": 1.4}
    remapped = rank_remap(matrix, mapping)
    for column in range(matrix.shape[1]):
        order = np.argsort(matrix[:, column], kind="stable")
        if np.any(np.diff(remapped[order, column]) < 0):
            raise AssertionError("rank remap failed empirical-copula monotonicity")
    weight = beta_rank_weights(len(matrix), mapping)
    if abs(weight.sum() - 1) > 1e-12:
        raise AssertionError("beta rank weights are not normalized")
    return {
        "passed": True, "identity_bit_exact": True,
        "rank_monotone_all_marginals": True,
        "rank_weight_sum": float(weight.sum()),
    }


def production(args) -> dict:
    if args.device != "cuda" or args.sim_device != "cuda" \
            or not torch.cuda.is_available():
        raise RuntimeError("Phase-16 production finalization is CUDA-only")
    if args.draws < 2 or args.test_bootstrap_replicates < 1_000:
        raise ValueError("finalization requires >=2 draws and >=1000 bootstraps")
    runtime_seeds = (args.posterior_seed, args.predictive_seed,
                     args.test_pit_seed, args.test_bootstrap_seed)
    if len(set(map(int, runtime_seeds))) != len(runtime_seeds):
        raise ValueError("posterior, predictive, PIT, and bootstrap seeds must differ")
    stage1, manifest, gate, checkpoint, directory = _verify_upstream(args)
    design_events, design_record = _load_redacted_design(manifest, stage1)
    reference_predictive, reference_provenance = _load_frozen_reference(
        args, design_events)
    polygon_context, total_context, observed, train_provenance = \
        _train_context_from_loo(manifest, design_events)
    maps = gate["selected_final_maps"]
    sources = _source_hashes()
    source_bundle = _bundle_sha(sources)
    gate_path = directory / "calpit_gate.json"
    gate_sha = file_sha256(gate_path)
    stage1_sha = file_sha256(OUTPUT_DIR / f"{args.name}_stage1.json")
    manifest_sha = file_sha256(directory / "manifest.json")
    final_root = OUTPUT_DIR / "phase16_final"
    output_directory = final_root / (
        f"{args.name}_pseed{args.posterior_seed}_predseed{args.predictive_seed}"
        f"_draws{args.draws}")
    output_directory.mkdir(parents=True, exist_ok=True)
    predictive_path = output_directory / "joint_predictive.npz"
    report_path = output_directory / "final_test_report.json"
    # The one-shot marker is model-global, not configuration-local: changing
    # a seed/draw count must not create another route to the same test labels.
    unlock_path = final_root / f"{args.name}_test_unlock.lock"
    if report_path.exists() or unlock_path.exists():
        raise RuntimeError(
            "Phase-16 final test was already unlocked; repeated evaluation is blocked")

    if not predictive_path.exists():
        # Source and checkpoint hashes were verified above. Torch 2.6 records
        # its inert TorchVersion metadata subclass in this trusted checkpoint.
        with torch.serialization.safe_globals([
                torch.torch_version.TorchVersion]):
            model = load_eventmask_model(
                design_events, args.name).to(args.device).eval()
        posterior_generator = torch.Generator(device="cpu").manual_seed(
            int(args.posterior_seed))
        posterior = model.sample_with_generator(
            args.draws, polygon_context[None].to(args.device),
            total_context[None].to(args.device), observed[None].to(args.device),
            posterior_generator)
        simulator = StudentTSimulator(design_events, device=args.sim_device)
        simulated = simulator.simulate(
            posterior, subset="All", seed=args.predictive_seed, log_scale=False)
        if not np.array_equal(
                simulated["event_index"].numpy(), np.arange(len(design_events))):
            raise RuntimeError("joint simulator returned an unexpected event order")
        raw_total = integer_counts(simulated["total"].numpy())
        raw_polygon = integer_counts(simulated["poly"].numpy())
        selected_total = rank_remap(raw_total, maps["total"])
        selected_polygon = rank_remap(raw_polygon, maps["polygon"])
        total_weight = beta_rank_weights(args.draws, maps["total"])
        polygon_weight = beta_rank_weights(args.draws, maps["polygon"])
        atomic_npz(
            predictive_path, posterior=posterior.numpy(),
            raw_total_count=raw_total, raw_polygon_count=raw_polygon,
            selected_total_count=selected_total,
            selected_polygon_count=selected_polygon,
            total_rank_weight=total_weight, polygon_rank_weight=polygon_weight,
            requested_draws=np.int64(args.draws),
            posterior_seed=np.int64(args.posterior_seed),
            predictive_seed=np.int64(args.predictive_seed),
            checkpoint_sha256=np.asarray(stage1["checkpoint"]["sha256"]),
            stage1_report_sha256=np.asarray(stage1_sha),
            loo_manifest_sha256=np.asarray(manifest_sha),
            calpit_gate_sha256=np.asarray(gate_sha),
            redacted_design_sha256=np.asarray(design_record["sha256"]),
            reference_polygon_sha256=np.asarray(
                reference_provenance["polygon_sha256"]),
            reference_total_sha256=np.asarray(
                reference_provenance["total_sha256"]),
            reference_meta_sha256=np.asarray(
                reference_provenance["meta_sha256"]),
            source_bundle_sha256=np.asarray(source_bundle),
            selected_total_map_a=np.asarray(float(maps["total"]["a"])),
            selected_total_map_b=np.asarray(float(maps["total"]["b"])),
            selected_polygon_map_a=np.asarray(float(maps["polygon"]["a"])),
            selected_polygon_map_b=np.asarray(float(maps["polygon"]["b"])),
            event_ids=np.asarray([event.event_id for event in design_events]),
            event_flags=np.asarray([event.flag for event in design_events]),
            polygons_per_event=np.asarray([
                len(event.poly_cell_idx) for event in design_events]),
            train_polygon_context_sha256=np.asarray(array_sha256(
                polygon_context.numpy())),
            train_total_context_sha256=np.asarray(array_sha256(total_context.numpy())),
            joint_rows_share_posterior_and_simulator_noise=np.bool_(True),
            stable_row_index_is_discrete_tie_breaker=np.bool_(True),
            joint_predictive_complete=np.bool_(True),
            test_numeric_outcomes_referenced=np.bool_(False))
    predictive_sha = file_sha256(predictive_path)
    n_events = len(design_events)
    n_polygons = sum(len(event.poly_cell_idx) for event in design_events)
    predictive = _validate_joint_forecast(
        predictive_path, draws=args.draws, n_events=n_events,
        n_polygons=n_polygons, checkpoint_sha=stage1["checkpoint"]["sha256"],
        stage1_sha=stage1_sha, manifest_sha=manifest_sha,
        gate_sha=gate_sha, design_sha=design_record["sha256"],
        source_bundle=source_bundle, posterior_seed=args.posterior_seed,
        predictive_seed=args.predictive_seed, maps=maps,
        polygon_context_sha=array_sha256(polygon_context.numpy()),
        total_context_sha=array_sha256(total_context.numpy()),
        expected_event_ids=np.asarray([
            event.event_id for event in design_events]),
        expected_event_flags=np.asarray([
            event.flag for event in design_events]),
        expected_polygons_per_event=np.asarray([
            len(event.poly_cell_idx) for event in design_events]),
        reference=reference_provenance)

    # Persistent, exclusive one-shot barrier.  If evaluation crashes after
    # this point, the marker remains and a manual provenance review is needed;
    # the script will never silently access the test labels again.
    unlock_payload = {
        "created_unix": time.time(), "joint_predictive_path": str(predictive_path),
        "joint_predictive_sha256": predictive_sha,
        "calpit_gate_sha256": gate_sha, "test_access_count_authorized": 1,
        "reference_polygon_sha256": reference_provenance["polygon_sha256"],
        "reference_total_sha256": reference_provenance["total_sha256"],
    }
    descriptor = os.open(
        unlock_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(unlock_payload, handle, sort_keys=True)
        handle.write("\n"); handle.flush(); os.fsync(handle.fileno())

    # First test-outcome deserialization and direct numeric access in stage 3.
    outcome_events = load_events_cached()
    if [(event.event_id, event.flag, len(event.poly_cell_idx))
        for event in outcome_events] != [
            (event.event_id, event.flag, len(event.poly_cell_idx))
            for event in design_events]:
        raise RuntimeError("unlocked outcome layout differs from redacted design")
    audit = _test_audit(
        design_events, outcome_events, predictive, maps, reference_predictive,
        pit_seed=args.test_pit_seed, bootstrap_seed=args.test_bootstrap_seed,
        bootstrap_replicates=args.test_bootstrap_replicates)
    report = {
        "phase": 16, "stage": "one-shot final test audit",
        "model": args.name, "beta_selected_on_train_only": gate["beta_selected"],
        "identity_fallback": gate["identity_fallback"],
        "selected_final_maps": maps,
        "sources": sources, "source_bundle_sha256": source_bundle,
        "upstream": {
            "checkpoint_sha256": stage1["checkpoint"]["sha256"],
            "stage1_report_sha256": stage1_sha,
            "loo_manifest_sha256": manifest_sha,
            "calpit_gate_sha256": gate_sha,
            "redacted_design_sha256": design_record["sha256"],
        },
        "train_conditioning": train_provenance,
        "frozen_student_reference": {
            **reference_provenance,
            "score_comparison_uses_same_one_shot_test_outcome_session": True,
            "monte_carlo_size_caveat": (
                "frozen reference has 1000 draws; Phase-16 has "
                f"{args.draws} draws, so their empirical-score Monte Carlo "
                "errors differ"),
        },
        "joint_predictive": {
            "path": str(predictive_path), "sha256": predictive_sha,
            "persisted_and_verified_before_test_outcome_deserialization": True,
            "selected_array_semantics": (
                "bit-exact raw physical simulator rows because identity was "
                "selected" if gate["identity_fallback"] else
                "stable-rank marginal beta transports; they preserve the "
                "empirical copula ordering but are not physical simulator "
                "rows and need not preserve total/polygon conservation"),
            "exact_marginal_beta_rank_weights_serialized": True,
            "draws": int(args.draws), "posterior_seed": int(args.posterior_seed),
            "predictive_seed": int(args.predictive_seed),
        },
        "test_unlock": {
            "path": str(unlock_path), "sha256": file_sha256(unlock_path),
            "exclusive_one_shot_marker_created_before_test_deserialization": True,
            "test_numeric_outcome_fields_used_in_one_evaluation_session": True,
        },
        "audit": audit,
        "repeated_test_caveat": (
            "The wider dissertation repository evaluated these 57 test events in "
            "earlier phases. This Phase-16 access is one-shot and untouched by its "
            "own fitting/selection, but the result is not a pristine confirmatory "
            "test of the overall research programme; confidence intervals are "
            "descriptive cluster-bootstrap intervals, not multiplicity-adjusted."),
    }
    atomic_json(report_path, report)
    return {**report, "report_path": str(report_path),
            "report_sha256": file_sha256(report_path)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="phase16_eventmask_student_s0")
    parser.add_argument("--forecast-seed", type=int, default=16_160)
    parser.add_argument("--loo-draws", type=int, default=2_000)
    parser.add_argument("--draws", type=int, default=2_000)
    parser.add_argument("--posterior-seed", type=int, default=16_360)
    parser.add_argument("--predictive-seed", type=int, default=16_460)
    parser.add_argument("--test-pit-seed", type=int, default=16_560)
    parser.add_argument("--test-bootstrap-seed", type=int, default=360_815)
    parser.add_argument("--test-bootstrap-replicates", type=int, default=10_000)
    parser.add_argument(
        "--reference-poly",
        default="outputs/phase11_npe_student_remote_paired_predictive_poly.parquet")
    parser.add_argument(
        "--reference-total",
        default="outputs/phase11_npe_student_remote_paired_predictive_total.parquet")
    parser.add_argument(
        "--reference-meta",
        default="outputs/phase11_npe_student_remote_paired_meta.json")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--sim-device", default="cuda")
    parser.add_argument("--cpu-smoke", action="store_true")
    args = parser.parse_args()
    if args.cpu_smoke:
        print(json.dumps(cpu_smoke(), indent=2, sort_keys=True))
        return
    result = production(args)
    print(json.dumps({
        "report_path": result["report_path"],
        "report_sha256": result["report_sha256"],
        "beta_selected_on_train_only": result["beta_selected_on_train_only"],
        "proper_score_means": result["audit"]["proper_score_means"],
        "large_event_residual": result["audit"][
            "historical_outcome_selected_large_event_total_log_residual"],
    }, indent=2))


if __name__ == "__main__":
    main()
