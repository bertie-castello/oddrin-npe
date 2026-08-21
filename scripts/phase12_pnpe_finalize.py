#!/usr/bin/env python3
"""Gate-guarded real-data finalization for a weighted Phase-12 Student-t NPE.

The gate and checkpoint hashes are verified before event objects or observed
outcomes are loaded.  A failed/missing/mismatched gate therefore cannot leak
real test outcomes into model or hyperparameter selection.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

from _common import (
    crps_ensemble,
    randomized_pit,
    tail_diagnostics,
    threshold_weighted_crps,
)
from npe_oddrin.config import CACHE_DIR, LOG_OFFSET, OUTPUT_DIR
from npe_oddrin.data import load_events_cached, observed_vectors
from npe_oddrin.npe import load_model
from npe_oddrin.robust_sim import StudentTSimulator
from npe_oddrin.weighted_npe import (
    EXPECTED_FIT_WEIGHT_SHA256,
    EXPECTED_PNPE_AUDIT_SHA256,
    EXPECTED_PNPE_NPZ_SHA256,
    EXPECTED_SPLIT_SHA256,
    EXPECTED_TRAIN_EVENT_X_FLOAT32_SHA256,
    EXPECTED_TRAIN_POLY_X_FLOAT32_SHA256,
    EXPECTED_VALIDATION_ROLE_SPLIT_SHA256,
    PNPE_VALIDATION_ROLE_SPLIT_SEED,
    file_sha256,
    sample_with_generator,
)


def _atomic_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    os.replace(tmp, path)


def _atomic_npz(path: Path, **arrays) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(tmp, path)


def verify_gate_before_observed_data(name: str, gate_path: Path) -> dict:
    """Fail closed before callers load event objects or observed tensors."""

    if not gate_path.exists():
        raise ValueError(f"missing validation/local-SBC gate: {gate_path}")
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    if gate.get("schema_version") != 1:
        raise ValueError("unsupported or missing gate schema version")
    if gate.get("name") != name:
        raise ValueError("gate model name mismatch")
    if gate.get("overall_passed") is not True \
            or gate.get("finalization_authorized") is not True:
        raise ValueError("validation/local-SBC gate did not pass")
    outcome_provenance = gate.get("outcome_provenance", {})
    required_isolation = {
        "legacy_event_design_objects_loaded": True,
        "legacy_event_schema_contains_observed_outcome_fields": True,
        "outcome_fields_replaced_by_nan_sentinels_before_design_or_model_use": True,
        "direct_observed_outcome_values_referenced_by_trainer": False,
        "direct_observed_outcome_values_used_by_trainer": False,
        "direct_test_outcome_values_used_by_trainer": False,
        "observed_vectors_called_by_trainer": False,
        "rf_artifact_intentionally_localized_using_train_observation": True,
        "rf_artifact_uses_test_outcomes": False,
    }
    for key, expected_value in required_isolation.items():
        if outcome_provenance.get(key) is not expected_value:
            raise ValueError(
                f"training gate outcome-provenance field {key} is invalid")
    role_split = gate.get("validation_role_split", {})
    required_split_flags = {
        "assignment_uses_theta": False,
        "assignment_uses_outcomes_or_summaries": False,
        "assignment_uses_weights": False,
        "weights_subset_and_renormalized_after_assignment": True,
        "disjoint": True,
        "full_parent_cover": True,
        "calibration_unused_for_early_stopping": True,
    }
    for key, expected_value in required_split_flags.items():
        if role_split.get(key) is not expected_value:
            raise ValueError(f"validation-role split field {key} is invalid")
    role_sizes = (
        role_split.get("parent_n"), role_split.get("n_early_stopping"),
        role_split.get("n_calibration"))
    if role_sizes != (12288, 6144, 6144):
        raise ValueError("validation-role split sizes are not preregistered")
    if role_split.get("seed") != PNPE_VALIDATION_ROLE_SPLIT_SEED \
            or role_split.get("roles_split_sha256") \
            != EXPECTED_VALIDATION_ROLE_SPLIT_SHA256:
        raise ValueError("validation-role split identity is not preregistered")
    for key in (
            "early_stopping_index_sha256", "calibration_index_sha256",
            "early_stopping_weight_sha256", "calibration_weight_sha256",
            "roles_split_sha256"):
        value = role_split.get(key)
        if not isinstance(value, str) or len(value) != 64:
            raise ValueError(f"validation-role split hash {key} is malformed")
    bank_alignment = gate.get("bank_outcome_alignment", {})
    expected_raw_outcomes = {
        "event_x_float32_sha256": EXPECTED_TRAIN_EVENT_X_FLOAT32_SHA256,
        "poly_x_float32_sha256": EXPECTED_TRAIN_POLY_X_FLOAT32_SHA256,
        "exact_raw_outcome_identity": True,
    }
    for key, expected_value in expected_raw_outcomes.items():
        if bank_alignment.get(key) != expected_value:
            raise ValueError(f"raw bank outcome identity field {key} is invalid")
    if bank_alignment.get("summary_numerical_alignment", {}).get(
            "within_declared_tolerance") is not True:
        raise ValueError("bank compact summaries exceeded declared tolerance")
    artifact = gate.get("artifact", {})
    expected = {
        "npz_sha256": EXPECTED_PNPE_NPZ_SHA256,
        "audit_sha256": EXPECTED_PNPE_AUDIT_SHA256,
        "split_sha256": EXPECTED_SPLIT_SHA256,
        "fit_weight_sha256": EXPECTED_FIT_WEIGHT_SHA256,
        "weight_tag": "ess0250",
    }
    for key, value in expected.items():
        if artifact.get(key) != value:
            raise ValueError(f"gate artifact field {key} is not preregistered")
    checkpoint = Path(gate["checkpoint"]["path"])
    expected_checkpoint = (CACHE_DIR / f"{name}.pt").resolve()
    if checkpoint.resolve() != expected_checkpoint:
        raise ValueError("gate checkpoint path mismatch")
    actual_sha = file_sha256(checkpoint)
    if actual_sha != gate["checkpoint"]["sha256"]:
        raise ValueError("checkpoint changed after validation/local SBC")
    package_dir = Path(__file__).resolve().parent.parent / "npe_oddrin"
    semantic_sources = {
        "weighted_module_sha256": package_dir / "weighted_npe.py",
        "npe_module_sha256": package_dir / "npe.py",
        "embedding_module_sha256": package_dir / "embedding.py",
        "flows_module_sha256": package_dir / "flows.py",
    }
    recorded_sources = gate.get("source_hashes", {})
    for label, source_path in semantic_sources.items():
        if file_sha256(source_path) != recorded_sources.get(label):
            raise ValueError(
                f"posterior implementation source {label} changed after "
                "validation/local SBC")
    return gate


def _metrics(y: np.ndarray, prediction: np.ndarray, mask: np.ndarray,
             *, pit_seed: int) -> dict:
    yv, pred = np.asarray(y)[mask], np.asarray(prediction)[:, mask]
    median = np.median(pred, axis=0)
    residual = yv - median
    pit = randomized_pit(yv, pred, seed=pit_seed)
    observed_large = yv > np.log(100.0 + LOG_OFFSET)
    tail = tail_diagnostics(yv, pred, seed=pit_seed)
    return {
        "n": int(len(yv)),
        "crps": float(crps_ensemble(yv, pred).mean()),
        "threshold_weighted_crps_100": float(
            threshold_weighted_crps(yv, pred, 100).mean()),
        "mean_observed_minus_predictive_median_log": float(residual.mean()),
        "fraction_observed_above_predictive_median": float((residual > 0).mean()),
        "randomized_pit_90_coverage": float(
            np.mean((pit >= 0.05) & (pit <= 0.95))),
        "observed_gt100_outcome_selected_descriptive": {
            "n": int(observed_large.sum()),
            "mean_residual": (float(residual[observed_large].mean())
                              if observed_large.any() else None),
            "fraction_above_median": (
                float((residual[observed_large] > 0).mean())
                if observed_large.any() else None),
        },
        "forecast_risk_and_proper_tail": tail,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="npe_student_pnpe25_s0")
    parser.add_argument("--gate", type=Path, default=None)
    parser.add_argument("--posterior-draws", type=int, default=2000)
    parser.add_argument("--predictive-draws", type=int, default=1000)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if torch.device(args.device).type != "cuda":
        raise SystemExit("production finalization is CUDA-only")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA finalization requested but unavailable")
    gate_path = args.gate or OUTPUT_DIR / f"phase12_{args.name}_gate.json"

    # This is intentionally the first substantive action.  No event/outcome
    # loader is called above this line.
    gate = verify_gate_before_observed_data(args.name, gate_path)
    streams = gate["rng_streams"]
    posterior_seed = int(streams["final_evaluation_reserved"])
    predictive_seed = posterior_seed + 1_000_003
    if predictive_seed in set(int(value) for value in streams.values()):
        raise AssertionError("final predictive seed collides with a training stream")

    events = load_events_cached()
    log_total, log_poly, _, _, train_event, train_polygon = observed_vectors(events)
    model = load_model(events, args.name)
    posterior_generator = torch.Generator(device="cpu")
    posterior_generator.manual_seed(posterior_seed)
    posterior = sample_with_generator(
        model, args.posterior_draws, log_poly[train_polygon][None, :],
        log_total[train_event][None, :], posterior_generator,
        device=args.device).cpu()
    n_predictive = min(args.predictive_draws, len(posterior))
    simulator = StudentTSimulator(events, device=args.device)
    predictive = simulator.simulate(
        posterior[:n_predictive], subset="All", seed=predictive_seed)

    output_npz = OUTPUT_DIR / f"phase12_{args.name}_final.npz"
    output_json = OUTPUT_DIR / f"phase12_{args.name}_final.json"
    _atomic_npz(
        output_npz, posterior=posterior.numpy(),
        predictive_total=predictive["total"].numpy(),
        predictive_poly=predictive["poly"].numpy())
    metric = {
        "total_train": _metrics(
            log_total.numpy(), predictive["total"].numpy(),
            train_event.numpy(), pit_seed=posterior_seed + 11),
        "total_test": _metrics(
            log_total.numpy(), predictive["total"].numpy(),
            ~train_event.numpy(), pit_seed=posterior_seed + 12),
        "polygon_train": _metrics(
            log_poly.numpy(), predictive["poly"].numpy(),
            train_polygon.numpy(), pit_seed=posterior_seed + 13),
        "polygon_test": _metrics(
            log_poly.numpy(), predictive["poly"].numpy(),
            ~train_polygon.numpy(), pit_seed=posterior_seed + 14),
    }
    report = {
        "schema_version": 1, "name": args.name,
        "gate": {"path": str(gate_path.resolve()),
                 "sha256": file_sha256(gate_path),
                 "checkpoint_sha256": gate["checkpoint"]["sha256"],
                 "verified_before_loading_observed_data": True},
        "posterior_identity": gate["posterior_identity"],
        "observed_vectors_called_only_after_gate_in_finalizer": True,
        "direct_test_outcome_values_used_only_for_final_metrics": True,
        "training_outcome_provenance": gate["outcome_provenance"],
        "posterior_seed": posterior_seed,
        "predictive_simulator_seed": predictive_seed,
        "evaluation_streams_distinct": True,
        "source_hashes": {
            "finalizer_sha256": file_sha256(Path(__file__).resolve()),
            "weighted_module_sha256": file_sha256(
                Path(__file__).resolve().parent.parent
                / "npe_oddrin" / "weighted_npe.py"),
        },
        "posterior_draws": int(len(posterior)),
        "predictive_draws": int(n_predictive),
        "metrics": metric,
        "artifact": {"path": str(output_npz.resolve()),
                     "sha256": file_sha256(output_npz)},
    }
    _atomic_json(output_json, report)
    print(f"finalized {args.name}: {output_json}")


if __name__ == "__main__":
    main()
