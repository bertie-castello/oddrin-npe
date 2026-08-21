#!/usr/bin/env python3
"""Write a score-free Phase-26 PNPE forecast after all frozen gates pass.

Gate and source identities are checked before event objects are loaded.  After
authorization, only the observed *training* counts are read for conditioning;
test outcomes are not read or scored.  The output is a raw-count joint forecast
for the separate frozen evaluation pipeline, preserving forecast-before-score.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from npe_oddrin.config import CACHE_DIR, LOG_OFFSET, OUTPUT_DIR
from npe_oddrin.data import load_events_cached
from npe_oddrin.npe import load_model
from npe_oddrin.robust_sim import StudentTSimulator
from npe_oddrin.weighted_npe26 import (
    EXPECTED_PHASE26_AUDIT_SHA256,
    EXPECTED_PHASE26_NPZ_SHA256,
    EXPECTED_PHASE26_RAW_FIT_WEIGHT_SHA256,
    EXPECTED_PHASE26_SPLIT_SHA256,
    EXPECTED_PHASE26_THETA_SHA256,
    EXPECTED_PHASE26_TRAIN_EVENT_X_FLOAT32_SHA256,
    EXPECTED_PHASE26_TRAIN_POLY_X_FLOAT32_SHA256,
    EXPECTED_PHASE26_VALIDATION_ROLE_SPLIT_SHA256,
    file_sha256,
    sample_with_generator,
)


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    os.replace(tmp, path)


def _atomic_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(tmp, path)


def verify_gate_before_event_load(name: str, gate_path: Path) -> dict:
    """Fail closed without deserializing any observed event object."""

    if not gate_path.exists():
        raise ValueError(f"missing Phase-26 gate: {gate_path}")
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    if gate.get("schema_version") != 2 or gate.get("phase") != 26:
        raise ValueError("unsupported Phase-26 gate schema")
    if gate.get("name") != name:
        raise ValueError("gate model-name mismatch")
    if gate.get("overall_passed") is not True \
            or gate.get("finalization_authorized") is not True:
        raise ValueError("Phase-26 simulation-only gates did not pass")
    if gate.get("all_gates_use_only_simulation_bank_pairs") is not True:
        raise ValueError("gate lacks simulation-only provenance")
    if gate.get("validation_gate", {}).get("passed") is not True \
            or gate.get("simulation_context_gate", {}).get("passed") is not True \
            or gate.get("local_weighted_pair_sbc", {}).get("gate", {}).get(
                "passed") is not True \
            or gate.get("strong_local_sbc_gate", {}).get("passed") is not True:
        raise ValueError("one or more required Phase-26 gates is not passing")
    if gate["simulation_context_gate"].get("uses_real_outcomes") is not False:
        raise ValueError("context gate provenance is invalid")

    provenance = gate.get("outcome_provenance", {})
    required_provenance = {
        "outcome_fields_replaced_by_nan_sentinels_before_design_or_model_use": True,
        "direct_observed_outcome_values_used_by_trainer": False,
        "direct_test_outcome_values_used_by_trainer": False,
        "observed_vectors_called_by_trainer": False,
        "rf_artifact_intentionally_localized_using_train_observation": True,
        "rf_artifact_uses_test_outcomes": False,
    }
    for key, expected in required_provenance.items():
        if provenance.get(key) is not expected:
            raise ValueError(f"gate outcome-provenance field {key} is invalid")

    roles = gate.get("validation_role_split", {})
    if (roles.get("parent_n"), roles.get("n_early_stopping"),
            roles.get("n_calibration")) != (12_288, 6_144, 6_144):
        raise ValueError("validation-role sizes are not frozen")
    if roles.get("roles_split_sha256") \
            != EXPECTED_PHASE26_VALIDATION_ROLE_SPLIT_SHA256:
        raise ValueError("validation-role identity is not frozen")
    required_role_flags = {
        "assignment_uses_theta": False,
        "assignment_uses_outcomes_or_summaries": False,
        "assignment_uses_weights": False,
        "disjoint": True, "full_parent_cover": True,
        "calibration_unused_for_early_stopping": True,
    }
    for key, expected in required_role_flags.items():
        if roles.get(key) is not expected:
            raise ValueError(f"validation-role field {key} is invalid")

    artifact = gate.get("artifact", {})
    expected_artifact = {
        "npz_sha256": EXPECTED_PHASE26_NPZ_SHA256,
        "audit_sha256": EXPECTED_PHASE26_AUDIT_SHA256,
        "split_sha256": EXPECTED_PHASE26_SPLIT_SHA256,
        "theta_sha256": EXPECTED_PHASE26_THETA_SHA256,
        "raw_fit_weight_sha256": (
            EXPECTED_PHASE26_RAW_FIT_WEIGHT_SHA256),
        "weight_tag": "ess0250",
    }
    for key, expected in expected_artifact.items():
        if artifact.get(key) != expected:
            raise ValueError(f"gate artifact field {key} is not frozen")
    normalization = artifact.get("fit_weight_normalization_audit", {})
    if normalization.get("all_numerical_normalization_checks_passed") is not True \
            or normalization.get(
                "derived_normalized_hash_is_not_an_authorization_condition") is not True:
        raise ValueError("fit-weight numerical normalization audit is invalid")
    required_checks = normalization.get("normalization_checks", {})
    if not required_checks or not all(value is True
                                      for value in required_checks.values()):
        raise ValueError("one or more fit-weight normalization checks failed")
    alignment = gate.get("bank_outcome_alignment", {})
    if alignment.get("event_x_float32_sha256") \
            != EXPECTED_PHASE26_TRAIN_EVENT_X_FLOAT32_SHA256 \
            or alignment.get("poly_x_float32_sha256") \
            != EXPECTED_PHASE26_TRAIN_POLY_X_FLOAT32_SHA256 \
            or alignment.get("exact_raw_outcome_identity") is not True \
            or alignment.get("summary_numerical_alignment", {}).get(
                "within_declared_tolerance") is not True:
        raise ValueError("gate bank-outcome alignment is invalid")

    checkpoint = Path(gate.get("checkpoint", {}).get("path", ""))
    if checkpoint.resolve() != (CACHE_DIR / f"{name}.pt").resolve():
        raise ValueError("checkpoint path mismatch")
    if file_sha256(checkpoint) != gate["checkpoint"].get("sha256"):
        raise ValueError("checkpoint changed after simulation-only gates")
    package = Path(__file__).resolve().parent.parent / "npe_oddrin"
    semantic_sources = {
        "phase26_weighted_module_sha256": package / "weighted_npe26.py",
        "base_weighted_module_sha256": package / "weighted_npe.py",
        "npe_module_sha256": package / "npe.py",
        "embedding_module_sha256": package / "embedding.py",
        "flows_module_sha256": package / "flows.py",
    }
    recorded = gate.get("source_hashes", {})
    for label, path in semantic_sources.items():
        if file_sha256(path) != recorded.get(label):
            raise ValueError(f"posterior source {label} changed after gating")
    return gate


def _training_observation_and_redacted_design():
    """Read train counts only; replace every outcome before model construction."""

    loaded = load_events_cached()
    train = [item for item in loaded if item.flag == "Train"]
    log_total = torch.log(torch.tensor(
        [float(item.total_mort) for item in train]) + LOG_OFFSET)
    log_poly = torch.cat([
        torch.log(item.poly_obs + LOG_OFFSET) for item in train])
    events = [replace(
        item, total_mort=float("nan"),
        poly_obs=torch.full(
            (len(item.poly_cell_idx),), float("nan"), dtype=item.pop.dtype),
    ) for item in loaded]
    del loaded, train
    return log_total, log_poly, events


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="phase26_pnpe25_pod_s0")
    parser.add_argument("--gate", type=Path, default=None)
    parser.add_argument("--posterior-draws", type=int, default=4_096)
    parser.add_argument("--replicates", type=int, default=2)
    parser.add_argument("--draws-per-replicate", type=int, default=2_048)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if torch.device(args.device).type != "cuda" or not torch.cuda.is_available():
        raise SystemExit("Phase-26 finalization is CUDA-only")
    if args.replicates != 2 or args.draws_per_replicate != 2_048 \
            or args.posterior_draws < args.replicates * args.draws_per_replicate:
        raise SystemExit("frozen forecast requires 2 x 2,048 joint draws")
    gate_path = args.gate or OUTPUT_DIR / f"phase26_{args.name}_gate.json"

    # No event object or observed tensor is loaded before this complete check.
    gate = verify_gate_before_event_load(args.name, gate_path)
    streams = gate["rng_streams"]
    posterior_seed = int(streams["final_evaluation_reserved"])
    predictive_seeds = [posterior_seed + 1_000_003 + i * 10_007
                        for i in range(args.replicates)]
    if set(predictive_seeds) & set(int(x) for x in streams.values()):
        raise AssertionError("forecast RNG stream collides with training")

    log_total, log_poly, events = _training_observation_and_redacted_design()
    model = load_model(events, args.name)
    posterior = sample_with_generator(
        model, args.posterior_draws, log_poly[None, :], log_total[None, :],
        torch.Generator(device="cpu").manual_seed(posterior_seed),
        device=args.device).cpu()
    simulator = StudentTSimulator(events, device=args.device)
    total, poly = [], []
    for replicate, seed in enumerate(predictive_seeds):
        start = replicate * args.draws_per_replicate
        stop = start + args.draws_per_replicate
        draw = simulator.simulate(
            posterior[start:stop], subset="All", seed=seed, log_scale=False)
        total.append(torch.round(draw["total"]).to(torch.int64).numpy())
        poly.append(torch.round(draw["poly"]).to(torch.int64).numpy())
    predictive_total = np.stack(total)
    predictive_poly = np.stack(poly)

    output_npz = OUTPUT_DIR / f"phase26_{args.name}_forecast.npz"
    output_json = OUTPUT_DIR / f"phase26_{args.name}_forecast.json"
    _atomic_npz(
        output_npz, posterior=posterior.numpy(),
        predictive_total=predictive_total, predictive_poly=predictive_poly,
        predictive_seeds=np.asarray(predictive_seeds, dtype=np.int64))
    report = {
        "schema_version": 1, "phase": 26, "name": args.name,
        "role": "score-free joint raw-count forecast",
        "gate": {"path": str(gate_path.resolve()),
                 "sha256": file_sha256(gate_path),
                 "checkpoint_sha256": gate["checkpoint"]["sha256"],
                 "verified_before_loading_event_objects": True},
        "conditioning_uses_observed_train_counts_only": True,
        "numeric_test_outcomes_accessed": False,
        "numeric_test_outcomes_scored": False,
        "forecast_written_before_any_test_score": True,
        "posterior_seed": posterior_seed,
        "predictive_seeds": predictive_seeds,
        "rng_streams_distinct": True,
        "posterior_draws": int(len(posterior)),
        "predictive_shape_total": list(predictive_total.shape),
        "predictive_shape_poly": list(predictive_poly.shape),
        "predictive_dtype": "int64 raw counts",
        "artifact": {"path": str(output_npz.resolve()),
                     "sha256": file_sha256(output_npz)},
        "source_hashes": {
            "finalizer_sha256": file_sha256(Path(__file__).resolve()),
            "phase26_weighted_module_sha256": file_sha256(
                Path(__file__).resolve().parent.parent
                / "npe_oddrin" / "weighted_npe26.py")},
    }
    _atomic_json(output_json, report)
    print(f"wrote score-free forecast {output_json}")


if __name__ == "__main__":
    main()
