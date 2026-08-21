#!/usr/bin/env python3
"""Train the canonical-pod, 25%-ESS PNPE behind simulation-only gates.

The RF artifact is allowed to depend on the observed *training* summary.  This
trainer itself receives only NaN-redacted event design objects and frozen
simulator-bank pairs.  Real test outcomes are never loaded or scored here.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from npe_oddrin import simbank
from npe_oddrin.config import CACHE_DIR, OUTPUT_DIR
from npe_oddrin.data import load_events_cached
from npe_oddrin.flows import ParamTransform
from npe_oddrin.npe import NPEModel, save_model
from npe_oddrin.precondition import build_pilot_design, compact_outcome_summaries, sha256_array
from npe_oddrin.robust_sim import StudentTPrior
from npe_oddrin.weighted_npe26 import (
    EXPECTED_PHASE26_SUMMARY_SHA256,
    PHASE26_CONTEXT_PERMUTATION_SEED,
    file_sha256,
    load_phase26_preconditioning,
    local_weighted_pair_sbc,
    phase26_validation_roles,
    sample_with_generator,
    screen_cross_split_duplicates,
    student_bounds,
    strong_local_sbc_gate,
    summary_alignment_diagnostics,
    train_weighted_npe,
    verify_phase26_raw_train_outcomes,
    weighted_context_dependence_gate,
)


PHASE26_DIR = OUTPUT_DIR / "pnpe_rf"
DEFAULT_NPZ = PHASE26_DIR / "phase26_pnpe_rf_podbank_weights.npz"
DEFAULT_AUDIT = PHASE26_DIR / "phase26_pnpe_rf_podbank_audit.json"
DEFAULT_BANK = CACHE_DIR / "simbank_t"
SEED_OFFSETS = {
    "initialisation": 0,
    "weighted_sampling": 1_000_003,
    "minibatch_order": 2_000_033,
    "validation_pair_selection": 3_000_077,
    "posterior_base_noise": 4_000_091,
    "final_evaluation_reserved": 5_000_099,
}


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    os.replace(tmp, path)


def _stream_seeds(seed: int) -> dict[str, int]:
    streams = {name: int(seed) + offset for name, offset in SEED_OFFSETS.items()}
    if len(set(streams.values())) != len(streams):
        raise AssertionError("RNG stream seeds are not distinct")
    return streams


def _train_axes(events) -> tuple[np.ndarray, np.ndarray]:
    event = np.asarray([item.flag == "Train" for item in events], dtype=bool)
    polygon = np.concatenate([
        np.full(len(item.poly_cell_idx), item.flag == "Train", dtype=bool)
        for item in events])
    return event, polygon


def _load_outcome_redacted_event_design():
    loaded = load_events_cached()
    events = [replace(
        item, total_mort=float("nan"),
        poly_obs=torch.full(
            (len(item.poly_cell_idx),), float("nan"), dtype=item.pop.dtype),
    ) for item in loaded]
    del loaded
    if not all(math.isnan(item.total_mort)
               and bool(torch.isnan(item.poly_obs).all()) for item in events):
        raise AssertionError("event outcome redaction failed")
    return events, {
        "legacy_event_design_objects_loaded": True,
        "legacy_event_schema_contains_observed_outcome_fields": True,
        "outcome_fields_replaced_by_nan_sentinels_before_design_or_model_use": True,
        "polygon_count_taken_from_fixed_polygon_cell_design": True,
        "direct_observed_outcome_values_referenced_by_trainer": False,
        "direct_observed_outcome_values_used_by_trainer": False,
        "direct_test_outcome_values_used_by_trainer": False,
        "observed_vectors_called_by_trainer": False,
        "rf_artifact_intentionally_localized_using_train_observation": True,
        "rf_artifact_uses_test_outcomes": False,
    }


def _verify_bank_outcome_alignment(events, event_x, poly_x, frozen,
                                   *, chunk_size: int = 512) -> dict:
    design = build_pilot_design(events)
    if event_x.shape != (len(frozen.theta), design.n_train_events):
        raise ValueError("loaded bank train-event axes do not match pilot design")
    if poly_x.shape != (len(frozen.theta), design.n_train_polygons):
        raise ValueError("loaded bank train-polygon axes do not match pilot design")
    raw_identity = verify_phase26_raw_train_outcomes(event_x, poly_x)
    blocks, names = [], None
    for start in range(0, len(frozen.theta), int(chunk_size)):
        stop = min(start + int(chunk_size), len(frozen.theta))
        block, block_names = compact_outcome_summaries(
            event_x[start:stop].numpy(), poly_x[start:stop].numpy(), design)
        if names is None:
            names = block_names
        elif names != block_names:
            raise AssertionError("pilot summary schema changed between blocks")
        blocks.append(block)
    summaries = np.concatenate(blocks, axis=0)
    expected_names = tuple(frozen.audit.get("summary", {}).get("names", ()))
    if names != expected_names:
        raise ValueError("loaded bank summary schema disagrees with RF audit")
    if sha256_array(frozen.summaries) != EXPECTED_PHASE26_SUMMARY_SHA256:
        raise ValueError("frozen compact-summary identity drift")
    numerical = summary_alignment_diagnostics(summaries, frozen.summaries)
    return {
        **raw_identity,
        "verification": (
            "exact raw aligned tensors plus schema-exact, tolerance-checked "
            "compact summary recomputation"),
        "n_rows": int(len(summaries)),
        "n_summary_features": int(summaries.shape[1]),
        "recomputed_summary_sha256": sha256_array(summaries),
        "frozen_summary_sha256": sha256_array(frozen.summaries),
        "summary_numerical_alignment": numerical,
        "exact_outcome_row_and_axis_alignment": True,
    }


def _cpu_smoke() -> None:
    """Exercise the new lock layer, weighted trainer and context gate on CPU."""

    frozen = load_phase26_preconditioning(DEFAULT_NPZ, DEFAULT_AUDIT)
    roles = phase26_validation_roles(frozen)
    if len(roles.calibration_index) != 6_144:
        raise AssertionError("Phase-26 validation role smoke failed")
    events, _ = _load_outcome_redacted_event_design()
    train_event, train_polygon = _train_axes(events)
    n = 80
    torch.manual_seed(26026001)
    theta = StudentTPrior().sample(n)
    generator = torch.Generator(device="cpu").manual_seed(26026002)
    event_x = torch.randn(n, int(train_event.sum()), generator=generator)
    poly_x = torch.randn(n, int(train_polygon.sum()), generator=generator)
    fit, validation = np.arange(64), np.arange(64, 80)
    fit_weights = np.linspace(1, 3, len(fit), dtype=np.float64)
    val_weights = np.linspace(1, 2, len(validation), dtype=np.float64)
    torch.manual_seed(26026003)
    model = NPEModel(
        events, subset="Train", use_poly=True, d_ctx=16, n_layers=2,
        n_bins=4, hidden=32, dim=13,
        transform=ParamTransform(13, student_bounds()))
    history, _ = train_weighted_npe(
        model, theta, poly_x, event_x, fit, validation,
        fit_weights, val_weights, device="cpu", sampling_seed=26026004,
        minibatch_seed=26026005, batch_size=16, draws_per_epoch=32,
        max_epochs=1, patience=1, verbose=False)
    if not np.isfinite(history["best_validation"]):
        raise AssertionError("weighted training smoke produced non-finite loss")
    gate = weighted_context_dependence_gate(
        model, theta, poly_x, event_x, validation, val_weights,
        seed=26026006, max_rows=8, minimum_margin=-1e9, device="cpu")
    if not gate["finite"]:
        raise AssertionError("context-gate smoke was non-finite")
    posterior = sample_with_generator(
        model, 8, poly_x[:1], event_x[:1],
        torch.Generator(device="cpu").manual_seed(26026007), device="cpu")
    if posterior.shape != (8, 13) or not torch.isfinite(posterior).all():
        raise AssertionError("posterior smoke failed")
    print("phase26 canonical-pod PNPE CPU smoke PASS")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="phase26_pnpe25_pod_s0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--artifact", type=Path, default=DEFAULT_NPZ)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--bank-dir", type=Path, default=DEFAULT_BANK)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--n-sbc", type=int, default=200)
    parser.add_argument("--n-posterior", type=int, default=600)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cpu-smoke", action="store_true")
    args = parser.parse_args()
    if args.cpu_smoke:
        _cpu_smoke()
        return
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise SystemExit("production Phase-26 PNPE training is CUDA-only")
    if args.n_sbc < 64 or args.n_posterior < 128:
        raise SystemExit("production gates require --n-sbc >=64 and --n-posterior >=128")

    streams = _stream_seeds(args.seed)
    frozen = load_phase26_preconditioning(args.artifact, args.audit)
    roles = phase26_validation_roles(frozen)
    duplicates = screen_cross_split_duplicates(
        frozen.theta, frozen.summaries, frozen.fit_index,
        frozen.validation_index)
    events, outcome_provenance = _load_outcome_redacted_event_design()
    train_event, train_polygon = _train_axes(events)
    bank = simbank.load(len(frozen.theta), bank_dir=args.bank_dir)
    bank_theta64 = bank["theta"].numpy().astype(np.float64)
    if sha256_array(bank_theta64) != frozen.theta_sha256 \
            or not np.array_equal(bank_theta64, frozen.theta):
        raise ValueError("Student-t bank theta is not the frozen pod artifact")
    theta = bank["theta"]
    event_x = bank["total"][:, torch.as_tensor(train_event)]
    poly_x = bank["poly"][:, torch.as_tensor(train_polygon)]
    del bank
    bank_alignment = _verify_bank_outcome_alignment(
        events, event_x, poly_x, frozen)

    torch.manual_seed(streams["initialisation"])
    model = NPEModel(
        events, subset="Train", use_poly=True, dim=13,
        transform=ParamTransform(13, student_bounds()))
    started = time.time()
    history, training_audit = train_weighted_npe(
        model, theta, poly_x, event_x, frozen.fit_index,
        roles.early_stopping_index, frozen.fit_weights,
        roles.early_stopping_weights, device=device,
        sampling_seed=streams["weighted_sampling"],
        minibatch_seed=streams["minibatch_order"],
        batch_size=args.batch_size, lr=args.learning_rate,
        max_epochs=args.epochs, patience=args.patience)
    elapsed_minutes = (time.time() - started) / 60.0
    learned = bool(math.isfinite(history["best_validation"])
                   and history["best_validation"]
                   < history["initial_validation"] - 1e-4)
    validation_gate = {
        "passed": learned,
        "initial_weighted_nll": history["initial_validation"],
        "best_weighted_nll": history["best_validation"],
        "minimum_improvement": 1e-4,
        "hard_failures": [] if learned else [
            "best weighted validation NLL did not improve over initialization"],
    }
    context_gate = weighted_context_dependence_gate(
        model, theta, poly_x, event_x, roles.calibration_index,
        roles.calibration_weights, seed=PHASE26_CONTEXT_PERMUTATION_SEED,
        device=device)
    sbc = local_weighted_pair_sbc(
        model, theta, poly_x, event_x, roles.calibration_index,
        roles.calibration_weights, n_sbc=args.n_sbc,
        n_posterior=args.n_posterior,
        selection_seed=streams["validation_pair_selection"],
        posterior_seed=streams["posterior_base_noise"], device=device,
        progress=print)
    sbc["validation_role"] = (
        "calibration half disjoint from all early-stopping evaluations")
    strong_sbc_gate = strong_local_sbc_gate(sbc)
    overall_passed = bool(
        validation_gate["passed"] and context_gate["passed"]
        and sbc["gate"]["passed"] and strong_sbc_gate["passed"])

    gate_path = OUTPUT_DIR / f"phase26_{args.name}_gate.json"
    checkpoint_path = CACHE_DIR / f"{args.name}.pt"
    package_dir = Path(__file__).resolve().parent.parent / "npe_oddrin"
    source_hashes = {
        "trainer_sha256": file_sha256(Path(__file__).resolve()),
        "phase26_weighted_module_sha256": file_sha256(
            package_dir / "weighted_npe26.py"),
        "base_weighted_module_sha256": file_sha256(
            package_dir / "weighted_npe.py"),
        "npe_module_sha256": file_sha256(package_dir / "npe.py"),
        "embedding_module_sha256": file_sha256(package_dir / "embedding.py"),
        "flows_module_sha256": file_sha256(package_dir / "flows.py"),
    }
    artifact = {
        "npz": frozen.artifact_npz, "npz_sha256": frozen.npz_sha256,
        "audit": frozen.artifact_audit, "audit_sha256": frozen.audit_sha256,
        "split_sha256": frozen.split_sha256,
        "theta_sha256": frozen.theta_sha256,
        "raw_fit_weight_sha256": frozen.fit_weight_sha256,
        "fit_weight_normalization_audit": frozen.audit[
            "phase26_weighted_training_verification"],
        "weight_tag": "ess0250", "target_fit_ess": frozen.target_ess,
    }
    posterior_identity = (
        "strictly positive x-only preconditioning changes amortisation effort "
        "but preserves the conditional posterior")
    meta = {
        "phase": 26, "method": "canonical-pod 25%-ESS RF-preconditioned Student-t NPE",
        "posterior_identity": posterior_identity,
        "outcome_provenance": outcome_provenance,
        "replicate_seed": int(args.seed), "rng_streams": streams,
        "artifact": artifact, "source_hashes": source_hashes,
        "duplicate_audit": duplicates, "validation_role_split": roles.audit,
        "bank_outcome_alignment": bank_alignment,
        "training": training_audit, "history": history,
        "training_minutes": elapsed_minutes,
        "validation_gate": validation_gate,
        "simulation_context_gate": context_gate,
        "local_sbc_gate": sbc["gate"],
        "strong_local_sbc_gate": strong_sbc_gate,
        "overall_gate_passed": overall_passed,
    }
    save_model(model, args.name, meta=meta)
    gate_report = {
        "schema_version": 2, "phase": 26, "name": args.name,
        "seed": int(args.seed), "method": meta["method"],
        "posterior_identity": posterior_identity,
        "overall_passed": overall_passed,
        "validation_gate": validation_gate,
        "simulation_context_gate": context_gate,
        "local_weighted_pair_sbc": sbc,
        "strong_local_sbc_gate": strong_sbc_gate,
        "all_gates_use_only_simulation_bank_pairs": True,
        "checkpoint": {"path": str(checkpoint_path.resolve()),
                       "sha256": file_sha256(checkpoint_path)},
        "artifact": artifact, "bank_outcome_alignment": bank_alignment,
        "validation_role_split": roles.audit,
        "source_hashes": source_hashes, "rng_streams": streams,
        "outcome_provenance": outcome_provenance,
        "finalization_authorized": overall_passed,
    }
    _atomic_json(gate_path, gate_report)
    print(f"wrote gate {gate_path}; pass={overall_passed}", flush=True)
    if not overall_passed:
        raise SystemExit("Phase-26 simulation-only PNPE gates failed; finalization blocked")


if __name__ == "__main__":
    main()
