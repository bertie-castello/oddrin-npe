#!/usr/bin/env python3
"""Train one artifact-locked, 25%-ESS RF-preconditioned Student-t NPE.

Production mode is CUDA-only and never references observed mortality values.
The legacy Event design objects loaded here contain outcome fields, so they are
immediately copied with NaN outcome sentinels before any model/design code.  The
locked RF artifact itself intentionally depends on the train observation, but
neither its construction nor this trainer uses test outcomes.  This script
uses disjoint halves of the frozen validation split for early stopping and
held-out-pair local SBC.  A separate finalizer may call ``observed_vectors``
only after this script writes a passing gate tied to the checkpoint hash.

Examples
--------
Production::

  ODDRIN_TRAIN_DEVICE=cuda .venv/bin/python scripts/phase12_pnpe_train.py \
      --name npe_student_pnpe25_s0 --seed 0

Local structural smoke (does not load/train the production bank)::

  .venv/bin/python scripts/phase12_pnpe_train.py --cpu-smoke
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
from npe_oddrin.precondition import (
    build_pilot_design,
    compact_outcome_summaries,
)
from npe_oddrin.robust_sim import StudentTPrior
from npe_oddrin.weighted_npe import (
    EXPECTED_PNPE_AUDIT_SHA256,
    EXPECTED_PNPE_NPZ_SHA256,
    EXPECTED_TRAIN_EVENT_X_FLOAT32_SHA256,
    EXPECTED_TRAIN_POLY_X_FLOAT32_SHA256,
    EXPECTED_VALIDATION_ROLE_SPLIT_SHA256,
    PNPE_VALIDATION_ROLE_SPLIT_SEED,
    file_sha256,
    load_frozen_preconditioning,
    local_weighted_pair_sbc,
    screen_cross_split_duplicates,
    sha256_array,
    split_validation_roles,
    summary_alignment_diagnostics,
    student_bounds,
    train_weighted_npe,
    verify_raw_train_outcome_hashes,
)


PNPE_DIR = OUTPUT_DIR / "pnpe_rf"
DEFAULT_NPZ = PNPE_DIR / "phase12_pnpe_rf_weights.npz"
DEFAULT_AUDIT = PNPE_DIR / "phase12_pnpe_rf_audit.json"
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
    streams = {name: int(seed) + offset
               for name, offset in SEED_OFFSETS.items()}
    if len(set(streams.values())) != len(streams):
        raise AssertionError("RNG stream seeds are not distinct")
    return streams


def _train_axes(events) -> tuple[np.ndarray, np.ndarray]:
    event = np.asarray([item.flag == "Train" for item in events], dtype=bool)
    polygon = np.concatenate([
        np.full(item.n_poly, item.flag == "Train", dtype=bool)
        for item in events])
    return event, polygon


def _load_outcome_redacted_event_design():
    """Load legacy Event objects, then make outcome values inaccessible.

    ``Event.n_poly`` historically derives its shape from ``poly_obs``.  A NaN
    sentinel of design-known length preserves that structural interface while
    ensuring any accidental numeric outcome use fails loudly.  The observed
    attributes themselves are not read: polygon count comes from the fixed
    polygon-cell design.
    """

    loaded = load_events_cached()
    events = [replace(
        item,
        total_mort=float("nan"),
        poly_obs=torch.full(
            (len(item.poly_cell_idx),), float("nan"), dtype=item.pop.dtype),
    ) for item in loaded]
    del loaded
    if not all(math.isnan(item.total_mort)
               and bool(torch.isnan(item.poly_obs).all()) for item in events):
        raise AssertionError("event outcome redaction failed")
    provenance = {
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
    return events, provenance


def _verify_bank_outcome_alignment(
        events, event_x: torch.Tensor, poly_x: torch.Tensor, frozen,
        *, chunk_size: int = 512,
) -> dict:
    """Prove the loaded bank outcomes are the rows used by the RF pilot.

    Matching theta alone is insufficient: a regenerated/corrupted bank can
    retain the same prior draws while changing simulator outcomes, which would
    silently attach frozen ``w(x)`` values to the wrong conditioning rows.
    Exact raw float32 hashes establish row-and-axis identity.  Recomputing the
    pilot's train-only summaries then checks schema and numerical equivalence
    without treating platform-dependent last-place reduction bits as identity.
    """

    design = build_pilot_design(events)
    if event_x.shape != (len(frozen.theta), design.n_train_events):
        raise ValueError("loaded bank train-event axes do not match pilot design")
    if poly_x.shape != (len(frozen.theta), design.n_train_polygons):
        raise ValueError("loaded bank train-polygon axes do not match pilot design")
    raw_identity = verify_raw_train_outcome_hashes(
        event_x, poly_x,
        expected_event_sha256=EXPECTED_TRAIN_EVENT_X_FLOAT32_SHA256,
        expected_poly_sha256=EXPECTED_TRAIN_POLY_X_FLOAT32_SHA256)
    blocks = []
    names = None
    for start in range(0, len(frozen.theta), int(chunk_size)):
        stop = min(start + int(chunk_size), len(frozen.theta))
        block, block_names = compact_outcome_summaries(
            event_x[start:stop].numpy(), poly_x[start:stop].numpy(), design)
        if names is None:
            names = block_names
        elif names != block_names:
            raise AssertionError("pilot summary schema changed between bank blocks")
        blocks.append(block)
    summaries = np.concatenate(blocks, axis=0)
    expected_names = tuple(frozen.audit.get("summary", {}).get("names", ()))
    if expected_names and names != expected_names:
        raise ValueError("loaded bank summary schema disagrees with pilot audit")
    frozen_summary_sha = sha256_array(frozen.summaries)
    expected_sha = frozen.audit.get("bank", {}).get("summary_sha256")
    if frozen_summary_sha != expected_sha:
        raise ValueError("frozen summary rows disagree with their pilot audit")
    numerical_alignment = summary_alignment_diagnostics(
        summaries, frozen.summaries)
    return {
        **raw_identity,
        "verification": (
            "exact raw aligned tensor identity plus finite, schema-exact, "
            "tightly tolerance-checked compact summary recomputation"),
        "n_rows": int(len(summaries)),
        "n_summary_features": int(summaries.shape[1]),
        "recomputed_summary_sha256": sha256_array(summaries),
        "frozen_summary_sha256": frozen_summary_sha,
        "frozen_summary_audit_sha256": expected_sha,
        "summary_numerical_alignment": numerical_alignment,
        "exact_outcome_row_and_axis_alignment": True,
    }


def _cpu_smoke() -> None:
    """Exercise weighted moments, sampling, validation, and flow sampling."""

    events, _ = _load_outcome_redacted_event_design()
    train_event, train_polygon = _train_axes(events)
    n = 64
    # Outcome generation, initialisation, weighted sampling, minibatch order,
    # and posterior base noise all use distinct streams even in smoke mode.
    torch.manual_seed(71001)
    theta = StudentTPrior().sample(n)
    outcome_generator = torch.Generator(device="cpu").manual_seed(71002)
    event_x = torch.randn(
        n, int(train_event.sum()), generator=outcome_generator) * 0.5 + 3.0
    poly_x = torch.randn(
        n, int(train_polygon.sum()), generator=outcome_generator) * 0.7 + 2.5
    fit = np.arange(48, dtype=np.int64)
    validation = np.arange(48, n, dtype=np.int64)
    fit_weights = np.linspace(1.0, 4.0, len(fit), dtype=np.float64)
    fit_weights /= fit_weights.sum()
    validation_weights = np.linspace(
        1.0, 2.0, len(validation), dtype=np.float64)
    validation_weights /= validation_weights.sum()
    torch.manual_seed(71003)
    model = NPEModel(
        events, subset="Train", use_poly=True, d_ctx=16, n_layers=2,
        n_bins=4, hidden=32, dim=13,
        transform=ParamTransform(13, student_bounds()))
    hist, audit = train_weighted_npe(
        model, theta, poly_x, event_x, fit, validation, fit_weights,
        validation_weights, device="cpu", sampling_seed=71004,
        minibatch_seed=71005, batch_size=16, draws_per_epoch=32,
        max_epochs=1, patience=1, verbose=False)
    if not np.isfinite(hist["best_validation"]):
        raise AssertionError("CPU smoke validation is non-finite")
    if audit["standardisation"]["kept_polygon_count"] <= 0:
        raise AssertionError("CPU smoke did not standardize kept polygons")
    posterior_generator = torch.Generator(device="cpu").manual_seed(71006)
    from npe_oddrin.weighted_npe import sample_with_generator
    posterior = sample_with_generator(
        model, 8, poly_x[:1], event_x[:1], posterior_generator, device="cpu")
    if posterior.shape != (8, 13) or not torch.isfinite(posterior).all():
        raise AssertionError("CPU smoke posterior is malformed")
    print("phase12 weighted Student-t CPU smoke PASS")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="npe_student_pnpe25_s0")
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
    if device.type != "cuda":
        raise SystemExit(
            "production Phase-12 weighted training is CUDA-only; use "
            "--cpu-smoke for the local structural check")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA production training requested but unavailable")
    if args.n_sbc < 64 or args.n_posterior < 128:
        raise SystemExit("production gates require --n-sbc >=64 and --n-posterior >=128")

    streams = _stream_seeds(args.seed)
    frozen = load_frozen_preconditioning(args.artifact, args.audit)
    validation_roles = split_validation_roles(
        frozen.validation_index, frozen.validation_weights,
        seed=PNPE_VALIDATION_ROLE_SPLIT_SEED)
    if validation_roles.audit["roles_split_sha256"] \
            != EXPECTED_VALIDATION_ROLE_SPLIT_SHA256:
        raise ValueError("preregistered validation-role split hash drift")
    duplicate_audit = screen_cross_split_duplicates(
        frozen.theta, frozen.summaries, frozen.fit_index,
        frozen.validation_index)
    print(
        f"locked PNPE artifact {frozen.npz_sha256[:12]}: "
        f"fit {len(frozen.fit_index)}, validation {len(frozen.validation_index)}, "
        f"ESS {frozen.target_ess:.0f}", flush=True)

    events, outcome_provenance = _load_outcome_redacted_event_design()
    train_event, train_polygon = _train_axes(events)
    bank = simbank.load(len(frozen.theta), bank_dir=args.bank_dir)
    bank_theta64 = bank["theta"].numpy().astype(np.float64)
    if sha256_array(bank_theta64) != frozen.theta_sha256:
        raise ValueError("Student-t bank theta does not match frozen PNPE artifact")
    if not np.array_equal(bank_theta64, frozen.theta):
        raise ValueError("Student-t bank theta rows are not exactly aligned")
    theta = bank["theta"]
    event_x = bank["total"][:, torch.as_tensor(train_event)]
    poly_x = bank["poly"][:, torch.as_tensor(train_polygon)]
    del bank
    bank_outcome_alignment = _verify_bank_outcome_alignment(
        events, event_x, poly_x, frozen)
    print(
        f"verified bank outcome/weight alignment "
        f"{bank_outcome_alignment['event_x_float32_sha256'][:12]} / "
        f"{bank_outcome_alignment['poly_x_float32_sha256'][:12]}", flush=True)

    torch.manual_seed(streams["initialisation"])
    model = NPEModel(
        events, subset="Train", use_poly=True, dim=13,
        transform=ParamTransform(13, student_bounds()))
    started = time.time()
    history, training_audit = train_weighted_npe(
        model, theta, poly_x, event_x, frozen.fit_index,
        validation_roles.early_stopping_index, frozen.fit_weights,
        validation_roles.early_stopping_weights, device=device,
        sampling_seed=streams["weighted_sampling"],
        minibatch_seed=streams["minibatch_order"],
        batch_size=args.batch_size, lr=args.learning_rate,
        max_epochs=args.epochs, patience=args.patience)
    elapsed_minutes = (time.time() - started) / 60.0
    learned = (math.isfinite(history["best_validation"])
               and history["best_validation"]
               < history["initial_validation"] - 1e-4)
    if not learned:
        print("weighted validation did not improve; local SBC will run for diagnosis", flush=True)

    sbc = local_weighted_pair_sbc(
        model, theta, poly_x, event_x, validation_roles.calibration_index,
        validation_roles.calibration_weights, n_sbc=args.n_sbc,
        n_posterior=args.n_posterior,
        selection_seed=streams["validation_pair_selection"],
        posterior_seed=streams["posterior_base_noise"], device=device,
        progress=print)
    sbc["validation_role"] = (
        "calibration half disjoint from all early-stopping loss evaluations")
    sbc["independent_of_early_stopping_rows"] = True
    validation_gate = {
        "passed": bool(learned),
        "validation_role": (
            "early-stopping half disjoint from local-SBC calibration rows"),
        "hard_failures": [] if learned else [
            "best weighted validation NLL did not improve over initialization"],
        "initial_weighted_nll": history["initial_validation"],
        "best_weighted_nll": history["best_validation"],
    }
    overall_passed = bool(validation_gate["passed"] and sbc["gate"]["passed"])

    gate_path = OUTPUT_DIR / f"phase12_{args.name}_gate.json"
    checkpoint_path = CACHE_DIR / f"{args.name}.pt"
    weighted_module_path = Path(__file__).resolve().parent.parent \
        / "npe_oddrin" / "weighted_npe.py"
    package_dir = weighted_module_path.parent
    source_hashes = {
        "trainer_sha256": file_sha256(Path(__file__).resolve()),
        "weighted_module_sha256": file_sha256(weighted_module_path),
        "npe_module_sha256": file_sha256(package_dir / "npe.py"),
        "embedding_module_sha256": file_sha256(package_dir / "embedding.py"),
        "flows_module_sha256": file_sha256(package_dir / "flows.py"),
    }
    meta = {
        "method": "25%-ESS RF-preconditioned Student-t NPE",
        "posterior_identity": (
            "preconditioning is observation-local but posterior-identity-"
            "preserving because its strictly positive weights depend only on x"),
        "outcome_provenance": outcome_provenance,
        "replicate_seed": int(args.seed),
        "rng_streams": streams,
        "rng_streams_distinct": len(set(streams.values())) == len(streams),
        "artifact": {
            "npz": frozen.artifact_npz, "npz_sha256": frozen.npz_sha256,
            "audit": frozen.artifact_audit,
            "audit_sha256": frozen.audit_sha256,
            "split_sha256": frozen.split_sha256,
            "theta_sha256": frozen.theta_sha256,
            "fit_weight_sha256": frozen.fit_weight_sha256,
            "weight_tag": "ess0250", "target_fit_ess": frozen.target_ess,
        },
        "source_hashes": source_hashes,
        "duplicate_audit": duplicate_audit,
        "validation_role_split": validation_roles.audit,
        "bank_outcome_alignment": bank_outcome_alignment,
        "training": training_audit,
        "history": history,
        "training_minutes": elapsed_minutes,
        "validation_gate": validation_gate,
        "local_sbc_gate": sbc["gate"],
        "overall_gate_passed": overall_passed,
        "gate_path": str(gate_path.resolve()),
    }
    save_model(model, args.name, meta=meta)
    checkpoint_sha = file_sha256(checkpoint_path)
    gate_report = {
        "schema_version": 1,
        "name": args.name, "seed": int(args.seed),
        "method": meta["method"],
        "posterior_identity": meta["posterior_identity"],
        "overall_passed": overall_passed,
        "validation_gate": validation_gate,
        "local_weighted_pair_sbc": sbc,
        "checkpoint": {"path": str(checkpoint_path.resolve()),
                       "sha256": checkpoint_sha},
        "artifact": meta["artifact"],
        "bank_outcome_alignment": bank_outcome_alignment,
        "validation_role_split": validation_roles.audit,
        "source_hashes": source_hashes,
        "rng_streams": streams,
        "outcome_provenance": outcome_provenance,
        "finalization_authorized": overall_passed,
    }
    _atomic_json(gate_path, gate_report)
    print(f"wrote checkpoint {checkpoint_path}", flush=True)
    print(f"wrote gate {gate_path}; pass={overall_passed}", flush=True)
    if not overall_passed:
        raise SystemExit(
            "Phase-12 validation/local-SBC gate failed; real-test finalization is blocked")


if __name__ == "__main__":
    main()
