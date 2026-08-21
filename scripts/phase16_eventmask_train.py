#!/usr/bin/env python3
"""Fail-closed Phase-16 stage 1: train and gate a mask-aware Student-t NPE.

This program deliberately cannot condition on real mortality outcomes.  It
loads the legacy Event objects only after replacing their outcome fields by
NaN sentinels, trains on the existing Student-t simulation bank, freezes a
design-only five-fold event split, and runs separate simulation-SBC gates for
fully observed and one-event-masked contexts.  Honest event-LOO forecasts and
Cal-PIT fitting are a later process and are not authorised unless this stage's
report says ``downstream_authorized: true``.

Production (CUDA is mandatory)::

    ODDRIN_TRAIN_DEVICE=cuda ODDRIN_SIM_DEVICE=cuda \
      .venv/bin/python scripts/phase16_eventmask_train.py \
      --name phase16_eventmask_student_s0 --seed 0

Small local structural smoke (never opens the simulation bank)::

    .venv/bin/python scripts/phase16_eventmask_train.py --cpu-smoke
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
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
from npe_oddrin.eventmask import (
    EventMaskNPE,
    design_only_event_folds,
    deterministic_split,
    file_sha256,
    save_eventmask_model,
    sha256_array,
    simulation_sbc_regime,
    student_bounds,
    train_eventmask_npe,
)
from npe_oddrin.flows import ParamTransform
from npe_oddrin.robust_sim import StudentTPrior, StudentTSimulator


BANK_DIR = CACHE_DIR / "simbank_t"
BANK_ROWS = 61_440
BANK_SEED0 = 7_000
SPLIT_SEED = 16_081_500
FOLD_SEED = 20_260_815
EXPECTED_FOLD_SHA256 = (
    "3b4b17522bcd133154d680817e54f5f68dc46c88a1c78710cb435f7512d85ee5")
SEED_OFFSETS = {
    "initialisation": 0,
    "training_mask_schedule": 1_000_003,
    "minibatch_order": 2_000_033,
    "validation_mask": 3_000_077,
    "validation_context_permutation": 3_500_081,
    "sbc_full_theta": 4_000_091,
    "sbc_full_simulator": 5_000_099,
    "sbc_full_mask": 6_000_103,
    "sbc_full_posterior": 7_000_109,
    "sbc_loo_theta": 8_000_123,
    "sbc_loo_simulator": 9_000_131,
    "sbc_loo_mask": 10_000_141,
    "sbc_loo_posterior": 11_000_149,
    "loo_forecast_reserved": 12_000_169,
    "calpit_bootstrap_reserved": 13_000_177,
    "final_test_reserved": 14_000_191,
}


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    os.replace(temporary, path)


def _seeds(seed: int) -> dict[str, int]:
    value = {name: int(seed) + offset for name, offset in SEED_OFFSETS.items()}
    if len(set(value.values())) != len(value):
        raise AssertionError("Phase-16 RNG streams are not distinct")
    return value


def _source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parent.parent
    paths = {
        "trainer": Path(__file__).resolve(),
        "eventmask": root / "npe_oddrin" / "eventmask.py",
        "flows": root / "npe_oddrin" / "flows.py",
        "robust_sim": root / "npe_oddrin" / "robust_sim.py",
        "simulator": root / "npe_oddrin" / "simulator.py",
        "simbank": root / "npe_oddrin" / "simbank.py",
        "summaries": root / "npe_oddrin" / "summaries.py",
        "data": root / "npe_oddrin" / "data.py",
        "config": root / "npe_oddrin" / "config.py",
    }
    return {f"{name}_sha256": file_sha256(path)
            for name, path in paths.items()}


def _bank_chunk_manifest(bank_dir: Path, n_rows: int) -> dict:
    """Lock the exact legacy chunks consumed by ``simbank.load``.

    The established CUDA Student-t bank predates a generation manifest.  This
    records its actual serialized identity without pretending that the
    historical simulator source hash or generation device can be recovered.
    """

    chunk_size = int(simbank.CHUNK)
    required = (int(n_rows) + chunk_size - 1) // chunk_size
    available = sorted(bank_dir.glob("chunk_*.pt"))
    selected = available[:required]
    expected_names = [f"chunk_{index:04d}.pt" for index in range(required)]
    if [path.name for path in selected] != expected_names:
        raise RuntimeError(
            "Student-t bank chunks are missing, non-contiguous, or sort before "
            "the expected chunk_0000... sequence")
    rows = [{
        "name": path.name, "bytes": int(path.stat().st_size),
        "sha256": file_sha256(path),
    } for path in selected]
    encoded = json.dumps(
        rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "chunk_size": chunk_size, "required_rows": int(n_rows),
        "selected_chunks": required,
        "available_chunk_files": len(available), "chunks": rows,
        "manifest_sha256": hashlib.sha256(encoded).hexdigest(),
        "generation_provenance": {
            "manifest_existed_at_generation": False,
            "historical_expected_seed0": BANK_SEED0,
            "seed0_verified_from_generation_manifest": False,
            "generation_device": "unknown; legacy bank has no manifest",
            "simulator_source_sha256_at_generation": None,
            "local_bit_reproducibility_claimed": False,
            "interpretation": (
                "content hashes identify this bank exactly; they do not prove "
                "that a local rebuild or a same-seed CPU bank is bit-identical"),
        },
    }


def _redacted_design_events():
    """Return the fixed design while making numeric outcomes unusable."""

    loaded = load_events_cached()
    events = [replace(
        event,
        total_mort=float("nan"),
        poly_obs=torch.full(
            (len(event.poly_cell_idx),), float("nan"), dtype=event.pop.dtype),
    ) for event in loaded]
    del loaded
    if not all(math.isnan(event.total_mort)
               and bool(torch.isnan(event.poly_obs).all()) for event in events):
        raise AssertionError("outcome redaction failed")
    return events, {
        "legacy_outcome_bearing_event_objects_deserialized": True,
        "numeric_outcomes_were_present_in_deserialized_objects": True,
        "outcome_fields_redacted_before_model_or_fold_construction": True,
        "redaction": "total_mort=NaN; poly_obs=NaN vector of design-known length",
        "polygon_count_source": "fixed polygon_cell_idx design",
        "observed_vectors_called": False,
        "numeric_outcome_fields_directly_referenced_before_redaction": False,
        "real_train_outcome_values_used": False,
        "real_test_outcome_values_used": False,
        "stage_uses_only_prior_predictive_outcomes": True,
    }


def _axes(events, simulator) -> tuple[torch.Tensor, torch.Tensor]:
    event = torch.tensor([item.flag == "Train" for item in events])
    polygon = event[simulator.poly_event_index("All")]
    if int(event.sum()) != 113:
        raise ValueError(f"expected 113 training events, found {int(event.sum())}")
    return event, polygon


def _layout_hash(events) -> tuple[dict, str]:
    value = {
        "event_ids": [int(event.event_id) for event in events],
        "event_names": [event.name for event in events],
        "event_flags": [event.flag for event in events],
        "polygons_per_event": [len(event.poly_cell_idx) for event in events],
    }
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return value, hashlib.sha256(encoded).hexdigest()


def cpu_smoke() -> dict:
    """Exercise the full-mask/LOO invariant without opening outcome artifacts."""

    events, provenance = _redacted_design_events()
    train_events = [event for event in events if event.flag == "Train"]
    n_events = len(train_events)
    n_polygons = sum(len(event.poly_cell_idx) for event in train_events)
    generator = torch.Generator().manual_seed(16)
    polygon = torch.randn(8, n_polygons, generator=generator)
    total = torch.randn(8, n_events, generator=generator)
    torch.manual_seed(16_001)
    theta = StudentTPrior().sample(8)
    torch.manual_seed(17)
    model = EventMaskNPE(
        events, transform=ParamTransform(13, student_bounds()),
        d_ctx=16, n_layers=2, n_bins=4, hidden=24)
    # Four validation rows give each exact-half mask regime two rows, the
    # minimum for the deterministic no-fixed-point context derangement.
    training, validation = deterministic_split(8, 0.50, 18)
    history, audit = train_eventmask_npe(
        model, theta, polygon, total, training, validation,
        device="cpu", schedule_seed=19, minibatch_seed=20,
        validation_mask_seed=21, context_permutation_seed=22,
        batch_size=3, max_epochs=1,
        patience=1, verbose=False)

    observed = torch.ones(1, n_events, dtype=torch.bool)
    masked = 7
    observed[:, masked] = False
    polygon_changed = polygon[:1].clone()
    total_changed = total[:1].clone()
    total_changed[:, masked] += 1e5
    start = sum(len(event.poly_cell_idx) for event in train_events[:masked])
    stop = start + len(train_events[masked].poly_cell_idx)
    polygon_changed[:, start:stop] -= 1e5
    with torch.no_grad():
        original = model.embedding(polygon[:1], total[:1], observed)
        changed = model.embedding(polygon_changed, total_changed, observed)
    difference = float((original - changed).abs().max())
    if difference != 0.0:
        raise AssertionError(
            f"masked-event outcomes altered context (max difference {difference})")
    folds, fold_meta = design_only_event_folds(events, seed=FOLD_SEED)
    return {
        "passed": True,
        "scope": (
            "structural CPU smoke only; production authorization gates are "
            "reported diagnostically but are not expected to pass on eight "
            "independent random rows and one epoch"),
        "production_authorization_attempted": False,
        "masked_context_max_abs_difference": difference,
        "epochs": history["epochs_run"], "best_validation": history["best_validation"],
        "validation_learning_gate_diagnostic": history[
            "validation_learning_gate"],
        "mask_audit": audit, "fold_sha256": sha256_array(folds),
        "fold_counts": fold_meta["fold_counts"], "outcome_provenance": provenance,
    }


def production(args) -> dict:
    device = torch.device(args.device)
    if device.type != "cuda":
        raise RuntimeError("Phase-16 production training is CUDA-only")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    streams = _seeds(args.seed)
    all_runtime_seeds = [*streams.values(), SPLIT_SEED, FOLD_SEED]
    if len(set(all_runtime_seeds)) != len(all_runtime_seeds):
        raise ValueError(
            "replicate seed makes a Phase-16 RNG stream collide with the "
            "frozen split/fold seed")
    source_hashes = _source_hashes()
    events, outcome_provenance = _redacted_design_events()
    simulator = StudentTSimulator(events, device=args.sim_device)
    if simulator.device.type != "cuda":
        raise RuntimeError("Phase-16 production simulator SBC is CUDA-only")
    event_axis, polygon_axis = _axes(events, simulator)
    layout, layout_sha256 = _layout_hash(events)
    folds, fold_metadata = design_only_event_folds(
        events, n_folds=5, seed=FOLD_SEED)
    if fold_metadata["fold_sha256"] != EXPECTED_FOLD_SHA256:
        raise RuntimeError(
            "design-only fold assignment changed; review and preregister a new hash")
    _atomic_json(OUTPUT_DIR / "phase16_event_folds.json", {
        **fold_metadata,
        "expected_fold_sha256": EXPECTED_FOLD_SHA256,
        "layout_sha256": layout_sha256,
        "frozen_before_training": True,
    })

    chunk_manifest = _bank_chunk_manifest(BANK_DIR, BANK_ROWS)
    available = simbank.size_of(BANK_DIR)
    if available < BANK_ROWS:
        raise RuntimeError(
            f"existing Student-t bank has {available} rows; {BANK_ROWS} required; "
            "this stage will not silently build or alter it")
    bank = simbank.load(BANK_ROWS, bank_dir=BANK_DIR)
    if bank["theta"].shape != (BANK_ROWS, 13):
        raise ValueError(f"unexpected Student-t bank theta shape {bank['theta'].shape}")
    expected_total_shape = (BANK_ROWS, len(events))
    expected_polygon_shape = (
        BANK_ROWS, sum(len(event.poly_cell_idx) for event in events))
    if tuple(bank["total"].shape) != expected_total_shape:
        raise ValueError(f"unexpected Student-t bank total shape {bank['total'].shape}")
    if tuple(bank["poly"].shape) != expected_polygon_shape:
        raise ValueError(f"unexpected Student-t bank polygon shape {bank['poly'].shape}")
    for field in ("theta", "total", "poly"):
        if not bool(torch.isfinite(bank[field]).all()):
            raise ValueError(f"non-finite values in Student-t bank {field}")
    polygon_x = bank["poly"][:, polygon_axis].contiguous()
    event_x = bank["total"][:, event_axis].contiguous()
    training, validation = deterministic_split(
        BANK_ROWS, args.validation_fraction, SPLIT_SEED)
    if np.intersect1d(training, validation).size:
        raise AssertionError("simulation train/validation overlap")

    torch.manual_seed(streams["initialisation"])
    model = EventMaskNPE(
        events, transform=ParamTransform(13, student_bounds()))
    started = time.time()
    history, mask_audit = train_eventmask_npe(
        model, bank["theta"], polygon_x, event_x, training, validation,
        device=device, schedule_seed=streams["training_mask_schedule"],
        minibatch_seed=streams["minibatch_order"],
        validation_mask_seed=streams["validation_mask"],
        context_permutation_seed=streams["validation_context_permutation"],
        batch_size=args.batch_size, learning_rate=args.learning_rate,
        max_epochs=args.epochs, patience=args.patience)
    training_seconds = time.time() - started

    def progress(message):
        print(message, flush=True)

    sbc_full = simulation_sbc_regime(
        model, StudentTPrior(), simulator, regime="full",
        n_sbc=args.sbc_observations, n_posterior=args.sbc_draws,
        theta_seed=streams["sbc_full_theta"],
        simulator_seed=streams["sbc_full_simulator"],
        mask_seed=streams["sbc_full_mask"],
        posterior_seed=streams["sbc_full_posterior"], device=device,
        progress=progress)
    sbc_loo = simulation_sbc_regime(
        model, StudentTPrior(), simulator, regime="loo",
        n_sbc=args.sbc_observations, n_posterior=args.sbc_draws,
        theta_seed=streams["sbc_loo_theta"],
        simulator_seed=streams["sbc_loo_simulator"],
        mask_seed=streams["sbc_loo_mask"],
        posterior_seed=streams["sbc_loo_posterior"], device=device,
        progress=progress)
    validation_learning_gate = history["validation_learning_gate"]
    validation_context_gate = mask_audit["validation_context_dependence"]
    sbc_gates_pass = bool(
        sbc_full["gate"]["passed"] and sbc_loo["gate"]["passed"])
    gates_pass = bool(
        validation_learning_gate["passed"]
        and validation_context_gate["passed"] and sbc_gates_pass)
    checkpoint_metadata = {
        "phase": 16, "stage": "mask-aware training and simulation SBC",
        "seed": int(args.seed), "streams": streams,
        "simulation_split_seed": SPLIT_SEED,
        "simulation_training_index_sha256": sha256_array(training),
        "simulation_validation_index_sha256": sha256_array(validation),
        "simulation_training_rows": int(len(training)),
        "simulation_validation_rows": int(len(validation)),
        "bank": {
            "directory": str(BANK_DIR), "rows": BANK_ROWS,
            "chunk_manifest": chunk_manifest,
            "theta_sha256": sha256_array(bank["theta"].numpy()),
            "all_event_total_sha256": sha256_array(bank["total"].numpy()),
            "all_polygon_sha256": sha256_array(bank["poly"].numpy()),
            "train_total_sha256": sha256_array(event_x.numpy()),
            "train_polygon_sha256": sha256_array(polygon_x.numpy()),
            "axis_alignment": {
                "event_columns_selected_by_current_redacted_event_flags": True,
                "polygon_columns_selected_via_current_simulator_event_index": True,
                "legacy_generation_layout_manifest_available": False,
                "semantic_ordering_proof": (
                    "current dimensions and project convention only; the "
                    "legacy bank did not serialize an event-layout manifest"),
            },
        },
        "source_hashes": source_hashes,
        "environment": {
            "torch_version": torch.__version__,
            "cuda_runtime_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "training_device": str(device),
            "simulator_device": str(simulator.device),
            "cuda_device_name": torch.cuda.get_device_name(device),
        },
        "layout": layout, "layout_sha256": layout_sha256,
        "outcome_provenance": outcome_provenance,
        "design_only_folds": fold_metadata,
        "mask_audit": mask_audit,
        "training": {**history, "seconds": training_seconds,
                     "device": str(device)},
        "simulation_sbc_full": sbc_full,
        "simulation_sbc_loo": sbc_loo,
        "validation_learning_gate": validation_learning_gate,
        "validation_context_dependence_gate": validation_context_gate,
        "both_simulation_sbc_gates_pass": sbc_gates_pass,
        "all_stage1_gates_pass": gates_pass,
        "downstream_authorized": gates_pass,
        "downstream_scope": (
            "event-LOO forecast persistence and train-only Cal-PIT fitting; "
            "final test access remains forbidden until the score bootstrap gate"),
    }
    checkpoint = save_eventmask_model(model, args.name, checkpoint_metadata)
    report = {
        **checkpoint_metadata,
        "checkpoint": {"path": str(checkpoint), "sha256": file_sha256(checkpoint)},
        "fail_closed": not gates_pass,
    }
    _atomic_json(OUTPUT_DIR / f"{args.name}_stage1.json", report)
    if not gates_pass:
        raise RuntimeError(
            "one or more validation/context/SBC gates failed; downstream is blocked; "
            f"inspect {OUTPUT_DIR / (args.name + '_stage1.json')}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="phase16_eventmask_student_s0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--sim-device", default="cuda")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--sbc-observations", type=int, default=200)
    parser.add_argument("--sbc-draws", type=int, default=600)
    parser.add_argument("--cpu-smoke", action="store_true")
    args = parser.parse_args()
    if args.cpu_smoke:
        result = cpu_smoke()
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
        return
    report = production(args)
    print(json.dumps({
        "checkpoint": report["checkpoint"],
        "both_simulation_sbc_gates_pass": report["both_simulation_sbc_gates_pass"],
        "all_stage1_gates_pass": report["all_stage1_gates_pass"],
        "downstream_authorized": report["downstream_authorized"],
    }, indent=2))


if __name__ == "__main__":
    main()
