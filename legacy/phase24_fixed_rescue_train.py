#!/usr/bin/env python3
"""Phase24 stage 1: simulation-only known-p0 mask-aware Student NPE.

Production is CUDA-only.  Numeric real outcomes are replaced with NaN
immediately after the legacy design objects are deserialized.  The established
Phase16 Student bank/report is hash-locked, split on base rows, and only then
expanded over p0=(0,.05,.10,.20).  A passing report authorizes train-event LOO
forecast generation only; it never authorizes test-outcome access.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from npe_oddrin import simbank
from npe_oddrin.config import CACHE_DIR, OUTPUT_DIR
from npe_oddrin.data import load_events_cached
from npe_oddrin.eventmask import (
    design_only_event_folds, deterministic_split, file_sha256, sha256_array,
    student_bounds,
)
from npe_oddrin.fixedrescue24 import (
    P0_GRID, KnownP0EventMaskNPE, expand_log_bank_grid,
    expanded_split_indices, save_known_p0_model,
    simulation_sbc_known_p0, train_known_p0_npe,
)
from npe_oddrin.flows import ParamTransform
from npe_oddrin.rescue18 import build_rescue_design
from npe_oddrin.robust_sim import StudentTPrior, StudentTSimulator


BANK_ROWS = 61_440
SPLIT_SEED = 24_081_500
FOLD_SEED = 20_260_815
EXPECTED_FOLD_SHA256 = (
    "3b4b17522bcd133154d680817e54f5f68dc46c88a1c78710cb435f7512d85ee5")
SEED_OFFSETS = {
    "initialisation": 24_000_000,
    "bank_occurrence": 25_000_003,
    "bank_allocation": 26_000_033,
    "training_mask": 27_000_077,
    "minibatch": 28_000_091,
    "validation_mask": 29_000_099,
    "context_permutation": 30_000_103,
    "sbc": 34_000_141,
    "loo_reserved": 64_000_193,
    "gate_reserved": 74_000_209,
}


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    os.replace(temporary, path)


def _seeds(seed: int) -> dict[str, int]:
    result = {key: int(seed) + value for key, value in SEED_OFFSETS.items()}
    if len(set(result.values())) != len(result):
        raise AssertionError("Phase24 RNG streams collide")
    return result


def _source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parent.parent
    paths = {
        "trainer": Path(__file__).resolve(),
        "forecast": Path(__file__).with_name("phase24_fixed_rescue_forecast.py"),
        "gate": Path(__file__).with_name("phase24_fixed_rescue_gate.py"),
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
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise RuntimeError(f"Phase24 source bundle is incomplete: {missing}")
    return {f"{name}_sha256": file_sha256(path)
            for name, path in paths.items()}


def _source_bundle_sha256(value: dict[str, str]) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def _redacted_design_events():
    loaded = load_events_cached()
    events = [replace(
        event, total_mort=float("nan"),
        poly_obs=torch.full(
            (len(event.poly_cell_idx),), float("nan"), dtype=event.pop.dtype))
        for event in loaded]
    del loaded
    if not all(math.isnan(event.total_mort)
               and bool(torch.isnan(event.poly_obs).all()) for event in events):
        raise AssertionError("Phase24 outcome redaction failed")
    return events, {
        "legacy_outcome_bearing_objects_deserialized": True,
        "outcome_fields_redacted_before_direct_numeric_reference": True,
        "numeric_real_train_outcomes_used": False,
        "numeric_real_test_outcomes_used": False,
        "observed_vectors_called": False,
        "prior_predictive_simulations_only": True,
    }


def _layout(events) -> tuple[dict, str]:
    value = {
        "event_ids": [int(event.event_id) for event in events],
        "event_names": [event.name for event in events],
        "event_flags": [event.flag for event in events],
        "polygons_per_event": [len(event.poly_cell_idx) for event in events],
    }
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return value, hashlib.sha256(encoded).hexdigest()


def _load_phase16_lock(path: Path) -> tuple[dict, str]:
    if not path.is_file():
        raise RuntimeError(f"missing reviewed Phase16 stage1 report: {path}")
    report = json.loads(path.read_text())
    if not report.get("downstream_authorized") \
            or not report.get("all_stage1_gates_pass") \
            or not report.get("bank", {}).get("chunk_manifest"):
        raise RuntimeError("Phase16 stage1 report did not pass its frozen gates")
    return report, file_sha256(path)


def _verify_bank_lock(bank_dir: Path, report: dict) -> dict:
    expected = report["bank"]["chunk_manifest"]
    selected_names = [path.name for path in sorted(
        bank_dir.glob("chunk_*.pt"))[:len(expected["chunks"])]]
    expected_names = [row["name"] for row in expected["chunks"]]
    if selected_names != expected_names:
        raise RuntimeError(
            "Student bank load order differs from the reviewed Phase16 chunks")
    rows = []
    for expected_row in expected["chunks"]:
        path = bank_dir / expected_row["name"]
        if not path.is_file():
            raise RuntimeError(f"Phase16 bank chunk is missing: {path}")
        row = {"name": path.name, "bytes": int(path.stat().st_size),
               "sha256": file_sha256(path)}
        if row != expected_row:
            raise RuntimeError(f"Phase16 bank chunk lock failed: {path.name}")
        rows.append(row)
    encoded = json.dumps(
        rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    manifest_sha = hashlib.sha256(encoded).hexdigest()
    if manifest_sha != expected["manifest_sha256"]:
        raise RuntimeError("Phase16 bank manifest hash does not reproduce")
    return {**expected, "verified_current_manifest_sha256": manifest_sha}


def _verify_shared_phase16_sources(report: dict, current: dict) -> None:
    for name in (
            "eventmask", "flows", "robust_sim", "simulator", "simbank",
            "summaries", "data", "config"):
        key = f"{name}_sha256"
        if current[key] != report["source_hashes"].get(key):
            raise RuntimeError(
                f"reviewed Phase16 dependency source drifted: {name}")


def cpu_smoke() -> dict:
    """Synthetic-only structural smoke; no legacy event/outcome loader."""

    from dataclasses import dataclass

    @dataclass
    class Event:
        event_id: int
        name: str
        flag: str
        pop: torch.Tensor
        haz_mmi: torch.Tensor
        poly_cell_idx: list[torch.Tensor]
        poly_empty: torch.Tensor

        @property
        def n_cells(self): return len(self.pop)
        @property
        def n_haz(self): return self.haz_mmi.shape[1]
        @property
        def n_poly(self): return len(self.poly_cell_idx)

    events = []
    for index in range(6):
        events.append(Event(
            event_id=100 + index, name=f"synthetic_{index}", flag="Train",
            pop=torch.tensor([10., 20., 30., 40.]) * (index + 1),
            haz_mmi=torch.tensor([[5.], [6.], [7.], [8.]]),
            poly_cell_idx=[torch.tensor([0, 1]), torch.tensor([2, 3])],
            poly_empty=torch.tensor([False, False])))
    generator = torch.Generator().manual_seed(240)
    n_base = 12
    base_polygon = torch.randn(n_base, 12, generator=generator)
    base_total = torch.randn(n_base, 6, generator=generator)
    torch.manual_seed(241_001)
    theta = StudentTPrior().sample(n_base)
    polygon = base_polygon.repeat((len(P0_GRID), 1))
    total = base_total.repeat((len(P0_GRID), 1))
    expanded_theta = theta.repeat((len(P0_GRID), 1))
    p0 = torch.tensor(P0_GRID).repeat_interleave(n_base)
    base_train, base_validation = deterministic_split(n_base, .5, 241)
    training, validation, split_audit = expanded_split_indices(
        n_base, base_train, base_validation)
    torch.manual_seed(242)
    model = KnownP0EventMaskNPE(
        events, transform=ParamTransform(13, student_bounds()),
        d_ctx=17, n_layers=2, n_bins=4, hidden=24)
    history, audit = train_known_p0_npe(
        model, expanded_theta, polygon, total, p0, training, validation,
        device="cpu", schedule_seed=243, minibatch_seed=244,
        validation_mask_seed=245, context_permutation_seed=246,
        batch_size=8, max_epochs=1, patience=1, verbose=False)
    observed = torch.ones(1, 6, dtype=torch.bool)
    observed[:, 2] = False
    changed_polygon, changed_total = polygon[:1].clone(), total[:1].clone()
    changed_polygon[:, 4:6] = torch.tensor([[float("nan"), float("inf")]])
    changed_total[:, 2] = float("nan")
    with torch.no_grad():
        original = model.embedding(
            polygon[:1], total[:1], observed, 0.10)
        changed = model.embedding(
            changed_polygon, changed_total, observed, 0.10)
        different_p0 = model.embedding(
            polygon[:1], total[:1], observed, 0.20)
    if not torch.equal(original, changed) or torch.equal(original, different_p0):
        raise AssertionError("Phase24 known-p0/mask invariant failed")
    return {
        "passed": True, "uses_real_outcomes": False,
        "epochs": history["epochs_run"], "split_audit": split_audit,
        "masked_values_invariant": True, "known_p0_changes_context": True,
        "context_gate_diagnostic": audit["validation_context_dependence"],
    }


def production(args) -> dict:
    device = torch.device(args.device)
    simulator_device = torch.device(args.sim_device)
    if device.type != "cuda" or simulator_device.type != "cuda" \
            or not torch.cuda.is_available():
        raise RuntimeError("Phase24 production training/SBC is CUDA-only")
    if int(args.rows) != BANK_ROWS:
        raise RuntimeError(f"Phase24 bank rows are frozen at {BANK_ROWS}")
    torch.set_float32_matmul_precision("high")
    streams = _seeds(args.seed)
    if len(set([*streams.values(), SPLIT_SEED, FOLD_SEED])) \
            != len(streams) + 2:
        raise RuntimeError("Phase24 runtime seed collides with split/fold seed")
    source_hashes = _source_hashes()
    source_bundle = _source_bundle_sha256(source_hashes)
    phase16, phase16_sha = _load_phase16_lock(args.phase16_stage1)
    _verify_shared_phase16_sources(phase16, source_hashes)
    chunk_manifest = _verify_bank_lock(args.bank_dir, phase16)

    events, outcome_provenance = _redacted_design_events()
    layout, layout_sha = _layout(events)
    if layout_sha != phase16.get("layout_sha256"):
        raise RuntimeError("Phase24 event layout differs from reviewed Phase16")
    folds, fold_meta = design_only_event_folds(
        events, n_folds=5, seed=FOLD_SEED)
    if fold_meta["fold_sha256"] != EXPECTED_FOLD_SHA256:
        raise RuntimeError("Phase24 design-only folds changed")
    simulator = StudentTSimulator(events, device=simulator_device)
    event_axis = torch.tensor([event.flag == "Train" for event in events])
    polygon_axis = event_axis[simulator.poly_event_index("All")]
    design = build_rescue_design(events, "Train")

    bank = simbank.load(BANK_ROWS, bank_dir=args.bank_dir)
    if bank["theta"].shape != (BANK_ROWS, 13) \
            or bank["total"].shape[0] != BANK_ROWS \
            or bank["poly"].shape[0] != BANK_ROWS:
        raise RuntimeError("Phase24 Student bank shapes changed")
    for key, expected_key in (
            ("theta", "theta_sha256"),
            ("total", "all_event_total_sha256"),
            ("poly", "all_polygon_sha256")):
        digest = sha256_array(bank[key].numpy())
        if digest != phase16["bank"].get(expected_key):
            raise RuntimeError(f"Phase24 Student bank {key} tensor hash mismatch")
    train_total = bank["total"][:, event_axis].contiguous()
    train_polygon = bank["poly"][:, polygon_axis].contiguous()
    if train_total.shape[1] != design.n_events \
            or train_polygon.shape[1] != design.n_polygons:
        raise RuntimeError("Phase24 bank/design train axes differ")
    expanded = expand_log_bank_grid(
        bank["theta"], train_polygon, train_total, design,
        occurrence_seed=streams["bank_occurrence"],
        allocation_seed=streams["bank_allocation"])
    training_base, validation_base = deterministic_split(
        BANK_ROWS, args.validation_fraction, SPLIT_SEED)
    training, validation, split_audit = expanded_split_indices(
        BANK_ROWS, training_base, validation_base)

    torch.manual_seed(streams["initialisation"])
    model = KnownP0EventMaskNPE(
        events, transform=ParamTransform(13, student_bounds()))
    started = time.time()
    history, training_audit = train_known_p0_npe(
        model, expanded.theta, expanded.polygon, expanded.total, expanded.p0,
        training, validation, device=device,
        schedule_seed=streams["training_mask"],
        minibatch_seed=streams["minibatch"],
        validation_mask_seed=streams["validation_mask"],
        context_permutation_seed=streams["context_permutation"],
        batch_size=args.batch_size, learning_rate=args.learning_rate,
        max_epochs=args.epochs, patience=args.patience)
    training_seconds = time.time() - started

    sbc = []
    for grid_index, p0 in enumerate(P0_GRID):
        for regime_index, regime in enumerate(("full", "loo")):
            origin = streams["sbc"] + 1_000_003 * grid_index \
                + 100_003 * regime_index
            sbc.append(simulation_sbc_known_p0(
                model, StudentTPrior(), simulator, design, p0=p0,
                regime=regime, n_sbc=args.sbc_observations,
                n_posterior=args.sbc_draws,
                theta_seed=origin + 1, simulator_seed=origin + 2,
                occurrence_seed=origin + 3, allocation_seed=origin + 4,
                mask_seed=origin + 5, posterior_seed=origin + 6,
                device=device))
    learning_gate = history["validation_learning_gate"]
    context_gate = training_audit["validation_context_dependence"]
    sbc_passed = all(row["gate"]["passed"] for row in sbc)
    passed = bool(learning_gate["passed"] and context_gate["passed"]
                  and sbc_passed)

    redacted_path = CACHE_DIR / f"{args.name}_redacted_design.pt"
    temporary = redacted_path.with_suffix(redacted_path.suffix + ".tmp")
    torch.save({
        "kind": "phase24_fixed_rescue_redacted_design",
        "events": events, "layout_sha256": layout_sha,
        "rescue_design_sha256": design.digest,
        "outcome_sentinels": "all total_mort/poly_obs numeric values are NaN",
    }, temporary)
    os.replace(temporary, redacted_path)
    redacted_record = {
        "path": str(redacted_path), "sha256": file_sha256(redacted_path),
        "layout_sha256": layout_sha, "rescue_design_sha256": design.digest,
        "contains_finite_numeric_outcomes": False,
    }
    metadata = {
        "phase": 24, "stage": "known-p0 mask-aware training and SBC",
        "name": args.name, "seed": int(args.seed), "streams": streams,
        "configuration": {
            "bank_rows": int(args.rows),
            "validation_fraction": float(args.validation_fraction),
            "batch_size": int(args.batch_size),
            "learning_rate": float(args.learning_rate),
            "maximum_epochs": int(args.epochs), "patience": int(args.patience),
            "sbc_observations_per_p0_regime": int(args.sbc_observations),
            "sbc_draws": int(args.sbc_draws),
            "training_device": str(device),
            "simulator_device": str(simulator_device),
        },
        "p0_grid": list(P0_GRID), "theta_dimension": 13,
        "p0_is_known_context_not_inferred": True,
        "phase18_continuous_p0_no_go_not_overridden": True,
        "source_hashes": source_hashes,
        "source_bundle_sha256": source_bundle,
        "phase16_lock": {"path": str(args.phase16_stage1),
                         "sha256": phase16_sha},
        "bank": {
            "directory": str(args.bank_dir), "base_rows": BANK_ROWS,
            "chunk_manifest": chunk_manifest,
            "theta_sha256": sha256_array(bank["theta"].numpy()),
            "all_event_total_sha256": sha256_array(bank["total"].numpy()),
            "all_polygon_sha256": sha256_array(bank["poly"].numpy()),
            "train_total_sha256": sha256_array(train_total.numpy()),
            "train_polygon_sha256": sha256_array(train_polygon.numpy()),
            "augmentation": expanded.audit,
        },
        "split": split_audit, "simulation_split_seed": SPLIT_SEED,
        "layout": layout, "layout_sha256": layout_sha,
        "rescue_design": design.metadata(),
        "design_only_folds": fold_meta,
        "redacted_design_artifact": redacted_record,
        "outcome_provenance": outcome_provenance,
        "training": {**history, "seconds": training_seconds},
        "training_audit": training_audit,
        "simulation_sbc": sbc,
        "validation_learning_gate": learning_gate,
        "validation_context_dependence_gate": context_gate,
        "all_sbc_gates_pass": sbc_passed,
        "all_stage1_gates_pass": passed,
        "downstream_authorized": passed,
        "downstream_scope": (
            "global all-candidate train-LOO forecast persistence only; no "
            "train-label scoring or test-outcome access"),
        "environment": {
            "python": sys.version, "platform": platform.platform(),
            "torch": str(torch.__version__), "numpy": np.__version__,
            "cuda_runtime": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "training_device": str(device),
            "simulator_device": str(simulator_device),
            "cuda_name": torch.cuda.get_device_name(device),
        },
    }
    checkpoint = save_known_p0_model(
        model, CACHE_DIR / f"{args.name}.pt", metadata)
    report = {**metadata,
              "checkpoint": {"path": str(checkpoint),
                             "sha256": file_sha256(checkpoint)},
              "fail_closed": not passed}
    output = OUTPUT_DIR / f"{args.name}_stage1.json"
    _atomic_json(output, report)
    if not passed:
        raise RuntimeError(f"Phase24 stage1 gates failed; inspect {output}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="phase24_fixed_rescue_student_s0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--sim-device", default="cuda")
    parser.add_argument("--bank-dir", type=Path,
                        default=CACHE_DIR / "simbank_t")
    parser.add_argument("--phase16-stage1", type=Path, default=OUTPUT_DIR /
                        "phase16_eventmask_student_s0_stage1.json")
    parser.add_argument("--rows", type=int, default=BANK_ROWS)
    parser.add_argument("--validation-fraction", type=float, default=.20)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--sbc-observations", type=int, default=200)
    parser.add_argument("--sbc-draws", type=int, default=250)
    parser.add_argument("--cpu-smoke", action="store_true")
    args = parser.parse_args()
    if args.cpu_smoke:
        print(json.dumps(cpu_smoke(), indent=2))
        return
    report = production(args)
    print(json.dumps({
        "downstream_authorized": report["downstream_authorized"],
        "p0_grid": report["p0_grid"],
        "checkpoint": report["checkpoint"],
    }, indent=2))


if __name__ == "__main__":
    main()
