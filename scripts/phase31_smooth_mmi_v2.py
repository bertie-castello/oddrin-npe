#!/usr/bin/env python3
"""Standalone CUDA bank/train/forecast runner for smooth-MMI Phase31 v2.

This namespace is intentionally separate from the frozen Phase31 physical-km
banks and their seed-31/32 artifacts.  It builds a fresh 61,440-row bank only
after the exact failing seed-31400, 1,024-row all-event CUDA simulation passes
twice bit-for-bit.  Training retains the reviewed Phase30/eval17 contract and
does not score or index a held-out outcome.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import scripts.phase30_eta_models as phase30  # noqa: E402
from npe_oddrin.config import CACHE_DIR, OUTPUT_DIR, resolve_train_device  # noqa: E402
from npe_oddrin.eval17 import bank_chunk_manifest, json_sha256  # noqa: E402
from npe_oddrin.flows import ParamTransform  # noqa: E402
from npe_oddrin.npe import NPEModel, save_model, train_npe  # noqa: E402
from npe_oddrin.simbank import build as build_bank, load as load_bank  # noqa: E402
from npe_oddrin.smoothmmi31v2 import (  # noqa: E402
    SmoothMMIThresholdStudentTSimulatorV2, SmoothThresholdPrior,
    mechanism_metadata_v2, smooth_threshold_bounds)


ROOT = Path(__file__).resolve().parents[1]
VARIANT = "smooth_mmi_v2"
BANK_DIR = CACHE_DIR / "simbank_phase31_smooth_mmi_v2_t"
PLAN_PATH = OUTPUT_DIR / "phase31_smooth_mmi_v2_bank.json"
BANK_SEED = 31_400
POSTERIOR_SEED = 31_610_000
PREDICTIVE_SEED = 31_620_000
DIMENSION = 14
PARAMETER_NAMES = [
    "sigma", "tau", "mu", "kappa", "b_PDens", "b_SHDI", "b_GNIc",
    "b_Vs30", "b_EQFreq", "b_night", "b_firsthaz",
    "b_night_x_firsthaz", "nu", "mmi_transition_halfwidth"]


def _source_record() -> dict[str, str]:
    paths = [
        Path(__file__).resolve(), ROOT / "npe_oddrin/smoothmmi31v2.py",
        ROOT / "npe_oddrin/spatial31.py",
        ROOT / "scripts/phase30_eta_models.py", ROOT / "npe_oddrin/npe.py",
        ROOT / "npe_oddrin/embedding.py", ROOT / "npe_oddrin/flows.py",
        ROOT / "npe_oddrin/simbank.py", ROOT / "npe_oddrin/simulator.py",
        ROOT / "npe_oddrin/robust_sim.py", ROOT / "npe_oddrin/grf.py",
        ROOT / "npe_oddrin/priors.py", ROOT / "npe_oddrin/nugget17.py",
        ROOT / "npe_oddrin/data.py", ROOT / "npe_oddrin/config.py",
        ROOT / "npe_oddrin/eval17.py",
    ]
    return {str(path.relative_to(ROOT)): phase30._sha(path) for path in paths}


def _tensor_sha(value: torch.Tensor) -> str:
    array = value.detach().cpu().contiguous().numpy()
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(json.dumps(list(array.shape)).encode())
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _validate_raw_counts(result: dict, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    total, polygon = result["total"], result["poly"]
    if total.shape != (rows, phase30.EXPECTED_EVENTS) \
            or polygon.shape != (rows, phase30.EXPECTED_POLYGONS) \
            or not bool(torch.isfinite(total).all()) \
            or not bool(torch.isfinite(polygon).all()) \
            or not torch.equal(total, total.round()) \
            or not torch.equal(polygon, polygon.round()) \
            or bool((total < 0).any()) or bool((polygon < 0).any()):
        raise RuntimeError("Phase31 smooth-MMI v2 raw counts are invalid")
    return total.to(torch.int64), polygon.to(torch.int64)


def cuda_smoke(*, quiet: bool = False) -> dict:
    """Reproduce the formerly failing first bank pass twice on CUDA."""

    environment = phase30._cuda_environment()
    outcome_objects = phase30.load_events_cached()
    events = phase30._redact(outcome_objects)
    layout = phase30._layout(events)
    simulator = SmoothMMIThresholdStudentTSimulatorV2(events, device="cuda")
    if simulator.device.type != "cuda":
        raise RuntimeError("Phase31 smooth-MMI v2 smoke is not on CUDA")

    repetitions = []
    for _ in range(2):
        torch.manual_seed(BANK_SEED)
        theta = SmoothThresholdPrior().sample(phase30.BANK_BATCH)
        simulator.reset_rng_buffers()
        result = simulator.simulate(theta, subset="All", log_scale=False)
        total, polygon = _validate_raw_counts(result, phase30.BANK_BATCH)
        repetitions.append({
            "theta": theta, "total": total, "polygon": polygon,
            "theta_sha256": _tensor_sha(theta),
            "total_count_sha256": _tensor_sha(total),
            "polygon_count_sha256": _tensor_sha(polygon),
        })
    for key in ("theta", "total", "polygon"):
        if not torch.equal(repetitions[0][key], repetitions[1][key]):
            raise RuntimeError(f"Phase31 smooth-MMI v2 CUDA smoke {key} changed")
    record = {
        "schema": "phase31-smooth-mmi-v2-prebank-cuda-smoke-v1",
        "seed": BANK_SEED, "rows": phase30.BANK_BATCH,
        "subset": "All", "runs": 2, "bit_exact_repeat": True,
        "layout_sha256": json_sha256(layout),
        "theta_sha256": repetitions[0]["theta_sha256"],
        "total_count_sha256": repetitions[0]["total_count_sha256"],
        "polygon_count_sha256": repetitions[0]["polygon_count_sha256"],
        "total_shape": list(repetitions[0]["total"].shape),
        "polygon_shape": list(repetitions[0]["polygon"].shape),
        "finite_nonnegative_integer_counts": True,
        "legacy_outcome_objects_deserialized": True,
        "numeric_outcome_values_referenced": False,
        "redacted_design_used": True,
        "environment": environment,
    }
    if not quiet:
        print(json.dumps(record, indent=2))
    return record


def _preflight_partial_bank() -> None:
    files = sorted(BANK_DIR.glob("chunk_*.pt")) if BANK_DIR.exists() else []
    expected = [f"chunk_{index:04d}.pt" for index in range(len(files))]
    if len(files) > phase30.BANK_ROWS // 512 \
            or [path.name for path in files] != expected:
        raise RuntimeError("Phase31 smooth-MMI v2 partial bank is not contiguous")


def build() -> dict:
    smoke = cuda_smoke(quiet=True)
    outcome_objects = phase30.load_events_cached()
    events = phase30._redact(outcome_objects)
    layout = phase30._layout(events)
    source = _source_record()
    plan = {
        "schema": "phase31-smooth-mmi-v2-bank-v1", "variant": VARIANT,
        "status": "building", "rows": phase30.BANK_ROWS,
        "batch": phase30.BANK_BATCH, "seed0": BANK_SEED,
        "device": "cuda", "layout_sha256": json_sha256(layout),
        "source_sha256": source, "environment": smoke["environment"],
        "mechanism": mechanism_metadata_v2(), "prebank_cuda_smoke": smoke,
        "outcome_provenance": {
            "legacy_outcome_objects_deserialized": True,
            "numeric_outcome_values_referenced": False,
            "redacted_design_used_for_simulation": True,
        },
    }
    if PLAN_PATH.exists():
        previous = json.loads(PLAN_PATH.read_text())
        for key in ("schema", "variant", "rows", "batch", "seed0", "device",
                    "layout_sha256", "source_sha256", "environment",
                    "mechanism", "prebank_cuda_smoke"):
            if previous.get(key) != plan.get(key):
                raise RuntimeError(f"Phase31 smooth-MMI v2 plan drift: {key}")
        if previous.get("status") == "complete":
            manifest = bank_chunk_manifest(BANK_DIR)
            if manifest["manifest_sha256"] \
                    != previous.get("manifest", {}).get("manifest_sha256"):
                raise RuntimeError("Phase31 smooth-MMI v2 completed bank changed")
            print(json.dumps({"bank": str(BANK_DIR), "status": "already complete",
                              "manifest": manifest["manifest_sha256"]}, indent=2))
            return previous
        if previous.get("status") != "building":
            raise RuntimeError("Phase31 smooth-MMI v2 plan status is invalid")
    else:
        phase30._atomic_json(PLAN_PATH, plan)
    _preflight_partial_bank()
    simulator = SmoothMMIThresholdStudentTSimulatorV2(events, device="cuda")
    build_bank(phase30.BANK_ROWS, events, batch=phase30.BANK_BATCH,
               seed0=BANK_SEED, sim=simulator, prior=SmoothThresholdPrior(),
               bank_dir=BANK_DIR)
    manifest = bank_chunk_manifest(BANK_DIR)
    complete = {**plan, "status": "complete", "manifest": {
        "directory": manifest["directory"], "n_rows": phase30.BANK_ROWS,
        "n_chunks": len(manifest["records"]),
        "manifest_sha256": manifest["manifest_sha256"],
        "records": manifest["records"]}}
    phase30._atomic_json(PLAN_PATH, complete)
    print(json.dumps({"bank": str(BANK_DIR),
                      "manifest": manifest["manifest_sha256"]}, indent=2))
    return complete


def train(seed: int, epochs: int, patience: int) -> dict:
    if resolve_train_device().type != "cuda":
        raise RuntimeError("Phase31 smooth-MMI v2 NPE training requires CUDA")
    name = f"phase31_smooth_mmi_v2_s{seed}"
    metadata_path = OUTPUT_DIR / f"{name}_meta.json"
    count_path = OUTPUT_DIR / f"{name}_predictive_counts.pt"
    posterior_path = OUTPUT_DIR / f"{name}_posterior.pt"
    checkpoint_path = CACHE_DIR / f"{name}.pt"
    for path in (metadata_path, count_path, posterior_path, checkpoint_path):
        if path.exists():
            raise FileExistsError(f"Phase31 smooth-MMI v2 refuses to overwrite {path}")

    if not PLAN_PATH.is_file():
        raise FileNotFoundError(PLAN_PATH)
    plan = json.loads(PLAN_PATH.read_text())
    if plan.get("schema") != "phase31-smooth-mmi-v2-bank-v1" \
            or plan.get("status") != "complete" \
            or plan.get("variant") != VARIANT:
        raise RuntimeError("Phase31 smooth-MMI v2 bank plan is incomplete")
    manifest = bank_chunk_manifest(BANK_DIR)
    if manifest["manifest_sha256"] != plan["manifest"]["manifest_sha256"]:
        raise RuntimeError("Phase31 smooth-MMI v2 bank changed")
    if _source_record() != plan.get("source_sha256"):
        raise RuntimeError("Phase31 smooth-MMI v2 source changed after bank")
    standard = phase30._standard_bank_record()

    outcome_objects = phase30.load_events_cached()
    events = phase30._redact(outcome_objects)
    layout = phase30._layout(events)
    bank = load_bank(phase30.BANK_ROWS, bank_dir=BANK_DIR)
    prior = SmoothThresholdPrior()
    if bank["theta"].shape != (phase30.BANK_ROWS, DIMENSION) \
            or bank["total"].shape != (phase30.BANK_ROWS, phase30.EXPECTED_EVENTS) \
            or bank["poly"].shape != (phase30.BANK_ROWS, phase30.EXPECTED_POLYGONS) \
            or not bool(torch.isfinite(prior.log_prob(bank["theta"])).all()) \
            or not bool(torch.isfinite(bank["total"]).all()) \
            or not bool(torch.isfinite(bank["poly"]).all()):
        raise RuntimeError("Phase31 smooth-MMI v2 bank tensors are invalid")
    train_event = torch.tensor([event.flag == "Train" for event in events])
    simulator = SmoothMMIThresholdStudentTSimulatorV2(events, device="cuda")
    train_polygon = train_event[simulator.poly_event_index("All")]
    if int(train_polygon.sum()) != phase30.EXPECTED_TRAIN_POLYGONS:
        raise RuntimeError("Phase31 smooth-MMI v2 training polygon mask changed")

    init_seed, train_seed = int(seed), int(seed) + 1_000_003
    torch.manual_seed(init_seed)
    model = NPEModel(
        events, subset="Train", use_poly=True, dim=DIMENSION,
        transform=ParamTransform(DIMENSION, smooth_threshold_bounds()))
    started = time.time()
    history = train_npe(
        model, bank["theta"], bank["poly"][:, train_polygon],
        bank["total"][:, train_event], max_epochs=epochs,
        patience=patience, seed=train_seed)
    seconds = time.time() - started
    learning = {"first_validation_nll": float(history["val"][0]),
                "best_validation_nll": float(history["best_val"])}
    learning["improvement"] = (
        learning["first_validation_nll"] - learning["best_validation_nll"])
    learning["passed"] = learning["improvement"] >= 1e-4
    context = phase30._context_gate(
        model, bank, train_polygon, train_event, train_seed)
    sbc = phase30._sbc_gate(
        model, simulator, SmoothThresholdPrior(), seed)
    if not (learning["passed"] and context["passed"] and sbc["passed"]):
        failure = OUTPUT_DIR / f"{name}_simulation_gate_failure.json"
        phase30._atomic_json(failure, {
            "schema": "phase31-smooth-mmi-v2-simulation-gate-failure-v1",
            "learning": learning, "context": context, "sbc": sbc,
            "source_sha256": _source_record()})
        raise RuntimeError(f"Phase31 smooth-MMI v2 gates failed: {failure}")

    source = _source_record()
    save_model(model, name, meta={
        "schema": "phase31-smooth-mmi-v2-checkpoint-v1",
        "candidate": name, "variant": VARIANT, "replicate_seed": seed,
        "bank_manifest_sha256": manifest["manifest_sha256"],
        "simulation_gates": {"learning": learning, "context": context,
                             "sbc": sbc},
        "mechanism": mechanism_metadata_v2(), "source_sha256": source})

    total_train, polygon_train = phase30._train_counts(outcome_objects)
    log_total = torch.log(total_train + 10)
    log_polygon = torch.log(polygon_train + 10)
    posterior_rows, total_rows, polygon_rows, replicate_rows, streams = [], [], [], [], []
    used_seeds = set()
    for replicate in range(phase30.REPLICATES):
        posterior_seed = POSTERIOR_SEED + seed + replicate * 100_003
        predictive_seed = PREDICTIVE_SEED + seed + replicate * 100_003
        if {posterior_seed, predictive_seed} & used_seeds \
                or posterior_seed == predictive_seed:
            raise RuntimeError("Phase31 smooth-MMI v2 RNG streams collide")
        used_seeds.update((posterior_seed, predictive_seed))
        torch.manual_seed(posterior_seed)
        posterior = model.sample(
            phase30.DRAWS, log_polygon[None], log_total[None])
        if posterior.shape != (phase30.DRAWS, DIMENSION) \
                or not bool(torch.isfinite(prior.log_prob(posterior)).all()):
            raise RuntimeError("Phase31 smooth-MMI v2 posterior is invalid")
        predictive = simulator.simulate(
            posterior, subset="All", seed=predictive_seed, log_scale=False)
        total, polygon = _validate_raw_counts(predictive, phase30.DRAWS)
        posterior_rows.append(posterior.cpu())
        total_rows.append(total); polygon_rows.append(polygon)
        replicate_rows.append(torch.full(
            (phase30.DRAWS,), replicate, dtype=torch.int64))
        streams.append({"replicate": replicate, "draws": phase30.DRAWS,
                        "posterior_seed": posterior_seed,
                        "predictive_seed": predictive_seed})

    posterior = torch.cat(posterior_rows)
    total_count, poly_count = torch.cat(total_rows), torch.cat(polygon_rows)
    replicate = torch.cat(replicate_rows)
    phase30._atomic_torch(posterior_path, {
        "posterior": posterior, "replicate": replicate,
        "parameter_order": PARAMETER_NAMES})
    phase30._atomic_torch(count_path, {
        "total_count": total_count, "poly_count": poly_count,
        "replicate": replicate})
    metadata = {
        "schema": "phase31-smooth-mmi-v2-forecast-v1", "candidate": name,
        "variant": VARIANT, "replicate_seed": seed,
        "parameter_dimension": DIMENSION, "parameter_order": PARAMETER_NAMES,
        "layout": layout, "layout_sha256": json_sha256(layout),
        "bank": standard,
        "training_bank": {"directory": manifest["directory"],
                          "n_rows": phase30.BANK_ROWS,
                          "manifest_sha256": manifest["manifest_sha256"]},
        "checkpoint": {"path": str(Path("..") / "cache" / checkpoint_path.name),
                       "sha256": phase30._sha(checkpoint_path)},
        "training": {"seconds": seconds, "epochs": len(history["train"]),
                     "device": str(resolve_train_device()),
                     "initialization_seed": init_seed,
                     "split_and_minibatch_seed": train_seed,
                     "best_validation_nll": learning["best_validation_nll"]},
        "simulation_only_gates": {"learning": learning, "context": context,
                                  "sbc": sbc, "passed": True},
        "mechanism": mechanism_metadata_v2(),
        "prebank_cuda_smoke": plan["prebank_cuda_smoke"],
        "predictive_replicates": streams,
        "joint_predictive_rows_paired": True,
        "raw_integer_joint_counts_used": True,
        "forecast_persisted_before_ppc": True,
        "ppc_or_proper_scores_computed_by_this_runner": False,
        "real_test_outcomes_accessed_or_scored": False,
        "real_train_outcomes_used_only_for_conditioning": True,
        "outcome_provenance": {
            "legacy_outcome_objects_deserialized": True,
            "numeric_train_values_referenced_for_conditioning": True,
            "numeric_test_values_indexed_or_referenced": False},
        "artifacts": {
            "posterior": {"path": posterior_path.name,
                          "sha256": phase30._sha(posterior_path),
                          "shape": list(posterior.shape)},
            "predictive_counts": {"path": count_path.name,
                "sha256": phase30._sha(count_path),
                "total_shape": list(total_count.shape),
                "poly_shape": list(poly_count.shape), "dtype": "torch.int64"}},
        "source_sha256": source, "environment": phase30._cuda_environment(),
        "interpretation": (
            "isolated numerical correction of the author-approved Phase31 "
            "smooth whole-predictor experiment; current split exploratory"),
    }
    phase30._atomic_json(metadata_path, metadata)
    print(json.dumps({
        "name": name, "training_minutes": seconds / 60,
        "width_quantiles": torch.quantile(
            posterior[:, -1], torch.tensor([.025, .5, .975])).tolist(),
        "metadata": str(metadata_path)}, indent=2))
    return metadata


def self_test() -> None:
    torch.manual_seed(31)
    prior = SmoothThresholdPrior()
    theta = prior.sample(64)
    assert theta.shape == (64, DIMENSION)
    assert bool(torch.isfinite(prior.log_prob(theta)).all())
    assert len(PARAMETER_NAMES) == DIMENSION
    assert mechanism_metadata_v2()["positive_active_cells_changed_from_v1"] is False
    print("phase31 smooth-MMI v2 self-test: PASS")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("cuda-smoke")
    subparsers.add_parser("bank")
    fit = subparsers.add_parser("train")
    fit.add_argument("--seed", type=int, default=31)
    fit.add_argument("--epochs", type=int, default=300)
    fit.add_argument("--patience", type=int, default=20)
    subparsers.add_parser("self-test")
    args = parser.parse_args()
    if args.command == "cuda-smoke":
        cuda_smoke()
    elif args.command == "bank":
        build()
    elif args.command == "train":
        train(args.seed, args.epochs, args.patience)
    else:
        self_test()


if __name__ == "__main__":
    main()
