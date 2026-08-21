#!/usr/bin/env python3
"""CUDA bank/train/forecast runner for the first four Phase-31 candidates.

This deliberately reuses the reviewed Phase-30 training and eval17 contracts:
61,440 all-event simulations, train-only NPE normalization, independent neural
and simulation streams, fail-closed learning/context/SBC gates, and a score-free
joint raw-int 2x2,048 forecast.  Proper scoring remains a separate
``phase17_evaluate.py`` process so forecasts are validated before test labels
are deserialized.
"""

from __future__ import annotations

import argparse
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
from npe_oddrin.spatial31 import (  # noqa: E402
    KmExponentialPrior, KmExponentialStudentTSimulator,
    KmMatern32NuggetPrior, KmMatern32NuggetStudentTSimulator,
    KmMatern32Prior, KmMatern32StudentTSimulator,
    SmoothMMIThresholdStudentTSimulator, SmoothThresholdPrior,
    km_matern32_nugget_bounds, load_event_midpoint_latitudes,
    mechanism_metadata, smooth_threshold_bounds, student_bounds)


ROOT = Path(__file__).resolve().parents[1]
PREFIX = "phase31"
BASE_NAMES = [
    "sigma", "tau", "mu", "kappa", "b_PDens", "b_SHDI", "b_GNIc",
    "b_Vs30", "b_EQFreq", "b_night", "b_firsthaz",
    "b_night_x_firsthaz", "nu"]


def _physical_factory(cls):
    def construct(events, device="cuda"):
        latitudes, provenance = load_event_midpoint_latitudes(events)
        simulator = cls(events, latitudes, device=device)
        simulator.phase31_spatial_design = provenance
        return simulator
    return construct


VARIANTS = {
    "km_exp": {
        "bank": CACHE_DIR / "simbank_phase31_km_exp_t",
        "bank_seed": 31_100, "posterior_seed": 31_310_000,
        "predictive_seed": 31_320_000, "dimension": 13,
        "prior": KmExponentialPrior,
        "simulator": _physical_factory(KmExponentialStudentTSimulator),
        "bounds": student_bounds, "parameter_names": BASE_NAMES,
    },
    "km_matern32": {
        "bank": CACHE_DIR / "simbank_phase31_km_matern32_t",
        "bank_seed": 31_200, "posterior_seed": 31_410_000,
        "predictive_seed": 31_420_000, "dimension": 13,
        "prior": KmMatern32Prior,
        "simulator": _physical_factory(KmMatern32StudentTSimulator),
        "bounds": student_bounds, "parameter_names": BASE_NAMES,
    },
    "km_matern32_nugget": {
        "bank": CACHE_DIR / "simbank_phase31_km_matern32_nugget_t",
        "bank_seed": 31_300, "posterior_seed": 31_510_000,
        "predictive_seed": 31_520_000, "dimension": 14,
        "prior": KmMatern32NuggetPrior,
        "simulator": _physical_factory(KmMatern32NuggetStudentTSimulator),
        "bounds": km_matern32_nugget_bounds,
        "parameter_names": BASE_NAMES + ["eta_nugget"],
    },
    "smooth_mmi": {
        "bank": CACHE_DIR / "simbank_phase31_smooth_mmi_t",
        "bank_seed": 31_400, "posterior_seed": 31_610_000,
        "predictive_seed": 31_620_000, "dimension": 14,
        "prior": SmoothThresholdPrior,
        "simulator": SmoothMMIThresholdStudentTSimulator,
        "bounds": smooth_threshold_bounds,
        "parameter_names": BASE_NAMES + ["mmi_transition_halfwidth"],
    },
}


def _source_record(_variant: str) -> dict[str, str]:
    paths = [
        Path(__file__).resolve(), ROOT / "npe_oddrin/spatial31.py",
        ROOT / "scripts/phase30_eta_models.py", ROOT / "npe_oddrin/npe.py",
        ROOT / "npe_oddrin/embedding.py", ROOT / "npe_oddrin/flows.py",
        ROOT / "npe_oddrin/simbank.py", ROOT / "npe_oddrin/simulator.py",
        ROOT / "npe_oddrin/robust_sim.py", ROOT / "npe_oddrin/grf.py",
        ROOT / "npe_oddrin/nugget17.py", ROOT / "npe_oddrin/data.py",
        ROOT / "npe_oddrin/config.py", ROOT / "npe_oddrin/eval17.py",
    ]
    return {str(path.relative_to(ROOT)): phase30._sha(path) for path in paths}


def _name(variant: str, seed: int) -> str:
    return f"{PREFIX}_{variant}_s{seed}"


def _plan_path(variant: str) -> Path:
    return OUTPUT_DIR / f"{PREFIX}_{variant}_bank.json"


def _spatial_record(simulator) -> dict:
    return getattr(simulator, "phase31_spatial_design", {
        "uses_observed_outcomes": False,
        "distance_rule": "not applicable; established degree GRF retained",
    })


def _preflight_partial_bank(bank_dir: Path) -> None:
    """Refuse gaps/extra files before the generic resumable bank writer runs.

    ``simbank.build`` resumes from the number of chunks and assumes that their
    names are the contiguous prefix.  Checking that assumption here prevents a
    gap from making it overwrite an existing later chunk or silently combine
    two construction histories.
    """

    files = sorted(bank_dir.glob("chunk_*.pt")) if bank_dir.exists() else []
    expected = [f"chunk_{index:04d}.pt" for index in range(len(files))]
    if len(files) > phase30.BANK_ROWS // 512 \
            or [path.name for path in files] != expected:
        raise RuntimeError("Phase31 partial bank is not a contiguous frozen prefix")


def build(variant: str) -> dict:
    spec = VARIANTS[variant]
    environment = phase30._cuda_environment()
    outcome_objects = phase30.load_events_cached()
    events = phase30._redact(outcome_objects)
    layout = phase30._layout(events)
    source = _source_record(variant)
    simulator = spec["simulator"](events, device="cuda")
    if simulator.device.type != "cuda":
        raise RuntimeError("Phase31 simulator is not on CUDA")
    plan = {
        "schema": "phase31-spatial-bank-v1", "variant": variant,
        "status": "building", "rows": phase30.BANK_ROWS,
        "batch": phase30.BANK_BATCH, "seed0": spec["bank_seed"],
        "device": "cuda", "layout_sha256": json_sha256(layout),
        "source_sha256": source, "environment": environment,
        "mechanism": mechanism_metadata()[variant],
        "spatial_design": _spatial_record(simulator),
        "outcome_provenance": {
            "legacy_outcome_objects_deserialized": True,
            "numeric_outcome_values_referenced": False,
            "redacted_design_used_for_simulation": True,
        },
    }
    path = _plan_path(variant)
    if path.exists():
        previous = json.loads(path.read_text())
        for key in ("schema", "variant", "rows", "batch", "seed0", "device",
                    "layout_sha256", "source_sha256", "environment",
                    "mechanism", "spatial_design"):
            if previous.get(key) != plan.get(key):
                raise RuntimeError(f"Phase31 {variant} bank plan drift: {key}")
        status = previous.get("status")
        if status == "complete":
            # A completed bank is immutable.  In particular, never recompute a
            # manifest and thereby bless a modified chunk on a routine rerun.
            manifest = bank_chunk_manifest(spec["bank"])
            if manifest["manifest_sha256"] \
                    != previous.get("manifest", {}).get("manifest_sha256"):
                raise RuntimeError(f"Phase31 {variant} completed bank changed")
            print(json.dumps({"variant": variant, "bank": str(spec["bank"]),
                              "manifest": manifest["manifest_sha256"],
                              "status": "already complete"}, indent=2))
            return previous
        if status != "building":
            raise RuntimeError(f"Phase31 {variant} bank plan has invalid status")
    else:
        phase30._atomic_json(path, plan)
    _preflight_partial_bank(spec["bank"])
    build_bank(phase30.BANK_ROWS, events, batch=phase30.BANK_BATCH,
               seed0=spec["bank_seed"], sim=simulator,
               prior=spec["prior"](), bank_dir=spec["bank"])
    manifest = bank_chunk_manifest(spec["bank"])
    completed = {**plan, "status": "complete", "manifest": {
        "directory": manifest["directory"], "n_rows": phase30.BANK_ROWS,
        "n_chunks": len(manifest["records"]),
        "manifest_sha256": manifest["manifest_sha256"],
        "records": manifest["records"]}}
    phase30._atomic_json(path, completed)
    print(json.dumps({"variant": variant, "bank": str(spec["bank"]),
                      "manifest": manifest["manifest_sha256"]}, indent=2))
    return completed


def train(variant: str, seed: int, epochs: int, patience: int) -> dict:
    if resolve_train_device().type != "cuda":
        raise RuntimeError("Phase31 NPE training requires CUDA")
    spec = VARIANTS[variant]
    name = _name(variant, seed)
    metadata_path = OUTPUT_DIR / f"{name}_meta.json"
    count_path = OUTPUT_DIR / f"{name}_predictive_counts.pt"
    posterior_path = OUTPUT_DIR / f"{name}_posterior.pt"
    checkpoint_path = CACHE_DIR / f"{name}.pt"
    for path in (metadata_path, count_path, posterior_path, checkpoint_path):
        if path.exists():
            raise FileExistsError(f"Phase31 refuses to overwrite {path}")

    plan_path = _plan_path(variant)
    if not plan_path.is_file():
        raise FileNotFoundError(plan_path)
    plan = json.loads(plan_path.read_text())
    if plan.get("schema") != "phase31-spatial-bank-v1" \
            or plan.get("status") != "complete" \
            or plan.get("variant") != variant:
        raise RuntimeError("Phase31 bank plan is incomplete")
    manifest = bank_chunk_manifest(spec["bank"])
    if manifest["manifest_sha256"] != plan["manifest"]["manifest_sha256"]:
        raise RuntimeError("Phase31 bank changed after generation")
    if _source_record(variant) != plan.get("source_sha256"):
        raise RuntimeError("Phase31 source changed after bank generation")
    # Validate and freeze the eval17 scaling-bank dependency before expensive
    # training or any real conditioning value is read.  A late failure here
    # would otherwise leave valid-but-unfinalized one-shot artifacts behind.
    standard = phase30._standard_bank_record()

    outcome_objects = phase30.load_events_cached()
    events = phase30._redact(outcome_objects)
    layout = phase30._layout(events)
    bank = load_bank(phase30.BANK_ROWS, bank_dir=spec["bank"])
    dimension = spec["dimension"]
    if bank["theta"].shape != (phase30.BANK_ROWS, dimension) \
            or bank["total"].shape != (phase30.BANK_ROWS, phase30.EXPECTED_EVENTS) \
            or bank["poly"].shape != (phase30.BANK_ROWS, phase30.EXPECTED_POLYGONS):
        raise RuntimeError("Phase31 loaded bank shapes are invalid")
    train_event = torch.tensor([event.flag == "Train" for event in events])
    simulator = spec["simulator"](events, device="cuda")
    train_polygon = train_event[simulator.poly_event_index("All")]
    if int(train_polygon.sum()) != phase30.EXPECTED_TRAIN_POLYGONS:
        raise RuntimeError("Phase31 training polygon mask changed")

    init_seed, train_seed = int(seed), int(seed) + 1_000_003
    torch.manual_seed(init_seed)
    model = NPEModel(
        events, subset="Train", use_poly=True, dim=dimension,
        transform=ParamTransform(dimension, spec["bounds"]()))
    started = time.time()
    history = train_npe(
        model, bank["theta"], bank["poly"][:, train_polygon],
        bank["total"][:, train_event], max_epochs=epochs,
        patience=patience, seed=train_seed)
    seconds = time.time() - started
    learning = {
        "first_validation_nll": float(history["val"][0]),
        "best_validation_nll": float(history["best_val"]),
    }
    learning["improvement"] = (
        learning["first_validation_nll"] - learning["best_validation_nll"])
    learning["passed"] = learning["improvement"] >= 1e-4
    context = phase30._context_gate(
        model, bank, train_polygon, train_event, train_seed)
    sbc = phase30._sbc_gate(model, simulator, spec["prior"](), seed)
    if not (learning["passed"] and context["passed"] and sbc["passed"]):
        failure = OUTPUT_DIR / f"{name}_simulation_gate_failure.json"
        phase30._atomic_json(failure, {
            "schema": "phase31-spatial-simulation-gate-failure-v1",
            "variant": variant, "learning": learning, "context": context,
            "sbc": sbc, "source_sha256": _source_record(variant)})
        raise RuntimeError(f"Phase31 simulation gates failed: {failure}")

    source = _source_record(variant)
    save_model(model, name, meta={
        "schema": "phase31-spatial-checkpoint-v1", "candidate": name,
        "variant": variant, "replicate_seed": seed,
        "bank_manifest_sha256": manifest["manifest_sha256"],
        "simulation_gates": {"learning": learning, "context": context,
                             "sbc": sbc},
        "mechanism": mechanism_metadata()[variant],
        "source_sha256": source,
    })

    total_train, polygon_train = phase30._train_counts(outcome_objects)
    log_total = torch.log(total_train + 10)
    log_polygon = torch.log(polygon_train + 10)
    posterior_rows, total_rows, polygon_rows, replicate_rows, streams = [], [], [], [], []
    prior = spec["prior"]()
    used_seeds = set()
    for replicate in range(phase30.REPLICATES):
        posterior_seed = spec["posterior_seed"] + seed + replicate * 100_003
        predictive_seed = spec["predictive_seed"] + seed + replicate * 100_003
        if posterior_seed == predictive_seed or {posterior_seed, predictive_seed} & used_seeds:
            raise RuntimeError("Phase31 posterior/predictive streams collide")
        used_seeds.update((posterior_seed, predictive_seed))
        torch.manual_seed(posterior_seed)
        posterior = model.sample(
            phase30.DRAWS, log_polygon[None], log_total[None])
        if posterior.shape != (phase30.DRAWS, dimension) \
                or not bool(torch.isfinite(prior.log_prob(posterior)).all()):
            raise RuntimeError("Phase31 posterior is invalid")
        predictive = simulator.simulate(
            posterior, subset="All", seed=predictive_seed, log_scale=False)
        total, polygon = predictive["total"], predictive["poly"]
        if total.shape != (phase30.DRAWS, phase30.EXPECTED_EVENTS) \
                or polygon.shape != (phase30.DRAWS, phase30.EXPECTED_POLYGONS) \
                or not torch.equal(total, total.round()) \
                or not torch.equal(polygon, polygon.round()) \
                or bool((total < 0).any()) or bool((polygon < 0).any()):
            raise RuntimeError("Phase31 raw predictive counts are invalid")
        posterior_rows.append(posterior.cpu())
        total_rows.append(total.to(torch.int64))
        polygon_rows.append(polygon.to(torch.int64))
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
        "parameter_order": spec["parameter_names"]})
    phase30._atomic_torch(count_path, {
        "total_count": total_count, "poly_count": poly_count,
        "replicate": replicate})

    metadata = {
        "schema": "phase31-spatial-forecast-v1", "candidate": name,
        "variant": variant, "replicate_seed": seed,
        "parameter_dimension": dimension, "parameter_order": spec["parameter_names"],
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
        "mechanism": mechanism_metadata()[variant],
        "spatial_design": _spatial_record(simulator),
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
            # Output artifacts are stored beside the metadata and named
            # relatively so a hash-preserving pod archive remains loadable.
            "posterior": {"path": posterior_path.name,
                          "sha256": phase30._sha(posterior_path),
                          "shape": list(posterior.shape)},
            "predictive_counts": {"path": count_path.name,
                "sha256": phase30._sha(count_path),
                "total_shape": list(total_count.shape),
                "poly_shape": list(poly_count.shape), "dtype": "torch.int64"}},
        "source_sha256": source, "environment": phase30._cuda_environment(),
        "interpretation": (
            "author-approved bounded Phase31 predictive experiment; the "
            "reused 57-event split remains exploratory"),
    }
    phase30._atomic_json(metadata_path, metadata)
    result = {"variant": variant, "name": name,
              "training_minutes": seconds / 60, "metadata": str(metadata_path)}
    if dimension == 14:
        result["extra_parameter_quantiles"] = torch.quantile(
            posterior[:, -1], torch.tensor([.025, .5, .975])).tolist()
    print(json.dumps(result, indent=2))
    return metadata


def self_test() -> None:
    metadata = mechanism_metadata()
    assert tuple(VARIANTS) == (
        "km_exp", "km_matern32", "km_matern32_nugget", "smooth_mmi")
    for variant, spec in VARIANTS.items():
        torch.manual_seed(31)
        theta = spec["prior"]().sample(64)
        assert theta.shape == (64, spec["dimension"]), variant
        assert bool(torch.isfinite(spec["prior"]().log_prob(theta)).all()), variant
        assert len(spec["parameter_names"]) == spec["dimension"]
        assert metadata[variant]["parameter_dimension"] == spec["dimension"]
    print("phase31 spatial self-test: PASS")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    bank = subparsers.add_parser("bank")
    bank.add_argument("--variant", choices=tuple(VARIANTS), required=True)
    fit = subparsers.add_parser("train")
    fit.add_argument("--variant", choices=tuple(VARIANTS), required=True)
    fit.add_argument("--seed", type=int, default=31)
    fit.add_argument("--epochs", type=int, default=300)
    fit.add_argument("--patience", type=int, default=20)
    subparsers.add_parser("self-test")
    args = parser.parse_args()
    if args.command == "bank":
        build(args.variant)
    elif args.command == "train":
        train(args.variant, args.seed, args.epochs, args.patience)
    else:
        self_test()


if __name__ == "__main__":
    main()
