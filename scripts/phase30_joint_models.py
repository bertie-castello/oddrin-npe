#!/usr/bin/env python3
"""Full CUDA bank/NPE attempts for the three untrained joint spatial models.

The flow conditions on mortality, displacement and building-damage aggregates.
For like-for-like ``eval17`` scoring, saved joint predictive rows are projected
to their mortality marginal (170 event totals and the original 1,225 mortality
polygons) before any held-out score is read.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import torch
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import scripts.phase30_eta_models as base
from npe_oddrin.config import (
    CACHE_DIR, DATA_DIR, OUTPUT_DIR, resolve_train_device)
from npe_oddrin.data import (
    IMPACT_TYPES, load_events_cached, load_multi_impacts_cached,
    multi_event_totals)
from npe_oddrin.embedding import MultiEmbedding
from npe_oddrin.eval17 import bank_chunk_manifest, json_sha256
from npe_oddrin.flows import ParamTransform
from npe_oddrin.jointhazardshare26 import (
    JointHazardShareMultiTPrior, JointHazardShareMultiTSimulator,
    joint_hazard_share_bounds)
from npe_oddrin.jointnugget24 import (
    JointNuggetMultiTPrior, JointNuggetMultiTSimulator, joint_nugget_bounds)
from npe_oddrin.jointrange28 import (
    JointRangeMultiTPrior, JointRangeMultiTSimulator, joint_range_bounds)
from npe_oddrin.npe import NPEModel, save_model, train_npe
from npe_oddrin.simbank import load as load_bank


BASE_NAMES = [
    "sigma", "tau", "mu", "kappa", "b_PDens", "b_SHDI", "b_GNIc",
    "b_Vs30", "b_EQFreq", "b_night", "b_firsthaz",
    "b_night_x_firsthaz", "sigma_disp", "sigma_bd", "rho_cross_impact",
    "mu_disp", "kappa_disp", "mu_bd", "kappa_bd", "nu"]


class JointNuggetAdapter(JointNuggetMultiTSimulator):
    def __init__(self, events, device="cuda"):
        super().__init__(events, load_multi_impacts_cached(events), device=device)


class JointHazardAdapter(JointHazardShareMultiTSimulator):
    def __init__(self, events, device="cuda"):
        super().__init__(events, load_multi_impacts_cached(events), device=device)


class JointRangeAdapter(JointRangeMultiTSimulator):
    def __init__(self, events, device="cuda"):
        super().__init__(events, load_multi_impacts_cached(events), device=device)


JOINT = {
    "joint_nugget": {
        "bank": CACHE_DIR / "simbank_phase30_joint_nugget_t",
        "bank_seed": 31_100,
        "posterior_seed": 31_310_000,
        "predictive_seed": 31_320_000,
        "prior": JointNuggetMultiTPrior, "simulator": JointNuggetAdapter,
        "bounds": joint_nugget_bounds,
        "parameter_names": BASE_NAMES + ["eta_nugget"],
        "module": "jointnugget24.py",
    },
    "joint_hazardshare": {
        "bank": CACHE_DIR / "simbank_phase30_joint_hazardshare_t",
        "bank_seed": 31_200,
        "posterior_seed": 31_410_000,
        "predictive_seed": 31_420_000,
        "prior": JointHazardShareMultiTPrior, "simulator": JointHazardAdapter,
        "bounds": joint_hazard_share_bounds,
        "parameter_names": BASE_NAMES + ["phi_hazard_share"],
        "module": "jointhazardshare26.py",
    },
    "joint_range": {
        "bank": CACHE_DIR / "simbank_phase30_joint_range_t",
        "bank_seed": 31_300,
        "posterior_seed": 31_510_000,
        "predictive_seed": 31_520_000,
        "prior": JointRangeMultiTPrior, "simulator": JointRangeAdapter,
        "bounds": joint_range_bounds,
        "parameter_names": BASE_NAMES + ["w_short_range"],
        "module": "jointrange28.py",
    },
}


def _source_record(variant: str) -> dict:
    root = Path(__file__).resolve().parents[1]
    paths = [
        Path(__file__).resolve(), root / "scripts/phase30_eta_models.py",
        root / f"npe_oddrin/{JOINT[variant]['module']}",
        root / "npe_oddrin/multisim.py", root / "npe_oddrin/npe.py",
        root / "npe_oddrin/embedding.py", root / "npe_oddrin/flows.py",
        root / "npe_oddrin/simbank.py", root / "npe_oddrin/simulator.py",
        root / "npe_oddrin/robust_sim.py", root / "npe_oddrin/grf.py",
        root / "npe_oddrin/data.py", root / "npe_oddrin/config.py",
    ]
    return {str(path.relative_to(root)): base._sha(path) for path in paths}


def install() -> None:
    base.VARIANTS.update(JOINT)
    base._source_record = _source_record


def _multi_axes(multi) -> tuple[torch.Tensor, torch.Tensor]:
    impact, train = [], []
    for record in multi:
        for index, name in enumerate(IMPACT_TYPES):
            count = len(record.of(name))
            impact.extend([index] * count)
            train.extend([record.flag == "Train"] * count)
    return (torch.tensor(impact, dtype=torch.long),
            torch.tensor(train, dtype=torch.bool))


def _design_only_availability(events, multi) -> torch.Tensor:
    """Read total identifiers, never their numeric outcome column."""
    table = pd.read_feather(
        DATA_DIR / "impact_totals_mv.feather", columns=["event_i", "impact"])
    keys = set(zip(table["event_i"].astype(int), table["impact"].astype(str)))
    available = torch.zeros(len(events), len(IMPACT_TYPES), dtype=torch.bool)
    for event_index, (event, record) in enumerate(zip(events, multi)):
        for impact_index, name in enumerate(IMPACT_TYPES):
            if (event.event_id, name) in keys \
                    and (name != "buildDam" or record.has_buildings):
                available[event_index, impact_index] = True
    return available


def train(variant: str, seed: int, epochs: int, patience: int) -> dict:
    if resolve_train_device().type != "cuda":
        raise RuntimeError("Phase30 joint training requires CUDA")
    spec = JOINT[variant]
    name = f"phase30_{variant}_s{seed}"
    meta_path = OUTPUT_DIR / f"{name}_meta.json"
    counts_path = OUTPUT_DIR / f"{name}_predictive_counts.pt"
    posterior_path = OUTPUT_DIR / f"{name}_posterior.pt"
    checkpoint_path = CACHE_DIR / f"{name}.pt"
    for path in (meta_path, counts_path, posterior_path, checkpoint_path):
        if path.exists():
            raise FileExistsError(f"Phase30 refuses to overwrite {path}")

    plan_path = OUTPUT_DIR / f"phase30_{variant}_bank.json"
    plan = json.loads(plan_path.read_text())
    manifest = bank_chunk_manifest(spec["bank"])
    if plan.get("status") != "complete" \
            or plan.get("manifest", {}).get("manifest_sha256") \
            != manifest["manifest_sha256"] \
            or plan.get("source_sha256") != _source_record(variant):
        raise RuntimeError("Phase30 joint bank provenance failed")

    outcomes = load_events_cached()
    events = base._redact(outcomes)
    layout = base._layout(events)
    multi = load_multi_impacts_cached(events)
    simulator = spec["simulator"](events, device="cuda")
    bank = load_bank(base.BANK_ROWS, bank_dir=spec["bank"])
    if bank["theta"].shape != (base.BANK_ROWS, 21) \
            or bank["total"].shape != (base.BANK_ROWS, 170, 3):
        raise RuntimeError("Phase30 joint bank theta/total shapes are invalid")
    impact_index, polygon_train_design = _multi_axes(multi)
    if bank["poly"].shape[1] != len(impact_index):
        raise RuntimeError("Phase30 joint polygon layout changed")
    train_event = torch.tensor([event.flag == "Train" for event in events])
    train_polygon = train_event[simulator.poly_event_index("All")]
    availability = _design_only_availability(events, multi)
    embedding = MultiEmbedding(events, multi, availability, subset="Train")
    init_seed, train_seed = seed, seed + 1_000_003
    torch.manual_seed(init_seed)
    model = NPEModel(
        events, subset="Train", dim=21,
        transform=ParamTransform(21, spec["bounds"]()), embedding=embedding)
    started = time.time()
    history = train_npe(
        model, bank["theta"], bank["poly"][:, train_polygon],
        bank["total"][:, train_event, :], max_epochs=epochs,
        patience=patience, seed=train_seed)
    seconds = time.time() - started
    learning = {"first_validation_nll": float(history["val"][0]),
                "best_validation_nll": float(history["best_val"])}
    learning["improvement"] = (
        learning["first_validation_nll"] - learning["best_validation_nll"])
    learning["passed"] = learning["improvement"] >= 1e-4
    context = base._context_gate(
        model, bank, train_polygon, train_event, train_seed)
    sbc = base._sbc_gate(model, simulator, spec["prior"](), seed)
    if not (learning["passed"] and context["passed"] and sbc["passed"]):
        failure = OUTPUT_DIR / f"{name}_simulation_gate_failure.json"
        base._atomic_json(failure, {"learning": learning, "context": context,
                                    "sbc": sbc})
        raise RuntimeError(f"Phase30 joint simulation gates failed: {failure}")

    source = _source_record(variant)
    save_model(model, name, meta={
        "schema": "phase30-joint-checkpoint-v1", "candidate": name,
        "variant": variant, "replicate_seed": seed,
        "bank_manifest_sha256": manifest["manifest_sha256"],
        "simulation_gates": {"learning": learning, "context": context,
                             "sbc": sbc}, "source_sha256": source})

    # Only training-event outcomes condition the posterior.  The legacy
    # multivariate cache contains test values in memory, but they are neither
    # selected nor scored in this runner.
    total_log, _availability = multi_event_totals(outcomes, multi)
    train_polygon_values = []
    for record in multi:
        if record.flag != "Train":
            continue
        for name in IMPACT_TYPES:
            train_polygon_values.extend(float(item.observed)
                                        for item in record.of(name))
    x_poly = torch.log(torch.tensor(
        train_polygon_values, dtype=torch.float32) + 10)[None]
    x_total = total_log[train_event][None]
    if x_poly.shape[1] != int(polygon_train_design.sum()):
        raise RuntimeError("Phase30 joint training observation layout changed")
    mortality_polygon = impact_index == 0
    if int(mortality_polygon.sum()) != 1_225:
        raise RuntimeError("Phase30 mortality marginal polygon count changed")
    prior = spec["prior"]()
    posterior_rows, total_rows, polygon_rows, replicate_rows, streams = [], [], [], [], []
    for replicate_index in range(base.REPLICATES):
        posterior_seed = (spec["posterior_seed"] + seed
                          + replicate_index * 100_003)
        predictive_seed = (spec["predictive_seed"] + seed
                           + replicate_index * 100_003)
        torch.manual_seed(posterior_seed)
        posterior = model.sample(base.DRAWS, x_poly, x_total)
        if posterior.shape != (base.DRAWS, 21) \
                or not bool(torch.isfinite(prior.log_prob(posterior)).all()):
            raise RuntimeError("Phase30 joint posterior is invalid")
        predictive = simulator.simulate(
            posterior, subset="All", seed=predictive_seed, log_scale=False)
        total = predictive["total"][:, :, 0]
        polygon = predictive["poly"][:, mortality_polygon]
        if total.shape != (base.DRAWS, 170) \
                or polygon.shape != (base.DRAWS, 1_225) \
                or not torch.equal(total, total.round()) \
                or not torch.equal(polygon, polygon.round()) \
                or bool((total < 0).any()) or bool((polygon < 0).any()):
            raise RuntimeError("Phase30 joint mortality forecast is invalid")
        posterior_rows.append(posterior.cpu())
        total_rows.append(total.to(torch.int64))
        polygon_rows.append(polygon.to(torch.int64))
        replicate_rows.append(torch.full(
            (base.DRAWS,), replicate_index, dtype=torch.int64))
        streams.append({"replicate": replicate_index, "draws": base.DRAWS,
                        "posterior_seed": posterior_seed,
                        "predictive_seed": predictive_seed})
    posterior = torch.cat(posterior_rows)
    total_count, poly_count = torch.cat(total_rows), torch.cat(polygon_rows)
    replicate = torch.cat(replicate_rows)
    base._atomic_torch(posterior_path, {
        "posterior": posterior, "replicate": replicate,
        "parameter_order": spec["parameter_names"]})
    base._atomic_torch(counts_path, {
        "total_count": total_count, "poly_count": poly_count,
        "replicate": replicate})
    standard = base._standard_bank_record()
    metadata = {
        "schema": "phase30-joint-forecast-v1", "candidate": name,
        "variant": variant, "replicate_seed": seed,
        "parameter_dimension": 21, "layout": layout,
        "layout_sha256": json_sha256(layout), "bank": standard,
        "training_bank": {"directory": manifest["directory"],
                          "n_rows": base.BANK_ROWS,
                          "manifest_sha256": manifest["manifest_sha256"]},
        "checkpoint": {"path": str(checkpoint_path),
                       "sha256": base._sha(checkpoint_path)},
        "training": {"seconds": seconds, "epochs": len(history["train"]),
                     "device": str(resolve_train_device()),
                     "best_validation_nll": learning["best_validation_nll"]},
        "simulation_only_gates": {"learning": learning, "context": context,
                                  "sbc": sbc, "passed": True},
        "predictive_replicates": streams,
        "joint_predictive_rows_paired": True,
        "raw_integer_joint_counts_used": True,
        "forecast_persisted_before_ppc": True,
        "ppc_or_proper_scores_computed_by_this_runner": False,
        "real_test_outcomes_accessed_or_scored": False,
        "real_train_outcomes_used_only_for_conditioning": True,
        "forecast_channel": "mortality marginal of jointly conditioned model",
        "artifacts": {
            "posterior": {"path": str(posterior_path),
                          "sha256": base._sha(posterior_path),
                          "shape": list(posterior.shape)},
            "predictive_counts": {"path": str(counts_path),
                "sha256": base._sha(counts_path),
                "total_shape": list(total_count.shape),
                "poly_shape": list(poly_count.shape), "dtype": "torch.int64"}},
        "source_sha256": source, "environment": base._cuda_environment(),
        "interpretation": (
            "full joint-impact predictive experiment overriding an earlier "
            "summary-recovery screen; current-split scoring is exploratory"),
    }
    base._atomic_json(meta_path, metadata)
    print(json.dumps({"variant": variant, "name": name,
                      "training_minutes": seconds / 60,
                      "posterior_extension_quantiles": torch.quantile(
                          posterior[:, -1], torch.tensor([.025, .5, .975])).tolist(),
                      "metadata": str(meta_path)}, indent=2))
    return metadata


def self_test() -> None:
    install()
    for variant, spec in JOINT.items():
        torch.manual_seed(31)
        theta = spec["prior"]().sample(16)
        assert theta.shape == (16, 21), variant
        assert torch.isfinite(spec["prior"]().log_prob(theta)).all(), variant
        assert len(spec["parameter_names"]) == 21
    print("phase30 joint self-test: PASS")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    bank = sub.add_parser("bank")
    bank.add_argument("--variant", choices=tuple(JOINT), required=True)
    train_parser = sub.add_parser("train")
    train_parser.add_argument("--variant", choices=tuple(JOINT), required=True)
    train_parser.add_argument("--seed", type=int, default=31)
    train_parser.add_argument("--epochs", type=int, default=300)
    train_parser.add_argument("--patience", type=int, default=20)
    sub.add_parser("self-test")
    args = parser.parse_args()
    install()
    if args.command == "bank":
        base.build(args.variant)
    elif args.command == "train":
        train(args.variant, args.seed, args.epochs, args.patience)
    else:
        self_test()


if __name__ == "__main__":
    main()
