#!/usr/bin/env python3
"""Train the two previously screen-stopped spatial eta extensions in full.

This runner deliberately overrides the Phase17/20 recovery-screen NO_GO for a
bounded predictive experiment requested by the dissertation author.  It builds
one 61,440-row all-event CUDA simbank and one 14-D mortality NPE per variant:

``nugget``
    ``sqrt(1-eta) * structured_GRF + sqrt(eta) * iid_N(0,1)``, with the
    preregistered ``eta ~ Beta(1,4)`` prior.

``nonstation``
    population-RMS-preserving redistribution of local variance by the fixed
    within-event MMI covariate, ``eta_mmi ~ U(-.4,.4)``.

No proper score or test outcome is read here.  The output is a score-free,
joint, raw-int 2x2,048 all-event forecast compatible with ``eval17``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from npe_oddrin.config import (  # noqa: E402
    CACHE_DIR, OUTPUT_DIR, UNIFORM_BOUNDS, resolve_train_device)
from npe_oddrin.data import load_events_cached  # noqa: E402
from npe_oddrin.eval17 import bank_chunk_manifest, json_sha256  # noqa: E402
from npe_oddrin.flows import ParamTransform  # noqa: E402
from npe_oddrin.nonstation20 import (  # noqa: E402
    NonstationaryMMIPrior, NonstationaryMMIStudentTSimulator,
    nonstationary_bounds)
from npe_oddrin.npe import NPEModel, save_model, train_npe  # noqa: E402
from npe_oddrin.nugget17 import (  # noqa: E402
    NuggetPrior, NuggetStudentTSimulator, nugget_bounds)
from npe_oddrin.robust_sim import NU_MAX, NU_MIN  # noqa: E402
from npe_oddrin.simbank import build as build_bank, load as load_bank  # noqa: E402


BANK_ROWS = 61_440
BANK_BATCH = 1_024
EXPECTED_EVENTS = 170
EXPECTED_POLYGONS = 1_225
EXPECTED_TRAIN_EVENTS = 113
EXPECTED_TRAIN_POLYGONS = 576
EXPECTED_LAYOUT_SHA256 = (
    "02e775a6654a414d0b955582bc130b609fbfc922f019ff33d4f8775015b2f2f0")
STANDARD_BANK = CACHE_DIR / "simbank_t"
STANDARD_BANK_MANIFEST = (
    "d71e0c7eceec7d1c029d36b482b363fffc733f673d965e12b0add1767dfe1885")
DRAWS = 2_048
REPLICATES = 2

VARIANTS = {
    "nugget": {
        "bank": CACHE_DIR / "simbank_phase30_nugget_t",
        "bank_seed": 30_100,
        "posterior_seed": 30_310_000,
        "predictive_seed": 30_320_000,
        "prior": NuggetPrior,
        "simulator": NuggetStudentTSimulator,
        "bounds": nugget_bounds,
        "parameter_names": [
            "sigma", "tau", "mu", "kappa", "b_PDens", "b_SHDI",
            "b_GNIc", "b_Vs30", "b_EQFreq", "b_night", "b_firsthaz",
            "b_night_x_firsthaz", "nu", "eta_nugget"],
    },
    "nonstation": {
        "bank": CACHE_DIR / "simbank_phase30_nonstation_t",
        "bank_seed": 30_200,
        "posterior_seed": 30_410_000,
        "predictive_seed": 30_420_000,
        "prior": NonstationaryMMIPrior,
        "simulator": NonstationaryMMIStudentTSimulator,
        "bounds": nonstationary_bounds,
        "parameter_names": [
            "sigma", "tau", "mu", "kappa", "b_PDens", "b_SHDI",
            "b_GNIc", "b_Vs30", "b_EQFreq", "b_night", "b_firsthaz",
            "b_night_x_firsthaz", "nu", "eta_mmi"],
    },
}


def _sha(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _atomic_torch(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def _redact(events):
    from npe_oddrin.data import Event
    result = []
    for event in events:
        n_poly = len(event.poly_cell_idx)
        result.append(Event(
            event_id=event.event_id, name=event.name, flag=event.flag,
            pop=event.pop, covs=event.covs, haz_mmi=event.haz_mmi,
            night=event.night, first_haz=event.first_haz,
            first_haz_night=event.first_haz_night,
            exposed_idx=event.exposed_idx, nrow=event.nrow, ncol=event.ncol,
            total_mort=float("nan"),
            poly_obs=torch.full((n_poly,), torch.nan, dtype=event.pop.dtype),
            poly_cell_idx=event.poly_cell_idx, poly_empty=event.poly_empty))
    return result


def _layout(events) -> dict:
    value = {
        "event_names": [event.name for event in events],
        "event_ids": [int(event.event_id) for event in events],
        "event_flags": [event.flag for event in events],
        "polygons_per_event": [int(event.n_poly) for event in events],
    }
    if len(events) != EXPECTED_EVENTS \
            or value["event_flags"].count("Train") != EXPECTED_TRAIN_EVENTS \
            or value["event_flags"].count("Test") != 57 \
            or sum(value["polygons_per_event"]) != EXPECTED_POLYGONS \
            or json_sha256(value) != EXPECTED_LAYOUT_SHA256:
        raise RuntimeError("Phase30 frozen event layout changed")
    return value


def _source_record(variant: str) -> dict:
    root = Path(__file__).resolve().parents[1]
    names = [
        Path(__file__).resolve(), root / "npe_oddrin/npe.py",
        root / "npe_oddrin/embedding.py", root / "npe_oddrin/flows.py",
        root / "npe_oddrin/simbank.py", root / "npe_oddrin/simulator.py",
        root / "npe_oddrin/robust_sim.py", root / "npe_oddrin/grf.py",
        root / "npe_oddrin/data.py", root / "npe_oddrin/config.py",
        root / ("npe_oddrin/nugget17.py" if variant == "nugget"
                else "npe_oddrin/nonstation20.py"),
    ]
    return {str(path.relative_to(root)): _sha(path) for path in names}


def _cuda_environment() -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("Phase30 requires CUDA")
    return {
        "python": sys.version, "platform": platform.platform(),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "device": str(torch.device("cuda")),
        "gpu": torch.cuda.get_device_name(0),
    }


def _standard_bank_record() -> dict:
    manifest = bank_chunk_manifest(STANDARD_BANK)
    if manifest["manifest_sha256"] != STANDARD_BANK_MANIFEST:
        raise RuntimeError("Phase30 Student standardization bank changed")
    return {
        "directory": manifest["directory"], "n_rows": BANK_ROWS,
        "n_chunks": len(manifest["records"]),
        "manifest_sha256": manifest["manifest_sha256"],
        "records": manifest["records"],
    }


def build(variant: str) -> dict:
    spec = VARIANTS[variant]
    environment = _cuda_environment()
    outcomes = load_events_cached()
    events = _redact(outcomes)
    layout = _layout(events)
    bank_dir = spec["bank"]
    plan_path = OUTPUT_DIR / f"phase30_{variant}_bank.json"
    source = _source_record(variant)
    plan = {
        "schema": "phase30-eta-bank-v1", "variant": variant,
        "status": "building", "rows": BANK_ROWS, "batch": BANK_BATCH,
        "seed0": spec["bank_seed"], "device": "cuda",
        "layout_sha256": json_sha256(layout), "source_sha256": source,
        "environment": environment,
        "outcome_provenance": {
            "legacy_outcome_objects_deserialized": True,
            "numeric_outcomes_referenced": False,
            "redacted_design_used": True,
        },
    }
    if plan_path.exists():
        previous = json.loads(plan_path.read_text())
        for key in ("schema", "variant", "rows", "batch", "seed0",
                    "device", "layout_sha256", "source_sha256", "environment"):
            if previous.get(key) != plan.get(key):
                raise RuntimeError(f"Phase30 {variant} bank plan drift: {key}")
    else:
        _atomic_json(plan_path, plan)
    simulator = spec["simulator"](events, device="cuda")
    if simulator.device.type != "cuda":
        raise RuntimeError("Phase30 simulator is not on CUDA")
    build_bank(BANK_ROWS, events, batch=BANK_BATCH,
               seed0=spec["bank_seed"], sim=simulator,
               prior=spec["prior"](), bank_dir=bank_dir)
    manifest = bank_chunk_manifest(bank_dir)
    completed = {**plan, "status": "complete", "manifest": {
        "directory": manifest["directory"], "n_rows": BANK_ROWS,
        "n_chunks": len(manifest["records"]),
        "manifest_sha256": manifest["manifest_sha256"],
        "records": manifest["records"]}}
    _atomic_json(plan_path, completed)
    print(json.dumps({"variant": variant, "bank": str(bank_dir),
                      "manifest": manifest["manifest_sha256"]}, indent=2))
    return completed


def _validation_indices(n: int, seed: int) -> torch.Tensor:
    torch.manual_seed(seed)
    return torch.randperm(n)[:int(.1 * n)]


@torch.no_grad()
def _context_gate(model, bank, train_polygon, train_event, seed: int) -> dict:
    validation = _validation_indices(len(bank["theta"]), seed)
    generator = torch.Generator().manual_seed(seed + 70_001)
    rows = validation[torch.randperm(len(validation), generator=generator)[:512]]
    wrong_rows = rows.roll(1)
    correct = float(-model.log_prob(
        bank["theta"][rows], bank["poly"][rows][:, train_polygon],
        bank["total"][rows][:, train_event]).mean())
    wrong = float(-model.log_prob(
        bank["theta"][rows], bank["poly"][wrong_rows][:, train_polygon],
        bank["total"][wrong_rows][:, train_event]).mean())
    return {"rows": len(rows), "correct_nll": correct, "wrong_nll": wrong,
            "margin": wrong - correct, "passed": bool(wrong - correct >= .01)}


@torch.no_grad()
def _sbc_gate(model, simulator, prior, seed: int) -> dict:
    observations, draws = 24, 256
    torch.manual_seed(seed + 80_001)
    truth = prior.sample(observations)
    simulated = simulator.simulate(
        truth, subset="Train", seed=seed + 80_003, log_scale=True)
    posterior = []
    for row in range(observations):
        torch.manual_seed(seed + 81_000 + row * 1_009)
        posterior.append(model.sample(
            draws, simulated["poly"][row:row + 1],
            simulated["total"][row:row + 1]).cpu())
    posterior = torch.stack(posterior)
    rank = (posterior < truth[:, None, :]).float().mean(1)
    lower, upper = posterior.quantile(.05, 1), posterior.quantile(.95, 1)
    coverage = ((truth >= lower) & (truth <= upper)).float().mean(0)
    support = torch.isfinite(prior.log_prob(
        posterior.reshape(-1, posterior.shape[-1]))).all()
    gates = {
        "finite_and_in_support": bool(torch.isfinite(posterior).all() and support),
        "mean_coverage90_at_least_0.70": float(coverage.mean()) >= .70,
        "minimum_coverage90_at_least_0.40": float(coverage.min()) >= .40,
        "rank_means_between_0.15_and_0.85": bool(
            ((rank.mean(0) >= .15) & (rank.mean(0) <= .85)).all()),
    }
    return {"observations": observations, "draws_each": draws,
            "coverage90": coverage.tolist(),
            "rank_mean": rank.mean(0).tolist(), "gates": gates,
            "passed": bool(all(gates.values()))}


def _train_counts(outcomes) -> tuple[torch.Tensor, torch.Tensor]:
    total = torch.tensor([event.total_mort for event in outcomes
                          if event.flag == "Train"], dtype=torch.float32)
    polygon = torch.cat([event.poly_obs for event in outcomes
                         if event.flag == "Train"]).float()
    if total.shape != (113,) or polygon.shape != (576,) \
            or not torch.equal(total, total.round()) \
            or not torch.equal(polygon, polygon.round()):
        raise RuntimeError("Phase30 train outcomes are invalid")
    return total, polygon


def train(variant: str, seed: int, epochs: int, patience: int) -> dict:
    if resolve_train_device().type != "cuda":
        raise RuntimeError("Phase30 NPE training is not on CUDA")
    spec = VARIANTS[variant]
    name = f"phase30_{variant}_s{seed}"
    output = OUTPUT_DIR / f"{name}_meta.json"
    count_path = OUTPUT_DIR / f"{name}_predictive_counts.pt"
    posterior_path = OUTPUT_DIR / f"{name}_posterior.pt"
    checkpoint_path = CACHE_DIR / f"{name}.pt"
    for path in (output, count_path, posterior_path, checkpoint_path):
        if path.exists():
            raise FileExistsError(f"Phase30 refuses to overwrite {path}")

    plan_path = OUTPUT_DIR / f"phase30_{variant}_bank.json"
    if not plan_path.is_file():
        raise FileNotFoundError(plan_path)
    plan = json.loads(plan_path.read_text())
    if plan.get("status") != "complete" or plan.get("variant") != variant:
        raise RuntimeError("Phase30 bank plan is incomplete")
    manifest = bank_chunk_manifest(spec["bank"])
    if plan.get("manifest", {}).get("manifest_sha256") \
            != manifest["manifest_sha256"]:
        raise RuntimeError("Phase30 bank changed after generation")
    if _source_record(variant) != plan.get("source_sha256"):
        raise RuntimeError("Phase30 source changed after bank generation")

    outcomes = load_events_cached()
    events = _redact(outcomes)
    layout = _layout(events)
    bank = load_bank(BANK_ROWS, bank_dir=spec["bank"])
    if bank["theta"].shape != (BANK_ROWS, 14) \
            or bank["total"].shape != (BANK_ROWS, EXPECTED_EVENTS) \
            or bank["poly"].shape != (BANK_ROWS, EXPECTED_POLYGONS):
        raise RuntimeError("Phase30 loaded bank shapes are invalid")
    train_event = torch.tensor([event.flag == "Train" for event in events])
    simulator = spec["simulator"](events, device="cuda")
    train_polygon = train_event[simulator.poly_event_index("All")]
    if int(train_polygon.sum()) != EXPECTED_TRAIN_POLYGONS:
        raise RuntimeError("Phase30 training polygon mask changed")

    init_seed, train_seed = seed, seed + 1_000_003
    torch.manual_seed(init_seed)
    model = NPEModel(
        events, subset="Train", use_poly=True, dim=14,
        transform=ParamTransform(14, spec["bounds"]()))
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
    context = _context_gate(
        model, bank, train_polygon, train_event, train_seed)
    sbc = _sbc_gate(model, simulator, spec["prior"](), seed)
    if not (learning["passed"] and context["passed"] and sbc["passed"]):
        failure = OUTPUT_DIR / f"{name}_simulation_gate_failure.json"
        _atomic_json(failure, {"learning": learning, "context": context,
                               "sbc": sbc})
        raise RuntimeError(f"Phase30 simulation gates failed: {failure}")

    source = _source_record(variant)
    save_model(model, name, meta={
        "schema": "phase30-eta-checkpoint-v1", "candidate": name,
        "variant": variant, "replicate_seed": seed,
        "bank_manifest_sha256": manifest["manifest_sha256"],
        "simulation_gates": {"learning": learning, "context": context,
                             "sbc": sbc},
        "source_sha256": source,
    })
    total_train, polygon_train = _train_counts(outcomes)
    log_total, log_polygon = torch.log(total_train + 10), torch.log(polygon_train + 10)
    posterior_rows, total_rows, polygon_rows, replicate_rows, streams = [], [], [], [], []
    prior = spec["prior"]()
    for replicate in range(REPLICATES):
        posterior_seed = spec["posterior_seed"] + seed + replicate * 100_003
        predictive_seed = spec["predictive_seed"] + seed + replicate * 100_003
        torch.manual_seed(posterior_seed)
        posterior = model.sample(DRAWS, log_polygon[None], log_total[None])
        if posterior.shape != (DRAWS, 14) \
                or not bool(torch.isfinite(prior.log_prob(posterior)).all()):
            raise RuntimeError("Phase30 posterior is invalid")
        predictive = simulator.simulate(
            posterior, subset="All", seed=predictive_seed, log_scale=False)
        total, polygon = predictive["total"], predictive["poly"]
        if total.shape != (DRAWS, EXPECTED_EVENTS) \
                or polygon.shape != (DRAWS, EXPECTED_POLYGONS) \
                or not torch.equal(total, total.round()) \
                or not torch.equal(polygon, polygon.round()) \
                or bool((total < 0).any()) or bool((polygon < 0).any()):
            raise RuntimeError("Phase30 raw predictive counts are invalid")
        posterior_rows.append(posterior.cpu())
        total_rows.append(total.to(torch.int64))
        polygon_rows.append(polygon.to(torch.int64))
        replicate_rows.append(torch.full((DRAWS,), replicate, dtype=torch.int64))
        streams.append({"replicate": replicate, "draws": DRAWS,
                        "posterior_seed": posterior_seed,
                        "predictive_seed": predictive_seed})
    posterior = torch.cat(posterior_rows)
    total_count, poly_count = torch.cat(total_rows), torch.cat(polygon_rows)
    replicate = torch.cat(replicate_rows)
    _atomic_torch(posterior_path, {
        "posterior": posterior, "replicate": replicate,
        "parameter_order": spec["parameter_names"]})
    _atomic_torch(count_path, {
        "total_count": total_count, "poly_count": poly_count,
        "replicate": replicate})
    standard = _standard_bank_record()
    meta = {
        "schema": "phase30-eta-forecast-v1", "candidate": name,
        "variant": variant, "replicate_seed": seed,
        "parameter_dimension": 14, "layout": layout,
        "layout_sha256": json_sha256(layout), "bank": standard,
        "training_bank": {
            "directory": manifest["directory"], "n_rows": BANK_ROWS,
            "manifest_sha256": manifest["manifest_sha256"]},
        "checkpoint": {"path": str(checkpoint_path),
                       "sha256": _sha(checkpoint_path)},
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
        "artifacts": {
            "posterior": {"path": str(posterior_path),
                          "sha256": _sha(posterior_path),
                          "shape": list(posterior.shape)},
            "predictive_counts": {"path": str(count_path),
                "sha256": _sha(count_path),
                "total_shape": list(total_count.shape),
                "poly_shape": list(poly_count.shape), "dtype": "torch.int64"}},
        "source_sha256": source, "environment": _cuda_environment(),
        "interpretation": (
            "full predictive experiment overriding an earlier summary-recovery "
            "screen; current-split evaluation remains exploratory"),
    }
    _atomic_json(output, meta)
    print(json.dumps({"variant": variant, "name": name,
                      "training_minutes": seconds / 60,
                      "posterior_eta_quantiles": torch.quantile(
                          posterior[:, -1], torch.tensor([.025, .5, .975])).tolist(),
                      "metadata": str(output)}, indent=2))
    return meta


def self_test() -> None:
    for variant, spec in VARIANTS.items():
        prior = spec["prior"]()
        torch.manual_seed(30)
        theta = prior.sample(64)
        assert theta.shape == (64, 14)
        assert torch.isfinite(prior.log_prob(theta)).all()
        bounds = spec["bounds"]()
        assert bounds[12] == (NU_MIN, NU_MAX) and 13 in bounds
        assert len(spec["parameter_names"]) == 14
    print("phase30 self-test: PASS")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    bank_parser = sub.add_parser("bank")
    bank_parser.add_argument("--variant", choices=tuple(VARIANTS), required=True)
    train_parser = sub.add_parser("train")
    train_parser.add_argument("--variant", choices=tuple(VARIANTS), required=True)
    train_parser.add_argument("--seed", type=int, default=31)
    train_parser.add_argument("--epochs", type=int, default=300)
    train_parser.add_argument("--patience", type=int, default=20)
    sub.add_parser("self-test")
    args = parser.parse_args()
    if args.command == "bank":
        build(args.variant)
    elif args.command == "train":
        train(args.variant, args.seed, args.epochs, args.patience)
    else:
        self_test()


if __name__ == "__main__":
    main()
