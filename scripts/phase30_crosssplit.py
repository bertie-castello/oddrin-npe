#!/usr/bin/env python3
"""Repeated cross-split confirmation for promising Phase-30 mortality models.

This is deliberately candidate-only: it reuses the already frozen Phase-21v3
Student-t reference forecasts.  Production must run all 18 ``forecast`` cells
before any ``score`` command.  Forecasting indexes only fit-event outcomes;
held-out labels are first referenced by the fresh scoring process.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import phase21_crosssplit as phase21_runner  # noqa: E402
from phase30_eta_models import VARIANTS as ETA_VARIANTS  # noqa: E402
from phase30_more_mortality import MORE as MORE_VARIANTS  # noqa: E402
from npe_oddrin.config import CACHE_DIR, OUTPUT_DIR, resolve_train_device  # noqa: E402
from npe_oddrin.data import load_events_cached  # noqa: E402
from npe_oddrin.eval17 import bank_chunk_manifest  # noqa: E402
from npe_oddrin.flows import ParamTransform  # noqa: E402
from npe_oddrin.npe import NPEModel, train_npe  # noqa: E402
from npe_oddrin.phase21_crosssplit import (  # noqa: E402
    MODEL_SEEDS, N_DRAWS, N_FOLDS, N_REPEATS, SCORE_SCHEMA,
    ForecastArtifact, aggregate_score_reports, apply_fold_flags,
    bank_standardization, compare_scores, context_dependence_diagnostics,
    event_score_rows, extract_fit_logs, extract_heldout_observations,
    file_sha256, fold_axes, fold_indices, json_sha256, load_forecast,
    monte_carlo_diagnostics, paired_bootstrap, tensor_sha256,
    validate_design_against_plan, validate_forecast_pair)
from npe_oddrin.simbank import load as load_bank  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
PLAN_PATH = OUTPUT_DIR / "phase21_crosssplit_plan_v3.json"
REFERENCE_PREFIX = "phase21v3"
PREFIX = "phase30x"
VARIANTS = {**ETA_VARIANTS, **MORE_VARIANTS}
SUPPORTED = tuple(sorted(VARIANTS))
SOURCE_PATHS = {
    "scripts/phase30_crosssplit.py": Path(__file__).resolve(),
    "scripts/phase30_eta_models.py": ROOT / "scripts/phase30_eta_models.py",
    "scripts/phase30_more_mortality.py": ROOT / "scripts/phase30_more_mortality.py",
    "npe_oddrin/phase21_crosssplit.py": ROOT / "npe_oddrin/phase21_crosssplit.py",
    "scripts/phase21_crosssplit.py": ROOT / "scripts/phase21_crosssplit.py",
    "npe_oddrin/npe.py": ROOT / "npe_oddrin/npe.py",
    "npe_oddrin/embedding.py": ROOT / "npe_oddrin/embedding.py",
    "npe_oddrin/flows.py": ROOT / "npe_oddrin/flows.py",
    "npe_oddrin/simulator.py": ROOT / "npe_oddrin/simulator.py",
    "npe_oddrin/robust_sim.py": ROOT / "npe_oddrin/robust_sim.py",
    "npe_oddrin/grf.py": ROOT / "npe_oddrin/grf.py",
    "npe_oddrin/nugget17.py": ROOT / "npe_oddrin/nugget17.py",
    "npe_oddrin/nonstation20.py": ROOT / "npe_oddrin/nonstation20.py",
    "npe_oddrin/hazardshare17.py": ROOT / "npe_oddrin/hazardshare17.py",
    "npe_oddrin/nonlinear19.py": ROOT / "npe_oddrin/nonlinear19.py",
    "npe_oddrin/shakemap25.py": ROOT / "npe_oddrin/shakemap25.py",
    "npe_oddrin/separate_nu27.py": ROOT / "npe_oddrin/separate_nu27.py",
    "npe_oddrin/polyreport28.py": ROOT / "npe_oddrin/polyreport28.py",
    "npe_oddrin/data.py": ROOT / "npe_oddrin/data.py",
}


def _sources() -> dict[str, str]:
    return {name: file_sha256(path) for name, path in SOURCE_PATHS.items()}


def _cell(variant: str, repeat: int, fold: int, seed: int) -> str:
    return f"{PREFIX}_{variant}_r{repeat}_f{fold}_s{seed}"


def _candidate_meta(variant: str, repeat: int, fold: int, seed: int) -> Path:
    return OUTPUT_DIR / f"{_cell(variant, repeat, fold, seed)}_candidate_meta.json"


def _reference_meta(repeat: int, fold: int, seed: int) -> Path:
    return OUTPUT_DIR / (
        f"{REFERENCE_PREFIX}_r{repeat}_f{fold}_s{seed}_reference_meta.json")


def _bank_record(variant: str, bank: dict) -> dict:
    plan_path = OUTPUT_DIR / f"phase30_{variant}_bank.json"
    plan = json.loads(plan_path.read_text())
    if plan.get("status") != "complete" or plan.get("variant") != variant:
        raise RuntimeError(f"Phase30 {variant} bank is not complete")
    manifest = bank_chunk_manifest(VARIANTS[variant]["bank"])
    if manifest["manifest_sha256"] != plan["manifest"]["manifest_sha256"]:
        raise RuntimeError(f"Phase30 {variant} bank manifest drift")
    hashes = {key: tensor_sha256(bank[key]) for key in ("theta", "total", "poly")}
    return {"plan": str(plan_path.resolve()), "plan_sha256": file_sha256(plan_path),
            "manifest_sha256": manifest["manifest_sha256"],
            "tensor_sha256": hashes}


def _masks(events) -> tuple[torch.Tensor, torch.Tensor]:
    event = torch.tensor([item.flag == "Train" for item in events])
    polygon = torch.cat([torch.full((item.n_poly,), item.flag == "Train",
                                    dtype=torch.bool) for item in events])
    return event, polygon


def _checkpoint_payload(model: NPEModel, metadata: dict) -> dict:
    transform = model.flow.transform
    bounds = {int(index): (transform.lo[index].item(), transform.hi[index].item())
              for index in torch.where(transform.is_unif)[0]}
    return {"state": model.state_dict(), "subset": model.subset,
            "use_poly": model.use_poly, "hparams": model.hparams,
            "bounds": bounds, "multi": False, "meta": metadata}


def _validate_cell(args) -> None:
    if args.repeat not in range(N_REPEATS) or args.fold not in range(N_FOLDS) \
            or args.model_seed not in MODEL_SEEDS:
        raise ValueError("repeat/fold/model seed outside frozen grid")


def forecast(args) -> None:
    _validate_cell(args)
    if args.device != "cuda" or not torch.cuda.is_available() \
            or resolve_train_device().type != "cuda":
        raise RuntimeError("Phase30 cross-split forecasting requires CUDA")
    plan, plan_hash = phase21_runner._load_plan(args.plan)
    design = phase21_runner._load_redacted(plan, args.plan)
    apply_fold_flags(design, plan, args.repeat, args.fold)
    fit, heldout = fold_indices(plan, args.repeat, args.fold)
    spec = VARIANTS[args.variant]
    bank = load_bank(61_440, bank_dir=spec["bank"])
    bank_record = _bank_record(args.variant, bank)
    event_fit, polygon_fit = _masks(design)
    dimension = int(bank["theta"].shape[1])
    if dimension != len(spec["parameter_names"]):
        raise RuntimeError("candidate bank parameter dimension mismatch")

    torch.manual_seed(args.model_seed)
    model = NPEModel(design, subset="Train", use_poly=True, dim=dimension,
                     transform=ParamTransform(dimension, spec["bounds"]()))
    train_seed = 1_000_003 + args.model_seed
    started = time.time()
    history = train_npe(model, bank["theta"], bank["poly"][:, polygon_fit],
                        bank["total"][:, event_fit], max_epochs=args.epochs,
                        patience=args.patience, seed=train_seed)
    training = {
        "initialization_seed": args.model_seed,
        "split_and_minibatch_seed": train_seed,
        "seconds": time.time() - started, "epochs": len(history["train"]),
        "first_validation_nll": float(history["val"][0]),
        "best_validation_nll": float(history["best_val"]),
    }
    training["learning_passed"] = bool(
        training["first_validation_nll"] - training["best_validation_nll"] >= 1e-4)
    training["context_gate"] = context_dependence_diagnostics(
        model, bank["theta"], bank["poly"][:, polygon_fit],
        bank["total"][:, event_fit], train_seed)

    simulator = spec["simulator"](design, device=args.device)
    if simulator.device.type != "cuda":
        raise RuntimeError("candidate simulator did not use CUDA")
    sbc_seed = 30_900_000 + args.repeat * 100_000 + args.fold * 10_000 \
        + args.model_seed * 101
    from phase30_eta_models import _sbc_gate
    training["fresh_sbc_gate"] = _sbc_gate(
        model, simulator, spec["prior"](), sbc_seed)
    training["all_passed"] = bool(training["learning_passed"]
                                  and training["context_gate"]["passed"]
                                  and training["fresh_sbc_gate"]["passed"])
    gate_path = OUTPUT_DIR / f"{_cell(args.variant, args.repeat, args.fold, args.model_seed)}_pre_outcome_gate.json"
    phase21_runner._write_new_json(gate_path, {
        "schema": "phase30-crosssplit-pre-outcome-gate-v1",
        "variant": args.variant, "repeat": args.repeat, "fold": args.fold,
        "model_seed": args.model_seed, "plan_sha256": plan_hash,
        "training": training, "passed": training["all_passed"],
        "heldout_outcomes_accessed": False, "source_sha256": _sources(),
        "bank": bank_record})
    if not training["all_passed"]:
        raise RuntimeError(f"simulation-only gate failed: {gate_path}")

    checkpoint = CACHE_DIR / f"{_cell(args.variant, args.repeat, args.fold, args.model_seed)}.pt"
    checkpoint_meta = {"variant": args.variant, "repeat": args.repeat,
                       "fold": args.fold, "model_seed": args.model_seed,
                       "plan_sha256": plan_hash, "training": training,
                       "source_sha256": _sources(), "bank": bank_record}
    phase21_runner._save_new_torch(
        checkpoint, _checkpoint_payload(model, checkpoint_meta))

    # Only fit indices are read; held-out values remain inaccessible to this process.
    outcome_events = load_events_cached()
    validate_design_against_plan(outcome_events, plan)
    fit_total, fit_poly = extract_fit_logs(
        outcome_events, plan, args.repeat, args.fold)
    counts, posterior, streams = phase21_runner._forecast_one(
        model, simulator, fit_poly, fit_total, args.repeat, args.fold,
        args.model_seed)
    count_path = OUTPUT_DIR / f"{_cell(args.variant, args.repeat, args.fold, args.model_seed)}_candidate_predictive_counts.pt"
    posterior_path = OUTPUT_DIR / f"{_cell(args.variant, args.repeat, args.fold, args.model_seed)}_candidate_posterior.pt"
    phase21_runner._save_new_torch(count_path, counts)
    phase21_runner._save_new_torch(
        posterior_path, {"posterior": posterior, "replicate": counts["replicate"]})
    metadata = {
        "schema": "phase30-crosssplit-forecast-v1", "role": "candidate",
        "name": _cell(args.variant, args.repeat, args.fold, args.model_seed),
        "variant": args.variant, "repeat": args.repeat, "fold": args.fold,
        "model_seed": args.model_seed,
        "plan": {"path": str(args.plan.resolve()), "sha256": plan_hash},
        "assignment_sha256": plan["repeats"][args.repeat]["diagnostics"]["assignment_sha256"],
        "fit_global_event_indices": fit.tolist(),
        "heldout_global_event_indices": heldout.tolist(),
        "predictive_replicates": streams, "training": training,
        "bank": bank_record,
        "checkpoint": {"path": str(checkpoint.resolve()),
                       "sha256": file_sha256(checkpoint)},
        "artifacts": {
            "predictive_counts": {"path": str(count_path.resolve()),
                                  "sha256": file_sha256(count_path)},
            "posterior": {"path": str(posterior_path.resolve()),
                          "sha256": file_sha256(posterior_path)}},
        "source_sha256": _sources(),
        "fit_outcomes_used_only_for_conditioning": True,
        "heldout_outcomes_accessed_or_scored": False,
        "forecast_persisted_before_fold_label_unlock": True,
    }
    phase21_runner._write_new_json(
        _candidate_meta(args.variant, args.repeat, args.fold, args.model_seed),
        metadata)
    print(json.dumps({"status": "forecast persisted", "cell": metadata["name"],
                      "heldout_outcomes_accessed": False}, indent=2))


def _load_candidate(args, plan, plan_hash: str) -> ForecastArtifact:
    path = _candidate_meta(args.variant, args.repeat, args.fold, args.model_seed)
    metadata = json.loads(path.read_text())
    if metadata.get("schema") != "phase30-crosssplit-forecast-v1" \
            or metadata.get("plan", {}).get("sha256") != plan_hash \
            or metadata.get("source_sha256") != _sources():
        raise RuntimeError("candidate metadata provenance mismatch")
    record = metadata["artifacts"]["predictive_counts"]
    count_path = Path(record["path"])
    if file_sha256(count_path) != record["sha256"]:
        raise RuntimeError("candidate count artifact changed")
    raw = torch.load(count_path, map_location="cpu", weights_only=True)
    total = np.asarray(raw["total_count"], dtype=np.int64)
    polygon = np.asarray(raw["poly_count"], dtype=np.int64)
    replicate = np.asarray(raw["replicate"], dtype=np.int64)
    if total.shape != (N_DRAWS, 170) or polygon.shape != (N_DRAWS, 1225) \
            or replicate.shape != (N_DRAWS,) or np.any(total < 0) \
            or np.any(polygon < 0):
        raise RuntimeError("candidate predictive axes/counts invalid")
    return ForecastArtifact(
        role="candidate", label=metadata["name"], metadata_path=path,
        metadata_sha256=file_sha256(path), count_path=count_path,
        count_sha256=record["sha256"], total_count=total,
        polygon_count=polygon, replicate=replicate, metadata=metadata)


def score(args) -> None:
    _validate_cell(args)
    plan, plan_hash = phase21_runner._load_plan(args.plan)
    candidate = _load_candidate(args, plan, plan_hash)
    reference = load_forecast(
        _reference_meta(args.repeat, args.fold, args.model_seed), plan=plan,
        plan_sha256=plan_hash, role="reference", repeat=args.repeat,
        fold=args.fold, model_seed=args.model_seed)
    # Normalize the custom schema into the exact pair fields checked by Phase21.
    validate_forecast_pair(candidate, reference)
    design = phase21_runner._load_redacted(plan, args.plan)
    apply_fold_flags(design, plan, args.repeat, args.fold)
    axes = fold_axes(design, plan, args.repeat, args.fold)
    student_bank = load_bank(61_440, bank_dir=CACHE_DIR / "simbank_t")
    standardization = bank_standardization(student_bank["total"],
                                           student_bank["poly"], axes)
    outcomes = load_events_cached()
    validate_design_against_plan(outcomes, plan)
    observations = extract_heldout_observations(
        outcomes, plan, args.repeat, args.fold)
    comparison = compare_scores(candidate, reference, observations, standardization)
    bootstrap_seed = 30_950_000 + args.repeat * 10_000 \
        + args.fold * 1_000 + args.model_seed
    report = {
        "schema": SCORE_SCHEMA, "variant": args.variant,
        "repeat": args.repeat, "fold": args.fold,
        "model_seed": args.model_seed,
        "forecasts_validated_before_fold_labels_loaded": True,
        "candidate": {"metadata_sha256": candidate.metadata_sha256,
                      "counts_sha256": candidate.count_sha256},
        "reference": {"metadata_sha256": reference.metadata_sha256,
                      "counts_sha256": reference.count_sha256},
        "paired_event_bootstrap": paired_bootstrap(
            comparison, seed=bootstrap_seed),
        "monte_carlo": monte_carlo_diagnostics(
            candidate, reference, observations, standardization, comparison),
        "event_score_rows": event_score_rows(
            comparison, observations, plan["design"]["records"]),
        "score_definition": "Phase21 generic C/S/T/Z plus report-only zero fraction and variogram",
    }
    path = OUTPUT_DIR / f"{_cell(args.variant, args.repeat, args.fold, args.model_seed)}_score.json"
    phase21_runner._write_new_json(path, report)
    print(json.dumps({"score": str(path), "sha256": file_sha256(path)}, indent=2))


def aggregate(args) -> None:
    plan, _ = phase21_runner._load_plan(args.plan)
    reports = []
    for repeat in range(N_REPEATS):
        for fold in range(N_FOLDS):
            for seed in MODEL_SEEDS:
                path = OUTPUT_DIR / f"{_cell(args.variant, repeat, fold, seed)}_score.json"
                reports.append(json.loads(path.read_text()))
    result = aggregate_score_reports(reports, plan)
    result["variant"] = args.variant
    result["source_sha256"] = _sources()
    result["reports_sha256"] = {
        _cell(args.variant, r, f, s): file_sha256(
            OUTPUT_DIR / f"{_cell(args.variant, r, f, s)}_score.json")
        for r in range(N_REPEATS) for f in range(N_FOLDS) for s in MODEL_SEEDS}
    path = OUTPUT_DIR / f"{PREFIX}_{args.variant}_aggregate.json"
    phase21_runner._write_new_json(path, result)
    print(json.dumps({"aggregate": str(path), "sha256": file_sha256(path),
                      "passed": result["decision"]["passed"]}, indent=2))


def self_test() -> None:
    assert set(("nugget", "nonstation", "hazardshare", "nonlinear",
                "shakemap", "separate_nu", "polyreport")) <= set(SUPPORTED)
    assert len({_cell("nugget", r, f, s) for r in range(2)
                for f in range(3) for s in MODEL_SEEDS}) == 18
    plan, _ = phase21_runner._load_plan(PLAN_PATH)
    assert len(fold_indices(plan, 0, 0)[1]) in (56, 57)
    print("phase30 cross-split self-test: PASS")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("forecast", "score", "aggregate", "self-test"))
    parser.add_argument("--variant", choices=SUPPORTED, default="nugget")
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--model-seed", type=int, default=31)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--plan", type=Path, default=PLAN_PATH)
    args = parser.parse_args()
    {"forecast": forecast, "score": score, "aggregate": aggregate,
     "self-test": lambda _: self_test()}[args.command](args)


if __name__ == "__main__":
    main()
