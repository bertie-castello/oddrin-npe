#!/usr/bin/env python3
"""Plan, fit/forecast, score, and aggregate frozen Phase21 cross-splits.

Production order is mandatory::

    phase21_crosssplit.py plan
    phase21_crosssplit.py forecast --repeat R --fold F --model-seed S --sim-device cuda
    phase21_crosssplit.py score    --repeat R --fold F --model-seed S
    phase21_crosssplit.py aggregate

The forecast command never indexes a held-out outcome.  The score command
validates both immutable forecasts and builds bank-only standardisation before
deserializing the outcome-bearing event cache.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from npe_oddrin.config import CACHE_DIR, OUTPUT_DIR, UNIFORM_BOUNDS, resolve_train_device
from npe_oddrin.data import load_events_cached
from npe_oddrin.eval17 import bank_chunk_manifest
from npe_oddrin.flows import ParamTransform
from npe_oddrin.npe import NPEModel, train_npe
from npe_oddrin.phase17_contam import (
    StudentTContaminationPrior, StudentTContaminationSimulator,
    augment_log_counts, phase17_bounds, phase17_names, sample_report_parameters)
from npe_oddrin.phase21_crosssplit import (
    AGGREGATE_SCHEMA, COVARIATE_BANK_FLAG_SEED,
    COVARIATE_BANK_PARAMETER_SEED, COVARIATE_BANK_POISSON_SEED,
    EXPECTED_COVARIATE_BANK, EXPECTED_STUDENT_BANK, FOLD_BOOTSTRAP_SEED,
    FORECAST_SCHEMA, MODEL_SEEDS, N_DRAWS_PER_REPLICATE, N_FOLDS,
    N_REPEATS, N_REPLICATES, PLAN_SCHEMA, RECOVERY_CONTROLS,
    RECOVERY_DRAWS, RECOVERY_OBSERVATIONS, SCORE_SCHEMA,
    aggregate_score_reports, apply_fold_flags, array_sha256,
    bank_standardization, compare_scores, design_records, event_score_rows,
    context_dependence_diagnostics,
    extract_fit_logs, extract_heldout_observations, file_sha256, fold_axes,
    fold_indices, json_sha256, load_forecast, make_plan,
    monte_carlo_diagnostics, paired_bootstrap, sbc_diagnostics, tensor_sha256,
    validate_design_against_plan, validate_forecast_pair, validate_plan)
from npe_oddrin.robust_sim import (CONTAMX_FEATURES, NU_MAX, NU_MIN,
                                   StudentTPrior, StudentTSimulator,
                                   contamination_features)
from npe_oddrin.simbank import load as load_bank


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PLAN = OUTPUT_DIR / "phase21_crosssplit_plan_v3.json"
DEFAULT_REDACTED = OUTPUT_DIR / "phase21_crosssplit_redacted_design_v3.pt"
DEFAULT_V2_PLAN = OUTPUT_DIR / "phase21_crosssplit_plan_v2.json"
DEFAULT_V2_REDACTED = OUTPUT_DIR / "phase21_crosssplit_redacted_design_v2.pt"
ARTIFACT_PREFIX = "phase21v3"
SOURCE_PATHS = {
    "scripts/phase21_crosssplit.py": Path(__file__).resolve(),
    "npe_oddrin/phase21_crosssplit.py": ROOT / "npe_oddrin/phase21_crosssplit.py",
    "npe_oddrin/phase17_contam.py": ROOT / "npe_oddrin/phase17_contam.py",
    "npe_oddrin/npe.py": ROOT / "npe_oddrin/npe.py",
    "npe_oddrin/embedding.py": ROOT / "npe_oddrin/embedding.py",
    "npe_oddrin/flows.py": ROOT / "npe_oddrin/flows.py",
    "npe_oddrin/robust_sim.py": ROOT / "npe_oddrin/robust_sim.py",
    "npe_oddrin/simulator.py": ROOT / "npe_oddrin/simulator.py",
    "npe_oddrin/data.py": ROOT / "npe_oddrin/data.py",
    "npe_oddrin/simbank.py": ROOT / "npe_oddrin/simbank.py",
    "npe_oddrin/config.py": ROOT / "npe_oddrin/config.py",
    "PHASE17_EXPERIMENT_REGISTRY.md": ROOT / "PHASE17_EXPERIMENT_REGISTRY.md",
}


def _source_hashes() -> dict[str, str]:
    return {name: file_sha256(path) for name, path in SOURCE_PATHS.items()}


def _verify_source_hashes(expected) -> None:
    if expected != _source_hashes():
        changed = [name for name, value in _source_hashes().items()
                   if expected.get(name) != value]
        raise RuntimeError(f"Phase21 source bundle drift: {changed}")


def _write_new_json(path: Path, value) -> None:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite frozen artifact: {path}")
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp",
                                             dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise


def _save_new_torch(path: Path, value) -> None:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite frozen artifact: {path}")
    temporary = path.with_name(path.name + ".tmp")
    if temporary.exists():
        raise FileExistsError(temporary)
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _load_plan(path: Path) -> tuple[dict, str]:
    path = path.expanduser().resolve()
    plan = json.loads(path.read_text())
    validate_plan(plan)
    _verify_source_hashes(plan["source_sha256"])
    return plan, file_sha256(path)


def _load_redacted(plan: dict, plan_path: Path) -> list:
    record = plan.get("redacted_design_artifact", {})
    path = Path(str(record.get("path", ""))).expanduser()
    if not path.is_file():
        path = (plan_path.resolve().parent / path).resolve()
    if not path.is_file() or file_sha256(path) != record.get("sha256"):
        raise RuntimeError("redacted design artifact is absent or changed")
    raw = torch.load(path, map_location="cpu", weights_only=False)
    if raw.get("schema") != "phase21-redacted-design-v3" \
            or raw.get("records_sha256") != plan["design"]["records_sha256"]:
        raise RuntimeError("redacted design schema/provenance mismatch")
    events = raw.get("events")
    validate_design_against_plan(events, plan)
    for event in events:
        if not torch.isnan(torch.as_tensor(event.poly_obs)).all() \
                or not torch.isnan(torch.as_tensor(event.total_mort)):
            raise RuntimeError("redacted design contains a numeric outcome")
    return events


def _student_bounds() -> dict[int, tuple[float, float]]:
    bounds = dict(UNIFORM_BOUNDS)
    bounds[12] = (NU_MIN, NU_MAX)
    return bounds


def _validate_bank(bank_dir: Path, bank: dict) -> dict:
    manifest = bank_chunk_manifest(bank_dir)
    if manifest["manifest_sha256"] != EXPECTED_STUDENT_BANK["manifest"]:
        raise RuntimeError("Student bank manifest differs from the frozen bank")
    hashes = {key: tensor_sha256(bank[key]) for key in ("theta", "total", "poly")}
    for key in hashes:
        if hashes[key] != EXPECTED_STUDENT_BANK[key]:
            raise RuntimeError(f"Student bank {key} hash mismatch")
    return {"manifest_sha256": manifest["manifest_sha256"],
            "tensor_sha256": hashes}


def _covariate_bank(bank: dict, events: list) -> tuple[dict, dict]:
    simulator = StudentTContaminationSimulator(events, "covariate")
    extra = sample_report_parameters(len(bank["theta"]), "covariate",
                                     seed=COVARIATE_BANK_PARAMETER_SEED)
    covariate = contamination_features(events, "All", CONTAMX_FEATURES)
    polygon, total = augment_log_counts(
        bank["poly"], bank["total"], extra,
        simulator.poly_event_index("All"), simulator.poly_empty_mask("All"),
        variant="covariate", covariates=covariate,
        flag_seed=COVARIATE_BANK_FLAG_SEED,
        poisson_seed=COVARIATE_BANK_POISSON_SEED)
    value = {"theta": torch.cat((bank["theta"], extra), dim=1),
             "total": total, "poly": polygon}
    hashes = {key: tensor_sha256(value[key]) for key in value}
    hashes["report_parameters"] = tensor_sha256(extra)
    if hashes != EXPECTED_COVARIATE_BANK:
        raise RuntimeError("covariate bank does not reproduce its frozen hashes")
    return value, hashes


def _checkpoint_payload(model: NPEModel, metadata: dict) -> dict:
    transform = model.flow.transform
    bounds = {int(index): (transform.lo[index].item(), transform.hi[index].item())
              for index in torch.where(transform.is_unif)[0]}
    return {"state": model.state_dict(), "subset": model.subset,
            "use_poly": model.use_poly, "hparams": model.hparams,
            "bounds": bounds, "multi": False, "meta": metadata}


def _fit_masks(events: list) -> tuple[torch.Tensor, torch.Tensor]:
    event = torch.tensor([item.flag == "Train" for item in events])
    polygon = torch.cat([
        torch.full((item.n_poly,), item.flag == "Train", dtype=torch.bool)
        for item in events])
    return event, polygon


def _train_one(events: list, bank: dict, role: str, model_seed: int,
               epochs: int, patience: int) -> tuple[NPEModel, dict]:
    event_fit, polygon_fit = _fit_masks(events)
    if role == "reference":
        dim, bounds = 13, _student_bounds()
    elif role == "candidate":
        dim, bounds = 17, phase17_bounds("covariate")
    else:
        raise ValueError(role)
    torch.manual_seed(model_seed)
    model = NPEModel(events, subset="Train", use_poly=True, dim=dim,
                     transform=ParamTransform(dim, bounds))
    train_seed = 1_000_003 + model_seed
    started = time.time()
    history = train_npe(model, bank["theta"], bank["poly"][:, polygon_fit],
                        bank["total"][:, event_fit], max_epochs=epochs,
                        patience=patience, seed=train_seed)
    return model, {
        "model_initialisation_seed": model_seed,
        "simulation_split_and_minibatch_seed": train_seed,
        "seconds": time.time() - started, "epochs_run": len(history["train"]),
        "first_validation_nll": float(history["val"][0]),
        "best_validation_nll": float(history["best_val"]),
        "last_train_nll": float(history["train"][-1]),
        "last_validation_nll": float(history["val"][-1]),
        "learning_improvement": float(history["val"][0] - history["best_val"]),
        "learning_gate_passed": bool(history["val"][0] - history["best_val"]
                                     >= 1e-4),
    }


def _recovery_seeds(repeat: int, fold: int, model_seed: int, role: str) -> dict:
    """Independent frozen streams for simulation-only fold-model checks."""

    if role not in ("reference", "candidate"):
        raise ValueError(role)
    offset = (repeat * 1_000_000 + fold * 100_000 + model_seed * 101
              + (50_000 if role == "candidate" else 0))
    base = 22_100_001 + offset
    return {
        "theta": base,
        "simulation": base + 10_001,
        "posterior_first": base + 20_001,
        "control_theta": base + 30_001,
        "control_simulation": base + 40_001,
        "control_null_posterior_first": base + 50_001,
        "control_signal_posterior_first": base + 60_001,
    }


@torch.no_grad()
def _simulated_posteriors(model: NPEModel, polygon: torch.Tensor,
                          total: torch.Tensor, *, draws: int,
                          first_seed: int) -> torch.Tensor:
    rows = []
    for index in range(len(total)):
        torch.manual_seed(first_seed + index)
        rows.append(model.sample(draws, polygon[index:index + 1],
                                 total[index:index + 1]))
    posterior = torch.stack(rows).detach().cpu()
    if not torch.isfinite(posterior).all():
        raise RuntimeError("fresh recovery posterior contains non-finite values")
    return posterior


def _rank(values) -> torch.Tensor:
    values = torch.as_tensor(values).detach().cpu()
    order = torch.argsort(values, stable=True)
    ranks = torch.empty(len(values), dtype=torch.float64)
    ranks[order] = torch.arange(len(values), dtype=torch.float64)
    return ranks


def _spearman(first, second) -> float:
    first_rank, second_rank = _rank(first), _rank(second)
    if first_rank.std() == 0 or second_rank.std() == 0:
        return float("nan")
    return float(torch.corrcoef(torch.stack((first_rank, second_rank)))[0, 1])


@torch.no_grad()
def _fresh_recovery(model: NPEModel, simulator, prior, role: str,
                    repeat: int, fold: int, model_seed: int) -> dict:
    """Fresh prior-predictive SBC plus the Phase17 covariate control.

    All thresholds reproduce the earlier source-model gross-collapse controls;
    none is tuned on a fold outcome.  The reference gets the same 13-D SBC.
    The candidate additionally has to recover the pre-existing paired
    a_MMI contrast, but this performance lane still makes no mechanism claim.
    """

    seeds = _recovery_seeds(repeat, fold, model_seed, role)
    torch.manual_seed(seeds["theta"])
    theta = prior.sample(RECOVERY_OBSERVATIONS)
    observation = simulator.simulate(
        theta, subset="Train", seed=seeds["simulation"], log_scale=True)
    posterior = _simulated_posteriors(
        model, observation["poly"], observation["total"], draws=RECOVERY_DRAWS,
        first_seed=seeds["posterior_first"])
    names = ([f"theta_{index}" for index in range(13)]
             if role == "reference" else phase17_names("covariate"))
    diagnostic = sbc_diagnostics(theta, posterior, names)
    diagnostic.update({
        "theta_sha256": tensor_sha256(theta),
        "simulated_polygon_sha256": tensor_sha256(observation["poly"]),
        "simulated_total_sha256": tensor_sha256(observation["total"]),
        "posterior_sha256": tensor_sha256(posterior),
        "seeds": seeds,
        "simulator_device": str(simulator.device),
        "subset": "fit events only",
    })
    if role == "reference":
        diagnostic["candidate_specific_control"] = None
        return diagnostic

    # This is the preregistered Phase17 covariate reporting-channel contrast.
    # Sharing the simulator seed makes the two observations a mechanistic
    # paired control: base mortality and reporting RNG streams are identical.
    torch.manual_seed(seeds["control_theta"])
    base = prior.sample(RECOVERY_CONTROLS)
    null, signal = base.clone(), base.clone()
    null[:, 13:17] = torch.tensor([-3.0, 0.0, 0.0, 5.0])
    signal[:, 13:17] = torch.tensor([-3.0, -1.5, 0.0, 5.0])
    null_observation = simulator.simulate(
        null, subset="Train", seed=seeds["control_simulation"], log_scale=True)
    signal_observation = simulator.simulate(
        signal, subset="Train", seed=seeds["control_simulation"], log_scale=True)
    null_posterior = _simulated_posteriors(
        model, null_observation["poly"], null_observation["total"],
        draws=RECOVERY_DRAWS,
        first_seed=seeds["control_null_posterior_first"])
    signal_posterior = _simulated_posteriors(
        model, signal_observation["poly"], signal_observation["total"],
        draws=RECOVERY_DRAWS,
        first_seed=seeds["control_signal_posterior_first"])
    key = 14  # a_max_mmi in phase17_names("covariate")
    truth = theta[:, key]
    median = posterior[:, :, key].median(1).values
    slope = float(torch.linalg.lstsq(
        torch.stack((truth, torch.ones_like(truth)), dim=1), median).solution[0])
    correlation = _spearman(truth, median)
    key_lower = posterior[:, :, key].quantile(0.05, dim=1)
    key_upper = posterior[:, :, key].quantile(0.95, dim=1)
    key_coverage = float(((truth >= key_lower) & (truth <= key_upper)).float().mean())
    contrast = float((signal_posterior[:, :, key].median(1).values
                      - null_posterior[:, :, key].median(1).values).mean())
    null_mean = float(null_posterior[:, :, key].mean())
    control_pass = bool(
        np.isfinite([slope, correlation, key_coverage, contrast, null_mean]).all()
        and correlation >= 0.25 and slope >= 0.15 and key_coverage >= 0.65
        and contrast <= -0.15 and abs(null_mean) <= 0.50)
    def finite_or_none(value: float):
        return float(value) if np.isfinite(value) else None

    control = {
        "key_parameter": phase17_names("covariate")[key],
        "spearman_true_vs_posterior_median": finite_or_none(correlation),
        "slope_true_vs_posterior_median": finite_or_none(slope),
        "coverage90": finite_or_none(key_coverage),
        "paired_signal_minus_null_posterior_median": finite_or_none(contrast),
        "fixed_null_posterior_mean": finite_or_none(null_mean),
        "requirements": {
            "spearman_minimum": 0.25, "slope_minimum": 0.15,
            "coverage90_minimum": 0.65,
            "paired_signal_minus_null_maximum": -0.15,
            "absolute_null_mean_maximum": 0.50,
        },
        "control_theta_sha256": tensor_sha256(base),
        "null_observation_sha256": json_sha256({
            "poly": tensor_sha256(null_observation["poly"]),
            "total": tensor_sha256(null_observation["total"])}),
        "signal_observation_sha256": json_sha256({
            "poly": tensor_sha256(signal_observation["poly"]),
            "total": tensor_sha256(signal_observation["total"])}),
        "null_posterior_sha256": tensor_sha256(null_posterior),
        "signal_posterior_sha256": tensor_sha256(signal_posterior),
        "passed": control_pass,
    }
    diagnostic["candidate_specific_control"] = control
    diagnostic["generic_sbc_passed"] = bool(diagnostic["passed"])
    diagnostic["passed"] = bool(diagnostic["passed"] and control_pass)
    return diagnostic


def _stream_seed(repeat: int, fold: int, model_seed: int,
                 replicate: int, kind: str) -> int:
    base = 21_800_001 if kind == "posterior" else 21_900_001
    return base + repeat * 1_000_000 + fold * 100_000 + model_seed * 101 \
        + replicate * 10_003


@torch.no_grad()
def _forecast_one(model: NPEModel, simulator, fit_poly: torch.Tensor,
                  fit_total: torch.Tensor, repeat: int, fold: int,
                  model_seed: int) -> tuple[dict, torch.Tensor, list[dict]]:
    posterior_rows, polygon_rows, total_rows, replicate_rows, streams = [], [], [], [], []
    for replicate in range(N_REPLICATES):
        posterior_seed = _stream_seed(repeat, fold, model_seed, replicate, "posterior")
        predictive_seed = _stream_seed(repeat, fold, model_seed, replicate, "predictive")
        torch.manual_seed(posterior_seed)
        posterior = model.sample(N_DRAWS_PER_REPLICATE, fit_poly[None], fit_total[None])
        prediction = simulator.simulate(posterior, subset="All",
                                        seed=predictive_seed, log_scale=False)
        polygon = torch.as_tensor(prediction["poly"]).detach().cpu()
        total = torch.as_tensor(prediction["total"]).detach().cpu()
        if not torch.isfinite(polygon).all() or not torch.isfinite(total).all() \
                or (polygon < 0).any() or (total < 0).any() \
                or not torch.equal(polygon, polygon.round()) \
                or not torch.equal(total, total.round()):
            raise RuntimeError("simulator returned invalid raw counts")
        posterior_rows.append(posterior.detach().cpu())
        polygon_rows.append(polygon.to(torch.int64))
        total_rows.append(total.to(torch.int64))
        replicate_rows.append(torch.full((N_DRAWS_PER_REPLICATE,), replicate,
                                         dtype=torch.int64))
        streams.append({"replicate": replicate, "draws": N_DRAWS_PER_REPLICATE,
                        "posterior_seed": posterior_seed,
                        "predictive_seed": predictive_seed})
    counts = {"poly_count": torch.cat(polygon_rows),
              "total_count": torch.cat(total_rows),
              "replicate": torch.cat(replicate_rows)}
    return counts, torch.cat(posterior_rows), streams


def command_plan(args) -> None:
    if args.plan.exists() or args.redacted_design.exists():
        raise FileExistsError("Phase21 plan/redacted design already exists")
    # Supersede the frozen v2 protocol using its already-redacted design.
    # In particular, v3 planning never deserializes the outcome-bearing cache.
    old_plan = json.loads(args.superseded_plan.read_text())
    if old_plan.get("schema") != "phase21-crosssplit-plan-v2":
        raise RuntimeError("superseded plan does not have the v2 schema")
    old_record = old_plan.get("redacted_design_artifact", {})
    if file_sha256(args.superseded_redacted_design) != old_record.get("sha256"):
        raise RuntimeError("superseded redacted design hash differs from v2 plan")
    old_redacted = torch.load(args.superseded_redacted_design, map_location="cpu",
                              weights_only=False)
    if old_redacted.get("schema") != "phase21-redacted-design-v2":
        raise RuntimeError("superseded redacted design has the wrong schema")
    design = old_redacted.get("events")
    if not isinstance(design, list) or any(
            not torch.isnan(torch.as_tensor(event.poly_obs)).all()
            or not torch.isnan(torch.as_tensor(event.total_mort))
            for event in design):
        raise RuntimeError("superseded design is not fully outcome-redacted")
    records = design_records(design)
    if json_sha256(records) != old_redacted.get("records_sha256") \
            or json_sha256(records) != old_plan.get("design", {}).get(
                "records_sha256"):
        raise RuntimeError("superseded design records differ from v2")
    redacted = {"schema": "phase21-redacted-design-v3",
                "events": copy.deepcopy(design),
                "records_sha256": json_sha256(records),
                "outcome_values_present": False}
    _save_new_torch(args.redacted_design, redacted)
    manifest = bank_chunk_manifest(args.student_bank)
    plan = make_plan(records, bank_manifest_sha256=manifest["manifest_sha256"],
                     source_sha256=_source_hashes())
    relative_redacted = os.path.relpath(args.redacted_design.resolve(),
                                        start=args.plan.resolve().parent)
    plan["redacted_design_artifact"] = {
        "path": relative_redacted,
        "sha256": file_sha256(args.redacted_design),
        "schema": "phase21-redacted-design-v3",
        "path_is_relative_to_plan": True}
    plan["supersedes"] = {
        "plan": {"path": args.superseded_plan.name,
                 "sha256": file_sha256(args.superseded_plan),
                 "schema": "phase21-crosssplit-plan-v2"},
        "redacted_design": {"path": args.superseded_redacted_design.name,
                            "sha256": file_sha256(args.superseded_redacted_design),
                            "schema": "phase21-redacted-design-v2"},
        "fold_assignments_changed": False,
        "reason": ("production v2 recovery branch failed before artifact creation "
                   "because numpy was not imported; v3 adds the import and a "
                   "production-branch regression test"),
    }
    plan["outcome_firewall"] = {
        "outcome_bearing_objects_deserialized_for_planning": False,
        "superseded_redacted_design_only": True,
        "numeric_outcome_attributes_referenced": False,
        "redacted_design_persisted": True,
        "folds_use_only_population_exposure_polygon_count_hazard_count_event_id": True,
    }
    _write_new_json(args.plan, plan)
    print(json.dumps({"plan": str(args.plan.resolve()),
                      "sha256": file_sha256(args.plan),
                      "redacted_design": str(args.redacted_design.resolve()),
                      "redacted_path_stored_in_plan": relative_redacted}, indent=2))


def command_forecast(args) -> None:
    if args.repeat not in range(N_REPEATS) or args.fold not in range(N_FOLDS) \
            or args.model_seed not in MODEL_SEEDS:
        raise ValueError("repeat/fold/model seed is outside the frozen grid")
    if str(args.sim_device) != "cuda" or not torch.cuda.is_available() \
            or resolve_train_device().type != "cuda":
        raise RuntimeError("Phase21 production training/simulation requires CUDA")
    plan, plan_hash = _load_plan(args.plan)
    design = _load_redacted(plan, args.plan)
    apply_fold_flags(design, plan, args.repeat, args.fold)
    fit, heldout = fold_indices(plan, args.repeat, args.fold)
    bank = load_bank(61_440, bank_dir=args.student_bank)
    bank_provenance = _validate_bank(args.student_bank, bank)
    covariate_bank, covariate_hashes = _covariate_bank(bank, design)

    prefix = f"{ARTIFACT_PREFIX}_r{args.repeat}_f{args.fold}_s{args.model_seed}"
    models, training = {}, {}
    event_fit, polygon_fit = _fit_masks(design)
    for role, role_bank in (("reference", bank), ("candidate", covariate_bank)):
        models[role], training[role] = _train_one(
            design, role_bank, role, args.model_seed, args.epochs, args.patience)
        training[role]["context_dependence_gate"] = context_dependence_diagnostics(
            models[role], role_bank["theta"], role_bank["poly"][:, polygon_fit],
            role_bank["total"][:, event_fit],
            training[role]["simulation_split_and_minibatch_seed"])

    # Fresh simulations run before the outcome-bearing cache is deserialized.
    # They also prove both role simulators resolved to the requested CUDA device.
    simulators = {
        "reference": StudentTSimulator(design, device=args.sim_device),
        "candidate": StudentTContaminationSimulator(
            design, "covariate", device=args.sim_device),
    }
    priors = {"reference": StudentTPrior(),
              "candidate": StudentTContaminationPrior("covariate")}
    if any(simulator.device.type != "cuda" for simulator in simulators.values()):
        raise RuntimeError("a Phase21 simulator did not resolve to CUDA")
    for role in ("reference", "candidate"):
        training[role]["fresh_recovery_sbc_gate"] = _fresh_recovery(
            models[role], simulators[role], priors[role], role,
            args.repeat, args.fold, args.model_seed)
        training[role]["all_simulation_only_gates_passed"] = bool(
            training[role]["learning_gate_passed"]
            and training[role]["context_dependence_gate"]["passed"]
            and training[role]["fresh_recovery_sbc_gate"]["passed"])

    pre_outcome_gate = {
        "schema": "phase21-pre-outcome-gate-v3",
        "repeat": args.repeat, "fold": args.fold,
        "model_seed": args.model_seed,
        "plan_sha256": plan_hash,
        "roles": training,
        "all_roles_passed": all(
            training[role]["all_simulation_only_gates_passed"]
            for role in ("reference", "candidate")),
        "outcome_bearing_cache_deserialized": False,
        "numeric_fit_or_heldout_outcomes_accessed": False,
        "source_sha256": _source_hashes(),
    }
    gate_path = args.output_dir / f"{prefix}_pre_outcome_gate.json"
    _write_new_json(gate_path, pre_outcome_gate)
    if not pre_outcome_gate["all_roles_passed"]:
        raise RuntimeError(
            f"one or more simulation-only gates failed; see {gate_path}")

    source_hashes = _source_hashes()
    checkpoints = {}
    for role in ("reference", "candidate"):
        checkpoint = args.cache_dir / f"{prefix}_{role}.pt"
        checkpoint_meta = {"schema": FORECAST_SCHEMA, "role": role,
                           "repeat": args.repeat, "fold": args.fold,
                           "model_seed": args.model_seed, "plan_sha256": plan_hash,
                           "training": training[role],
                           "pre_outcome_gate": {
                               "path": str(gate_path.resolve()),
                               "sha256": file_sha256(gate_path)},
                           "heldout_numeric_outcomes_accessed": False,
                           "source_sha256": source_hashes}
        _save_new_torch(checkpoint, _checkpoint_payload(models[role], checkpoint_meta))
        checkpoints[role] = {"path": str(checkpoint.resolve()),
                             "sha256": file_sha256(checkpoint)}

    # The outcome-bearing cache is loaded only after both simulation-only fits
    # and checkpoints are complete.  The accessor indexes fit events only.
    outcome_events = load_events_cached()
    validate_design_against_plan(outcome_events, plan)
    fit_total, fit_poly = extract_fit_logs(outcome_events, plan,
                                           args.repeat, args.fold)
    forecast = {}
    for role in ("reference", "candidate"):
        forecast[role] = _forecast_one(models[role], simulators[role], fit_poly,
                                       fit_total, args.repeat, args.fold,
                                       args.model_seed)
    if forecast["candidate"][2] != forecast["reference"][2]:
        raise AssertionError("candidate/reference streams are not exactly paired")

    assignment_hash = plan["repeats"][args.repeat]["diagnostics"][
        "assignment_sha256"]
    metadata = {}
    for role in ("reference", "candidate"):
        counts, posterior, streams = forecast[role]
        count_path = args.output_dir / f"{prefix}_{role}_predictive_counts.pt"
        posterior_path = args.output_dir / f"{prefix}_{role}_posterior.pt"
        _save_new_torch(count_path, counts)
        _save_new_torch(posterior_path, {"posterior": posterior,
                                         "replicate": counts["replicate"]})
        metadata[role] = {
            "schema": FORECAST_SCHEMA, "name": f"{prefix}_{role}", "role": role,
            "repeat": args.repeat, "fold": args.fold,
            "model_seed": args.model_seed,
            "plan": {"path": str(args.plan.resolve()), "sha256": plan_hash,
                     "schema": PLAN_SCHEMA},
            "assignment_sha256": assignment_hash,
            "fit_global_event_indices": fit.tolist(),
            "heldout_global_event_indices": heldout.tolist(),
            "checkpoint": checkpoints[role], "training": training[role],
            "pre_outcome_gate": {"path": str(gate_path.resolve()),
                                 "sha256": file_sha256(gate_path),
                                 "all_roles_passed": True},
            "bank": {"student": bank_provenance,
                     "role_tensor_sha256": (EXPECTED_STUDENT_BANK if role == "reference"
                                            else covariate_hashes)},
            "predictive_replicates": streams,
            "joint_predictive_rows_paired": True,
            "fit_numeric_outcomes_used_for_conditioning_only": True,
            "heldout_numeric_outcomes_accessed_or_scored": False,
            "forecast_persisted_before_fold_label_unlock": True,
            "outcome_bearing_cache_deserialized_after_simulation_only_training": True,
            "simulation_device": str(simulators[role].device),
            "training_device": str(resolve_train_device()),
            "environment": {"torch_version": str(torch.__version__),
                            "cuda_runtime_version": torch.version.cuda,
                            "cudnn_version": torch.backends.cudnn.version(),
                            "cuda_device_name": torch.cuda.get_device_name(0)},
            "artifacts": {
                "predictive_counts": {
                    "path": str(count_path.resolve()), "sha256": file_sha256(count_path),
                    "poly_shape": list(counts["poly_count"].shape),
                    "total_shape": list(counts["total_count"].shape),
                    "dtype": "torch.int64"},
                "posterior": {"path": str(posterior_path.resolve()),
                              "sha256": file_sha256(posterior_path),
                              "shape": list(posterior.shape)}},
            "source_sha256": source_hashes,
            "scientific_scope": ("generic proper-score/dependence performance; "
                                 "not a reporting-zero or misspecification claim"),
        }
    # Both raw forecasts exist before either metadata record authorizes scoring.
    for role in ("reference", "candidate"):
        meta_path = args.output_dir / f"{prefix}_{role}_meta.json"
        _write_new_json(meta_path, metadata[role])
    print(json.dumps({"prefix": prefix, "status": "forecasts persisted",
                      "heldout_labels_accessed": False,
                      "next": "run score in a fresh process"}, indent=2))


def command_score(args) -> None:
    if args.model_seed not in MODEL_SEEDS:
        raise ValueError("model seed is outside the frozen grid")
    plan, plan_hash = _load_plan(args.plan)
    prefix = f"{ARTIFACT_PREFIX}_r{args.repeat}_f{args.fold}_s{args.model_seed}"
    reference_meta = args.output_dir / f"{prefix}_reference_meta.json"
    candidate_meta = args.output_dir / f"{prefix}_candidate_meta.json"
    reference = load_forecast(reference_meta, plan=plan, plan_sha256=plan_hash,
                              role="reference", repeat=args.repeat, fold=args.fold,
                              model_seed=args.model_seed)
    candidate = load_forecast(candidate_meta, plan=plan, plan_sha256=plan_hash,
                              role="candidate", repeat=args.repeat, fold=args.fold,
                              model_seed=args.model_seed)
    validate_forecast_pair(candidate, reference)
    _verify_source_hashes(reference.metadata["source_sha256"])
    _verify_source_hashes(candidate.metadata["source_sha256"])

    # Everything through standardisation is forecast/design/simulation only.
    design = _load_redacted(plan, args.plan)
    apply_fold_flags(design, plan, args.repeat, args.fold)
    axes = fold_axes(design, plan, args.repeat, args.fold)
    bank = load_bank(61_440, bank_dir=args.student_bank)
    bank_provenance = _validate_bank(args.student_bank, bank)
    standardization = bank_standardization(bank["total"], bank["poly"], axes)

    # Numeric held-out labels are first referenced here, after both forecasts,
    # their source bundles, plan, assignments, and bank scales have validated.
    outcome_events = load_events_cached()
    validate_design_against_plan(outcome_events, plan)
    observations = extract_heldout_observations(outcome_events, plan,
                                                args.repeat, args.fold)
    comparison = compare_scores(candidate, reference, observations, standardization)
    bootstrap_seed = (FOLD_BOOTSTRAP_SEED + args.repeat * 10_000
                      + args.fold * 1_000 + args.model_seed)
    bootstrap = paired_bootstrap(comparison, seed=bootstrap_seed)
    monte_carlo = monte_carlo_diagnostics(candidate, reference, observations,
                                          standardization, comparison)
    report = {
        "schema": SCORE_SCHEMA, "repeat": args.repeat, "fold": args.fold,
        "model_seed": args.model_seed,
        "plan": {"path": str(args.plan.resolve()), "sha256": plan_hash},
        "assignment_sha256": plan["repeats"][args.repeat]["diagnostics"][
            "assignment_sha256"],
        "forecasts_validated_before_fold_labels_loaded": True,
        "bank_standardization_completed_before_fold_labels_loaded": True,
        "fit_only_conditioning": True,
        "raw_integer_joint_counts_used": True,
        "structurally_empty_polygons_excluded": True,
        "tail_score": "proper twCRPS at 100 on log(y+10), every held-out unit",
        "score_definition": "C=.5 total CRPS + .5 event-equal polygon CRPS; S=C+T+.25Z",
        "candidate": {"metadata_path": str(candidate.metadata_path),
                      "metadata_sha256": candidate.metadata_sha256,
                      "counts_path": str(candidate.count_path),
                      "counts_sha256": candidate.count_sha256},
        "reference": {"metadata_path": str(reference.metadata_path),
                      "metadata_sha256": reference.metadata_sha256,
                      "counts_path": str(reference.count_path),
                      "counts_sha256": reference.count_sha256},
        "bank": bank_provenance,
        "standardization": standardization.provenance,
        "paired_event_bootstrap": bootstrap,
        "monte_carlo": monte_carlo,
        "event_score_rows": event_score_rows(
            comparison, observations, plan["design"]["records"]),
        "zero_metrics_used_for_selection": False,
        "source_sha256": _source_hashes(),
    }
    report_path = args.output_dir / f"{prefix}_score.json"
    _write_new_json(report_path, report)
    print(json.dumps({"score": str(report_path.resolve()),
                      "sha256": file_sha256(report_path),
                      "C": bootstrap["metrics"]["C"],
                      "S": bootstrap["metrics"]["S"]}, indent=2))


def command_aggregate(args) -> None:
    plan, plan_hash = _load_plan(args.plan)
    reports, inputs = [], []
    for repeat in range(N_REPEATS):
        for fold in range(N_FOLDS):
            for seed in MODEL_SEEDS:
                path = args.output_dir / (
                    f"{ARTIFACT_PREFIX}_r{repeat}_f{fold}_s{seed}_score.json")
                if not path.is_file():
                    raise FileNotFoundError(path)
                report = json.loads(path.read_text())
                if report.get("plan", {}).get("sha256") != plan_hash \
                        or report.get("source_sha256") != _source_hashes():
                    raise RuntimeError(f"score report provenance drift: {path}")
                reports.append(report)
                inputs.append({"path": str(path.resolve()),
                               "sha256": file_sha256(path)})
    aggregate = aggregate_score_reports(reports, plan)
    if aggregate.get("schema") != AGGREGATE_SCHEMA:
        raise AssertionError("aggregate schema mismatch")
    aggregate.update({
        "plan": {"path": str(args.plan.resolve()), "sha256": plan_hash},
        "input_score_reports": inputs,
        "source_sha256": _source_hashes(),
        "outcomes_loaded_by_aggregate_process": False,
    })
    _write_new_json(args.aggregate_output, aggregate)
    print(json.dumps({"aggregate": str(args.aggregate_output.resolve()),
                      "sha256": file_sha256(args.aggregate_output),
                      "decision": aggregate["decision"]}, indent=2))


def command_self_test(_args) -> None:
    import unittest
    from tests.test_phase21_crosssplit import Phase21CrossSplitTests
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(Phase21CrossSplitTests))
    raise SystemExit(0 if result.wasSuccessful() else 1)


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser()
    sub = top.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    plan.add_argument("--redacted-design", type=Path, default=DEFAULT_REDACTED)
    plan.add_argument("--superseded-plan", type=Path, default=DEFAULT_V2_PLAN)
    plan.add_argument("--superseded-redacted-design", type=Path,
                      default=DEFAULT_V2_REDACTED)
    plan.add_argument("--student-bank", type=Path, default=CACHE_DIR / "simbank_t")
    plan.set_defaults(function=command_plan)

    forecast = sub.add_parser("forecast")
    forecast.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    forecast.add_argument("--student-bank", type=Path, default=CACHE_DIR / "simbank_t")
    forecast.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    forecast.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    forecast.add_argument("--repeat", type=int, required=True)
    forecast.add_argument("--fold", type=int, required=True)
    forecast.add_argument("--model-seed", type=int, required=True)
    forecast.add_argument("--epochs", type=int, default=300)
    forecast.add_argument("--patience", type=int, default=20)
    forecast.add_argument("--sim-device", default="cuda")
    forecast.set_defaults(function=command_forecast)

    score = sub.add_parser("score")
    score.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    score.add_argument("--student-bank", type=Path, default=CACHE_DIR / "simbank_t")
    score.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    score.add_argument("--repeat", type=int, required=True)
    score.add_argument("--fold", type=int, required=True)
    score.add_argument("--model-seed", type=int, required=True)
    score.set_defaults(function=command_score)

    aggregate = sub.add_parser("aggregate")
    aggregate.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    aggregate.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    aggregate.add_argument("--aggregate-output", type=Path,
                           default=OUTPUT_DIR / "phase21_crosssplit_aggregate_v3.json")
    aggregate.set_defaults(function=command_aggregate)

    self_test = sub.add_parser("self-test")
    self_test.set_defaults(function=command_self_test)
    return top


def main() -> None:
    args = parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
