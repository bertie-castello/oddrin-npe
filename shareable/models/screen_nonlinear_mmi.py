#!/usr/bin/env python3
"""Phase 19 simulation-only screen for one nonlinear MMI direction.

No bank and no real outcome diagnostic is used.  Legacy event objects are
deserialized, their numeric outcomes are immediately redacted, and all basis
fitting/strata use only the 113 training-event designs.  The script first
checks affine orthogonality, bounded deformation, analytic monotonicity, and a
bit-exact Student-t null.  It then asks whether normalized gamma can be
recovered in the presence of the full Student-t nuisance prior.

A GO permits only a separately reviewed bank/NPE with a truncated-Normal
gamma prior.  It does not permit test-outcome access.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))

import numpy as np
import sklearn
import torch
from sklearn.ensemble import ExtraTreesRegressor

from oddrin_npe.core.config import OUTPUT_DIR
from oddrin_npe.core.data import load_events_cached
from oddrin_npe.modifications.nonlinear_mmi import (
    MAX_ABS_WARP, MIN_DERIVATIVE, NonlinearMMIStudentTSimulator,
    build_summary_design, fit_mmi_basis, nonlinear_summaries,
)
from oddrin_npe.simulation.robust import StudentTPrior, StudentTSimulator


SCHEMA = "phase19_nonlinear_mmi_identifiability_v1"
SCREEN_ROWS = 2_048
CONTROL_ROWS = 256
LADDER_U = (-1.0, -0.5, 0.0, 0.5, 1.0)
BATCH_ROWS = 128
THETA_SEED = 19_101
GAMMA_SEED = 19_201
SIMULATION_SEED = 19_301
SPLIT_SEED = 19_401
FOREST_SEED = 19_501
CONTROL_THETA_SEED = 19_601
CONTROL_SIMULATION_SEED = 19_701
NULL_SEED = 19_801

THRESHOLDS = {
    "u_primary_min_correlation": 0.60,
    "u_primary_min_slope": 0.30,
    "u_five_split_min_correlation": 0.55,
    "u_five_split_min_slope": 0.25,
    "nuisance_min_correlation": 0.40,
    "maximum_abs_null_prediction_mean": 0.15,
    "minimum_high_minus_low_prediction": 0.40,
    "ladder_monotonic_tolerance": 0.05,
}


def _sha_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha_tensor(value) -> str:
    array = np.ascontiguousarray(torch.as_tensor(value).detach().cpu().numpy())
    return hashlib.sha256(array.tobytes()).hexdigest()


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    allow_nan=False))
    temporary.replace(path)


def _design_only_events():
    """Record object deserialization separately from numeric outcome use."""

    loaded = load_events_cached()
    events = [replace(
        event, total_mort=float("nan"),
        poly_obs=torch.full_like(event.poly_obs, float("nan")))
        for event in loaded]
    del loaded
    if not all(math.isnan(event.total_mort)
               and bool(torch.isnan(event.poly_obs).all()) for event in events):
        raise RuntimeError("Phase19 outcome redaction failed")
    return events


def _simulate_batched(simulator, theta: torch.Tensor, *, batch_rows: int,
                      base_seed: int) -> dict:
    totals, polygons = [], []
    for start in range(0, len(theta), batch_rows):
        stop = min(start + batch_rows, len(theta))
        # Explicit per-batch seeds make the artifact independent of unrelated
        # global RNG use and preserve an auditable replay schedule.
        seed = base_seed + 10_003 * (start // batch_rows)
        result = simulator.simulate(theta[start:stop], subset="Train",
                                    seed=seed, log_scale=False)
        totals.append(result["total"])
        polygons.append(result["poly"])
    return {"total": torch.cat(totals), "poly": torch.cat(polygons)}


def _fit_targets(target: np.ndarray, summary: np.ndarray, split_seed: int):
    rng = np.random.default_rng(split_seed)
    order = rng.permutation(len(target))
    cut = int(0.75 * len(target))
    fit, validation = order[:cut], order[cut:]
    forests, metrics = [], {}
    for column, name in enumerate(("u", "sigma", "tau")):
        forest = ExtraTreesRegressor(
            n_estimators=500, min_samples_leaf=8, max_features=0.8,
            n_jobs=-1, random_state=FOREST_SEED + column)
        forest.fit(summary[fit], target[fit, column])
        estimate = forest.predict(summary[validation])
        truth = target[validation, column]
        metrics[name] = {
            "correlation": float(np.corrcoef(truth, estimate)[0, 1]),
            "slope": float(np.polyfit(truth, estimate, 1)[0]),
            "rmse": float(np.sqrt(np.mean((truth - estimate) ** 2))),
        }
        forests.append(forest)
    return forests[0], {
        "fit_rows": int(len(fit)), "validation_rows": int(len(validation)),
        "parameters": metrics, "fit_index_sha256": _sha_tensor(fit),
        "validation_index_sha256": _sha_tensor(validation),
    }


def _mechanism_audit(events, basis, device: str) -> dict:
    grid = torch.linspace(4.3, 12.0, 65_537, dtype=torch.float64)
    basis_values = basis.value(grid)
    basis_derivative = basis.derivative(grid)
    minimum_derivative = float(torch.min(
        1.0 - basis.gamma_max * basis_derivative.abs()))

    torch.manual_seed(NULL_SEED + 1)
    base_theta = StudentTPrior().sample(8)
    nonlinear_theta = torch.cat([base_theta, torch.zeros(8, 1)], 1)
    nonlinear = NonlinearMMIStudentTSimulator(events, basis=basis,
                                               device=device)
    baseline = StudentTSimulator(events, device=device)
    candidate = nonlinear.simulate(nonlinear_theta, subset="Train",
                                   seed=NULL_SEED, log_scale=False)
    reference = baseline.simulate(base_theta, subset="Train", seed=NULL_SEED,
                                  log_scale=False)
    repeated = nonlinear.simulate(nonlinear_theta, subset="Train",
                                  seed=NULL_SEED, log_scale=False)
    checks = {
        "affine_weighted_mean_abs_at_most_2e-10": (
            abs(basis.weighted_mean) <= 2e-10),
        "affine_weighted_mmi_cov_abs_at_most_2e-9": (
            abs(basis.weighted_mmi_covariance) <= 2e-9),
        "basis_max_abs_at_most_one": float(basis_values.abs().max())
        <= 1.0 + 1e-10,
        "gamma_range_at_most_half_mmi": basis.gamma_max <= MAX_ABS_WARP,
        "minimum_warp_derivative_at_least_0.20": (
            minimum_derivative >= MIN_DERIVATIVE - 1e-8),
        "gamma0_total_bit_exact_student_t": torch.equal(
            candidate["total"], reference["total"]),
        "gamma0_polygon_bit_exact_student_t": torch.equal(
            candidate["poly"], reference["poly"]),
        "public_seed_total_repeatable": torch.equal(
            candidate["total"], repeated["total"]),
        "public_seed_polygon_repeatable": torch.equal(
            candidate["poly"], repeated["poly"]),
    }
    return {
        "checks": checks, "passed": bool(all(checks.values())),
        "max_abs_basis": float(basis_values.abs().max()),
        "max_abs_basis_derivative": float(basis_derivative.abs().max()),
        "minimum_warp_derivative": minimum_derivative,
        "maximum_abs_latent_deformation": basis.gamma_max
        * float(basis_values.abs().max()),
        "null_rows": 8, "null_seed": NULL_SEED,
    }


def _source_record() -> dict:
    root = Path(__file__).resolve().parent.parent
    paths = [
        root / "src/oddrin_npe/modifications/nonlinear_mmi.py", Path(__file__).resolve(),
        root / "src/oddrin_npe/simulation/mortality.py", root / "src/oddrin_npe/simulation/robust.py",
        root / "src/oddrin_npe/core/data.py",
    ]
    return {str(path.relative_to(root)): _sha_path(path) for path in paths}


def run_screen(args) -> dict:
    if args.rows != SCREEN_ROWS or args.control_rows != CONTROL_ROWS:
        raise ValueError("Phase19 decision screen is frozen at 2048/256 rows")
    if args.device not in {"cpu", "cuda"}:
        raise ValueError("Phase19 device must be cpu or cuda")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    started = time.time()
    events = _design_only_events()
    basis = fit_mmi_basis(events)
    summary_design = build_summary_design(events, basis)
    audit = _mechanism_audit(events, basis, args.device)
    if not audit["passed"]:
        raise RuntimeError(f"Phase19 mechanism preflight failed: {audit}")

    simulator = NonlinearMMIStudentTSimulator(events, basis=basis,
                                               device=args.device)
    torch.manual_seed(THETA_SEED)
    theta = StudentTPrior().sample(args.rows)
    gamma_generator = torch.Generator().manual_seed(GAMMA_SEED)
    normalized_gamma = (2.0 * torch.rand(args.rows, generator=gamma_generator)
                        - 1.0)
    extended = torch.cat(
        [theta, (basis.gamma_max * normalized_gamma)[:, None]], 1)
    simulated = _simulate_batched(
        simulator, extended, batch_rows=args.batch_rows,
        base_seed=SIMULATION_SEED)
    summary_tensor, names = nonlinear_summaries(
        simulated["total"], simulated["poly"], summary_design)
    summary = summary_tensor.numpy()
    target = torch.stack([normalized_gamma, theta[:, 0], theta[:, 1]], 1).numpy()
    forest, recovery = _fit_targets(target, summary, SPLIT_SEED)
    repeated_recovery = []
    for repeat in range(5):
        _, check = _fit_targets(
            target, summary, SPLIT_SEED + 10_003 * repeat)
        repeated_recovery.append(check["parameters"])

    torch.manual_seed(CONTROL_THETA_SEED)
    base = StudentTPrior().sample(args.control_rows)
    ladder_predictions, ladder_summaries = [], []
    for normalized_level in LADDER_U:
        gamma = normalized_level * basis.gamma_max
        control_theta = torch.cat(
            [base, torch.full((args.control_rows, 1), gamma)], 1)
        result = _simulate_batched(
            simulator, control_theta, batch_rows=args.batch_rows,
            base_seed=CONTROL_SIMULATION_SEED)
        control_summary, _ = nonlinear_summaries(
            result["total"], result["poly"], summary_design)
        array = control_summary.numpy()
        ladder_summaries.append(array)
        ladder_predictions.append(float(forest.predict(array).mean()))

    null_position = LADDER_U.index(0.0)
    null_mean = ladder_predictions[null_position]
    high_minus_low = ladder_predictions[-1] - ladder_predictions[0]
    monotone = bool(np.all(
        np.diff(ladder_predictions)
        >= -THRESHOLDS["ladder_monotonic_tolerance"]))
    effect = ((ladder_summaries[-1].mean(0)
               - ladder_summaries[0].mean(0))
              / np.maximum(ladder_summaries[null_position].std(0), 1e-6))
    u_primary = recovery["parameters"]["u"]
    u_repeats = [value["u"] for value in repeated_recovery]
    nuisance = recovery["parameters"]
    gates = {
        "mechanism_preflight": audit["passed"],
        "u_correlation_at_least_0.60": (
            u_primary["correlation"] >= THRESHOLDS["u_primary_min_correlation"]),
        "u_slope_at_least_0.30": (
            u_primary["slope"] >= THRESHOLDS["u_primary_min_slope"]),
        "five_split_u_correlation_min_0.55": min(
            row["correlation"] for row in u_repeats)
        >= THRESHOLDS["u_five_split_min_correlation"],
        "five_split_u_slope_min_0.25": min(
            row["slope"] for row in u_repeats)
        >= THRESHOLDS["u_five_split_min_slope"],
        "sigma_correlation_at_least_0.40": (
            nuisance["sigma"]["correlation"]
            >= THRESHOLDS["nuisance_min_correlation"]),
        "tau_correlation_at_least_0.40": (
            nuisance["tau"]["correlation"]
            >= THRESHOLDS["nuisance_min_correlation"]),
        "absolute_null_prediction_mean_at_most_0.15": (
            abs(null_mean)
            <= THRESHOLDS["maximum_abs_null_prediction_mean"]),
        "high_minus_low_prediction_at_least_0.40": (
            high_minus_low
            >= THRESHOLDS["minimum_high_minus_low_prediction"]),
        "fixed_ladder_monotone_tolerance_0.05": monotone,
    }
    passed = bool(all(gates.values()))
    report = {
        "schema": SCHEMA, "decision": "GO" if passed else "NO_GO",
        "production_bank_authorized": passed,
        "interpretation": (
            "Simulation-only identifiability decision. NO_GO means the one "
            "nonlinear direction is not distinguishable enough to justify a "
            "bank; it is not evidence that real vulnerability is affine."),
        "negative_evidence_incorporated": {
            "magnitude_x_hinge": (
                "b_MagX*std(Mw)*max(I-7,0) posterior +0.111 +/- 0.191; "
                "overlapped zero and did not improve Student-t prediction"),
            "convex_mmi": (
                "event-centred (I-6)+^2 was only a fixed-theta arm aimed at "
                "a stale top_share signal; corrected screen did not justify bank"),
            "phase19_difference": (
                "one saturating, magnitude-free, globally affine-orthogonal "
                "train-design basis; no outcome-selected statistic or pivot"),
        },
        "rows": args.rows, "control_rows_per_level": args.control_rows,
        "batch_rows": args.batch_rows,
        "screen_parameter": "u=gamma/gamma_max ~ Uniform(-1,1) for recovery only",
        "prior_if_authorized": basis.metadata()["gamma_if_authorized_prior"],
        "basis": basis.metadata(), "summary_design_sha256": summary_design.digest,
        "mechanism_audit": audit, "recovery": recovery,
        "repeated_split_recovery": repeated_recovery,
        "control_ladder_u": list(LADDER_U),
        "control_ladder_gamma": [value * basis.gamma_max for value in LADDER_U],
        "control_ladder_prediction_mean_u": ladder_predictions,
        "control_null_prediction_mean_u": null_mean,
        "control_high_minus_low_prediction_u": high_minus_low,
        "gates": gates, "thresholds": THRESHOLDS,
        "summary_names": names,
        "high_minus_low_summary_effect_in_null_sd": dict(
            zip(names, effect.tolist())),
        "design": {
            "train_events": summary_design.n_events,
            "train_polygons": summary_design.n_polygons,
            "nonempty_positive_exposure_polygons": int(
                summary_design.nonempty_polygon.sum()),
            "basis_fitted_from_train_design_only": True,
            "summary_strata_fitted_from_train_design_only": True,
        },
        "seeds": {
            "theta": THETA_SEED, "normalized_gamma": GAMMA_SEED,
            "simulation_base": SIMULATION_SEED, "split": SPLIT_SEED,
            "forest": FOREST_SEED, "control_theta": CONTROL_THETA_SEED,
            "control_simulation_base": CONTROL_SIMULATION_SEED,
            "null": NULL_SEED,
        },
        "outcome_provenance": {
            "legacy_outcome_bearing_objects_deserialized": True,
            "numeric_outcomes_redacted_immediately_after_deserialization": True,
            "numeric_train_outcomes_referenced": False,
            "numeric_test_outcomes_referenced": False,
            "test_design_used_to_fit_basis_or_summaries": False,
        },
        "environment": {
            "python": platform.python_version(), "torch": torch.__version__,
            "numpy": np.__version__, "sklearn": sklearn.__version__,
            "device": str(simulator.device), "cuda_runtime": torch.version.cuda,
            "gpu": (torch.cuda.get_device_name(simulator.device)
                    if simulator.device.type == "cuda" else None),
        },
        "source_sha256": _source_record(),
        "elapsed_seconds": time.time() - started,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=SCREEN_ROWS)
    parser.add_argument("--control-rows", type=int, default=CONTROL_ROWS)
    parser.add_argument("--batch-rows", type=int, default=BATCH_ROWS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--output", type=Path,
        default=OUTPUT_DIR / "nonlinear_mmi_identifiability.json")
    args = parser.parse_args()
    report = run_screen(args)
    _write_json(args.output, report)
    print(json.dumps({
        "decision": report["decision"], "recovery": report["recovery"],
        "ladder_prediction": report["control_ladder_prediction_mean_u"],
        "gates": report["gates"], "elapsed_seconds": report["elapsed_seconds"],
        "output": str(args.output),
    }, indent=2, allow_nan=False))
    # A failed identifiability gate is a scientific result, not an execution error.


if __name__ == "__main__":
    main()
