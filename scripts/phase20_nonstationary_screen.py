#!/usr/bin/env python3
"""Frozen Phase 20 screen for one-covariate nonstationary local variance.

This is a simulation/mechanism screen, not an NPE trainer.  It tests the only
constrained nonstationary spatial extension retained after the failed free
range, two-scale, nugget, MagX, and magnitude-pooled-scale experiments:

* Student-t event and local errors are retained;
* rho remains fixed at the thesis value of one degree;
* one fixed, outcome-blind within-event maximum-MMI covariate modulates local
  variance;
* event-average local variance is normalised back to the Student-t value; and
* eta_mmi=0 is the exact Student-t null.

Authorization requires both useful simulation recovery and a predeclared
train-only discrepancy.  The discrepancy is the event-equal slope of squared
coordinate-standardised polygon residuals against the fixed MMI score.  Its
same-law null uses leave-one-draw-out moments of the frozen, hash-locked
Student posterior predictive.  It is exploratory because the posterior was
conditioned on those training outcomes.  Test outcomes are never referenced.

The screen is frozen on CPU so the reviewed run does not consume GPU and a
post-result device rerun cannot be selected opportunistically.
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.ensemble import ExtraTreesRegressor

from npe_oddrin.config import LOG_OFFSET, OUTPUT_DIR
from npe_oddrin.data import load_events_cached
from npe_oddrin.nonstation20 import (
    ETA_MAX, ETA_MIN, NonstationaryMMIPrior,
    NonstationaryMMIStudentTSimulator, NonstationaryDesign,
    build_nonstationary_design,
)
from npe_oddrin.robust_sim import StudentTPrior, StudentTSimulator


SCHEMA = "phase20_constrained_mmi_nonstationary_screen_v1"
ROWS = 2_048
CONTROL_ROWS = 256
BATCH = 128
LADDER = (-0.4, -0.2, 0.0, 0.2, 0.4)

BASE_THETA_SEED = 20_101
ETA_SEED = 20_102
SIMULATION_SEED = 20_201
SPLIT_SEED = 20_301
FOREST_SEED = 20_401
CONTROL_THETA_SEED = 20_501
CONTROL_SIMULATION_SEED = 20_601

FROZEN_REFERENCE_SHA256 = (
    "88eceb93cb5bba72babc5956cbb48bd8944c5d07719f386fc26040e0f626a0a3")
DEFAULT_REFERENCE = (
    Path("outputs_cuda")
    / "phase11_npe_student_remote_paired_predictive_poly.parquet")

# One death above zero changes log(y+10) by this amount.  Its square is a
# scientifically interpretable floor for finite-ensemble predictive variance.
PREDICTIVE_VARIANCE_FLOOR = math.log(11.0 / 10.0) ** 2

THRESHOLDS = {
    "primary_eta_min_correlation": 0.65,
    "primary_eta_min_slope": 0.40,
    "five_split_eta_min_correlation": 0.60,
    "five_split_eta_min_slope": 0.35,
    "maximum_absolute_null_prediction": 0.05,
    "minimum_positive_endpoint_separation": 0.15,
    "minimum_negative_endpoint_separation": 0.15,
    "ladder_monotonic_tolerance": 0.02,
    "minimum_signed_target_effect_null_sd": 0.50,
    "train_discrepancy_lower_quantile": 0.01,
    "train_discrepancy_upper_quantile": 0.99,
}

HISTORICAL_EVIDENCE = {
    "fixed_short_range": (
        "Three corrected rho=.05 Student-t retrains averaged event/polygon "
        "CRPS .3173/.0581 versus canonical .3153/.0575; no paired proper-score "
        "interval established improvement."),
    "two_scale": (
        "Simulation recovery of the short-range mixture was absent: Student-t "
        "slope of posterior mean w on true w was .003 (+/-.021); test polygon "
        "CRPS .0606."),
    "nugget": (
        "Variance-preserving nugget recovery correlation/slope .213/.0345 and "
        "eta=.5-minus-null prediction separation .0181."),
    "MagX": (
        "Magnitude-by-high-MMI mean term posterior .111 (+/-.191), event/poly "
        "CRPS .3293/.0584; it did not establish a mean-response correction."),
    "pooled_scale": (
        "Magnitude-indexed event-error scale posterior -.195 (+/-.214), "
        "event/poly CRPS .3310/.0595; it did not improve prediction."),
    "why_this_is_distinct": (
        "Phase20 keeps range and event-average local variance fixed and tests "
        "only within-event redistribution of local variance by one MMI design "
        "covariate."),
}

TRAIN_ONLY_GATE_IF_SCREEN_PASSES = {
    "status": "predeclared before any Phase20 NPE or held-out label access",
    "required_forecasts": (
        "honest event-LOO joint forecasts for all 113 training events, persisted "
        "before each held-out training label is loaded"),
    "primary_discrepancy": (
        "event-equal MMI-score slope of squared coordinate-standardised "
        "nonempty-polygon residuals"),
    "required_direction": (
        "candidate same-law randomized-PPC quantile closer to [.01,.99] than "
        "Student reference, without crossing to the opposite tail"),
    "proper_score_noninferiority": (
        "candidate-minus-Student event-equal compound CRPS/twCRPS/zero-Brier "
        "one-sided 90% upper event-bootstrap bound <= 0"),
    "test_outcomes": "remain forbidden; no Phase20 screen can unlock them",
}


def _sha_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha_array(value) -> str:
    array = np.ascontiguousarray(np.asarray(value))
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(json.dumps(array.shape).encode("ascii"))
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _write_json(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(
        report, indent=2, sort_keys=True, allow_nan=False))
    temporary.replace(path)


def _load_design_and_train_observation():
    """Load legacy objects, touch only Train outcome values, then redact all."""

    loaded = load_events_cached()
    train_observed_polygon = torch.cat([
        torch.log(event.poly_obs.detach().cpu().to(torch.float64) + LOG_OFFSET)
        for event in loaded if event.flag == "Train"
    ])
    redacted = [replace(
        event, total_mort=float("nan"),
        poly_obs=torch.full_like(event.poly_obs, float("nan")))
        for event in loaded]
    del loaded
    if not all(math.isnan(event.total_mort)
               and bool(torch.isnan(event.poly_obs).all())
               for event in redacted):
        raise RuntimeError("Phase20 outcome redaction failed")
    return redacted, train_observed_polygon


def _screen_design(design: NonstationaryDesign) -> dict:
    score = design.polygon_score.to(torch.float64)
    nonempty = design.nonempty_polygon
    cuts = torch.quantile(score[nonempty], torch.tensor(
        [.25, .5, .75], dtype=torch.float64))
    score_bin = torch.bucketize(score, cuts)
    regression_events = []
    discrepancy_events = []
    for event in range(design.n_events):
        use = ((design.polygon_event_index == event) & nonempty)
        columns = torch.where(use)[0]
        if len(columns) < 2:
            continue
        z = score[columns]
        if float(z.var(unbiased=False)) <= 1e-4:
            continue
        discrepancy_events.append(columns)
        if len(columns) >= 3:
            regression_events.append(columns)
    if not regression_events or not discrepancy_events:
        raise RuntimeError("Phase20 design has no informative polygon events")
    return {"score": score, "nonempty": nonempty, "score_bin": score_bin,
            "regression_events": regression_events,
            "discrepancy_events": discrepancy_events}


def nonstationary_summaries(
        total: torch.Tensor, polygon: torch.Tensor, design: NonstationaryDesign,
        screen_design: dict | None = None) -> tuple[np.ndarray, list[str]]:
    """Low-dimensional occurrence and design-stratified variance summaries."""

    if total.ndim != 2 or polygon.ndim != 2:
        raise ValueError("total and polygon counts must be matrices")
    if total.shape[1] != design.n_events or polygon.shape[1] != design.n_polygons:
        raise ValueError("simulation axes do not match Phase20 design")
    d = screen_design or _screen_design(design)
    total = total.to(torch.float64)
    polygon = polygon.to(torch.float64)
    kept = polygon[:, d["nonempty"]]
    values, names = [], []

    def add(name, value):
        names.append(name)
        values.append(value.to(torch.float64))

    for label, value in (("event", total), ("polygon", kept)):
        add(label + "_zero", (value == 0).to(torch.float64).mean(1))
        add(label + "_one", (value == 1).to(torch.float64).mean(1))
        add(label + "_le5", (value <= 5).to(torch.float64).mean(1))
        log_value = torch.log(value + LOG_OFFSET)
        add(label + "_log_mean", log_value.mean(1))
        add(label + "_log_var", log_value.var(1, unbiased=False))

    for score_bin in range(4):
        use = d["nonempty"] & (d["score_bin"] == score_bin)
        value = polygon[:, use]
        if value.shape[1] == 0:
            raise RuntimeError(f"empty Phase20 polygon-score bin {score_bin}")
        add(f"mmi_bin{score_bin}_zero", (value == 0).double().mean(1))
        add(f"mmi_bin{score_bin}_one", (value == 1).double().mean(1))
        log_value = torch.log(value + LOG_OFFSET)
        add(f"mmi_bin{score_bin}_log_mean", log_value.mean(1))
        add(f"mmi_bin{score_bin}_log_var", log_value.var(1, unbiased=False))

    slopes, contrasts, residual_variances = [], [], []
    score = d["score"]
    for columns in d["regression_events"]:
        value = torch.log(polygon[:, columns] + LOG_OFFSET)
        z = score[columns]
        z = z - z.mean()
        z2 = z.square().mean().clamp_min(1e-8)
        coefficient = (value * z[None, :]).mean(1) / z2
        residual = value - value.mean(1, keepdim=True) \
            - coefficient[:, None] * z[None, :]
        squared = residual.square()
        scale = squared.mean(1).clamp_min(1e-6)
        slopes.append((squared * z[None, :]).mean(1) / z2 / scale)
        high, low = z >= 0, z < 0
        if bool(high.any()) and bool(low.any()):
            contrasts.append((squared[:, high].mean(1)
                              - squared[:, low].mean(1)) / scale)
        residual_variances.append(scale)
    slope = torch.stack(slopes, 1)
    contrast = torch.stack(contrasts, 1)
    residual_variance = torch.stack(residual_variances, 1)
    add("hetero_residual_variance_slope_mean", slope.mean(1))
    add("hetero_residual_variance_slope_sd", slope.std(1, unbiased=False))
    add("hetero_high_minus_low_variance_mean", contrast.mean(1))
    add("hetero_high_minus_low_variance_sd", contrast.std(1, unbiased=False))
    add("event_equal_residual_logvar_mean", residual_variance.mean(1))
    add("event_equal_residual_logvar_sd",
        residual_variance.std(1, unbiased=False))

    result = torch.stack(values, 1)
    if not bool(torch.isfinite(result).all()):
        raise RuntimeError("non-finite Phase20 screen summaries")
    return result.numpy(), names


def predictive_variance_slope_discrepancy(
        observed_log: np.ndarray, predictive_log: np.ndarray,
        design: NonstationaryDesign, *, variance_floor: float =
        PREDICTIVE_VARIANCE_FLOOR) -> dict:
    """Train-only observed statistic and its leave-one-draw-out same-law null."""

    observed = np.asarray(observed_log, dtype=np.float64)
    predictive = np.asarray(predictive_log, dtype=np.float64)
    if predictive.ndim != 2 or observed.shape != (predictive.shape[1],):
        raise ValueError("observed/predictive polygon axes do not align")
    if predictive.shape[0] < 20:
        raise ValueError("at least 20 predictive draws are required")
    if not np.isfinite(predictive).all() or not np.isfinite(observed).all():
        raise ValueError("discrepancy inputs must be finite")
    d = _screen_design(design)
    event_columns = [columns.numpy() for columns in d["discrepancy_events"]]
    score = d["score"].numpy()

    n_draw = len(predictive)
    total = predictive.sum(0)
    square_total = np.square(predictive).sum(0)
    mean = total / n_draw
    variance = predictive.var(0, ddof=1)
    loo_mean = (total[None, :] - predictive) / (n_draw - 1)
    loo_variance = ((square_total[None, :] - np.square(predictive))
                    - (n_draw - 1) * np.square(loo_mean)) / (n_draw - 2)
    loo_variance = np.maximum(loo_variance, 0.0)

    def statistic(value, centre, spread):
        squared = np.square(value - centre) / np.maximum(spread, variance_floor)
        if squared.ndim == 1:
            squared = squared[None, :]
        event_slopes = []
        for columns in event_columns:
            z = score[columns]
            z = z - z.mean()
            event_slopes.append(
                (squared[:, columns] * z[None, :]).mean(1)
                / max(float(np.mean(np.square(z))), 1e-8))
        return np.stack(event_slopes, 1).mean(1)

    observed_statistic = float(statistic(observed, mean, variance)[0])
    null = statistic(predictive, loo_mean, loo_variance)
    below = float(np.mean(null < observed_statistic))
    equal = float(np.mean(null == observed_statistic))
    expected_randomized_quantile = below + 0.5 * equal
    return {
        "name": "event_equal_mmi_variance_slope",
        "observed": observed_statistic,
        "same_law_mean": float(null.mean()),
        "same_law_median": float(np.median(null)),
        "same_law_q01": float(np.quantile(null, .01)),
        "same_law_q99": float(np.quantile(null, .99)),
        "expected_randomized_quantile": expected_randomized_quantile,
        "tail_extreme_1_to_99": bool(
            expected_randomized_quantile < THRESHOLDS[
                "train_discrepancy_lower_quantile"]
            or expected_randomized_quantile > THRESHOLDS[
                "train_discrepancy_upper_quantile"]),
        "predictive_draws": n_draw,
        "eligible_events": len(event_columns),
        "variance_floor": variance_floor,
        "same_law_null_definition": (
            "each predictive row is treated as a pseudo-observation and "
            "standardised by moments of the other S-1 rows"),
    }


def _simulate_batched(simulator, theta, *, seed: int, batch: int):
    totals, polygons = [], []
    for start in range(0, len(theta), batch):
        output = simulator.simulate(
            theta[start:start + batch], subset="Train", seed=seed + start,
            log_scale=False)
        totals.append(output["total"])
        polygons.append(output["poly"])
    return torch.cat(totals), torch.cat(polygons)


def _fit(target: np.ndarray, summary: np.ndarray, split_seed: int):
    generator = np.random.default_rng(split_seed)
    order = generator.permutation(len(target))
    cut = int(.75 * len(target))
    fit, validation = order[:cut], order[cut:]
    forests, metrics = [], {}
    for column, name in enumerate(("eta_mmi", "sigma", "tau")):
        forest = ExtraTreesRegressor(
            n_estimators=500, min_samples_leaf=8, max_features=.8,
            n_jobs=-1, random_state=FOREST_SEED + column)
        forest.fit(summary[fit], target[fit, column])
        estimate = forest.predict(summary[validation])
        truth = target[validation, column]
        metrics[name] = {
            "correlation": float(np.corrcoef(truth, estimate)[0, 1]),
            "slope": float(np.polyfit(truth, estimate, 1)[0]),
        }
        forests.append(forest)
    return forests[0], {
        "fit_rows": len(fit), "validation_rows": len(validation),
        "fit_index_sha256": _sha_array(fit),
        "validation_index_sha256": _sha_array(validation),
        "parameters": metrics,
    }


def _load_reference(path: Path) -> np.ndarray:
    frame = pd.read_parquet(path)
    if frame.shape[1] == 1 and frame.dtypes.iloc[0] == object:
        value = np.stack(frame.iloc[:, 0].to_numpy())
    else:
        value = frame.to_numpy()
    value = np.asarray(value, dtype=np.float64)
    if value.ndim != 2 or not np.isfinite(value).all():
        raise ValueError("invalid frozen Student polygon predictive")
    return value


def _source_record() -> dict:
    root = Path(__file__).resolve().parents[1]
    paths = [Path(__file__).resolve(), root / "npe_oddrin/nonstation20.py",
             root / "npe_oddrin/robust_sim.py", root / "npe_oddrin/simulator.py",
             root / "npe_oddrin/grf.py", root / "npe_oddrin/data.py"]
    return {str(path.relative_to(root)): _sha_path(path) for path in paths}


def run_screen(args) -> dict:
    started = time.time()
    if args.rows != ROWS or args.control_rows != CONTROL_ROWS \
            or args.batch != BATCH or args.device != "cpu":
        raise ValueError(
            f"frozen Phase20 screen is CPU, rows={ROWS}, controls={CONTROL_ROWS}, "
            f"batch={BATCH}")
    reference_path = Path(args.reference_poly)
    reference_sha = _sha_path(reference_path)
    if reference_sha != FROZEN_REFERENCE_SHA256:
        raise RuntimeError(
            "frozen Student predictive SHA mismatch: "
            f"{reference_sha} != {FROZEN_REFERENCE_SHA256}")

    events, train_observed_polygon = _load_design_and_train_observation()
    design = build_nonstationary_design(events, "Train")
    screen_design = _screen_design(design)
    simulator = NonstationaryMMIStudentTSimulator(events, device="cpu")

    torch.manual_seed(BASE_THETA_SEED)
    base = StudentTPrior().sample(ROWS)
    eta_generator = torch.Generator(device="cpu").manual_seed(ETA_SEED)
    eta = ETA_MIN + (ETA_MAX - ETA_MIN) * torch.rand(
        ROWS, 1, generator=eta_generator)
    theta = torch.cat((base, eta), 1)
    total, polygon = _simulate_batched(
        simulator, theta, seed=SIMULATION_SEED, batch=BATCH)
    summary, summary_names = nonstationary_summaries(
        total, polygon, design, screen_design)
    target = theta[:, [13, 0, 1]].numpy()
    forest, primary = _fit(target, summary, SPLIT_SEED)
    repeated = []
    for repeat in range(5):
        _, result = _fit(target, summary, SPLIT_SEED + 10_003 * repeat)
        repeated.append(result)

    torch.manual_seed(CONTROL_THETA_SEED)
    control_base = StudentTPrior().sample(CONTROL_ROWS)
    predictions, rows, control_summaries = [], [], []
    for level in LADDER:
        control_theta = torch.cat((
            control_base,
            torch.full((CONTROL_ROWS, 1), level, dtype=control_base.dtype)), 1)
        control_total, control_polygon = _simulate_batched(
            simulator, control_theta, seed=CONTROL_SIMULATION_SEED, batch=BATCH)
        control_summary, _ = nonstationary_summaries(
            control_total, control_polygon, design, screen_design)
        prediction = forest.predict(control_summary)
        predictions.append(float(prediction.mean()))
        control_summaries.append(control_summary)
        rows.append({
            "truth_eta_mmi": level,
            "prediction_mean": float(prediction.mean()),
            "prediction_q10": float(np.quantile(prediction, .1)),
            "prediction_q90": float(np.quantile(prediction, .9)),
            "total_sha256": _sha_array(control_total.numpy()),
            "polygon_sha256": _sha_array(control_polygon.numpy()),
            "summary_sha256": _sha_array(control_summary),
        })

    # Exact-null control against the unmodified simulator with common seeds.
    base_simulator = StudentTSimulator(events, device="cpu")
    null_total, null_polygon = _simulate_batched(
        base_simulator, control_base, seed=CONTROL_SIMULATION_SEED, batch=BATCH)
    zero_total, zero_polygon = _simulate_batched(
        simulator, torch.cat((control_base, torch.zeros(CONTROL_ROWS, 1)), 1),
        seed=CONTROL_SIMULATION_SEED, batch=BATCH)
    exact_null = (torch.equal(null_total, zero_total)
                  and torch.equal(null_polygon, zero_polygon))

    target_name = "hetero_residual_variance_slope_mean"
    target_column = summary_names.index(target_name)
    negative, null, positive = (control_summaries[0][:, target_column],
                                control_summaries[2][:, target_column],
                                control_summaries[-1][:, target_column])
    signed_effect = float(
        (positive.mean() - negative.mean()) / max(null.std(), 1e-6))

    reference = _load_reference(reference_path)
    all_polygon_train = np.concatenate([
        np.full(event.n_poly, event.flag == "Train", dtype=bool)
        for event in events])
    if reference.shape[1] != len(all_polygon_train):
        raise RuntimeError("frozen Student predictive layout mismatch")
    reference_train = reference[:, all_polygon_train]
    train_discrepancy = predictive_variance_slope_discrepancy(
        train_observed_polygon.numpy(), reference_train, design)

    eta_primary = primary["parameters"]["eta_mmi"]
    eta_repeats = [row["parameters"]["eta_mmi"] for row in repeated]
    monotone = bool(np.all(np.diff(predictions)
                           >= -THRESHOLDS["ladder_monotonic_tolerance"]))
    gates = {
        "exact_student_t_null": exact_null,
        "primary_eta_correlation": eta_primary["correlation"] >= THRESHOLDS[
            "primary_eta_min_correlation"],
        "primary_eta_slope": eta_primary["slope"] >= THRESHOLDS[
            "primary_eta_min_slope"],
        "five_split_eta_correlation": min(
            row["correlation"] for row in eta_repeats) >= THRESHOLDS[
                "five_split_eta_min_correlation"],
        "five_split_eta_slope": min(
            row["slope"] for row in eta_repeats) >= THRESHOLDS[
                "five_split_eta_min_slope"],
        "null_prediction_near_zero": abs(predictions[2]) <= THRESHOLDS[
            "maximum_absolute_null_prediction"],
        "positive_endpoint_separation": (
            predictions[-1] - predictions[2]) >= THRESHOLDS[
                "minimum_positive_endpoint_separation"],
        "negative_endpoint_separation": (
            predictions[2] - predictions[0]) >= THRESHOLDS[
                "minimum_negative_endpoint_separation"],
        "fixed_ladder_monotone": monotone,
        "signed_target_effect": signed_effect >= THRESHOLDS[
            "minimum_signed_target_effect_null_sd"],
        "train_discrepancy_outside_1_to_99": train_discrepancy[
            "tail_extreme_1_to_99"],
    }
    passed = bool(all(gates.values()))
    report = {
        "schema": SCHEMA,
        "decision": "GO_TO_REVIEWED_NPE" if passed else "NO_GO",
        "production_bank_or_npe_authorized": passed,
        "real_test_outcome_access_authorized": False,
        "mechanism": (
            "population-RMS-preserving redistribution of the Student-t local "
            "field variance by one fixed within-event maximum-MMI covariate"),
        "parameter": {"name": "eta_mmi", "support": [ETA_MIN, ETA_MAX],
                      "prior_if_authorized": "Uniform(-0.4,0.4)",
                      "exact_student_t_null": 0.0},
        "historical_evidence_reviewed": HISTORICAL_EVIDENCE,
        "rows": ROWS, "control_rows_per_level": CONTROL_ROWS,
        "batch": BATCH, "thresholds": THRESHOLDS, "gates": gates,
        "primary_recovery": primary,
        "repeated_split_recovery": repeated,
        "control_ladder": rows,
        "control_ladder_prediction_mean": predictions,
        "target_summary": target_name,
        "positive_minus_negative_target_effect_null_sd": signed_effect,
        "summary_names": summary_names,
        "feature_importance": dict(zip(
            summary_names, forest.feature_importances_.tolist())),
        "train_only_predeclared_discrepancy": train_discrepancy,
        "train_only_gate_if_screen_passes": TRAIN_ONLY_GATE_IF_SCREEN_PASSES,
        "design": {**design.metadata(),
                   "heteroskedastic_regression_events": len(
                       screen_design["regression_events"]),
                   "discrepancy_events": len(
                       screen_design["discrepancy_events"])},
        "seeds": {
            "base_theta": BASE_THETA_SEED, "eta": ETA_SEED,
            "simulation": SIMULATION_SEED, "split": SPLIT_SEED,
            "forest": FOREST_SEED, "control_theta": CONTROL_THETA_SEED,
            "control_simulation": CONTROL_SIMULATION_SEED},
        "reference": {
            "path": str(reference_path), "sha256": reference_sha,
            "expected_sha256": FROZEN_REFERENCE_SHA256,
            "shape": list(reference.shape),
            "test_predictive_columns_deserialized": True,
            "test_predictive_columns_used": False},
        "outcome_provenance": {
            "legacy_event_objects_with_outcomes_deserialized": True,
            "numeric_train_polygon_outcomes_referenced_only_for_predeclared_discrepancy": True,
            "numeric_train_outcomes_used_for_simulation_or_recovery": False,
            "numeric_test_outcome_values_referenced": False,
            "all_event_outcomes_redacted_before_simulator_construction": True},
        "source_sha256": _source_record(),
        "environment": {
            "python": sys.version, "platform": platform.platform(),
            "torch": torch.__version__, "numpy": np.__version__,
            "sklearn": sklearn.__version__, "device": "cpu"},
        "elapsed_seconds": time.time() - started,
        "interpretation": (
            "Fail-closed simulation recovery plus an exploratory train-only "
            "posterior-predictive discrepancy. A NO_GO forbids a Phase20 bank "
            "or NPE. A GO would still require reviewed event-LOO train forecasts "
            "and would not unlock repeatedly used test outcomes."),
    }
    _write_json(Path(args.output), report)
    return report


def parser():
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--rows", type=int, default=ROWS)
    value.add_argument("--control-rows", type=int, default=CONTROL_ROWS)
    value.add_argument("--batch", type=int, default=BATCH)
    value.add_argument("--device", default="cpu")
    value.add_argument("--reference-poly", type=Path, default=DEFAULT_REFERENCE)
    value.add_argument(
        "--output", type=Path,
        default=OUTPUT_DIR / "phase20_nonstationary_identifiability.json")
    return value


def main():
    args = parser().parse_args()
    report = run_screen(args)
    print(json.dumps({
        "decision": report["decision"],
        "eta_recovery": report["primary_recovery"]["parameters"]["eta_mmi"],
        "control_ladder_prediction_mean": report[
            "control_ladder_prediction_mean"],
        "train_discrepancy": report["train_only_predeclared_discrepancy"],
        "gates": report["gates"], "output": str(args.output)}, indent=2))
    raise SystemExit(0 if report["production_bank_or_npe_authorized"] else 2)


if __name__ == "__main__":
    main()
