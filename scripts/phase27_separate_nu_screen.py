#!/usr/bin/env python3
"""Outcome-blind CPU screen for separate event/local Student tail indices.

This is a bounded precursor to a 2,048-row CUDA recovery screen, not a bank or
an NPE run.  It consumes the frozen Phase21 artifact whose mortality outcomes
are all NaN, simulates only the 113 training *designs*, and asks whether
``nu_event`` and ``nu_local`` leave distinguishable signals:

* tails across event totals and event-level polygon locations target the
  event-wide scale mixture;
* within-event centred polygon dispersion/tails target the local GRF scale;
* within-event zero co-occurrence/discordance target local clustering.

The two mixtures are independent, so this is a hierarchical robust-error
extension and is not claimed to be a multivariate t distribution.  Smoke
success can recommend an independently reviewed CUDA recovery screen but can
never authorize a production simulation bank, NPE, or real-outcome access.
"""

from __future__ import annotations

import argparse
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
import sklearn
import torch
from sklearn.ensemble import ExtraTreesRegressor

from npe_oddrin.config import LOG_OFFSET, OUTPUT_DIR
from npe_oddrin.robust_sim import StudentTPrior, StudentTSimulator
from npe_oddrin.separate_nu27 import (
    SeparateNuPrior, SeparateNuStudentTSimulator,
)


SCHEMA = "phase27-separate-event-local-nu-cpu-screen-v1"
ROWS = 192
CONTROL_ROWS = 48
BATCH = 16
COMMON_NU = 8.0
NU_LADDER = (3.0, 5.0, 8.0, 15.0, 30.0)
REPEATED_SPLITS = 5

THETA_SEED = 27_420_001
SIMULATION_SEED = 27_420_101
SPLIT_SEED = 27_420_201
FOREST_SEED = 27_420_301
CONTROL_THETA_SEED = 27_420_401
CONTROL_SIMULATION_SEED = 27_420_501

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REDACTED = ROOT / "outputs/phase21_crosssplit_redacted_design_v2.pt"

# These gates authorize only escalation to independent review of a larger
# recovery screen.  They deliberately require two distinct signals.
WARRANT_THRESHOLDS = {
    "primary_min_correlation": 0.15,
    "repeated_min_correlation": 0.00,
    "endpoint_prediction_separation": 0.025,
    "endpoint_target_effect_null_sd": 0.15,
    "ladder_monotonic_tolerance": 0.035,
    "maximum_cross_talk_ratio": 1.25,
}

# Predeclared before any full result.  A future CUDA screen must meet these
# and retain the same summaries/ladders; the CPU smoke cannot evaluate them
# precisely enough and cannot authorize production regardless of result.
FULL_CUDA_RECOVERY_GATES = {
    "rows": 2_048,
    "control_rows_per_level": 256,
    "nu_event_primary_correlation_min": 0.45,
    "nu_local_primary_correlation_min": 0.45,
    "both_primary_slope_min": 0.25,
    "five_split_correlation_min": 0.35,
    "five_split_slope_min": 0.18,
    "sigma_and_tau_primary_correlation_min": 0.35,
    "both_endpoint_prediction_separation_min": 0.06,
    "both_endpoint_target_effect_null_sd_min": 0.30,
    "fixed_ladders_monotone_tolerance": 0.025,
    "maximum_cross_talk_ratio": 0.75,
    "exact_diagonal_student_t_bit_equal": True,
}


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_sha(value) -> str:
    array = np.ascontiguousarray(np.asarray(value))
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(json.dumps(array.shape).encode("ascii"))
    digest.update(memoryview(array).cast("B"))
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


def load_redacted_design(path: Path) -> tuple[list, dict]:
    artifact = torch.load(path, map_location="cpu", weights_only=False)
    if artifact.get("schema") != "phase21-redacted-design-v2" \
            or artifact.get("outcome_values_present") is not False:
        raise RuntimeError("Phase27 requires the frozen Phase21 v2 redacted design")
    events = artifact.get("events")
    if not isinstance(events, list) or len(events) != 170:
        raise RuntimeError("Phase27 redacted design is not the 170-event panel")
    if any(not bool(torch.isnan(torch.as_tensor(event.total_mort)).all())
           or not bool(torch.isnan(event.poly_obs).all()) for event in events):
        raise RuntimeError("Phase27 redacted artifact contains an outcome value")
    split = {name: sum(event.flag == name for event in events)
             for name in ("Train", "Test")}
    if split != {"Train": 113, "Test": 57}:
        raise RuntimeError(f"unexpected event split: {split}")
    return events, {
        "path": str(path.resolve()), "sha256": _sha(path),
        "schema": artifact["schema"], "records_sha256": artifact.get(
            "records_sha256"), "split_count": split,
    }


def make_design(events: list, simulator) -> dict:
    train = [event for event in events if event.flag == "Train"]
    event_index = simulator.poly_event_index("Train")
    nonempty = ~simulator.poly_empty_mask("Train")
    eligible = []
    for position, _event in enumerate(train):
        columns = torch.where((event_index == position) & nonempty)[0]
        if len(columns) >= 2:
            eligible.append(columns)
    if len(eligible) < 20:
        raise RuntimeError("too few multi-polygon training events")
    return {
        "event_index": event_index, "nonempty": nonempty,
        "eligible": eligible, "train_events": len(train),
        "train_polygons": len(event_index),
    }


def _row_distribution(add, prefix: str, matrix: torch.Tensor) -> None:
    """Stable row-wise location, spread, and tail summaries."""
    log_value = torch.log(matrix.to(torch.float64) + LOG_OFFSET)
    centered = log_value - log_value.median(1, keepdim=True).values
    absolute = centered.abs()
    add(prefix + "_zero", (matrix == 0).double().mean(1))
    add(prefix + "_le5", (matrix <= 5).double().mean(1))
    add(prefix + "_log_mean", log_value.mean(1))
    add(prefix + "_log_sd", log_value.std(1, unbiased=False))
    add(prefix + "_centered_q05", torch.quantile(centered, .05, dim=1))
    add(prefix + "_centered_q95", torch.quantile(centered, .95, dim=1))
    add(prefix + "_abs_centered_q90", torch.quantile(absolute, .90, dim=1))
    add(prefix + "_abs_centered_q95", torch.quantile(absolute, .95, dim=1))
    add(prefix + "_abs_centered_max", absolute.max(1).values)


def separate_nu_summaries(total: torch.Tensor, polygon: torch.Tensor,
                          design: dict) -> tuple[np.ndarray, list[str]]:
    """Event-tail versus within-event local-tail count summaries."""
    if total.ndim != 2 or polygon.ndim != 2:
        raise ValueError("Phase27 total/polygon inputs must be matrices")
    if total.shape[1] != design["train_events"] \
            or polygon.shape[1] != design["train_polygons"]:
        raise ValueError("Phase27 simulated axes do not match design")
    values, names = [], []

    def add(name, value):
        names.append(name)
        values.append(value.to(torch.float64))

    _row_distribution(add, "event", total)
    _row_distribution(add, "polygon", polygon[:, design["nonempty"]])

    within_variance, within_mad, within_absmax = [], [], []
    within_zero, within_both_zero, within_zero_discord = [], [], []
    within_location = []
    for columns in design["eligible"]:
        count = polygon[:, columns].to(torch.float64)
        log_count = torch.log(count + LOG_OFFSET)
        centre = log_count.mean(1, keepdim=True)
        residual = log_count - centre
        n_polygon = count.shape[1]
        n_zero = (count == 0).double().sum(1)
        denominator = float(n_polygon * (n_polygon - 1))
        within_variance.append(residual.square().mean(1))
        within_mad.append(residual.abs().mean(1))
        within_absmax.append(residual.abs().max(1).values)
        within_zero.append(n_zero / n_polygon)
        within_both_zero.append(n_zero * (n_zero - 1) / denominator)
        within_zero_discord.append(
            2 * n_zero * (n_polygon - n_zero) / denominator)
        within_location.append(centre[:, 0])

    def summarize_event_distribution(prefix, rows):
        matrix = torch.stack(rows, 1)
        add(prefix + "_mean", matrix.mean(1))
        add(prefix + "_sd", matrix.std(1, unbiased=False))
        add(prefix + "_q90", torch.quantile(matrix, .90, dim=1))
        add(prefix + "_max", matrix.max(1).values)

    summarize_event_distribution("within_event_logvar", within_variance)
    summarize_event_distribution("within_event_mad", within_mad)
    summarize_event_distribution("within_event_absmax", within_absmax)
    summarize_event_distribution("within_event_zero", within_zero)
    summarize_event_distribution("within_event_pair_both_zero", within_both_zero)
    summarize_event_distribution("within_event_pair_zero_discord", within_zero_discord)
    summarize_event_distribution("event_polygon_location", within_location)

    result = torch.stack(values, 1)
    if not bool(torch.isfinite(result).all()):
        raise RuntimeError("non-finite Phase27 summary")
    return result.numpy(), names


def _tail_coordinate(nu) -> np.ndarray:
    """Monotone [0,1] coordinate: heavy at 0, near-Gaussian at 1."""
    return np.log(np.asarray(nu, dtype=np.float64) / 2.0) / math.log(15.0)


def _simulate_batched(simulator, theta, seed: int):
    totals, polygons = [], []
    for start in range(0, len(theta), BATCH):
        output = simulator.simulate(
            theta[start:start + BATCH], subset="Train", seed=seed + start,
            log_scale=False)
        totals.append(output["total"])
        polygons.append(output["poly"])
    return torch.cat(totals), torch.cat(polygons)


def _targets(theta: torch.Tensor) -> np.ndarray:
    return np.column_stack((
        _tail_coordinate(theta[:, 12].numpy()),
        _tail_coordinate(theta[:, 13].numpy()),
        theta[:, 0].numpy(), theta[:, 1].numpy()))


TARGET_NAMES = ("nu_event_coordinate", "nu_local_coordinate", "sigma", "tau")


def _fit(target: np.ndarray, summary: np.ndarray, split_seed: int):
    generator = np.random.default_rng(split_seed)
    order = generator.permutation(len(target))
    cut = int(.75 * len(target))
    fit, validation = order[:cut], order[cut:]
    forest = ExtraTreesRegressor(
        n_estimators=384, min_samples_leaf=6, max_features=.8,
        n_jobs=-1, random_state=FOREST_SEED)
    forest.fit(summary[fit], target[fit])
    prediction = forest.predict(summary[validation])
    metrics = {}
    for column, name in enumerate(TARGET_NAMES):
        truth, estimate = target[validation, column], prediction[:, column]
        metrics[name] = {
            "correlation": float(np.corrcoef(truth, estimate)[0, 1]),
            "slope": float(np.polyfit(truth, estimate, 1)[0]),
            "rmse": float(np.sqrt(np.mean(np.square(truth - estimate)))),
        }
    return forest, {
        "fit_rows": len(fit), "validation_rows": len(validation),
        "fit_index_sha256": _array_sha(fit),
        "validation_index_sha256": _array_sha(validation),
        "parameters": metrics,
    }


def _ladder(simulator, forest, base: torch.Tensor, design: dict,
            vary: str) -> tuple[list[dict], list[np.ndarray]]:
    rows, summaries = [], []
    for level in NU_LADDER:
        theta = torch.cat((
            base[:, :12],
            torch.full((len(base), 1), level if vary == "event" else COMMON_NU),
            torch.full((len(base), 1), level if vary == "local" else COMMON_NU),
        ), 1)
        total, polygon = _simulate_batched(
            simulator, theta, CONTROL_SIMULATION_SEED)
        summary, _ = separate_nu_summaries(total, polygon, design)
        prediction = forest.predict(summary)
        summaries.append(summary)
        rows.append({
            "nu_event": float(theta[0, 12]), "nu_local": float(theta[0, 13]),
            "truth_coordinate": float(_tail_coordinate([level])[0]),
            "prediction_mean": {
                name: float(prediction[:, column].mean())
                for column, name in enumerate(TARGET_NAMES)},
            "summary_sha256": _array_sha(summary),
            "total_sha256": _array_sha(total.numpy()),
            "polygon_sha256": _array_sha(polygon.numpy()),
        })
    return rows, summaries


def _ladder_metrics(rows: list[dict], own: str, other: str) -> dict:
    own_prediction = np.array([
        row["prediction_mean"][own] for row in rows])
    other_prediction = np.array([
        row["prediction_mean"][other] for row in rows])
    separation = float(own_prediction[-1] - own_prediction[0])
    cross_range = float(np.ptp(other_prediction))
    return {
        "own_prediction": own_prediction.tolist(),
        "other_prediction": other_prediction.tolist(),
        "own_endpoint_separation": separation,
        "other_cross_talk_range": cross_range,
        "cross_talk_ratio": cross_range / max(abs(separation), 1e-8),
        "monotone_with_tolerance": bool(np.all(
            np.diff(own_prediction) >= -WARRANT_THRESHOLDS[
                "ladder_monotonic_tolerance"])),
    }


def run(args) -> dict:
    started = time.time()
    if args.device != "cpu":
        raise ValueError("Phase27 precursor is frozen to CPU")
    events, artifact = load_redacted_design(Path(args.redacted_design))
    simulator = SeparateNuStudentTSimulator(events, device="cpu")
    design = make_design(events, simulator)

    torch.manual_seed(THETA_SEED)
    theta = SeparateNuPrior().sample(ROWS)
    total, polygon = _simulate_batched(simulator, theta, SIMULATION_SEED)
    summary, names = separate_nu_summaries(total, polygon, design)
    target = _targets(theta)
    forest, primary = _fit(target, summary, SPLIT_SEED)
    repeated = []
    for repeat in range(REPEATED_SPLITS):
        _, fit = _fit(target, summary, SPLIT_SEED + 10_003 * repeat)
        repeated.append(fit)

    torch.manual_seed(CONTROL_THETA_SEED)
    base = StudentTPrior().sample(CONTROL_ROWS)
    base[:, 12] = COMMON_NU
    event_ladder, event_summaries = _ladder(
        simulator, forest, base, design, "event")
    local_ladder, local_summaries = _ladder(
        simulator, forest, base, design, "local")
    event_metrics = _ladder_metrics(
        event_ladder, "nu_event_coordinate", "nu_local_coordinate")
    local_metrics = _ladder_metrics(
        local_ladder, "nu_local_coordinate", "nu_event_coordinate")

    # Mechanism-specific target effects: heavy-tail endpoint minus light-tail
    # endpoint, standardized by the common-nu control distribution.
    event_target = names.index("event_abs_centered_q95")
    local_target = names.index("within_event_logvar_q90")
    event_effect = float(
        (event_summaries[0][:, event_target].mean()
         - event_summaries[-1][:, event_target].mean())
        / max(event_summaries[2][:, event_target].std(), 1e-8))
    local_effect = float(
        (local_summaries[0][:, local_target].mean()
         - local_summaries[-1][:, local_target].mean())
        / max(local_summaries[2][:, local_target].std(), 1e-8))

    # Exact diagonal through the public API, over all 113 train designs.
    diagonal = torch.cat((base, base[:, 12:13]), 1)
    baseline = StudentTSimulator(events, device="cpu")
    baseline_total, baseline_polygon = _simulate_batched(
        baseline, base, CONTROL_SIMULATION_SEED + 1_000_000)
    diagonal_total, diagonal_polygon = _simulate_batched(
        simulator, diagonal, CONTROL_SIMULATION_SEED + 1_000_000)
    exact_diagonal = (torch.equal(baseline_total, diagonal_total)
                      and torch.equal(baseline_polygon, diagonal_polygon))

    event_primary = primary["parameters"]["nu_event_coordinate"]
    local_primary = primary["parameters"]["nu_local_coordinate"]
    event_repeat = [row["parameters"]["nu_event_coordinate"] for row in repeated]
    local_repeat = [row["parameters"]["nu_local_coordinate"] for row in repeated]
    gates = {
        "exact_diagonal_student_t_bit_equal": exact_diagonal,
        "event_primary_correlation": event_primary["correlation"]
        >= WARRANT_THRESHOLDS["primary_min_correlation"],
        "local_primary_correlation": local_primary["correlation"]
        >= WARRANT_THRESHOLDS["primary_min_correlation"],
        "event_repeated_min_correlation": min(
            value["correlation"] for value in event_repeat)
        >= WARRANT_THRESHOLDS["repeated_min_correlation"],
        "local_repeated_min_correlation": min(
            value["correlation"] for value in local_repeat)
        >= WARRANT_THRESHOLDS["repeated_min_correlation"],
        "event_endpoint_prediction_separation": event_metrics[
            "own_endpoint_separation"]
        >= WARRANT_THRESHOLDS["endpoint_prediction_separation"],
        "local_endpoint_prediction_separation": local_metrics[
            "own_endpoint_separation"]
        >= WARRANT_THRESHOLDS["endpoint_prediction_separation"],
        "event_target_effect": event_effect
        >= WARRANT_THRESHOLDS["endpoint_target_effect_null_sd"],
        "local_target_effect": local_effect
        >= WARRANT_THRESHOLDS["endpoint_target_effect_null_sd"],
        "event_ladder_monotone": event_metrics["monotone_with_tolerance"],
        "local_ladder_monotone": local_metrics["monotone_with_tolerance"],
        "event_cross_talk_bounded": event_metrics["cross_talk_ratio"]
        <= WARRANT_THRESHOLDS["maximum_cross_talk_ratio"],
        "local_cross_talk_bounded": local_metrics["cross_talk_ratio"]
        <= WARRANT_THRESHOLDS["maximum_cross_talk_ratio"],
    }
    warranted = bool(all(gates.values()))
    root = Path(__file__).resolve().parents[1]
    report = {
        "schema": SCHEMA,
        "decision": ("RECOMMEND_INDEPENDENT_REVIEW_FOR_FULL_CUDA_SCREEN"
                     if warranted else "NO_GO_TO_FULL_CUDA_SCREEN"),
        "full_cuda_recovery_screen_warranted": warranted,
        "full_cuda_recovery_screen_authorized": False,
        "production_bank_or_npe_authorized": False,
        "real_outcome_access_authorized": False,
        "mechanism": {
            "theta_layout": "base12 + nu_event + nu_local",
            "prior": "nu_event, nu_local independently Uniform(2,30)",
            "event_error": "sigma * StudentT(nu_event)",
            "local_error": (
                "tau*sigma*GRF*sqrt(nu_local/ChiSquare(nu_local)), with one "
                "independent local scale per event"),
            "claim_excluded": "not a multivariate Student-t distribution",
            "scientific_rationale": (
                "event-wide unobserved vulnerability and local spatial "
                "heterogeneity are distinct latent mechanisms and need not "
                "share a tail index"),
        },
        "rows": ROWS, "control_rows_per_level": CONTROL_ROWS,
        "batch": BATCH, "device": "cpu", "common_nu": COMMON_NU,
        "nu_ladder": list(NU_LADDER),
        "warrant_thresholds": WARRANT_THRESHOLDS,
        "future_full_cuda_recovery_gates": FULL_CUDA_RECOVERY_GATES,
        "warrant_gates": gates,
        "primary_recovery": primary,
        "repeated_split_recovery": repeated,
        "event_nu_ladder": event_ladder,
        "local_nu_ladder": local_ladder,
        "event_nu_ladder_metrics": event_metrics,
        "local_nu_ladder_metrics": local_metrics,
        "mechanism_target_effect_null_sd": {
            "event_abs_centered_q95_heavy_minus_light": event_effect,
            "within_event_logvar_q90_heavy_minus_light": local_effect,
        },
        "summary_names": names,
        "feature_importance": dict(zip(
            names, forest.feature_importances_.tolist())),
        "simulated": {
            "theta_sha256": _array_sha(theta.numpy()),
            "total_sha256": _array_sha(total.numpy()),
            "polygon_sha256": _array_sha(polygon.numpy()),
            "summary_sha256": _array_sha(summary),
        },
        "design": {
            "redacted_artifact": artifact,
            "train_events": design["train_events"],
            "train_polygons": design["train_polygons"],
            "nonempty_polygons": int(design["nonempty"].sum()),
            "multi_nonempty_polygon_events": len(design["eligible"]),
            "numeric_train_outcomes_referenced": False,
            "numeric_test_outcomes_referenced": False,
        },
        "seeds": {
            "theta": THETA_SEED, "simulation": SIMULATION_SEED,
            "split": SPLIT_SEED, "forest": FOREST_SEED,
            "control_theta": CONTROL_THETA_SEED,
            "control_simulation": CONTROL_SIMULATION_SEED,
        },
        "source_sha256": {
            "npe_oddrin/separate_nu27.py": _sha(
                root / "npe_oddrin/separate_nu27.py"),
            "scripts/phase27_separate_nu_screen.py": _sha(Path(__file__)),
            "tests/test_separate_nu27.py": _sha(
                root / "tests/test_separate_nu27.py"),
            "npe_oddrin/robust_sim.py": _sha(
                root / "npe_oddrin/robust_sim.py"),
            "npe_oddrin/simulator.py": _sha(root / "npe_oddrin/simulator.py"),
        },
        "environment": {
            "python": platform.python_version(), "torch": torch.__version__,
            "numpy": np.__version__, "sklearn": sklearn.__version__,
            "cuda_used": False,
        },
        "elapsed_seconds": time.time() - started,
        "interpretation": (
            "A smoke NO_GO is evidence that the two tail indices are not "
            "separately recoverable at this resolution, not evidence that "
            "the scientific mechanisms truly share one nu. A smoke GO only "
            "warrants independent review before the frozen full CUDA screen."),
    }
    _atomic_json(Path(args.output), report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--redacted-design", type=Path, default=DEFAULT_REDACTED)
    parser.add_argument("--output", type=Path, default=(
        OUTPUT_DIR / "phase27_separate_nu_cpu_screen.json"))
    args = parser.parse_args()
    report = run(args)
    print(json.dumps({
        "decision": report["decision"],
        "warrant_gates": report["warrant_gates"],
        "primary_recovery": report["primary_recovery"]["parameters"],
        "mechanism_target_effect_null_sd": report[
            "mechanism_target_effect_null_sd"],
        "elapsed_seconds": report["elapsed_seconds"],
        "output": str(args.output),
    }, indent=2, sort_keys=True))
    raise SystemExit(0 if report["full_cuda_recovery_screen_warranted"] else 2)


if __name__ == "__main__":
    main()
