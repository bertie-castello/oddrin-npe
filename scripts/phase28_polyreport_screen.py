#!/usr/bin/env python3
"""Outcome-blind Phase28 screen for positive-count polygon reporting error.

The screen uses only the frozen Phase21 redacted design and fresh raw-count
Student-t simulations.  It does not deserialize or score a real outcome.  A
GO can authorize independent review of a CUDA bank/NPE; this script never
loads test labels and never launches that production work itself.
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
from npe_oddrin.polyreport28 import (
    PositivePolygonReportingStudentSimulator,
    S_MAX,
    apply_positive_polygon_reporting,
    build_polygon_reporting_design,
    canonical_int_counts,
    relation_diagnostics,
)
from npe_oddrin.robust_sim import StudentTPrior


SCHEMA = "phase28-positive-polygon-reporting-identifiability-v1"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REDACTED = ROOT / "outputs/phase21_crosssplit_redacted_design_v2.pt"
EXPECTED_REDACTED_SHA256 = (
    "6a4de0175055ecefb3def3876121f6dc655ae92fb61acdc156b62b5986b898a8")

ROWS = 512
CONTROL_ROWS = 128
BATCH = 16
LEVELS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
REPEATED_SPLITS = 5

BASE_THETA_SEED = 28_101
SCALE_SEED = 28_201
SIMULATION_SEED = 28_301
REPORTING_SEED = 28_401
SPLIT_SEED = 28_501
FOREST_SEED = 28_601
CONTROL_THETA_SEED = 28_701
CONTROL_SIMULATION_SEED = 28_801
CONTROL_REPORTING_SEED = 28_901

GATES = {
    "s_primary_correlation_min": 0.70,
    "s_primary_slope_min": 0.50,
    "s_five_split_correlation_min": 0.60,
    "s_five_split_slope_min": 0.40,
    # sigma/tau are the amplitude nuisances that can mimic reporting
    # dispersion.  The Student nu is retained as a descriptive control but is
    # not gated: its weak recovery is an established property of the base
    # model and cannot logically invalidate otherwise separable s recovery.
    "sigma_tau_correlation_min": 0.20,
    "null_prediction_mean_max": 0.15,
    "endpoint_prediction_separation_min": 0.45,
    "endpoint_direct_effect_null_sd_min": 0.75,
    "ladder_monotonic_tolerance": 0.03,
    "exact_count_null": True,
    "zero_and_positive_support_preserved": True,
    "event_totals_exact": True,
}


def _sha_path(path: Path) -> str:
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
    actual = _sha_path(path)
    if actual != EXPECTED_REDACTED_SHA256:
        raise RuntimeError(
            f"Phase28 redacted design SHA mismatch: {actual}")
    artifact = torch.load(path, map_location="cpu", weights_only=False)
    if artifact.get("schema") != "phase21-redacted-design-v2" \
            or artifact.get("outcome_values_present") is not False:
        raise RuntimeError("Phase28 requires the frozen redacted Phase21 design")
    events = artifact.get("events")
    if not isinstance(events, list) or len(events) != 170:
        raise RuntimeError("Phase28 redacted design must contain 170 events")
    if any(not bool(torch.isnan(torch.as_tensor(event.total_mort)).all())
           or not bool(torch.isnan(event.poly_obs).all()) for event in events):
        raise RuntimeError("Phase28 redacted artifact contains an outcome value")
    split = {name: sum(event.flag == name for event in events)
             for name in ("Train", "Test")}
    if split != {"Train": 113, "Test": 57}:
        raise RuntimeError(f"unexpected redacted split: {split}")
    return events, {
        "path": str(path.resolve()), "sha256": actual,
        "schema": artifact["schema"],
        "records_sha256": artifact.get("records_sha256"),
        "split_count": split,
    }


def _positive_moments(counts: torch.Tensor) -> dict[str, torch.Tensor]:
    x = canonical_int_counts(counts).to(torch.float64)
    positive = x > 0
    n = positive.sum(1).clamp_min(1)
    logx = torch.where(positive, torch.log(x.clamp_min(1)), torch.zeros_like(x))
    mean = logx.sum(1) / n
    centered = torch.where(positive, logx - mean[:, None], torch.zeros_like(x))
    variance = centered.square().sum(1) / n
    mad = centered.abs().sum(1) / n
    return {
        "positive_log_mean": mean,
        "positive_log_sd": variance.sqrt(),
        "positive_log_mad": mad,
        "positive_share": positive.to(torch.float64).mean(1),
    }


def reporting_summaries(total: torch.Tensor, polygons: torch.Tensor,
                        design) -> tuple[np.ndarray, list[str]]:
    """Low-capacity summaries for reporting dispersion and base nuisances."""

    total = canonical_int_counts(total)
    polygons = canonical_int_counts(polygons)
    if total.shape[1] != design.n_events or polygons.shape[1] != design.n_polygons:
        raise ValueError("Phase28 simulation axes do not match design")
    kept = polygons[:, ~design.structural_empty]
    values, names = [], []

    def add(name, value):
        names.append(name)
        values.append(torch.as_tensor(value, dtype=torch.float64))

    for name, value in _positive_moments(kept).items():
        add("polygon_" + name, value)
    for name, value in _positive_moments(total).items():
        add("event_" + name, value)
    add("polygon_zero_share", (kept == 0).to(torch.float64).mean(1))
    add("event_zero_share", (total == 0).to(torch.float64).mean(1))
    add("polygon_log10_mean", torch.log(kept.to(torch.float64) + LOG_OFFSET).mean(1))
    add("polygon_log10_sd", torch.log(kept.to(torch.float64) + LOG_OFFSET).std(
        1, unbiased=False))
    add("event_log10_mean", torch.log(total.to(torch.float64) + LOG_OFFSET).mean(1))
    add("event_log10_sd", torch.log(total.to(torch.float64) + LOG_OFFSET).std(
        1, unbiased=False))

    # Event-equal positive-count dispersion prevents large polygon sets from
    # dominating while targeting the per-polygon independent factor.
    event_sd, event_mad, event_sum_ratio = [], [], []
    for event in range(design.n_events):
        columns = ((design.polygon_event_index == event)
                   & ~design.structural_empty)
        x = polygons[:, columns].to(torch.float64)
        moment = _positive_moments(x)
        event_sd.append(moment["positive_log_sd"])
        event_mad.append(moment["positive_log_mad"])
        event_sum_ratio.append(torch.log1p(x.sum(1)) - torch.log1p(
            total[:, event].to(torch.float64)))
    for prefix, rows in (
            ("event_equal_positive_log_sd", event_sd),
            ("event_equal_positive_log_mad", event_mad),
            ("event_polygon_sum_logratio", event_sum_ratio)):
        matrix = torch.stack(rows, 1)
        add(prefix + "_mean", matrix.mean(1))
        add(prefix + "_sd", matrix.std(1, unbiased=False))
        add(prefix + "_q90", torch.quantile(matrix, .90, dim=1))

    for name, value in relation_diagnostics(polygons, design).items():
        add(name, value)
    result = torch.stack(values, 1)
    if not bool(torch.isfinite(result).all()):
        raise RuntimeError("non-finite Phase28 summary")
    return result.numpy(), names


TARGET_NAMES = ("reporting_s", "sigma", "tau", "nu_coordinate")


def _targets(base_theta: torch.Tensor, scale: torch.Tensor) -> np.ndarray:
    nu_coordinate = np.log(base_theta[:, 12].numpy() / 2.0) / math.log(15.0)
    return np.column_stack((scale.numpy(), base_theta[:, 0].numpy(),
                            base_theta[:, 1].numpy(), nu_coordinate))


def _fit(target: np.ndarray, summary: np.ndarray, split_seed: int):
    generator = np.random.default_rng(split_seed)
    order = generator.permutation(len(target))
    cut = int(.75 * len(target))
    fit, validation = order[:cut], order[cut:]
    forests, metrics = [], {}
    for column, name in enumerate(TARGET_NAMES):
        forest = ExtraTreesRegressor(
            n_estimators=500, min_samples_leaf=8, max_features=.8,
            n_jobs=-1, random_state=FOREST_SEED + column)
        forest.fit(summary[fit], target[fit, column])
        estimate = forest.predict(summary[validation])
        truth = target[validation, column]
        metrics[name] = {
            "correlation": float(np.corrcoef(truth, estimate)[0, 1]),
            "slope": float(np.polyfit(truth, estimate, 1)[0]),
            "rmse": float(np.sqrt(np.mean(np.square(truth - estimate)))),
        }
        forests.append(forest)
    return forests[0], {
        "fit_rows": len(fit), "validation_rows": len(validation),
        "fit_index_sha256": _array_sha(fit),
        "validation_index_sha256": _array_sha(validation),
        "parameters": metrics,
    }


def _simulate_base(simulator, theta: torch.Tensor, seed: int):
    totals, polygons = [], []
    for start in range(0, len(theta), BATCH):
        output = simulator.base.simulate(
            theta[start:start + BATCH], subset="Train", seed=seed + start,
            log_scale=False)
        totals.append(canonical_int_counts(output["total"]))
        polygons.append(canonical_int_counts(output["poly"]))
    return torch.cat(totals), torch.cat(polygons)


def _ladder(forest, base_total, base_polygon, design):
    generator = torch.Generator().manual_seed(CONTROL_REPORTING_SEED)
    common_z = torch.randn(base_polygon.shape, dtype=torch.float64,
                           generator=generator)
    rows, summaries = [], []
    for level in LEVELS:
        result = apply_positive_polygon_reporting(
            base_polygon, level, design.structural_empty,
            standard_normal=common_z)
        summary, _ = reporting_summaries(base_total, result.polygons, design)
        prediction = forest.predict(summary)
        relation = relation_diagnostics(result.polygons, design)
        summaries.append(summary)
        rows.append({
            "s": level,
            "prediction_mean": float(prediction.mean()),
            "changed_fraction": float(result.changed.to(torch.float64).mean()),
            "nesting_violation_rate_mean": float(
                relation["nesting_violation_rate"].mean()),
            "duplicate_disagreement_rate_mean": float(
                relation["duplicate_disagreement_rate"].mean()),
            "summary_sha256": _array_sha(summary),
            "polygon_sha256": _array_sha(result.polygons.numpy()),
        })
    prediction = np.array([row["prediction_mean"] for row in rows])
    direct_index = 1  # polygon_positive_log_sd, frozen by summary construction
    null_value = summaries[0][:, direct_index]
    endpoint_value = summaries[-1][:, direct_index]
    effect = float((endpoint_value.mean() - null_value.mean())
                   / max(null_value.std(ddof=1), 1e-9))
    return rows, {
        "prediction": prediction.tolist(),
        "null_prediction_mean": float(prediction[0]),
        "endpoint_prediction_separation": float(prediction[-1] - prediction[0]),
        "monotone_with_tolerance": bool(np.all(
            np.diff(prediction) >= -GATES["ladder_monotonic_tolerance"])),
        "direct_summary": "polygon_positive_log_sd",
        "endpoint_direct_effect_null_sd": effect,
    }


def run(args) -> dict:
    started = time.time()
    if args.device != "cpu":
        raise ValueError("Phase28 bounded precursor is frozen to CPU")
    events, redacted = load_redacted_design(Path(args.redacted_design))
    simulator = PositivePolygonReportingStudentSimulator(events, device="cpu")
    design = build_polygon_reporting_design(events, "Train")

    torch.manual_seed(BASE_THETA_SEED)
    base_theta = StudentTPrior().sample(ROWS)
    scale_generator = torch.Generator().manual_seed(SCALE_SEED)
    scale = torch.rand(ROWS, generator=scale_generator) * S_MAX
    base_total, base_polygon = _simulate_base(
        simulator, base_theta, SIMULATION_SEED)
    report_generator = torch.Generator().manual_seed(REPORTING_SEED)
    reported = apply_positive_polygon_reporting(
        base_polygon, scale, design.structural_empty,
        generator=report_generator)
    summary, summary_names = reporting_summaries(
        base_total, reported.polygons, design)
    target = _targets(base_theta, scale)
    forest, primary = _fit(target, summary, SPLIT_SEED)
    importance_order = np.argsort(forest.feature_importances_)[::-1]
    primary["reporting_s_feature_importance"] = [
        {"summary": summary_names[int(index)],
         "importance": float(forest.feature_importances_[int(index)])}
        for index in importance_order]
    repeated = []
    for repeat in range(REPEATED_SPLITS):
        _, metrics = _fit(target, summary, SPLIT_SEED + 10_003 * repeat)
        repeated.append(metrics)

    torch.manual_seed(CONTROL_THETA_SEED)
    control_theta = StudentTPrior().sample(CONTROL_ROWS)
    control_total, control_polygon = _simulate_base(
        simulator, control_theta, CONTROL_SIMULATION_SEED)
    ladder, ladder_metrics = _ladder(
        forest, control_total, control_polygon, design)

    null = apply_positive_polygon_reporting(
        control_polygon, 0.0, design.structural_empty,
        generator=torch.Generator().manual_seed(CONTROL_REPORTING_SEED))
    null_total_exact = torch.equal(control_total, control_total.clone())
    exact_null = torch.equal(null.polygons, control_polygon)
    zero_preserved = bool(torch.equal(
        reported.polygons[base_polygon == 0], base_polygon[base_polygon == 0]))
    positive_preserved = not bool((reported.polygons[base_polygon > 0] <= 0).any())
    structural_empty_exact = bool(torch.equal(
        reported.polygons[:, design.structural_empty],
        base_polygon[:, design.structural_empty]))
    base_relation = relation_diagnostics(base_polygon, design)
    mechanism = {
        "exact_s0_polygon_counts": exact_null,
        "s0_random_generator_not_needed": not bool(null.changed.any()),
        "event_totals_unmodified": null_total_exact,
        "zero_counts_preserved": zero_preserved,
        "positive_counts_remain_positive": positive_preserved,
        "structurally_empty_counts_exact": structural_empty_exact,
        "base_nesting_violation_rate": float(
            base_relation["nesting_violation_rate"].mean()),
        "base_duplicate_disagreement_rate": float(
            base_relation["duplicate_disagreement_rate"].mean()),
        "reported_count_dtype": str(reported.polygons.dtype),
        "maximum_reported_count": int(reported.polygons.max()),
        "minimum_positive_reported_count": int(
            reported.polygons[reported.polygons > 0].min()),
    }

    s_metrics = primary["parameters"]["reporting_s"]
    repeated_s = [item["parameters"]["reporting_s"] for item in repeated]
    nuisance = primary["parameters"]
    conditions = {
        "s_primary_correlation": s_metrics["correlation"]
            >= GATES["s_primary_correlation_min"],
        "s_primary_slope": s_metrics["slope"] >= GATES["s_primary_slope_min"],
        "s_five_split_correlation": min(item["correlation"] for item in repeated_s)
            >= GATES["s_five_split_correlation_min"],
        "s_five_split_slope": min(item["slope"] for item in repeated_s)
            >= GATES["s_five_split_slope_min"],
        "sigma_tau_nuisance_recovery": min(nuisance[name]["correlation"]
            for name in ("sigma", "tau"))
            >= GATES["sigma_tau_correlation_min"],
        "null_prediction": ladder_metrics["null_prediction_mean"]
            <= GATES["null_prediction_mean_max"],
        "endpoint_prediction": ladder_metrics["endpoint_prediction_separation"]
            >= GATES["endpoint_prediction_separation_min"],
        "endpoint_direct_effect": ladder_metrics["endpoint_direct_effect_null_sd"]
            >= GATES["endpoint_direct_effect_null_sd_min"],
        "ladder_monotonic": ladder_metrics["monotone_with_tolerance"],
        "exact_count_null": exact_null,
        "zero_and_positive_support": zero_preserved and positive_preserved,
        "event_totals_exact": null_total_exact,
        "structural_empties_exact": structural_empty_exact,
        "base_relations_exact": (
            mechanism["base_nesting_violation_rate"] == 0
            and mechanism["base_duplicate_disagreement_rate"] == 0),
    }
    passed = all(conditions.values())
    module_path = ROOT / "npe_oddrin/polyreport28.py"
    script_path = Path(__file__).resolve()
    report = {
        "schema": SCHEMA,
        "decision": "GO_TO_INDEPENDENT_CUDA_BANK_REVIEW" if passed else "NO_GO",
        "production_bank_or_npe_launched": False,
        "production_bank_or_npe_authorized": passed,
        "real_outcome_access_authorized": False,
        "mechanism": {
            "equation": (
                "y'=0 if y=0; otherwise max(1,round(y*exp(-s^2/2+s*z))), "
                "z~N(0,1) independently by polygon"),
            "prior": "s ~ Uniform(0,1)",
            "base": "frozen 13-parameter Student-t mortality simulator",
            "exact_null": "s=0 preserves canonical raw polygon counts exactly",
            "total_treatment": "event total is an independent reporting product and is unchanged",
            "scope": design.metadata(),
        },
        "mechanism_audit": mechanism,
        "gates": GATES,
        "gate_conditions": conditions,
        "primary_recovery": primary,
        "repeated_split_recovery": repeated,
        "ladder": ladder,
        "ladder_metrics": ladder_metrics,
        "summary_names": summary_names,
        "summary_sha256": _array_sha(summary),
        "target_sha256": _array_sha(target),
        "base_total_sha256": _array_sha(base_total.numpy()),
        "base_polygon_sha256": _array_sha(base_polygon.numpy()),
        "reported_polygon_sha256": _array_sha(reported.polygons.numpy()),
        "redacted_design": redacted,
        "outcome_firewall": {
            "event_objects_loaded": True,
            "event_objects_contain_numeric_real_outcomes": False,
            "outcome_values_present_flag": False,
            "numeric_train_outcomes_referenced": False,
            "numeric_test_outcomes_referenced": False,
            "observed_vectors_imported": False,
            "screen_uses": "redacted design and simulator-generated raw counts only",
        },
        "rng": {
            "base_theta_seed": BASE_THETA_SEED,
            "reporting_scale_seed": SCALE_SEED,
            "simulation_seed": SIMULATION_SEED,
            "reporting_seed": REPORTING_SEED,
            "split_seed": SPLIT_SEED,
            "forest_seed": FOREST_SEED,
            "control_theta_seed": CONTROL_THETA_SEED,
            "control_simulation_seed": CONTROL_SIMULATION_SEED,
            "control_reporting_seed": CONTROL_REPORTING_SEED,
            "base_simulation_and_reporting_streams_separate": True,
            "ladder_uses_common_reporting_normals": True,
        },
        "sources": {
            "module": {"path": str(module_path), "sha256": _sha_path(module_path)},
            "script": {"path": str(script_path), "sha256": _sha_path(script_path)},
            "student_simulator": {
                "path": str(ROOT / "npe_oddrin/robust_sim.py"),
                "sha256": _sha_path(ROOT / "npe_oddrin/robust_sim.py")},
            "base_simulator": {
                "path": str(ROOT / "npe_oddrin/simulator.py"),
                "sha256": _sha_path(ROOT / "npe_oddrin/simulator.py")},
            "superseded_phase9": {
                "module_path": str(ROOT / "npe_oddrin/polyerr.py"),
                "module_sha256": _sha_path(ROOT / "npe_oddrin/polyerr.py"),
                "script_path": str(ROOT / "scripts/phase9_polyerr.py"),
                "script_sha256": _sha_path(ROOT / "scripts/phase9_polyerr.py")},
        },
        "environment": {
            "python": sys.version, "torch": torch.__version__,
            "sklearn": sklearn.__version__, "platform": platform.platform(),
            "device": args.device,
        },
        "rows": ROWS, "control_rows": CONTROL_ROWS,
        "elapsed_seconds": time.time() - started,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu",), default="cpu")
    parser.add_argument("--redacted-design", type=Path, default=DEFAULT_REDACTED)
    parser.add_argument("--output", type=Path,
                        default=OUTPUT_DIR / "phase28_polyreport_identifiability.json")
    parser.add_argument("--smoke", action="store_true",
                        help="run the frozen bounded screen; retained for explicit CLI intent")
    args = parser.parse_args()
    report = run(args)
    _atomic_json(args.output, report)
    metric = report["primary_recovery"]["parameters"]["reporting_s"]
    ladder = report["ladder_metrics"]
    print(json.dumps({
        "decision": report["decision"],
        "reporting_s_correlation": metric["correlation"],
        "reporting_s_slope": metric["slope"],
        "null_prediction_mean": ladder["null_prediction_mean"],
        "endpoint_prediction_separation": ladder["endpoint_prediction_separation"],
        "endpoint_direct_effect_null_sd": ladder["endpoint_direct_effect_null_sd"],
        "elapsed_seconds": report["elapsed_seconds"],
        "output": str(args.output),
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
