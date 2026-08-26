#!/usr/bin/env python3
"""CPU-only simulation screen for the Phase23 coherent composite.

The pilot reuses Student-t bank rows and never references a real train or test
outcome.  It asks whether the two exact-null occurrence strengths can be
recovered jointly after enforcing physical common-cell aggregation:

``pi_z``
    spike-and-slab design-linked rescue of eligible base-zero events;
``pi_c``
    strength of Phase17-style covariate reporting proposals on base-positive
    events only.

The base-zero/base-positive split is frozen from the Student simulator before
either channel.  It prevents the reporting component from manufacturing the
dead-event signal used to infer rescue.  A 25% exact spike at ``pi_z=0`` is a
model-selection prior, not a relaxed gate: the Phase18 requirement that the
posterior mean at the exact null be at most .15 is retained unchanged.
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
import sklearn
import torch
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

from npe_oddrin.composite23 import (
    LAMBDA_MAX, PI_C_MAX, PI_Z_MAX, PI_Z_SPIKE_PROBABILITY, SLOPE_MAX,
    SLOPE_MIN, CompositeDesign, augment_composite_log,
    build_composite_design, counts_from_log,
)
from npe_oddrin.config import CACHE_DIR, LOG_OFFSET, OUTPUT_DIR
from npe_oddrin.data import load_events_cached
from npe_oddrin.simbank import CHUNK, load as load_bank


SCHEMA = "phase23_common_cell_composite_identifiability_v1"
ROWS = 2_048
CONTROL_ROWS = 256
PARAMETER_SEED = 23_101
RESCUE_SEED = 23_201
REPORTING_SEED = 23_301
POISSON_SEED = 23_401
SPLIT_SEED = 23_501
FOREST_SEED = 23_601
CONTROL_RESCUE_SEED = 23_701
CONTROL_REPORTING_SEED = 23_801
CONTROL_POISSON_SEED = 23_901

THRESHOLDS = {
    "pi_z_slab_min_correlation": 0.65,
    "pi_z_slab_min_slope": 0.40,
    "pi_c_min_correlation": 0.50,
    "pi_c_min_slope": 0.25,
    "a_mmi_min_correlation": 0.25,
    "a_mmi_min_slope": 0.15,
    "exact_null_max_pi_z_mean": 0.15,
    "exact_null_min_pi_z_spike_probability": 0.50,
    "exact_null_max_pi_c_mean": 0.035,
    "rescue_half_min_separation": 0.20,
    "contamination_012_min_separation": 0.040,
    "rescue_to_pi_c_max_crosstalk": 0.030,
    "contamination_to_pi_z_max_crosstalk": 0.10,
}

CONTROL_LEVELS = (
    ("joint_null", 0.0, 0.0),
    ("rescue_020", 0.2, 0.0),
    ("rescue_050", 0.5, 0.0),
    ("report_005", 0.0, 0.05),
    ("report_012", 0.0, 0.12),
    ("joint_signal", 0.5, 0.12),
)

HISTORICAL_BOUNDARY_EVIDENCE = {
    "phase18_common_cell": {
        "null_prediction_mean": 0.19591064863116264,
        "required_maximum": 0.15,
        "decision": "NO_GO"},
    "explicit_summary_zero_hurdle_three_seed_null_means": [
        0.1996141739655286, 0.20220515551045537, 0.2050265041179955],
    "conclusion": (
        "Appending the dead-event scalar improved recovery slopes but did not "
        "materially reduce the continuous-prior boundary mean. Phase23 therefore "
        "tests an explicit null spike while retaining the .15 mean gate."),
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


def _redacted_events():
    loaded = load_events_cached()
    events = [replace(
        event, total_mort=float("nan"),
        poly_obs=torch.full_like(event.poly_obs, float("nan")))
        for event in loaded]
    del loaded
    if not all(math.isnan(event.total_mort)
               and bool(torch.isnan(event.poly_obs).all()) for event in events):
        raise RuntimeError("Phase23 outcome redaction failed")
    return events


def _private_parameters(n: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(PARAMETER_SEED)
    is_spike = torch.rand(n, generator=generator) < PI_Z_SPIKE_PROBABILITY
    pi_z = PI_Z_MAX * torch.rand(n, generator=generator)
    pi_z[is_spike] = 0.0
    pi_c = PI_C_MAX * torch.rand(n, generator=generator)
    slopes = SLOPE_MIN + (SLOPE_MAX - SLOPE_MIN) * torch.rand(
        n, 2, generator=generator)
    lam = LAMBDA_MAX * torch.rand(n, generator=generator)
    return torch.column_stack((pi_z, pi_c, slopes, lam))


def _screen_design(design: CompositeDesign) -> dict:
    bins = []
    for column in range(2):
        value = design.covariates[:, column]
        cuts = torch.quantile(value[design.nonempty_polygon], torch.tensor(
            [.25, .5, .75], dtype=torch.float64))
        bins.append(torch.bucketize(value, cuts))
    return {"bins": bins}


def composite_summaries(total: torch.Tensor, polygon: torch.Tensor,
                        design: CompositeDesign,
                        screen_design: dict | None = None):
    """Explicit dead-event scalar plus low-count covariate summaries."""

    if total.shape[1] != design.n_events or polygon.shape[1] != design.n_polygons:
        raise ValueError("Phase23 count axes do not match design")
    d = screen_design or _screen_design(design)
    total, polygon = total.to(torch.float64), polygon.to(torch.float64)
    kept = polygon[:, design.nonempty_polygon]
    values, names = [], []

    def add(name, value):
        names.append(name); values.append(value.to(torch.float64))

    eligible = design.eligible_rescue_event
    dead = (total[:, eligible] == 0).to(torch.float64)
    hits = dead.sum(1)
    p = (hits + .5) / (dead.shape[1] + 1.0)
    add("explicit_dead_event_share_logit", torch.log(p / (1 - p)))
    for label, value in (("event", total), ("polygon", kept)):
        add(label + "_zero", (value == 0).double().mean(1))
        add(label + "_one", (value == 1).double().mean(1))
        add(label + "_le5", (value <= 5).double().mean(1))
        log = torch.log(value + LOG_OFFSET)
        add(label + "_logmean", log.mean(1))
        add(label + "_logvar", log.var(1, unbiased=False))

    for covariate, label in enumerate(("mmi", "population")):
        for bin_index in range(4):
            use = (design.nonempty_polygon
                   & (d["bins"][covariate] == bin_index))
            value = polygon[:, use]
            add(f"{label}_bin{bin_index}_zero",
                (value == 0).double().mean(1))
            add(f"{label}_bin{bin_index}_one",
                (value == 1).double().mean(1))
            add(f"{label}_bin{bin_index}_le5",
                (value <= 5).double().mean(1))
            add(f"{label}_bin{bin_index}_logmean",
                torch.log(value + LOG_OFFSET).mean(1))

    event_zero, event_one, event_logvar = [], [], []
    for event in range(design.n_events):
        use = ((design.polygon_event_index == event)
               & design.nonempty_polygon)
        if int(use.sum()) < 2:
            continue
        value = polygon[:, use]
        event_zero.append((value == 0).double().mean(1))
        event_one.append((value == 1).double().mean(1))
        event_logvar.append(torch.log(value + LOG_OFFSET).var(
            1, unbiased=False))
    for label, rows in (("event_equal_poly_zero", event_zero),
                        ("event_equal_poly_one", event_one),
                        ("event_equal_poly_logvar", event_logvar)):
        matrix = torch.stack(rows, 1)
        add(label + "_mean", matrix.mean(1))
        add(label + "_sd", matrix.std(1, unbiased=False))
    result = torch.stack(values, 1)
    if not bool(torch.isfinite(result).all()):
        raise RuntimeError("non-finite Phase23 summaries")
    return result.numpy(), names


def _split(n: int, seed: int):
    generator = np.random.default_rng(seed)
    order = generator.permutation(n)
    cut = int(.75 * n)
    return order[:cut], order[cut:]


def _metrics(truth, estimate):
    return {"correlation": float(np.corrcoef(truth, estimate)[0, 1]),
            "slope": float(np.polyfit(truth, estimate, 1)[0])}


def _fit_models(parameters: np.ndarray, summaries: np.ndarray, seed: int):
    fit, validation = _split(len(parameters), seed)
    spike = parameters[:, 0] == 0
    classifier = ExtraTreesClassifier(
        n_estimators=500, min_samples_leaf=8, max_features=.8, n_jobs=-1,
        random_state=FOREST_SEED)
    classifier.fit(summaries[fit], spike[fit])
    slab_fit = fit[~spike[fit]]
    slab_validation = validation[~spike[validation]]
    pi_z = ExtraTreesRegressor(
        n_estimators=500, min_samples_leaf=8, max_features=.8, n_jobs=-1,
        random_state=FOREST_SEED + 1)
    pi_z.fit(summaries[slab_fit], parameters[slab_fit, 0])
    pi_c = ExtraTreesRegressor(
        n_estimators=500, min_samples_leaf=8, max_features=.8, n_jobs=-1,
        random_state=FOREST_SEED + 2)
    pi_c.fit(summaries[fit], parameters[fit, 1])
    a_mmi = ExtraTreesRegressor(
        n_estimators=500, min_samples_leaf=8, max_features=.8, n_jobs=-1,
        random_state=FOREST_SEED + 3)
    a_mmi.fit(summaries[fit], parameters[fit, 2])
    p_spike = classifier.predict_proba(summaries[validation])[:, 1]
    pz_slab = pi_z.predict(summaries[slab_validation])
    pc_estimate = pi_c.predict(summaries[validation])
    ammi_estimate = a_mmi.predict(summaries[validation])
    return (classifier, pi_z, pi_c, a_mmi), {
        "fit_rows": len(fit), "validation_rows": len(validation),
        "slab_fit_rows": len(slab_fit),
        "slab_validation_rows": len(slab_validation),
        "fit_index_sha256": _sha_array(fit),
        "validation_index_sha256": _sha_array(validation),
        "pi_z_slab": _metrics(parameters[slab_validation, 0], pz_slab),
        "pi_c": _metrics(parameters[validation, 1], pc_estimate),
        "a_max_mmi": _metrics(parameters[validation, 2], ammi_estimate),
        "spike_classifier": {
            "truth_spike_rate": float(spike[validation].mean()),
            "mean_predicted_spike_probability": float(p_spike.mean()),
            "mean_probability_if_spike": float(p_spike[spike[validation]].mean()),
            "mean_probability_if_slab": float(p_spike[~spike[validation]].mean()),
            "accuracy_at_half": float(((p_spike >= .5) == spike[validation]).mean()),
        },
    }


def _predict(models, summary):
    classifier, pi_z, pi_c, a_mmi = models
    spike_probability = classifier.predict_proba(summary)[:, 1]
    slab_mean = pi_z.predict(summary)
    return {
        "pi_z_mean": (1.0 - spike_probability) * slab_mean,
        "pi_z_spike_probability": spike_probability,
        "pi_c_mean": pi_c.predict(summary),
        "a_mmi_mean": a_mmi.predict(summary),
    }


def _bank_sources(bank_dir: Path, rows: int) -> dict:
    count = math.ceil(rows / CHUNK)
    paths = sorted(bank_dir.glob("chunk_*.pt"))[:count]
    if len(paths) != count:
        raise FileNotFoundError("insufficient Student-t bank chunks")
    return {path.name: _sha_path(path) for path in paths}


def _source_record():
    root = Path(__file__).resolve().parents[1]
    paths = [Path(__file__).resolve(), root / "npe_oddrin/composite23.py",
             root / "npe_oddrin/rescue18.py",
             root / "npe_oddrin/robust_sim.py", root / "npe_oddrin/data.py"]
    return {str(path.relative_to(root)): _sha_path(path) for path in paths}


def run_screen(args):
    started = time.time()
    if args.rows != ROWS or args.control_rows != CONTROL_ROWS:
        raise ValueError(f"Phase23 pilot is frozen at {ROWS}/{CONTROL_ROWS} rows")
    events = _redacted_events()
    design = build_composite_design(events, "Train")
    screen_design = _screen_design(design)
    needed = ROWS + CONTROL_ROWS
    bank_dir = Path(args.bank_dir)
    bank = load_bank(max_sims=needed, bank_dir=bank_dir)
    if bank["theta"].shape != (needed, 13):
        raise RuntimeError("Phase23 requires a 13-parameter Student-t bank")
    train_event = torch.tensor([event.flag == "Train" for event in events])
    train_polygon = train_event[torch.cat([
        torch.full((event.n_poly,), index, dtype=torch.long)
        for index, event in enumerate(events)])]
    base_total = bank["total"][:, train_event]
    base_polygon = bank["poly"][:, train_polygon]
    if base_total.shape[1] != design.n_events \
            or base_polygon.shape[1] != design.n_polygons:
        raise RuntimeError("Phase23 bank/design layout mismatch")

    parameters = _private_parameters(ROWS)
    polygon_log, total_log, result = augment_composite_log(
        base_polygon[:ROWS], base_total[:ROWS], pi_z=parameters[:, 0],
        pi_c=parameters[:, 1], slopes=parameters[:, 2:4],
        lam=parameters[:, 4], design=design, rescue_seed=RESCUE_SEED,
        reporting_seed=REPORTING_SEED, poisson_seed=POISSON_SEED)
    summaries, names = composite_summaries(
        result.total, result.polygons, design, screen_design)
    models, recovery = _fit_models(parameters.numpy(), summaries, SPLIT_SEED)

    repeated = []
    for repeat in range(5):
        _, check = _fit_models(
            parameters.numpy(), summaries, SPLIT_SEED + repeat * 10_003)
        repeated.append(check)

    control_parameters = torch.zeros(CONTROL_ROWS, 5)
    control_parameters[:, 2] = -1.0
    control_parameters[:, 4] = 5.0
    control_rows = []
    control_predictions = {}
    for label, pi_z, pi_c in CONTROL_LEVELS:
        value = control_parameters.clone()
        value[:, 0] = pi_z; value[:, 1] = pi_c
        poly_log, tot_log, transformed = augment_composite_log(
            base_polygon[ROWS:needed], base_total[ROWS:needed], pi_z=value[:, 0],
            pi_c=value[:, 1], slopes=value[:, 2:4], lam=value[:, 4],
            design=design, rescue_seed=CONTROL_RESCUE_SEED,
            reporting_seed=CONTROL_REPORTING_SEED,
            poisson_seed=CONTROL_POISSON_SEED)
        summary, _ = composite_summaries(
            transformed.total, transformed.polygons, design, screen_design)
        prediction = _predict(models, summary)
        means = {name: float(column.mean())
                 for name, column in prediction.items()}
        control_predictions[label] = means
        control_rows.append({
            "label": label, "truth_pi_z": pi_z, "truth_pi_c": pi_c,
            **means, "rescued_event_cells": int(transformed.rescued.sum()),
            "reporting_source_records": int(
                (transformed.reporting_source_increment > 0).sum()),
            "total_log_sha256": _sha_array(tot_log.numpy()),
            "polygon_log_sha256": _sha_array(poly_log.numpy()),
            "summary_sha256": _sha_array(summary),
        })

    null_poly, null_total, null_result = augment_composite_log(
        base_polygon[ROWS:needed], base_total[ROWS:needed], pi_z=0.0, pi_c=0.0,
        slopes=torch.zeros(CONTROL_ROWS, 2), lam=torch.zeros(CONTROL_ROWS),
        design=design, rescue_seed=999_001, reporting_seed=999_002,
        poisson_seed=999_003)
    exact_null = (torch.equal(null_poly, base_polygon[ROWS:needed])
                  and torch.equal(null_total, base_total[ROWS:needed])
                  and not bool((null_result.total_increment > 0).any()))

    primary_z, primary_c, primary_a = (
        recovery["pi_z_slab"], recovery["pi_c"], recovery["a_max_mmi"])
    null = control_predictions["joint_null"]
    rescue = control_predictions["rescue_050"]
    report = control_predictions["report_012"]
    repeat_z = [row["pi_z_slab"] for row in repeated]
    repeat_c = [row["pi_c"] for row in repeated]
    gates = {
        "exact_joint_student_null": exact_null,
        "pi_z_slab_primary_correlation": primary_z["correlation"] >= THRESHOLDS[
            "pi_z_slab_min_correlation"],
        "pi_z_slab_primary_slope": primary_z["slope"] >= THRESHOLDS[
            "pi_z_slab_min_slope"],
        "pi_z_slab_five_split_correlation": min(
            row["correlation"] for row in repeat_z) >= THRESHOLDS[
                "pi_z_slab_min_correlation"],
        "pi_z_slab_five_split_slope": min(
            row["slope"] for row in repeat_z) >= THRESHOLDS[
                "pi_z_slab_min_slope"],
        "pi_c_primary_correlation": primary_c["correlation"] >= THRESHOLDS[
            "pi_c_min_correlation"],
        "pi_c_primary_slope": primary_c["slope"] >= THRESHOLDS[
            "pi_c_min_slope"],
        "pi_c_five_split_correlation": min(
            row["correlation"] for row in repeat_c) >= THRESHOLDS[
                "pi_c_min_correlation"],
        "pi_c_five_split_slope": min(
            row["slope"] for row in repeat_c) >= THRESHOLDS[
                "pi_c_min_slope"],
        "a_mmi_recovery": (
            primary_a["correlation"] >= THRESHOLDS["a_mmi_min_correlation"]
            and primary_a["slope"] >= THRESHOLDS["a_mmi_min_slope"]),
        "joint_null_pi_z_mean": null["pi_z_mean"] <= THRESHOLDS[
            "exact_null_max_pi_z_mean"],
        "joint_null_pi_z_spike_probability": (
            null["pi_z_spike_probability"] >= THRESHOLDS[
                "exact_null_min_pi_z_spike_probability"]),
        "joint_null_pi_c_mean": null["pi_c_mean"] <= THRESHOLDS[
            "exact_null_max_pi_c_mean"],
        "rescue_half_separation": (
            rescue["pi_z_mean"] - null["pi_z_mean"] >= THRESHOLDS[
                "rescue_half_min_separation"]),
        "contamination_012_separation": (
            report["pi_c_mean"] - null["pi_c_mean"] >= THRESHOLDS[
                "contamination_012_min_separation"]),
        "rescue_does_not_mimic_contamination": abs(
            rescue["pi_c_mean"] - null["pi_c_mean"]) <= THRESHOLDS[
                "rescue_to_pi_c_max_crosstalk"],
        "contamination_does_not_mimic_rescue": abs(
            report["pi_z_mean"] - null["pi_z_mean"]) <= THRESHOLDS[
                "contamination_to_pi_z_max_crosstalk"],
    }
    passed = bool(all(gates.values()))
    output = {
        "schema": SCHEMA,
        "decision": "GO_TO_REVIEWED_NPE" if passed else "NO_GO",
        "production_bank_or_npe_authorized": passed,
        "real_train_outcome_access_authorized": False,
        "real_test_outcome_access_authorized": False,
        "mechanism": (
            "mutually exclusive base-zero common-cell rescue and base-positive "
            "covariate reporting proposals, both reaggregated from atomic cells"),
        "parameters": {
            "pi_z": {"support": [0, PI_Z_MAX], "spike_at_zero":
                     PI_Z_SPIKE_PROBABILITY,
                     "slab": "Uniform(0,.8)"},
            "pi_c": {"support": [0, PI_C_MAX], "prior": "Uniform(0,.15)"},
            "nuisance_reporting": {
                "a_max_mmi": [SLOPE_MIN, SLOPE_MAX],
                "a_log_population": [SLOPE_MIN, SLOPE_MAX],
                "lambda": [0, LAMBDA_MAX]}},
        "posthoc_bank_feasible": True,
        "historical_null_evidence": HISTORICAL_BOUNDARY_EVIDENCE,
        "rows": ROWS, "control_n_rows": CONTROL_ROWS,
        "thresholds": THRESHOLDS, "gates": gates,
        "primary_recovery": recovery,
        "repeated_split_recovery": repeated,
        "control_rows": control_rows,
        "design": design.metadata(),
        "mechanism_counts": {
            "rescued_event_cells": int(result.rescued.sum()),
            "reporting_source_records": int(
                (result.reporting_source_increment > 0).sum()),
            "total_increment": int(result.total_increment.sum()),
            "polygon_increment": int(result.polygon_increment.sum()),
            "overlap_explains_polygon_total_difference": True},
        "bank": {"directory": str(bank_dir), "rows_loaded": needed,
                 "chunk_sha256": _bank_sources(bank_dir, needed),
                 "theta_sha256": _sha_array(bank["theta"].numpy())},
        "seeds": {
            "parameters": PARAMETER_SEED, "rescue": RESCUE_SEED,
            "reporting": REPORTING_SEED, "poisson": POISSON_SEED,
            "split": SPLIT_SEED, "forest": FOREST_SEED,
            "control_rescue": CONTROL_RESCUE_SEED,
            "control_reporting": CONTROL_REPORTING_SEED,
            "control_poisson": CONTROL_POISSON_SEED},
        "outcome_provenance": {
            "legacy_outcome_objects_deserialized": True,
            "all_outcome_values_replaced_with_nan_before_design_use": True,
            "numeric_real_train_outcomes_referenced": False,
            "numeric_real_test_outcomes_referenced": False,
            "student_bank_test_columns_deserialized": True,
            "student_bank_test_columns_used": False},
        "source_sha256": _source_record(),
        "environment": {"python": sys.version, "platform": platform.platform(),
                        "torch": torch.__version__, "numpy": np.__version__,
                        "sklearn": sklearn.__version__, "device": "cpu"},
        "elapsed_seconds": time.time() - started,
        "interpretation": (
            "Simulation-only pilot. A NO_GO forbids composite training. A GO "
            "would authorize only a separately reviewed spike-classifier plus "
            "conditional NPE and honest train-only LOO proper scoring; it would "
            "not import the old polygon-reporting score gains or unlock test data."),
    }
    _write_json(Path(args.output), output)
    return output


def parser():
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--bank-dir", type=Path, default=CACHE_DIR / "simbank_t")
    value.add_argument("--rows", type=int, default=ROWS)
    value.add_argument("--control-rows", type=int, default=CONTROL_ROWS)
    value.add_argument("--output", type=Path,
                       default=OUTPUT_DIR / "phase23_composite_identifiability.json")
    return value


def main():
    args = parser().parse_args()
    report = run_screen(args)
    print(json.dumps({"decision": report["decision"],
                      "recovery": report["primary_recovery"],
                      "controls": report["control_rows"],
                      "gates": report["gates"],
                      "output": str(args.output)}, indent=2))
    raise SystemExit(0 if report["production_bank_or_npe_authorized"] else 2)


if __name__ == "__main__":
    main()
