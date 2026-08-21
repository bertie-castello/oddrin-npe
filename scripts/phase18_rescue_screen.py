#!/usr/bin/env python3
"""Phase 18 outcome-blind screen for design-linked one-death rescue.

This script reuses prior-predictive Student-t bank rows and touches only the
113 training-event simulator columns.  Real train/test outcome values are
redacted immediately after legacy event objects are deserialized and are never
scored.  The screen is an information/mechanism gate, not posterior inference.

Run on CPU::

    .venv/bin/python scripts/phase18_rescue_screen.py

A GO authorizes only a separately reviewed Beta(1,4) Phase18 simulator/NPE.
It never authorizes real test-outcome access.  Honest train-only predictive
gates are frozen in the output and require event-LOO forecasts before test
unlock.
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
from sklearn.ensemble import ExtraTreesRegressor

from npe_oddrin.cellreport import event_design_sha256
from npe_oddrin.config import CACHE_DIR, OUTPUT_DIR
from npe_oddrin.data import load_events_cached
from npe_oddrin.rescue18 import (
    P0_ALPHA, P0_BETA, P0_SCREEN_MAX, RescueDesign, apply_rescue_counts,
    augment_log_counts, build_rescue_design, counts_from_log,
)
from npe_oddrin.simbank import CHUNK, load as load_bank


SCHEMA = "phase18_design_linked_rescue_identifiability_v1"
BANK_ROWS = 2_048
CONTROL_ROWS = 256
SCREEN_LEVELS = (0.0, 0.1, 0.25, 0.5, 0.75)
P0_SEED = 18_101
OCCURRENCE_SEED = 18_201
ALLOCATION_SEED = 18_301
SPLIT_SEED = 18_401
FOREST_SEED = 18_501
CONTROL_OCCURRENCE_SEED = 18_601
CONTROL_ALLOCATION_SEED = 18_701
BOOTSTRAP_SEED = 180_815

THRESHOLDS = {
    "p0_primary_min_correlation": 0.70,
    "p0_primary_min_slope": 0.50,
    "p0_five_split_min_correlation": 0.65,
    "p0_five_split_min_slope": 0.40,
    "maximum_null_prediction_mean": 0.15,
    "minimum_half_minus_null": 0.25,
    "minimum_075_minus_null": 0.35,
    "ladder_monotonic_tolerance": 0.02,
}

# Frozen before any honest LOO label may be opened.  These gates explicitly
# incorporate the earlier hurdle's polygon-tail degradation and cell-report's
# non-identifiability.  A candidate that only repairs event zeros cannot pass
# by sacrificing polygon calibration or upper-tail proper scores.
TRAIN_ONLY_GATE = {
    "required_forecasts": (
        "113 honest event-LOO joint total/polygon forecasts from a reviewed "
        "mask-aware Phase18 NPE; each forecast persisted before its held-out "
        "train label is loaded"),
    "folds": "frozen design-only five-fold event split",
    "event_weighting": "each training event has equal weight",
    "polygon_block": "within-event mean over structurally nonempty polygons",
    "per_coordinate_score": "CRPS + twCRPS@100 + 0.25*Brier(Y=0)",
    "paired_bootstrap": {"replicates": 10_000, "seed": BOOTSTRAP_SEED},
    "required_checks": [
        "one-sided 90% upper CI(candidate-base compound total block) < 0",
        "one-sided 90% upper CI(candidate-base compound polygon block) < 0",
        "point total CRPS non-worse",
        "point event-equal nonempty-polygon CRPS non-worse",
        "point total zero-Brier strictly lower",
        "point event-equal nonempty-polygon zero-Brier strictly lower",
        "point total twCRPS@100 non-worse",
        "point event-equal nonempty-polygon twCRPS@100 non-worse",
    ],
    "identity_fallback": True,
    "test_outcome_unlock": (
        "forbidden unless every simulation/SBC/LOO train gate passes; one "
        "final evaluation only, with repeated-test caveat"),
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


def design_only_events():
    """Distinguish legacy object loading from numeric outcome use."""

    loaded = load_events_cached()
    events = [replace(
        event, total_mort=float("nan"),
        poly_obs=torch.full_like(event.poly_obs, float("nan")))
        for event in loaded]
    del loaded
    if not all(math.isnan(event.total_mort)
               and bool(torch.isnan(event.poly_obs).all()) for event in events):
        raise RuntimeError("Phase18 outcome redaction failed")
    return events


def _jeffreys_logit(indicator: torch.Tensor) -> torch.Tensor:
    if indicator.ndim != 2 or indicator.shape[1] == 0:
        raise ValueError("indicator summaries need a nonempty column axis")
    hits = indicator.to(torch.float64).sum(1)
    p = (hits + 0.5) / (indicator.shape[1] + 1.0)
    return torch.log(p / (1.0 - p))


def rescue_summaries(total: torch.Tensor, polygons: torch.Tensor,
                     design: RescueDesign) -> tuple[np.ndarray, list[str]]:
    """Explicit occurrence summaries plus low-capacity nuisance diagnostics."""

    total = total.to(torch.float64)
    polygons = polygons.to(torch.float64)
    if total.shape[1] != design.n_events or polygons.shape[1] != design.n_polygons:
        raise ValueError("summary axes do not match Phase18 design")
    kept = polygons[:, design.nonempty_polygon]
    values, names = [], []

    def add(name, value):
        names.append(name)
        values.append(value.to(torch.float64))

    add("event_zero_logit", _jeffreys_logit(total == 0))
    add("event_one_logit", _jeffreys_logit(total == 1))
    add("event_1_to_5_logit", _jeffreys_logit((total >= 1) & (total <= 5)))
    add("polygon_zero_logit", _jeffreys_logit(kept == 0))
    add("polygon_one_logit", _jeffreys_logit(kept == 1))
    add("polygon_1_to_5_logit", _jeffreys_logit((kept >= 1) & (kept <= 5)))

    for score_bin in range(4):
        use = design.score_bin == score_bin
        if not bool(use.any()):
            raise RuntimeError(f"empty Phase18 event-score bin {score_bin}")
        add(f"score_bin{score_bin}_event_zero_logit",
            _jeffreys_logit(total[:, use] == 0))
        add(f"score_bin{score_bin}_event_one_logit",
            _jeffreys_logit(total[:, use] == 1))

    event_zero, event_one, multi_dead = [], [], []
    for event in range(design.n_events):
        columns = ((design.polygon_event_index == event)
                   & design.nonempty_polygon)
        if not bool(columns.any()):
            continue
        event_poly = polygons[:, columns]
        event_zero.append((event_poly == 0).to(torch.float64).mean(1))
        event_one.append((event_poly == 1).to(torch.float64).mean(1))
        if int(columns.sum()) >= 2:
            multi_dead.append(event_poly.sum(1) == 0)
    event_zero = torch.stack(event_zero, 1)
    event_one = torch.stack(event_one, 1)
    add("event_equal_polygon_zero_mean", event_zero.mean(1))
    add("event_equal_polygon_zero_sd", event_zero.std(1, unbiased=False))
    add("event_equal_polygon_one_mean", event_one.mean(1))
    add("event_equal_polygon_one_sd", event_one.std(1, unbiased=False))
    add("multi_polygon_dead_logit", _jeffreys_logit(torch.stack(multi_dead, 1)))

    add("event_log_mean", torch.log(total + 10).mean(1))
    add("event_log_var", torch.log(total + 10).var(1, unbiased=False))
    add("polygon_log_mean", torch.log(kept + 10).mean(1))
    add("polygon_log_var", torch.log(kept + 10).var(1, unbiased=False))
    result = torch.stack(values, 1)
    if not bool(torch.isfinite(result).all()):
        raise RuntimeError("non-finite Phase18 summaries")
    return result.numpy(), names


def _fit(target: np.ndarray, summary: np.ndarray, split_seed: int):
    rng = np.random.default_rng(split_seed)
    order = rng.permutation(len(target))
    cut = int(0.75 * len(target))
    fit, validation = order[:cut], order[cut:]
    metrics = {}
    forests = []
    for column, name in enumerate(("p0", "sigma", "tau")):
        # Fit separately so the larger numerical variance of tau/sigma cannot
        # dominate tree splits for the occurrence parameter.
        forest = ExtraTreesRegressor(
            n_estimators=500, min_samples_leaf=8, max_features=0.8,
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
        "fit_rows": int(len(fit)), "validation_rows": int(len(validation)),
        "parameters": metrics,
        "fit_index_sha256": _sha_tensor(fit),
        "validation_index_sha256": _sha_tensor(validation),
    }


def _mechanism_audit(base_total, base_polygon, result, design) -> dict:
    delta_total = result.total - base_total
    delta_polygon = result.polygons - base_polygon
    positive = base_total > 0
    checks = {
        "positive_event_totals_bit_exact": bool(torch.equal(
            result.total[positive], base_total[positive])),
        "positive_event_polygon_rows_bit_exact": True,
        "base_zero_only": not bool((result.injected & (base_total != 0)).any()),
        "event_increment_equals_injection": bool(torch.equal(
            delta_total, result.injected.to(delta_total.dtype))),
        "event_increment_bounded_zero_one": bool(torch.all(
            (delta_total == 0) | (delta_total == 1))),
        "polygon_increment_is_sampled_cell_projection": bool(torch.equal(
            delta_polygon, result.polygon_increment)),
        "polygon_increment_bounded_zero_one": bool(torch.all(
            (delta_polygon == 0) | (delta_polygon == 1))),
        "base_zero_totals_have_zero_polygons": True,
    }
    for event in range(design.n_events):
        lo, hi = (int(design.polygon_offsets[event]),
                  int(design.polygon_offsets[event + 1]))
        zero_rows = base_total[:, event] == 0
        if bool(zero_rows.any()) and bool(
                (base_polygon[zero_rows, lo:hi] != 0).any()):
            checks["base_zero_totals_have_zero_polygons"] = False
        if not bool(positive[:, event].any()):
            continue
        rows = positive[:, event]
        if not torch.equal(result.polygons[rows, lo:hi],
                           base_polygon[rows, lo:hi]):
            checks["positive_event_polygon_rows_bit_exact"] = False
            break

    partition_ok = True
    nested_ok = True
    for event, membership in enumerate(design.polygon_membership):
        lo, hi = (int(design.polygon_offsets[event]),
                  int(design.polygon_offsets[event + 1]))
        cover = membership.to(torch.long).sum(0)
        if bool(torch.all(cover == 1)):
            partition_ok &= bool(torch.equal(
                delta_polygon[:, lo:hi].sum(1), delta_total[:, event]))
        sets = [set(torch.where(row > 0)[0].tolist()) for row in membership]
        for child, child_set in enumerate(sets):
            if not child_set:
                continue
            for parent, parent_set in enumerate(sets):
                if child != parent and child_set < parent_set:
                    nested_ok &= bool(torch.all(
                        delta_polygon[:, lo + child]
                        <= delta_polygon[:, lo + parent]))
    checks["true_partitions_conserve_increment"] = partition_ok
    checks["nested_polygon_increments_monotone"] = nested_ok
    return {"checks": checks, "passed": all(checks.values()),
            "injected_event_cells": int(result.injected.sum()),
            "changed_polygon_cells": int((delta_polygon > 0).sum())}


def _bank_sources(bank_dir: Path, rows: int) -> dict:
    count = math.ceil(rows / CHUNK)
    files = sorted(bank_dir.glob("chunk_*.pt"))[:count]
    if len(files) != count:
        raise FileNotFoundError(
            f"Phase18 needs {count} Student-t bank chunks in {bank_dir}")
    return {path.name: _sha_path(path) for path in files}


def source_record() -> dict:
    root = Path(__file__).resolve().parent.parent
    paths = [
        root / "npe_oddrin/rescue18.py", Path(__file__).resolve(),
        root / "npe_oddrin/simbank.py", root / "npe_oddrin/simulator.py",
        root / "npe_oddrin/robust_sim.py", root / "npe_oddrin/data.py",
    ]
    return {str(path.relative_to(root)): _sha_path(path) for path in paths}


def run_screen(args) -> dict:
    started = time.time()
    events = design_only_events()
    design = build_rescue_design(events, "Train")
    bank_dir = Path(args.bank_dir)
    needed = BANK_ROWS + CONTROL_ROWS
    bank = load_bank(max_sims=needed, bank_dir=bank_dir)
    if bank["theta"].shape != (needed, 13):
        raise ValueError("Phase18 requires the 13-parameter Student-t bank")
    event_mask = torch.tensor([event.flag == "Train" for event in events])
    polygon_mask = torch.cat([
        torch.full((event.n_poly,), event.flag == "Train", dtype=torch.bool)
        for event in events])
    base_total_log = bank["total"][:, event_mask]
    base_polygon_log = bank["poly"][:, polygon_mask]
    if (base_total_log.shape[1] != design.n_events
            or base_polygon_log.shape[1] != design.n_polygons):
        raise ValueError("Student-t bank layout does not match Phase18 design")

    p_generator = torch.Generator(device="cpu").manual_seed(P0_SEED)
    p0 = P0_SCREEN_MAX * torch.rand(
        BANK_ROWS, generator=p_generator, dtype=torch.float32)
    _, _, augmented = augment_log_counts(
        base_total_log[:BANK_ROWS], base_polygon_log[:BANK_ROWS], p0, design,
        occurrence_seed=OCCURRENCE_SEED, allocation_seed=ALLOCATION_SEED)
    summary, summary_names = rescue_summaries(
        augmented.total, augmented.polygons, design)
    target = torch.stack((
        p0, bank["theta"][:BANK_ROWS, 0], bank["theta"][:BANK_ROWS, 1]),
        dim=1).numpy()
    forest, primary = _fit(target, summary, SPLIT_SEED)
    repeated = []
    for repeat in range(5):
        _, metrics = _fit(target, summary, SPLIT_SEED + 10_003 * repeat)
        repeated.append(metrics)

    control_total_log = base_total_log[BANK_ROWS:needed]
    control_polygon_log = base_polygon_log[BANK_ROWS:needed]
    control_total = counts_from_log(control_total_log)
    control_polygon = counts_from_log(control_polygon_log)
    ladder_predictions, ladder_rows, ladder_results = [], [], []
    for level in SCREEN_LEVELS:
        total_log, polygon_log, result = augment_log_counts(
            control_total_log, control_polygon_log, level, design,
            occurrence_seed=CONTROL_OCCURRENCE_SEED,
            allocation_seed=CONTROL_ALLOCATION_SEED)
        control_summary, _ = rescue_summaries(
            result.total, result.polygons, design)
        prediction = forest.predict(control_summary)
        ladder_predictions.append(float(prediction.mean()))
        ladder_results.append(result)
        ladder_rows.append({
            "truth_p0": level, "prediction_mean": float(prediction.mean()),
            "prediction_q10": float(np.quantile(prediction, .1)),
            "prediction_q90": float(np.quantile(prediction, .9)),
            "injected_event_cells": int(result.injected.sum()),
            "total_log_sha256": _sha_tensor(total_log),
            "polygon_log_sha256": _sha_tensor(polygon_log),
            "summary_sha256": _sha_tensor(control_summary),
        })

    # Explicit null audit includes stored-float identity and no mutation of the
    # global RNG.  The strongest rung audits the common-cell mechanism.
    global_before = torch.random.get_rng_state().clone()
    null_total_log, null_polygon_log, _ = augment_log_counts(
        control_total_log, control_polygon_log, 0.0, design,
        occurrence_seed=999_001, allocation_seed=999_002)
    global_unchanged = torch.equal(global_before, torch.random.get_rng_state())
    null_exact = (torch.equal(null_total_log, control_total_log)
                  and torch.equal(null_polygon_log, control_polygon_log))
    mechanism = _mechanism_audit(
        control_total, control_polygon, ladder_results[-1], design)
    mechanism["checks"]["p0_zero_log_storage_bit_exact"] = null_exact
    mechanism["checks"]["private_rng_does_not_mutate_global"] = global_unchanged
    mechanism["passed"] = all(mechanism["checks"].values())

    p0_primary = primary["parameters"]["p0"]
    p0_repeats = [row["parameters"]["p0"] for row in repeated]
    monotone = bool(np.all(
        np.diff(ladder_predictions)
        >= -THRESHOLDS["ladder_monotonic_tolerance"]))
    gates = {
        "mechanism_preflight": mechanism["passed"],
        "primary_p0_correlation": (
            p0_primary["correlation"]
            >= THRESHOLDS["p0_primary_min_correlation"]),
        "primary_p0_slope": (
            p0_primary["slope"] >= THRESHOLDS["p0_primary_min_slope"]),
        "five_split_min_p0_correlation": (
            min(row["correlation"] for row in p0_repeats)
            >= THRESHOLDS["p0_five_split_min_correlation"]),
        "five_split_min_p0_slope": (
            min(row["slope"] for row in p0_repeats)
            >= THRESHOLDS["p0_five_split_min_slope"]),
        "null_prediction_mean": (
            ladder_predictions[0]
            <= THRESHOLDS["maximum_null_prediction_mean"]),
        "half_minus_null": (
            ladder_predictions[3] - ladder_predictions[0]
            >= THRESHOLDS["minimum_half_minus_null"]),
        "075_minus_null": (
            ladder_predictions[-1] - ladder_predictions[0]
            >= THRESHOLDS["minimum_075_minus_null"]),
        "fixed_ladder_monotone": monotone,
    }
    passed = all(gates.values())
    report = {
        "schema": SCHEMA,
        "decision": "GO_TO_REVIEWED_NPE" if passed else "NO_GO",
        "production_npe_authorized": passed,
        "real_test_outcome_access_authorized": False,
        "mechanism": (
            "base-zero event rescue with design-linked probability; exactly "
            "one atomic cell death reaggregated to every containing polygon"),
        "severity_model": "unchanged existing Student-t simulator",
        "prior_if_authorized": {
            "distribution": "Beta(1,4)", "alpha": P0_ALPHA,
            "beta": P0_BETA, "exact_null": 0.0},
        "screen_parameter_sampling": f"Uniform(0,{P0_SCREEN_MAX})",
        "rows": BANK_ROWS, "control_rows_per_level": CONTROL_ROWS,
        "thresholds": THRESHOLDS, "gates": gates,
        "primary_recovery": primary,
        "repeated_split_recovery": repeated,
        "control_ladder": ladder_rows,
        "control_ladder_prediction_mean": ladder_predictions,
        "mechanism_audit": mechanism,
        "summary_names": summary_names,
        "feature_importance": dict(zip(
            summary_names, forest.feature_importances_.tolist())),
        "design": design.metadata(),
        "train_only_predictive_gate_if_npe_passes": TRAIN_ONLY_GATE,
        "outcome_provenance": {
            "legacy_outcome_objects_deserialized": True,
            "outcome_values_replaced_before_direct_reference_or_use": True,
            "numeric_real_train_outcomes_referenced": False,
            "numeric_real_test_outcomes_referenced": False,
            "student_t_prior_predictive_test_columns_deserialized": True,
            "student_t_prior_predictive_test_columns_used": False,
        },
        "seeds": {
            "p0": P0_SEED, "occurrence": OCCURRENCE_SEED,
            "allocation": ALLOCATION_SEED, "split": SPLIT_SEED,
            "forest": FOREST_SEED,
            "control_occurrence": CONTROL_OCCURRENCE_SEED,
            "control_allocation": CONTROL_ALLOCATION_SEED,
        },
        "bank": {
            "directory": str(bank_dir), "rows_loaded": needed,
            "theta_sha256": _sha_tensor(bank["theta"]),
            "source_chunks_sha256": _bank_sources(bank_dir, needed),
        },
        "event_design_sha256_outcomes_excluded": event_design_sha256(events),
        "source_sha256": source_record(),
        "environment": {
            "python": sys.version, "platform": platform.platform(),
            "torch": torch.__version__, "numpy": np.__version__,
            "sklearn": sklearn.__version__, "device": "cpu"},
        "elapsed_seconds": time.time() - started,
        "interpretation": (
            "Simulation-only identifiability/mechanism screen. A GO does not "
            "show that rescue is present in real data and does not unlock test "
            "outcomes. The earlier zero-hurdle predictive trade-off requires "
            "the frozen honest train-LOO proper-score gates."),
    }
    _write_json(Path(args.output), report)
    return report


def parser():
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument(
        "--bank-dir", type=Path, default=CACHE_DIR / "simbank_t")
    value.add_argument(
        "--output", type=Path,
        default=OUTPUT_DIR / "phase18_rescue_identifiability.json")
    value.add_argument("--rows", type=int, default=BANK_ROWS,
                       help="frozen; included only to fail closed")
    value.add_argument("--control-rows", type=int, default=CONTROL_ROWS,
                       help="frozen; included only to fail closed")
    return value


def main():
    args = parser().parse_args()
    if args.rows != BANK_ROWS or args.control_rows != CONTROL_ROWS:
        raise ValueError(
            f"Phase18 screen is frozen at {BANK_ROWS}/{CONTROL_ROWS} rows")
    report = run_screen(args)
    p0 = report["primary_recovery"]["parameters"]["p0"]
    print(json.dumps({
        "decision": report["decision"], "p0_recovery": p0,
        "ladder_prediction_mean": report["control_ladder_prediction_mean"],
        "gates": report["gates"], "output": str(args.output)}, indent=2))
    raise SystemExit(0 if report["production_npe_authorized"] else 2)


if __name__ == "__main__":
    main()
