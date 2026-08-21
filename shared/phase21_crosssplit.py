"""Frozen repeated cross-split protocol for the Phase-17B performance lane.

This module deliberately contains no dataset loader and performs no file writes.
The production driver validates and persists forecasts before it imports numeric
held-out outcomes.  Planning uses design fields only.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch


PLAN_SCHEMA = "phase21-crosssplit-plan-v3"
FORECAST_SCHEMA = "phase21-crosssplit-forecast-v3"
SCORE_SCHEMA = "phase21-crosssplit-score-v3"
AGGREGATE_SCHEMA = "phase21-crosssplit-aggregate-v3"
PLANNER_SEEDS = (26_170_301, 26_170_302)
MODEL_SEEDS = (31, 32, 33)
N_REPEATS = 2
N_FOLDS = 3
N_EVENTS = 170
N_POLYGONS = 1_225
N_REPLICATES = 2
N_DRAWS_PER_REPLICATE = 2_048
N_DRAWS = N_REPLICATES * N_DRAWS_PER_REPLICATE
N_BLOCKS = 8
BLOCK_DRAWS = N_DRAWS // N_BLOCKS
BOOTSTRAP_REPLICATES = 20_000
FOLD_BOOTSTRAP_SEED = 26_214_001
AGGREGATE_BOOTSTRAP_SEED = 26_214_101
BANK_SPLIT_SEED = 26_170_101
BANK_ROWS = 61_440
BANK_TRAIN_ROWS = 49_152
LOG_OFFSET = 10.0
RECOVERY_OBSERVATIONS = 24
RECOVERY_DRAWS = 256
RECOVERY_CONTROLS = 12
CONTEXT_ROWS = 512
CONTEXT_NLL_MARGIN = 0.01

EXPECTED_STUDENT_BANK = {
    "manifest": "d71e0c7eceec7d1c029d36b482b363fffc733f673d965e12b0add1767dfe1885",
    "theta": "56ae41aa1abe3cfeb45513d27674b8386c0500872f2c0a0ad63cfa830a354d1b",
    "total": "eab3078a4981c80f4a6dce022ab3215982aa0286dd6c32b9f0af71e30a93294a",
    "poly": "1b394a613ca36a8dd604da11557dd64665a25143bdbdb1679cc003d89a74476a",
}
EXPECTED_COVARIATE_BANK = {
    "theta": "aab442211beb44fd3ee30cf042a8ee3b2a58d1513c2bf141bc394539e154d4b6",
    "total": "49c00a15586424b34c7ab42a0725f8ec60a2ed2997dd9a953423a63d61bcd0bf",
    "poly": "b94223a53eef384261bd12b08e2fdb91c48d2fc449cc5dff5c5eff71d7c6370d",
    "report_parameters": "22ee2d6c9d07118ee329c77b261807f32fb888090482e5ebe47b5a1dc61bba6e",
}
COVARIATE_BANK_PARAMETER_SEED = 17_200_001
COVARIATE_BANK_FLAG_SEED = 17_200_002
COVARIATE_BANK_POISSON_SEED = 18_200_035


def file_sha256(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def json_sha256(value) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(json.dumps(array.shape).encode("ascii"))
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def tensor_sha256(value: torch.Tensor) -> str:
    return array_sha256(value.detach().cpu().contiguous().numpy())


@torch.no_grad()
def context_dependence_diagnostics(model, theta: torch.Tensor,
                                   polygon: torch.Tensor,
                                   total: torch.Tensor,
                                   train_seed: int) -> dict:
    """Simulation-validation contexts must beat a fixed cyclic mismatch.

    The validation indices exactly reproduce ``train_npe``'s seeded split.
    The permutation has no fixed points and is independent of any observed
    earthquake outcome.  This is a gross context-collapse check, not a claim
    that the learned conditional density is calibrated.
    """

    if theta.ndim != 2 or polygon.ndim != 2 or total.ndim != 2 \
            or not (len(theta) == len(polygon) == len(total)):
        raise ValueError("context-dependence arrays have incompatible axes")
    torch.manual_seed(int(train_seed))
    n_validation = int(len(theta) * 0.1)
    if n_validation < 2:
        raise ValueError("context-dependence gate needs at least two validation rows")
    validation = torch.randperm(len(theta))[:n_validation]
    selected = validation[:min(CONTEXT_ROWS, n_validation)]
    mismatch = torch.roll(selected, 1)
    if torch.any(selected == mismatch):
        raise AssertionError("context mismatch contains a fixed point")
    correct = -model.log_prob(theta[selected], polygon[selected], total[selected])
    wrong = -model.log_prob(theta[selected], polygon[mismatch], total[mismatch])
    difference = wrong - correct
    finite = bool(torch.isfinite(correct).all() and torch.isfinite(wrong).all())
    margin = float(difference.mean()) if finite else float("nan")
    paired_se = (float(difference.std(unbiased=True) / math.sqrt(len(difference)))
                 if finite and len(difference) > 1 else float("nan"))
    return {
        "rows": int(len(selected)),
        "validation_index_sha256": tensor_sha256(selected),
        "mismatch_index_sha256": tensor_sha256(mismatch),
        "correct_context_nll": float(correct.mean()) if finite else None,
        "mismatched_context_nll": float(wrong.mean()) if finite else None,
        "paired_nll_margin": margin if finite else None,
        "paired_margin_standard_error": paired_se if finite else None,
        "required_margin": CONTEXT_NLL_MARGIN,
        "finite": finite,
        "passed": bool(finite and margin >= CONTEXT_NLL_MARGIN),
        "scope": "deterministic simulation-validation context-collapse gate",
    }


def sbc_diagnostics(theta: torch.Tensor, posterior: torch.Tensor,
                    parameter_names: Sequence[str] | None = None) -> dict:
    """Bounded simulation-based gross calibration check for all parameters.

    With only 24 observations this is deliberately not a uniform-rank test.
    It fails catastrophic undercoverage/non-finiteness while avoiding a noisy
    high-dimensional hypothesis-test battery as a new model-selection device.
    """

    theta = torch.as_tensor(theta).detach().cpu()
    posterior = torch.as_tensor(posterior).detach().cpu()
    if theta.ndim != 2 or posterior.ndim != 3 \
            or posterior.shape[0] != theta.shape[0] \
            or posterior.shape[2] != theta.shape[1] \
            or posterior.shape[1] < 2:
        raise ValueError("SBC theta/posterior axes are incompatible")
    n_observations, draws, dimension = posterior.shape
    names = ([f"theta_{index}" for index in range(dimension)]
             if parameter_names is None else list(parameter_names))
    if len(names) != dimension:
        raise ValueError("SBC parameter-name dimension mismatch")
    finite = bool(torch.isfinite(theta).all() and torch.isfinite(posterior).all())
    if not finite:
        return {
            "n_observations": int(n_observations), "draws_each": int(draws),
            "dimension": int(dimension), "finite": False, "passed": False,
        }
    lower = posterior.quantile(0.05, dim=1)
    upper = posterior.quantile(0.95, dim=1)
    coverage = ((theta >= lower) & (theta <= upper)).float().mean(0)
    ranks = (posterior < theta[:, None, :]).float().mean(1)
    coverage_mean = float(coverage.mean())
    coverage_minimum = float(coverage.min())
    rank_grand_mean = float(ranks.mean())
    coverage_pass = coverage_mean >= 0.75 and coverage_minimum >= 0.50
    rank_pass = 0.20 <= rank_grand_mean <= 0.80
    return {
        "n_observations": int(n_observations), "draws_each": int(draws),
        "dimension": int(dimension), "finite": True,
        "coverage90_mean": coverage_mean,
        "coverage90_minimum": coverage_minimum,
        "rank_grand_mean": rank_grand_mean,
        "rank_grand_sd": float(ranks.std(unbiased=False)),
        "coverage_requirement": "mean >= 0.75 and every parameter >= 0.50",
        "rank_requirement": "grand mean in [0.20, 0.80]",
        "coverage_passed": bool(coverage_pass),
        "rank_passed": bool(rank_pass),
        "by_parameter": [
            {"parameter": names[index],
             "coverage90": float(coverage[index]),
             "rank_mean": float(ranks[:, index].mean())}
            for index in range(dimension)],
        "passed": bool(coverage_pass and rank_pass),
        "scope": "fresh prior-predictive gross-collapse/SBC calibration gate",
    }


def predictive_streams(repeat: int, fold: int, model_seed: int) -> list[dict]:
    if repeat not in range(N_REPEATS) or fold not in range(N_FOLDS) \
            or model_seed not in MODEL_SEEDS:
        raise ValueError("forecast stream cell is outside the frozen grid")
    streams = []
    for replicate in range(N_REPLICATES):
        offset = (repeat * 1_000_000 + fold * 100_000 + model_seed * 101
                  + replicate * 10_003)
        streams.append({"replicate": replicate, "draws": N_DRAWS_PER_REPLICATE,
                        "posterior_seed": 21_800_001 + offset,
                        "predictive_seed": 21_900_001 + offset})
    return streams


def design_records(events: Sequence) -> list[dict]:
    """Read only outcome-blind event design fields.

    Tests use sentinels whose outcome attributes raise on access, so adding an
    outcome-derived stratum here fails immediately.
    """

    records = []
    for position, event in enumerate(events):
        population = torch.as_tensor(event.pop).detach().cpu()
        if population.ndim != 1 or not torch.isfinite(population).all() \
                or (population < 0).any():
            raise ValueError("invalid design population exposure")
        n_poly, n_haz = int(event.n_poly), int(event.n_haz)
        if n_poly < 1 or n_haz < 1:
            raise ValueError("invalid design polygon/hazard count")
        records.append({
            "global_event_index": position,
            "event_id": int(event.event_id),
            "event_name": str(event.name),
            "population_exposure": float(population.sum()),
            "log1p_population_exposure": float(torch.log1p(population.sum())),
            "polygon_count": n_poly,
            "hazard_count": n_haz,
        })
    if len(records) != N_EVENTS or len({row["event_id"] for row in records}) != N_EVENTS:
        raise ValueError("Phase21 requires 170 uniquely identified events")
    if sum(row["polygon_count"] for row in records) != N_POLYGONS:
        raise ValueError("Phase21 design does not contain 1,225 polygons")
    return records


def _rank_bins(values: np.ndarray, event_ids: np.ndarray, bins: int = 4) -> np.ndarray:
    order = np.lexsort((event_ids, values))
    rank = np.empty(len(values), dtype=np.int64)
    rank[order] = np.arange(len(values))
    return np.minimum((rank * bins) // len(values), bins - 1)


def balance_matrix(records: Sequence[Mapping]) -> tuple[np.ndarray, dict]:
    """Continuous design balance plus fixed outcome-blind marginal strata."""

    event_id = np.asarray([row["event_id"] for row in records], dtype=np.float64)
    exposure = np.asarray([row["log1p_population_exposure"] for row in records])
    polygon = np.log1p([row["polygon_count"] for row in records])
    hazard = np.asarray([row["hazard_count"] for row in records], dtype=np.float64)
    continuous = np.column_stack((exposure, polygon, hazard, event_id))
    continuous = (continuous - continuous.mean(0)) / np.maximum(
        continuous.std(0), 1e-8)

    categorical = []
    names = []
    for name, value in (("exposure_q4", exposure),
                        ("polygon_q4", polygon),
                        ("event_id_q4", event_id)):
        label = _rank_bins(np.asarray(value), event_id.astype(np.int64), 4)
        for level in range(4):
            categorical.append((label == level).astype(np.float64))
            names.append(f"{name}_{level}")
    hazard_label = np.minimum(hazard.astype(np.int64), 3)
    for level in sorted(np.unique(hazard_label)):
        categorical.append((hazard_label == level).astype(np.float64))
        names.append(f"hazard_{level if level < 3 else '3plus'}")
    matrix = np.column_stack((continuous, *categorical))
    matrix = (matrix - matrix.mean(0)) / np.maximum(matrix.std(0), 1e-8)
    return matrix, {
        "continuous": ["log1p_population_exposure", "log1p_polygon_count",
                       "hazard_count", "event_id"],
        "marginal_strata": names,
        "matrix_sha256": array_sha256(matrix),
        "method": ("exact-capacity seeded assignment followed by deterministic "
                   "pair-swap minimisation of standardized design imbalance"),
    }


def _objective(assignment: np.ndarray, matrix: np.ndarray,
               capacities: np.ndarray) -> float:
    target = capacities[:, None] / len(assignment) * matrix.sum(0)[None]
    sums = np.stack([matrix[assignment == fold].sum(0)
                     for fold in range(N_FOLDS)])
    return float(np.sum((sums - target) ** 2 / capacities[:, None]))


def plan_assignment(records: Sequence[Mapping], seed: int) -> tuple[np.ndarray, dict]:
    if seed not in PLANNER_SEEDS:
        raise ValueError("planner seed is not frozen")
    matrix, specification = balance_matrix(records)
    capacities = np.asarray([57, 57, 56], dtype=np.int64)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(records))
    assignment = np.empty(len(records), dtype=np.int64)
    assignment[order] = np.repeat(np.arange(N_FOLDS), capacities)
    initial = _objective(assignment, matrix, capacities)

    # Best improving cross-fold swap.  A seeded priority breaks numerical ties
    # without changing the objective or exact fold sizes.
    priority = rng.permutation(len(records))
    tie_rank = np.empty(len(records), dtype=np.int64)
    tie_rank[priority] = np.arange(len(records))
    for _ in range(2_000):
        sums = np.stack([matrix[assignment == fold].sum(0)
                         for fold in range(N_FOLDS)])
        target = capacities[:, None] / len(records) * matrix.sum(0)[None]
        residual = sums - target
        best = None
        for a in range(N_FOLDS):
            first = np.flatnonzero(assignment == a)
            for b in range(a + 1, N_FOLDS):
                second = np.flatnonzero(assignment == b)
                shift = matrix[second][None, :, :] - matrix[first][:, None, :]
                norm = np.sum(shift * shift, axis=2)
                delta = ((2 * np.einsum("ijk,k->ij", shift, residual[a]) + norm)
                         / capacities[a]
                         + (-2 * np.einsum("ijk,k->ij", shift, residual[b]) + norm)
                         / capacities[b])
                # The perturbation is far below the stopping tolerance and
                # supplies only a stable seeded tie ordering.
                tie = (tie_rank[first][:, None] + tie_rank[second][None, :])
                chosen = int(np.argmin(delta + tie * 1e-15))
                i, j = np.unravel_index(chosen, delta.shape)
                key = (float(delta[i, j]), int(tie[i, j]),
                       int(first[i]), int(second[j]))
                if best is None or key < best[0]:
                    best = (key, int(first[i]), int(second[j]))
        if best is None or best[0][0] >= -1e-12:
            break
        first, second = best[1], best[2]
        assignment[first], assignment[second] = assignment[second], assignment[first]

    final = _objective(assignment, matrix, capacities)
    if sorted(np.bincount(assignment, minlength=N_FOLDS).tolist()) != [56, 57, 57]:
        raise AssertionError("planner lost exact fold capacities")
    if final > initial + 1e-10:
        raise AssertionError("design balancing made the assignment worse")
    summaries = []
    for fold in range(N_FOLDS):
        chosen = assignment == fold
        summaries.append({
            "fold": fold,
            "n_events": int(chosen.sum()),
            "event_ids": [int(records[i]["event_id"])
                          for i in np.flatnonzero(chosen)],
            "global_event_indices": np.flatnonzero(chosen).tolist(),
            "population_exposure_range": [
                float(min(records[i]["population_exposure"]
                          for i in np.flatnonzero(chosen))),
                float(max(records[i]["population_exposure"]
                          for i in np.flatnonzero(chosen)))],
            "polygon_count_range": [
                int(min(records[i]["polygon_count"]
                        for i in np.flatnonzero(chosen))),
                int(max(records[i]["polygon_count"]
                        for i in np.flatnonzero(chosen)))],
            "hazard_count_range": [
                int(min(records[i]["hazard_count"]
                        for i in np.flatnonzero(chosen))),
                int(max(records[i]["hazard_count"]
                        for i in np.flatnonzero(chosen)))],
        })
    return assignment, {
        **specification, "seed": seed, "initial_objective": initial,
        "final_objective": final,
        "assignment_sha256": array_sha256(assignment), "folds": summaries,
    }


def make_plan(records: Sequence[Mapping], *, bank_manifest_sha256: str,
              source_sha256: Mapping[str, str]) -> dict:
    records = [dict(row) for row in records]
    repeats = []
    assignments = []
    for repeat, seed in enumerate(PLANNER_SEEDS):
        assignment, diagnostics = plan_assignment(records, seed)
        assignments.append(assignment)
        repeats.append({"repeat": repeat, "planner_seed": seed,
                        "assignment": assignment.tolist(),
                        "diagnostics": diagnostics})
    pair_first = assignments[0][:, None] == assignments[0][None, :]
    pair_second = assignments[1][:, None] == assignments[1][None, :]
    if np.array_equal(pair_first, pair_second):
        raise RuntimeError("the repeated planners produced the same partition")
    return {
        "schema": PLAN_SCHEMA,
        "protocol": {
            "planner_seeds": list(PLANNER_SEEDS),
            "model_seeds": list(MODEL_SEEDS),
            "n_repeats": N_REPEATS, "n_folds": N_FOLDS,
            "predictive_replicates": N_REPLICATES,
            "draws_per_replicate": N_DRAWS_PER_REPLICATE,
            "fit_only_conditioning": True,
            "forecast_before_fold_label_unlock": True,
            "candidate": "Student-t plus frozen covariate reporting channel",
            "reference": "Student-t",
            "lane": ("generic proper-score/dependence performance; not a "
                     "reporting-zero or identified-misspecification claim"),
            "zero_metrics_are_report_only": True,
            "variogram_is_report_only": True,
            "pre_outcome_simulation_gates": {
                "context_validation_rows": CONTEXT_ROWS,
                "context_nll_margin": CONTEXT_NLL_MARGIN,
                "fresh_recovery_observations": RECOVERY_OBSERVATIONS,
                "posterior_draws_per_recovery_observation": RECOVERY_DRAWS,
                "covariate_fixed_control_pairs": RECOVERY_CONTROLS,
                "all_parameter_coverage90_mean_minimum": 0.75,
                "all_parameter_coverage90_each_minimum": 0.50,
                "grand_rank_mean_interval": [0.20, 0.80],
            },
        },
        "design": {
            "records": records,
            "records_sha256": json_sha256(records),
            "outcome_fields_used": False,
            "strata": ["population exposure", "polygon count", "hazard count",
                       "event ID"],
        },
        "repeats": repeats,
        "bank": {
            "rows": BANK_ROWS,
            "student_manifest_sha256": bank_manifest_sha256,
            "expected_student_tensor_sha256": EXPECTED_STUDENT_BANK,
            "expected_covariate_tensor_sha256": EXPECTED_COVARIATE_BANK,
            "covariate_rng": {
                "parameter_seed": COVARIATE_BANK_PARAMETER_SEED,
                "flag_seed": COVARIATE_BANK_FLAG_SEED,
                "poisson_seed": COVARIATE_BANK_POISSON_SEED,
            },
        },
        "decision_rule": {
            "pooled_C_upper95_below_zero": True,
            "pooled_S_upper95_below_zero": True,
            "each_repeat_at_least_two_of_three_folds_C_and_S_negative": True,
            "no_fold_C_or_S_degradation_over_fraction": 0.02,
            "at_least_two_of_three_model_seeds_C_and_S_negative": True,
            "tail_upper90_noninferiority_fraction": 0.05,
            "aggregate_MCSE_fraction_of_event_SE": 0.10,
            "zero_Brier_zero_fraction_and_variogram": (
                "reported, never selection gates"),
        },
        "source_sha256": dict(source_sha256),
    }


def validate_plan(plan: Mapping) -> None:
    if plan.get("schema") != PLAN_SCHEMA:
        raise ValueError("wrong Phase21 plan schema")
    protocol = plan.get("protocol", {})
    if protocol.get("planner_seeds") != list(PLANNER_SEEDS) \
            or protocol.get("model_seeds") != list(MODEL_SEEDS) \
            or protocol.get("n_repeats") != N_REPEATS \
            or protocol.get("n_folds") != N_FOLDS \
            or protocol.get("predictive_replicates") != N_REPLICATES \
            or protocol.get("draws_per_replicate") != N_DRAWS_PER_REPLICATE \
            or protocol.get("zero_metrics_are_report_only") is not True \
            or protocol.get("variogram_is_report_only") is not True \
            or protocol.get("pre_outcome_simulation_gates") != {
                "context_validation_rows": CONTEXT_ROWS,
                "context_nll_margin": CONTEXT_NLL_MARGIN,
                "fresh_recovery_observations": RECOVERY_OBSERVATIONS,
                "posterior_draws_per_recovery_observation": RECOVERY_DRAWS,
                "covariate_fixed_control_pairs": RECOVERY_CONTROLS,
                "all_parameter_coverage90_mean_minimum": 0.75,
                "all_parameter_coverage90_each_minimum": 0.50,
                "grand_rank_mean_interval": [0.20, 0.80],
            }:
        raise ValueError("Phase21 frozen protocol fields changed")
    records = plan.get("design", {}).get("records", [])
    if len(records) != N_EVENTS or json_sha256(records) != plan["design"].get(
            "records_sha256") or plan["design"].get("outcome_fields_used") is not False:
        raise ValueError("Phase21 design record provenance mismatch")
    repeats = plan.get("repeats", [])
    if len(repeats) != N_REPEATS:
        raise ValueError("Phase21 repeat count mismatch")
    for repeat, seed in enumerate(PLANNER_SEEDS):
        assignment, diagnostics = plan_assignment(records, seed)
        row = repeats[repeat]
        if row.get("repeat") != repeat or row.get("planner_seed") != seed \
                or row.get("assignment") != assignment.tolist() \
                or row.get("diagnostics", {}).get("assignment_sha256") != \
                diagnostics["assignment_sha256"]:
            raise ValueError("Phase21 fold assignment is not reproducible")
    bank = plan.get("bank", {})
    if bank.get("rows") != BANK_ROWS \
            or bank.get("student_manifest_sha256") != EXPECTED_STUDENT_BANK["manifest"] \
            or bank.get("expected_student_tensor_sha256") != EXPECTED_STUDENT_BANK \
            or bank.get("expected_covariate_tensor_sha256") != EXPECTED_COVARIATE_BANK:
        raise ValueError("Phase21 frozen bank binding changed")


def fold_assignment(plan: Mapping, repeat: int) -> np.ndarray:
    validate_plan(plan)
    if repeat not in range(N_REPEATS):
        raise ValueError("repeat is outside the frozen plan")
    return np.asarray(plan["repeats"][repeat]["assignment"], dtype=np.int64)


def fold_indices(plan: Mapping, repeat: int, fold: int) -> tuple[np.ndarray, np.ndarray]:
    if fold not in range(N_FOLDS):
        raise ValueError("fold is outside the frozen plan")
    assignment = fold_assignment(plan, repeat)
    heldout = np.flatnonzero(assignment == fold)
    fit = np.flatnonzero(assignment != fold)
    if len(heldout) not in (56, 57) or len(fit) not in (113, 114):
        raise AssertionError("unexpected Phase21 fold size")
    return fit, heldout


def apply_fold_flags(events: Sequence, plan: Mapping,
                     repeat: int, fold: int) -> None:
    _, heldout = fold_indices(plan, repeat, fold)
    heldout_set = set(heldout.tolist())
    for index, event in enumerate(events):
        event.flag = "Test" if index in heldout_set else "Train"


def validate_design_against_plan(events: Sequence, plan: Mapping) -> None:
    records = design_records(events)
    if json_sha256(records) != plan["design"]["records_sha256"]:
        raise ValueError("current event design differs from the frozen plan")


def extract_fit_logs(events: Sequence, plan: Mapping,
                     repeat: int, fold: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Read numeric outcomes only for fit indices."""

    fit, _ = fold_indices(plan, repeat, fold)
    total, polygon = [], []
    for index in fit:
        event = events[int(index)]
        total.append(float(event.total_mort))
        polygon.append(torch.as_tensor(event.poly_obs).detach().cpu())
    total = torch.as_tensor(total, dtype=torch.float32)
    polygon = torch.cat(polygon).to(torch.float32)
    if not torch.isfinite(total).all() or not torch.isfinite(polygon).all() \
            or (total < 0).any() or (polygon < 0).any():
        raise ValueError("fit outcomes are invalid")
    return torch.log(total + LOG_OFFSET), torch.log(polygon + LOG_OFFSET)


@dataclass(frozen=True)
class FoldAxes:
    event_global: np.ndarray
    polygon_global: np.ndarray
    polygon_event_position: np.ndarray
    empty_polygon: np.ndarray
    nonempty_count: np.ndarray


def fold_axes(events: Sequence, plan: Mapping, repeat: int, fold: int) -> FoldAxes:
    """Construct held-out axes using design/mapping fields only."""

    _, heldout = fold_indices(plan, repeat, fold)
    lookup = np.full(N_EVENTS, -1, dtype=np.int64)
    lookup[heldout] = np.arange(len(heldout))
    polygon_event = np.concatenate([
        np.full(int(event.n_poly), index, dtype=np.int64)
        for index, event in enumerate(events)])
    polygon_global = np.flatnonzero(np.isin(polygon_event, heldout))
    position = lookup[polygon_event[polygon_global]]
    empty_all = np.concatenate([
        torch.as_tensor(event.poly_empty).detach().cpu().numpy().astype(bool)
        for event in events])
    empty = empty_all[polygon_global]
    nonempty = np.bincount(position[~empty], minlength=len(heldout))
    if np.any(nonempty < 1):
        raise ValueError("held-out event has no nonempty polygon")
    return FoldAxes(event_global=heldout, polygon_global=polygon_global,
                    polygon_event_position=position, empty_polygon=empty,
                    nonempty_count=nonempty)


@dataclass(frozen=True)
class FoldObservations:
    axes: FoldAxes
    total_count: np.ndarray
    polygon_count: np.ndarray


def extract_heldout_observations(events: Sequence, plan: Mapping,
                                 repeat: int, fold: int) -> FoldObservations:
    """Unlock numeric held-out labels; callers must validate forecasts first."""

    axes = fold_axes(events, plan, repeat, fold)
    total, polygon = [], []
    for index in axes.event_global:
        event = events[int(index)]
        total.append(float(event.total_mort))
        polygon.append(torch.as_tensor(event.poly_obs).detach().cpu().numpy())
    total = np.asarray(total, dtype=np.float64)
    polygon = np.concatenate(polygon).astype(np.float64)
    total_round, polygon_round = np.rint(total), np.rint(polygon)
    if not np.isfinite(total).all() or not np.isfinite(polygon).all() \
            or np.any(total < 0) or np.any(polygon < 0) \
            or not np.array_equal(total, total_round) \
            or not np.array_equal(polygon, polygon_round):
        raise ValueError("held-out labels are not exact nonnegative counts")
    return FoldObservations(axes=axes, total_count=total_round.astype(np.int64),
                            polygon_count=polygon_round.astype(np.int64))


def _integer_matrix(value, name: str) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    if array.ndim != 2 or not np.issubdtype(array.dtype, np.integer) \
            or np.any(array < 0):
        raise ValueError(f"{name} must be a nonnegative integer matrix")
    return array.astype(np.int64, copy=False)


@dataclass(frozen=True)
class ForecastArtifact:
    role: str
    label: str
    metadata_path: Path
    metadata_sha256: str
    count_path: Path
    count_sha256: str
    total_count: np.ndarray
    polygon_count: np.ndarray
    replicate: np.ndarray
    metadata: dict


def _resolve_artifact(path: str, metadata_path: Path) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_file():
        return candidate.resolve()
    relative = (metadata_path.parent / candidate).resolve()
    if relative.is_file():
        return relative
    raise FileNotFoundError(path)


def load_forecast(metadata_path: Path | str, *, plan: Mapping,
                  plan_sha256: str, role: str, repeat: int, fold: int,
                  model_seed: int) -> ForecastArtifact:
    path = Path(metadata_path).expanduser().resolve()
    metadata = json.loads(path.read_text())
    if metadata.get("schema") != FORECAST_SCHEMA or metadata.get("role") != role:
        raise ValueError("wrong Phase21 forecast role/schema")
    if metadata.get("plan", {}).get("sha256") != plan_sha256 \
            or metadata.get("repeat") != repeat or metadata.get("fold") != fold \
            or metadata.get("model_seed") != model_seed:
        raise ValueError("forecast does not belong to the requested plan cell")
    if metadata.get("heldout_numeric_outcomes_accessed_or_scored") is not False \
            or metadata.get("fit_numeric_outcomes_used_for_conditioning_only") is not True \
            or metadata.get("forecast_persisted_before_fold_label_unlock") is not True \
            or metadata.get("joint_predictive_rows_paired") is not True:
        raise ValueError("forecast firewall provenance is absent")
    gate_record = metadata.get("pre_outcome_gate", {})
    gate_path = _resolve_artifact(str(gate_record.get("path", "")), path)
    if file_sha256(gate_path) != gate_record.get("sha256") \
            or gate_record.get("all_roles_passed") is not True:
        raise ValueError("pre-outcome simulation gate artifact is absent or changed")
    gate = json.loads(gate_path.read_text())
    if gate.get("schema") != "phase21-pre-outcome-gate-v3" \
            or gate.get("plan_sha256") != plan_sha256 \
            or gate.get("repeat") != repeat or gate.get("fold") != fold \
            or gate.get("model_seed") != model_seed \
            or gate.get("all_roles_passed") is not True \
            or gate.get("outcome_bearing_cache_deserialized") is not False \
            or gate.get("numeric_fit_or_heldout_outcomes_accessed") is not False \
            or gate.get("roles", {}).get(role, {}).get(
                "all_simulation_only_gates_passed") is not True:
        raise ValueError("pre-outcome simulation gate provenance is invalid")
    fit, heldout = fold_indices(plan, repeat, fold)
    if metadata.get("fit_global_event_indices") != fit.tolist() \
            or metadata.get("heldout_global_event_indices") != heldout.tolist() \
            or metadata.get("assignment_sha256") != plan["repeats"][repeat][
                "diagnostics"]["assignment_sha256"]:
        raise ValueError("forecast fold membership mismatch")
    record = metadata.get("artifacts", {}).get("predictive_counts", {})
    count_path = _resolve_artifact(str(record.get("path", "")), path)
    count_hash = file_sha256(count_path)
    if count_hash != record.get("sha256"):
        raise ValueError("forecast count hash mismatch")
    raw = torch.load(count_path, map_location="cpu", weights_only=True)
    if not isinstance(raw, dict) or not {"total_count", "poly_count", "replicate"} \
            <= set(raw):
        raise ValueError("forecast count schema mismatch")
    total = _integer_matrix(raw["total_count"], "total_count")
    polygon = _integer_matrix(raw["poly_count"], "poly_count")
    replicate = np.asarray(raw["replicate"], dtype=np.int64).reshape(-1)
    expected_rep = np.repeat(np.arange(N_REPLICATES), N_DRAWS_PER_REPLICATE)
    if total.shape != (N_DRAWS, N_EVENTS) \
            or polygon.shape != (N_DRAWS, N_POLYGONS) \
            or not np.array_equal(replicate, expected_rep) \
            or record.get("total_shape") != list(total.shape) \
            or record.get("poly_shape") != list(polygon.shape) \
            or record.get("dtype") not in ("torch.int64", "int64"):
        raise ValueError("forecast count axes/replicates mismatch")
    reps = metadata.get("predictive_replicates", [])
    if reps != predictive_streams(repeat, fold, model_seed):
        raise ValueError("forecast seed metadata mismatch")
    bank = metadata.get("bank", {})
    if bank.get("student", {}).get("manifest_sha256") != \
            EXPECTED_STUDENT_BANK["manifest"]:
        raise ValueError("forecast is not bound to the frozen Student bank")
    expected_role_bank = (EXPECTED_STUDENT_BANK if role == "reference"
                          else EXPECTED_COVARIATE_BANK)
    if bank.get("role_tensor_sha256") != expected_role_bank:
        raise ValueError("forecast role bank hash mismatch")

    checkpoint = metadata.get("checkpoint", {})
    checkpoint_path = _resolve_artifact(str(checkpoint.get("path", "")), path)
    if file_sha256(checkpoint_path) != checkpoint.get("sha256"):
        raise ValueError("forecast checkpoint hash mismatch")
    posterior_record = metadata.get("artifacts", {}).get("posterior", {})
    posterior_path = _resolve_artifact(str(posterior_record.get("path", "")), path)
    if file_sha256(posterior_path) != posterior_record.get("sha256"):
        raise ValueError("forecast posterior hash mismatch")
    posterior_raw = torch.load(posterior_path, map_location="cpu", weights_only=True)
    if not isinstance(posterior_raw, dict) or not {"posterior", "replicate"} \
            <= set(posterior_raw):
        raise ValueError("forecast posterior schema mismatch")
    posterior = torch.as_tensor(posterior_raw["posterior"])
    expected_dim = 13 if role == "reference" else 17
    if posterior.shape != (N_DRAWS, expected_dim) \
            or posterior_record.get("shape") != list(posterior.shape) \
            or not torch.isfinite(posterior).all() \
            or not np.array_equal(np.asarray(posterior_raw["replicate"]),
                                  expected_rep):
        raise ValueError("forecast posterior axes/values mismatch")
    return ForecastArtifact(
        role=role, label=str(metadata.get("name")), metadata_path=path,
        metadata_sha256=file_sha256(path), count_path=count_path,
        count_sha256=count_hash, total_count=total, polygon_count=polygon,
        replicate=replicate, metadata=metadata)


def validate_forecast_pair(candidate: ForecastArtifact,
                           reference: ForecastArtifact) -> None:
    keys = ("repeat", "fold", "model_seed", "assignment_sha256",
            "fit_global_event_indices", "heldout_global_event_indices")
    if any(candidate.metadata.get(key) != reference.metadata.get(key) for key in keys):
        raise ValueError("candidate/reference fold provenance differs")
    if candidate.metadata.get("predictive_replicates") != \
            reference.metadata.get("predictive_replicates"):
        raise ValueError("candidate/reference streams are not paired")
    if not np.array_equal(candidate.replicate, reference.replicate):
        raise ValueError("candidate/reference replicate layout differs")


def ensemble_crps(observed: np.ndarray, predictive: np.ndarray) -> np.ndarray:
    observed = np.asarray(observed, dtype=np.float64).reshape(-1)
    predictive = np.asarray(predictive, dtype=np.float64)
    if predictive.ndim == 1:
        predictive = predictive[:, None]
    if predictive.ndim != 2 or predictive.shape[1] != len(observed) \
            or len(predictive) < 2 or not np.isfinite(predictive).all() \
            or not np.isfinite(observed).all():
        raise ValueError("invalid CRPS arrays")
    n = len(predictive)
    first = np.abs(predictive - observed[None]).mean(0)
    ordered = np.sort(predictive, axis=0)
    weights = (2 * np.arange(1, n + 1) - n - 1)[:, None]
    pair = 2 * np.sum(weights * ordered, axis=0) / (n * n)
    return first - 0.5 * pair


def _event_mean(values: np.ndarray, position: np.ndarray,
                n_events: int) -> np.ndarray:
    total = np.bincount(position, weights=np.asarray(values, dtype=np.float64),
                        minlength=n_events)
    count = np.bincount(position, minlength=n_events)
    if np.any(count == 0):
        raise ValueError("event mean has an empty event")
    return total / count


def features(total: np.ndarray, polygon: np.ndarray, axes: FoldAxes) -> np.ndarray:
    total = np.asarray(total, dtype=np.int64)
    polygon = np.asarray(polygon, dtype=np.int64)
    if total.ndim == 1:
        total = total[None]
    if polygon.ndim == 1:
        polygon = polygon[None]
    keep = ~axes.empty_polygon
    polygon = polygon[:, keep]
    position = axes.polygon_event_position[keep]
    m, n_events = total.shape
    sums = np.zeros((m, n_events), dtype=np.float64)
    zeros = np.zeros_like(sums)
    low = np.zeros_like(sums)
    for event in range(n_events):
        selected = position == event
        sums[:, event] = polygon[:, selected].sum(1)
        zeros[:, event] = (polygon[:, selected] == 0).mean(1)
        low[:, event] = (polygon[:, selected] <= 5).mean(1)
    return np.stack((np.log(total + LOG_OFFSET),
                     np.log(sums + LOG_OFFSET), zeros, low), axis=2)


@dataclass(frozen=True)
class Standardization:
    center: np.ndarray
    scale: np.ndarray
    provenance: dict


def bank_standardization(total_log: torch.Tensor, polygon_log: torch.Tensor,
                         axes: FoldAxes) -> Standardization:
    if total_log.shape != (BANK_ROWS, N_EVENTS) \
            or polygon_log.shape != (BANK_ROWS, N_POLYGONS):
        raise ValueError("standardization bank has wrong shape")
    order = np.random.default_rng(BANK_SPLIT_SEED).permutation(BANK_ROWS)
    train_index = np.sort(order[BANK_ROWS - BANK_TRAIN_ROWS:])
    sums = np.zeros((len(axes.event_global), 4), dtype=np.float64)
    squares = np.zeros_like(sums)
    consumed = 0
    for first in range(0, len(train_index), 2_048):
        index = train_index[first:first + 2_048]
        total = np.rint(np.exp(total_log[index][:, axes.event_global].numpy()
                               .astype(np.float64)) - LOG_OFFSET)
        polygon = np.rint(np.exp(polygon_log[index][:, axes.polygon_global].numpy()
                                 .astype(np.float64)) - LOG_OFFSET)
        value = features(np.maximum(total, 0).astype(np.int64),
                         np.maximum(polygon, 0).astype(np.int64), axes)
        sums += value.sum(0)
        squares += (value * value).sum(0)
        consumed += len(value)
    center = sums / consumed
    variance = np.maximum(squares / consumed - center * center, 0)
    scale = np.sqrt(variance)
    floored = scale < 1e-6
    scale = np.maximum(scale, 1e-6)
    return Standardization(center=center, scale=scale, provenance={
        "method": "Student all-event bank simulation-training rows only",
        "bank_rows": BANK_ROWS, "training_rows": consumed,
        "split_seed": BANK_SPLIT_SEED,
        "training_index_sha256": array_sha256(train_index),
        "center_sha256": array_sha256(center),
        "scale_sha256": array_sha256(scale),
        "scale_floor": 1e-6, "n_floored": int(floored.sum()),
    })


def _variogram_score(observed: np.ndarray, predictive: np.ndarray) -> np.ndarray:
    score = np.zeros(predictive.shape[1], dtype=np.float64)
    pairs = [(a, b) for a in range(4) for b in range(a + 1, 4)]
    for first, second in pairs:
        target = np.abs(observed[:, first] - observed[:, second]) ** 0.5
        forecast = np.mean(np.abs(predictive[:, :, first]
                                  - predictive[:, :, second]) ** 0.5, axis=0)
        score += (target - forecast) ** 2 / len(pairs)
    return score


def score_forecast(forecast: ForecastArtifact, observations: FoldObservations,
                   standardization: Standardization,
                   rows: slice | np.ndarray | None = None) -> dict[str, np.ndarray]:
    selected = slice(None) if rows is None else rows
    axes = observations.axes
    total = forecast.total_count[selected][:, axes.event_global]
    polygon = forecast.polygon_count[selected][:, axes.polygon_global]
    threshold = math.log(100 + LOG_OFFSET)
    total_log = np.log(total + LOG_OFFSET)
    observed_total_log = np.log(observations.total_count + LOG_OFFSET)
    total_crps = ensemble_crps(observed_total_log, total_log)
    total_tail = ensemble_crps(np.maximum(observed_total_log, threshold),
                               np.maximum(total_log, threshold))
    total_zero = ((total == 0).mean(0) - (observations.total_count == 0)) ** 2

    keep = ~axes.empty_polygon
    position = axes.polygon_event_position[keep]
    poly = polygon[:, keep]
    observed_poly = observations.polygon_count[keep]
    poly_log = np.log(poly + LOG_OFFSET)
    observed_poly_log = np.log(observed_poly + LOG_OFFSET)
    poly_crps = ensemble_crps(observed_poly_log, poly_log)
    poly_tail = ensemble_crps(np.maximum(observed_poly_log, threshold),
                              np.maximum(poly_log, threshold))
    poly_zero = ((poly == 0).mean(0) - (observed_poly == 0)) ** 2
    n_events = len(observations.total_count)
    c_score = 0.5 * (total_crps + _event_mean(poly_crps, position, n_events))
    t_score = 0.5 * (total_tail + _event_mean(poly_tail, position, n_events))
    z_score = 0.5 * (total_zero + _event_mean(poly_zero, position, n_events))

    predictive_feature = features(total, polygon, axes)
    observed_feature = features(observations.total_count,
                                observations.polygon_count, axes)[0]
    zero_fraction = ensemble_crps(observed_feature[:, 2],
                                  predictive_feature[:, :, 2])
    if standardization.center.shape != (n_events, 4) \
            or standardization.scale.shape != (n_events, 4):
        raise ValueError("standardization axes mismatch")
    standardized_predictive = ((predictive_feature - standardization.center[None])
                                / standardization.scale[None])
    standardized_observed = ((observed_feature - standardization.center)
                              / standardization.scale)
    variogram = _variogram_score(standardized_observed, standardized_predictive)
    variogram[axes.nonempty_count < 2] = np.nan
    return {"C": c_score, "T": t_score, "Z": z_score,
            "S": c_score + t_score + 0.25 * z_score,
            "zero_fraction_crps": zero_fraction, "variogram": variogram}


def compare_scores(candidate: ForecastArtifact, reference: ForecastArtifact,
                   observations: FoldObservations,
                   standardization: Standardization,
                   rows: slice | np.ndarray | None = None) -> dict:
    first = score_forecast(candidate, observations, standardization, rows)
    second = score_forecast(reference, observations, standardization, rows)
    return {"candidate": first, "reference": second,
            "delta": {key: first[key] - second[key] for key in first}}


def paired_bootstrap(comparison: Mapping, *, seed: int) -> dict:
    delta = comparison["delta"]
    n_events = len(delta["C"])
    rng = np.random.default_rng(seed)
    index = rng.integers(0, n_events, size=(BOOTSTRAP_REPLICATES, n_events))
    metrics = {}
    for key, value in delta.items():
        value = np.asarray(value, dtype=np.float64)
        finite = np.isfinite(value)
        chosen = finite[index]
        denominator = chosen.sum(1)
        if np.any(denominator == 0):
            raise RuntimeError(f"bootstrap contains no eligible {key} event")
        draw = np.where(chosen, value[index], 0).sum(1) / denominator
        metrics[key] = {
            "candidate_mean": float(np.nanmean(comparison["candidate"][key])),
            "reference_mean": float(np.nanmean(comparison["reference"][key])),
            "mean_difference": float(np.nanmean(value)),
            "upper_90": float(np.quantile(draw, 0.90)),
            "upper_95": float(np.quantile(draw, 0.95)),
            "percentile_95_interval": [float(x) for x in
                                       np.quantile(draw, (0.025, 0.975))],
            "n_events": int(finite.sum()),
        }
    return {"seed": seed, "replicates": BOOTSTRAP_REPLICATES,
            "resampling_unit": "whole held-out event",
            "same_event_indices_for_all_metrics": True,
            "index_sha256": array_sha256(index), "metrics": metrics}


def monte_carlo_diagnostics(candidate: ForecastArtifact,
                            reference: ForecastArtifact,
                            observations: FoldObservations,
                            standardization: Standardization,
                            full_comparison: Mapping) -> dict:
    blocks = {key: [] for key in ("C", "S")}
    replicates = {key: [] for key in ("C", "S")}
    for block in range(N_BLOCKS):
        result = compare_scores(candidate, reference, observations,
                                standardization,
                                slice(block * BLOCK_DRAWS,
                                      (block + 1) * BLOCK_DRAWS))
        for key in blocks:
            blocks[key].append(float(np.nanmean(result["delta"][key])))
    for replicate in range(N_REPLICATES):
        result = compare_scores(candidate, reference, observations,
                                standardization,
                                slice(replicate * N_DRAWS_PER_REPLICATE,
                                      (replicate + 1) * N_DRAWS_PER_REPLICATE))
        for key in replicates:
            replicates[key].append(float(np.nanmean(result["delta"][key])))
    metrics, passed = {}, True
    for key in blocks:
        block = np.asarray(blocks[key])
        event_delta = np.asarray(full_comparison["delta"][key])
        mcse = float(block.std(ddof=1) / math.sqrt(N_BLOCKS))
        event_se = float(event_delta.std(ddof=1) / math.sqrt(len(event_delta)))
        limit = 0.10 * event_se
        same_sign = all(value < 0 for value in replicates[key])
        ok = bool(mcse <= limit and same_sign)
        passed &= ok
        metrics[key] = {"block_differences": block.tolist(), "mcse": mcse,
                        "event_cluster_standard_error": event_se,
                        "mcse_limit": limit, "mcse_limit_fraction": 0.10,
                        "replicate_differences": replicates[key],
                        "both_replicates_negative": same_sign, "passed": ok}
    return {"passed": passed, "n_blocks": N_BLOCKS,
            "draws_per_block": BLOCK_DRAWS, "metrics": metrics}


def event_score_rows(comparison: Mapping, observations: FoldObservations,
                     records: Sequence[Mapping]) -> list[dict]:
    rows = []
    for local, global_index in enumerate(observations.axes.event_global):
        row = {"heldout_event_local": local,
               "global_event_index": int(global_index),
               "event_id": int(records[int(global_index)]["event_id"])}
        for key in comparison["delta"]:
            for role in ("candidate", "reference"):
                value = comparison[role][key][local]
                row[f"{role}_{key}"] = (None if not np.isfinite(value)
                                         else float(value))
            value = comparison["delta"][key][local]
            row[f"delta_{key}"] = None if not np.isfinite(value) else float(value)
        rows.append(row)
    return rows


def aggregate_score_reports(reports: Sequence[Mapping], plan: Mapping) -> dict:
    """Aggregate model seeds, then repeats, retaining event as the cluster."""

    validate_plan(plan)
    expected = {(repeat, fold, seed) for repeat in range(N_REPEATS)
                for fold in range(N_FOLDS) for seed in MODEL_SEEDS}
    cells = {(int(row["repeat"]), int(row["fold"]), int(row["model_seed"])): row
             for row in reports}
    if set(cells) != expected or len(cells) != len(reports):
        raise ValueError("aggregate requires exactly all 18 unique score cells")
    metric_names = ("C", "S", "T", "Z", "zero_fraction_crps", "variogram")
    by_event = {metric: {role: np.full((N_REPEATS, len(MODEL_SEEDS), N_EVENTS),
                                        np.nan)
                         for role in ("candidate", "reference")}
                for metric in metric_names}
    for (repeat, fold, seed), report in cells.items():
        if report.get("schema") != SCORE_SCHEMA:
            raise ValueError("wrong Phase21 score schema")
        assignment = fold_assignment(plan, repeat)
        for event in report["event_score_rows"]:
            global_index = int(event["global_event_index"])
            if assignment[global_index] != fold:
                raise ValueError("score event is outside its planned fold")
            seed_pos = MODEL_SEEDS.index(seed)
            for metric in metric_names:
                for role in ("candidate", "reference"):
                    value = event[f"{role}_{metric}"]
                    by_event[metric][role][repeat, seed_pos, global_index] = (
                        np.nan if value is None else float(value))
    for metric in metric_names:
        if np.any(~np.isfinite(by_event[metric]["candidate"][:, :, :])
                  & ~np.isnan(by_event[metric]["candidate"])):
            raise ValueError("non-finite aggregate score")
        if metric != "variogram" and (np.isnan(by_event[metric]["candidate"]).any()
                                      or np.isnan(by_event[metric]["reference"]).any()):
            raise ValueError("aggregate is missing event scores")

    # Each event is scored once per repeat and model seed.  Average algorithmic
    # seeds and repeats before the event-cluster bootstrap.
    comparison = {"candidate": {}, "reference": {}, "delta": {}}
    for metric in metric_names:
        for role in ("candidate", "reference"):
            comparison[role][metric] = np.nanmean(
                by_event[metric][role], axis=(0, 1))
        comparison["delta"][metric] = (comparison["candidate"][metric]
                                        - comparison["reference"][metric])
    bootstrap = paired_bootstrap(comparison, seed=AGGREGATE_BOOTSTRAP_SEED)

    fold_summary = []
    for repeat in range(N_REPEATS):
        assignment = fold_assignment(plan, repeat)
        for fold in range(N_FOLDS):
            selected = assignment == fold
            row = {"repeat": repeat, "fold": fold,
                   "n_events": int(selected.sum())}
            for metric in metric_names:
                for role in ("candidate", "reference"):
                    value = np.nanmean(by_event[metric][role][repeat, :, selected])
                    row[f"{role}_{metric}"] = float(value)
                row[f"delta_{metric}"] = (row[f"candidate_{metric}"]
                                           - row[f"reference_{metric}"])
            fold_summary.append(row)
    seed_summary = []
    for seed_pos, seed in enumerate(MODEL_SEEDS):
        row = {"model_seed": seed}
        for metric in metric_names:
            for role in ("candidate", "reference"):
                row[f"{role}_{metric}"] = float(np.nanmean(
                    by_event[metric][role][:, seed_pos]))
            row[f"delta_{metric}"] = (row[f"candidate_{metric}"]
                                       - row[f"reference_{metric}"])
        seed_summary.append(row)

    # Average matched block/replicate differences over all fold/seed cells.
    mc_metrics, mc_pass = {}, True
    pooled_event = comparison["delta"]
    for metric in ("C", "S"):
        weights = np.asarray([len(cells[key]["event_score_rows"])
                              for key in sorted(cells)], dtype=np.float64)
        block = np.average([cells[key]["monte_carlo"]["metrics"][metric][
            "block_differences"] for key in sorted(cells)], axis=0, weights=weights)
        replicate = np.average([cells[key]["monte_carlo"]["metrics"][metric][
            "replicate_differences"] for key in sorted(cells)], axis=0,
                               weights=weights)
        mcse = float(np.std(block, ddof=1) / math.sqrt(N_BLOCKS))
        finite = np.isfinite(pooled_event[metric])
        event_se = float(np.std(pooled_event[metric][finite], ddof=1)
                         / math.sqrt(finite.sum()))
        limit = 0.10 * event_se
        same_sign = bool(np.all(replicate < 0))
        passed = bool(mcse <= limit and same_sign)
        mc_pass &= passed
        mc_metrics[metric] = {"mean_block_differences": block.tolist(),
                              "mcse": mcse,
                              "event_cluster_standard_error": event_se,
                              "mcse_limit": limit,
                              "mcse_limit_fraction": 0.10,
                              "mean_replicate_differences": replicate.tolist(),
                              "both_replicates_negative": same_sign,
                              "passed": passed}
    monte_carlo = {"passed": mc_pass, "averaged_score_cells": len(cells),
                   "metrics": mc_metrics}

    metric = bootstrap["metrics"]
    repeat_pass = []
    for repeat in range(N_REPEATS):
        rows = [row for row in fold_summary if row["repeat"] == repeat]
        repeat_pass.append(sum(row["delta_C"] < 0 and row["delta_S"] < 0
                               for row in rows) >= 2)
    no_fold_harm = all(
        row["delta_C"] <= 0.02 * row["reference_C"]
        and row["delta_S"] <= 0.02 * row["reference_S"]
        for row in fold_summary)
    seed_stability = sum(row["delta_C"] < 0 and row["delta_S"] < 0
                         for row in seed_summary) >= 2
    conditions = {
        "pooled_C_upper95_below_zero": metric["C"]["upper_95"] < 0,
        "pooled_S_upper95_below_zero": metric["S"]["upper_95"] < 0,
        "each_repeat_two_of_three_folds_C_and_S_negative": all(repeat_pass),
        "no_fold_C_or_S_degradation_over_two_percent": no_fold_harm,
        "two_of_three_model_seeds_C_and_S_negative": seed_stability,
        "tail_upper90_within_five_percent_reference": (
            metric["T"]["upper_90"] <= 0.05 * metric["T"]["reference_mean"]),
        "aggregate_monte_carlo_gate": mc_pass,
    }
    return {
        "schema": AGGREGATE_SCHEMA,
        "lane": "generic proper-score/dependence performance",
        "paired_event_bootstrap": bootstrap,
        "fold_summary": fold_summary, "model_seed_summary": seed_summary,
        "monte_carlo": monte_carlo,
        "decision": {"passed": all(conditions.values()),
                     "conditions": conditions,
                     "zero_metrics_used_for_selection": False,
                     "variogram_used_for_selection": False},
        "scientific_caveat": ("This lane cannot establish a reporting-zero "
                              "mechanism or identify simulator misspecification."),
    }
