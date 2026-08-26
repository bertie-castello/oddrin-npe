"""Phase-26 locks and simulation-only gates for pod-bank PNPE.

This module deliberately leaves :mod:`npe_oddrin.weighted_npe` unchanged.  It
reuses its reviewed weighted objective and local held-out-pair SBC, while
binding them to the independently generated, canonical CUDA-pod simulation
bank artifact.  Every artifact byte is locked before parsing and every
important array identity is checked again after parsing.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from .precondition import normalize_weights, sha256_array
from .weighted_npe import (
    FrozenPreconditioning,
    ValidationRoleSplit,
    file_sha256,
    local_weighted_pair_sbc,
    sample_with_generator,
    screen_cross_split_duplicates,
    split_validation_roles,
    student_bounds,
    summary_alignment_diagnostics,
    train_weighted_npe,
    verify_preconditioning_arrays,
    verify_raw_train_outcome_hashes,
)


PHASE26_WEIGHT_TAG = "ess0250"
PHASE26_VALIDATION_ROLE_SPLIT_SEED = 26021805
PHASE26_CONTEXT_PERMUTATION_SEED = 26021806
PHASE26_CONTEXT_ROWS = 512
PHASE26_MIN_CONTEXT_NLL_MARGIN = 1e-2

EXPECTED_PHASE26_NPZ_SHA256 = (
    "d4c96de34f59e853d2b721049994997a5954b2e8919e61d83877f90a6e57e52f")
EXPECTED_PHASE26_AUDIT_SHA256 = (
    "7a21c224eb097ebed3becb98c9ff2089a01b53393ce42fb06f881f7860c4948b")
EXPECTED_PHASE26_SPLIT_SHA256 = (
    "32675a2f5e07b7de06c2fb64287733158e2d9840df6833b15a38fe6db75db022")
EXPECTED_PHASE26_THETA_SHA256 = (
    "a6bcbdceeeedf6e8aa215338645a71771ec553a422c12a3e5b134a134afb154d")
EXPECTED_PHASE26_SUMMARY_SHA256 = (
    "15fc5fac89eae5e6b6609feb080eb956f427d3a6269c8aff1a07362763cd22c6")
EXPECTED_PHASE26_RAW_FIT_WEIGHT_SHA256 = (
    "44a1195caac9994d899011f7eb68a651e408c220af6e149e9e75029ac257b8ab")
EXPECTED_PHASE26_RAW_VALIDATION_WEIGHT_SHA256 = (
    "29d32255b6e816a087ad0e48ff03a90c900d90216c5cb6fdd219b2e852267397")
EXPECTED_PHASE26_NORMALIZED_VALIDATION_WEIGHT_SHA256 = (
    "29d32255b6e816a087ad0e48ff03a90c900d90216c5cb6fdd219b2e852267397")
EXPECTED_PHASE26_VALIDATION_ROLE_SPLIT_SHA256 = (
    "136e7c7b83df8fc1e21d0dc3a5be1ea37530cd04bbd186e5ecac8c844a375f52")
EXPECTED_PHASE26_TRAIN_EVENT_X_FLOAT32_SHA256 = (
    "daec4deabc531d69209c425c5f5ce920bb13ef567bf72b472915fb14de90ecea")
EXPECTED_PHASE26_TRAIN_POLY_X_FLOAT32_SHA256 = (
    "367c53577015444cd6f313070bbd0cbf481a63c694f8f35efa8d980d0915823a")
EXPECTED_PHASE26_BANK_MANIFEST_SHA256 = (
    "b3408bd002722bc870b6488399d6b651408e5e4d3ba6d055663919ebea85cfae")
EXPECTED_PHASE26_USED_TENSOR_STREAM_SHA256 = (
    "fd83daa7f6221f64b94629233e4e32f3abcff3bca404ffbc505f26333da17712")

# Derived reductions and vector division can differ by a few last-place bits
# across NumPy/BLAS builds.  Raw artifact bytes above establish identity; these
# bounds establish that the single trainer-entry normalization has its intended
# numerical meaning without making authorization platform-dependent.
EXPECTED_PHASE26_FIT_WEIGHT_SUM = 0.9999999999999999
EXPECTED_PHASE26_FIT_WEIGHT_ESS = 12_288.0
EXPECTED_PHASE26_FIT_WEIGHT_MIN = 1.19484338963569e-5
EXPECTED_PHASE26_FIT_WEIGHT_MAX = 8.330234149251878e-4
PHASE26_WEIGHT_SUM_ATOL = 5e-15
PHASE26_WEIGHT_ESS_ATOL = 1e-8
PHASE26_WEIGHT_EXTREMA_ATOL = 5e-18
PHASE26_NORMALIZATION_CHANGE_ATOL = 2e-19


def load_phase26_preconditioning(
        npz_path: Path | str, audit_path: Path | str,
) -> FrozenPreconditioning:
    """Load only the reviewed canonical-pod PNPE artifact, failing closed."""

    npz_path, audit_path = Path(npz_path), Path(audit_path)
    actual_files = {
        "npz": file_sha256(npz_path), "audit": file_sha256(audit_path)}
    expected_files = {
        "npz": EXPECTED_PHASE26_NPZ_SHA256,
        "audit": EXPECTED_PHASE26_AUDIT_SHA256,
    }
    for label, expected in expected_files.items():
        if actual_files[label] != expected:
            raise ValueError(
                f"Phase-26 PNPE {label} hash drift: {actual_files[label]}; "
                f"expected {expected}")

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("scope", {}).get("uses_test_outcomes") is not False:
        raise ValueError("Phase-26 RF audit does not prove train-only outcomes")
    if audit.get("split", {}).get("performed_before_forest_fit") is not True:
        raise ValueError("Phase-26 RF audit does not prove a pre-fit split")
    mixture = next((row for row in audit.get("ess_mixtures", [])
                    if row.get("tag") == PHASE26_WEIGHT_TAG), None)
    if mixture is None or mixture.get("requested_fraction") != 0.25 \
            or mixture.get("target_ess") != 12_288.0:
        raise ValueError("Phase-26 RF audit lacks the frozen 25%-ESS mixture")

    with np.load(npz_path, allow_pickle=False) as artifact:
        required = {
            "theta", "summaries", "fit_index", "validation_index",
            "fit_weights_ess0250", "validation_weights_ess0250",
        }
        missing = required - set(artifact.files)
        if missing:
            raise ValueError(f"Phase-26 PNPE artifact is missing {sorted(missing)}")
        theta = np.asarray(artifact["theta"], dtype=np.float64)
        summaries = np.asarray(artifact["summaries"], dtype=np.float64)
        fit_index = np.asarray(artifact["fit_index"], dtype=np.int64)
        validation_index = np.asarray(
            artifact["validation_index"], dtype=np.int64)
        # Hash before normalization: the audit records the stored float64
        # array.  The fit sum is one ULP below 1, so normalization legitimately
        # has a different byte identity which is locked separately below.
        raw_fit_weights = np.asarray(
            artifact["fit_weights_ess0250"], dtype=np.float64)
        raw_validation_weights = np.asarray(
            artifact["validation_weights_ess0250"], dtype=np.float64)
        raw_fit_sha = sha256_array(raw_fit_weights)
        raw_validation_sha = sha256_array(raw_validation_weights)
        training_fit_weights = normalize_weights(raw_fit_weights)
        normalized_validation_weights = normalize_weights(raw_validation_weights)

    if raw_fit_sha != EXPECTED_PHASE26_RAW_FIT_WEIGHT_SHA256 \
            or raw_fit_sha != mixture.get("weight_sha256"):
        raise ValueError("Phase-26 raw stored fit-weight hash drift")
    if raw_validation_sha != EXPECTED_PHASE26_RAW_VALIDATION_WEIGHT_SHA256:
        raise ValueError("Phase-26 raw stored validation-weight hash drift")
    array_audit = verify_preconditioning_arrays(
        theta, summaries, fit_index, validation_index, raw_fit_weights,
        raw_validation_weights, expected_fit_ess=float(mixture["target_ess"]))
    split_payload = np.concatenate(
        (fit_index, np.asarray([-1], dtype=np.int64), validation_index))
    split_sha = sha256_array(split_payload)
    theta_sha = sha256_array(theta)
    fit_weight_sha = sha256_array(training_fit_weights)
    validation_weight_sha = sha256_array(normalized_validation_weights)
    raw_sum = float(raw_fit_weights.sum())
    normalized_sum = float(training_fit_weights.sum())
    raw_ess = float(raw_sum * raw_sum / np.dot(
        raw_fit_weights, raw_fit_weights))
    normalized_ess = float(1.0 / np.dot(
        training_fit_weights, training_fit_weights))
    raw_min, raw_max = float(raw_fit_weights.min()), float(raw_fit_weights.max())
    normalized_min = float(training_fit_weights.min())
    normalized_max = float(training_fit_weights.max())
    max_change = float(np.max(np.abs(
        raw_fit_weights - training_fit_weights)))
    normalization_checks = {
        "raw_sum_within_tolerance": abs(
            raw_sum - EXPECTED_PHASE26_FIT_WEIGHT_SUM) <= PHASE26_WEIGHT_SUM_ATOL,
        "normalized_sum_within_tolerance": abs(
            normalized_sum - 1.0) <= PHASE26_WEIGHT_SUM_ATOL,
        "raw_ess_within_tolerance": abs(
            raw_ess - EXPECTED_PHASE26_FIT_WEIGHT_ESS) <= PHASE26_WEIGHT_ESS_ATOL,
        "normalized_ess_within_tolerance": abs(
            normalized_ess - EXPECTED_PHASE26_FIT_WEIGHT_ESS)
            <= PHASE26_WEIGHT_ESS_ATOL,
        "raw_min_within_tolerance": abs(
            raw_min - EXPECTED_PHASE26_FIT_WEIGHT_MIN)
            <= PHASE26_WEIGHT_EXTREMA_ATOL,
        "raw_max_within_tolerance": abs(
            raw_max - EXPECTED_PHASE26_FIT_WEIGHT_MAX)
            <= PHASE26_WEIGHT_EXTREMA_ATOL,
        "normalized_min_within_tolerance": abs(
            normalized_min - EXPECTED_PHASE26_FIT_WEIGHT_MIN)
            <= PHASE26_WEIGHT_EXTREMA_ATOL,
        "normalized_max_within_tolerance": abs(
            normalized_max - EXPECTED_PHASE26_FIT_WEIGHT_MAX)
            <= PHASE26_WEIGHT_EXTREMA_ATOL,
        "normalization_change_within_tolerance": (
            max_change <= PHASE26_NORMALIZATION_CHANGE_ATOL),
        "raw_support_strictly_positive": bool(np.all(raw_fit_weights > 0)),
        "normalized_support_strictly_positive": bool(
            np.all(training_fit_weights > 0)),
    }
    if not all(normalization_checks.values()):
        failed = sorted(key for key, passed in normalization_checks.items()
                        if not passed)
        raise ValueError(
            f"Phase-26 fit-weight numerical normalization audit failed: {failed}")
    actual = {
        "split": split_sha,
        "theta": theta_sha,
        "summaries": sha256_array(summaries),
        "normalized validation weight": validation_weight_sha,
        "bank manifest": audit["bank"]["file_manifest_sha256"],
        "used tensor stream": audit["bank"][
            "used_tensor_stream_sha256"],
    }
    expected = {
        "split": EXPECTED_PHASE26_SPLIT_SHA256,
        "theta": EXPECTED_PHASE26_THETA_SHA256,
        "summaries": EXPECTED_PHASE26_SUMMARY_SHA256,
        "normalized validation weight": (
            EXPECTED_PHASE26_NORMALIZED_VALIDATION_WEIGHT_SHA256),
        "bank manifest": EXPECTED_PHASE26_BANK_MANIFEST_SHA256,
        "used tensor stream": EXPECTED_PHASE26_USED_TENSOR_STREAM_SHA256,
    }
    for label, value in actual.items():
        if value != expected[label]:
            raise ValueError(f"Phase-26 preregistered {label} hash drift")
    expected_from_audit = {
        "split": audit["split"]["split_sha256"],
        "theta": audit["bank"]["theta_sha256"],
        "summaries": audit["bank"]["summary_sha256"],
    }
    for label, expected_value in expected_from_audit.items():
        if actual[label] != expected_value:
            raise ValueError(f"Phase-26 {label} disagrees with RF audit")
    if audit.get("bank", {}).get("n_rows") != 61_440:
        raise ValueError("Phase-26 artifact is not the 61,440-row bank")
    audit = dict(audit)
    audit["phase26_weighted_training_verification"] = {
        **array_audit,
        "raw_fit_weight_sha256": raw_fit_sha,
        "derived_normalized_fit_weight_sha256_diagnostic_only": fit_weight_sha,
        "derived_normalized_hash_is_not_an_authorization_condition": True,
        "normalization_location": (
            "one canonical normalization at weighted trainer entry; loader "
            "returns the exact stored raw array"),
        "raw_fit_weight_sum": raw_sum,
        "normalized_fit_weight_sum": normalized_sum,
        "raw_fit_weight_ess": raw_ess,
        "normalized_fit_weight_ess": normalized_ess,
        "raw_fit_weight_min": raw_min,
        "raw_fit_weight_max": raw_max,
        "normalized_fit_weight_min": normalized_min,
        "normalized_fit_weight_max": normalized_max,
        "normalization_max_absolute_change": max_change,
        "declared_tolerances": {
            "sum_absolute": PHASE26_WEIGHT_SUM_ATOL,
            "ess_absolute": PHASE26_WEIGHT_ESS_ATOL,
            "extrema_absolute": PHASE26_WEIGHT_EXTREMA_ATOL,
            "normalization_change_absolute": PHASE26_NORMALIZATION_CHANGE_ATOL,
        },
        "normalization_checks": normalization_checks,
        "all_numerical_normalization_checks_passed": True,
        "raw_validation_weight_sha256": raw_validation_sha,
        "normalized_validation_weight_sha256": validation_weight_sha,
    }
    return FrozenPreconditioning(
        theta=theta, summaries=summaries, fit_index=fit_index,
        # Return stored weights.  The reviewed trainer performs exactly one
        # normalization, producing the separately locked pod hash above.
        validation_index=validation_index, fit_weights=raw_fit_weights,
        validation_weights=raw_validation_weights,
        artifact_npz=str(npz_path.resolve()),
        artifact_audit=str(audit_path.resolve()),
        npz_sha256=actual_files["npz"], audit_sha256=actual_files["audit"],
        split_sha256=split_sha, theta_sha256=theta_sha,
        fit_weight_sha256=raw_fit_sha,
        target_ess=float(mixture["target_ess"]), audit=audit)


def phase26_validation_roles(frozen: FrozenPreconditioning) -> ValidationRoleSplit:
    """Return and lock the outcome-blind early-stop/calibration partition."""

    roles = split_validation_roles(
        frozen.validation_index, frozen.validation_weights,
        seed=PHASE26_VALIDATION_ROLE_SPLIT_SEED)
    if roles.audit["roles_split_sha256"] \
            != EXPECTED_PHASE26_VALIDATION_ROLE_SPLIT_SHA256:
        raise ValueError("Phase-26 validation-role split hash drift")
    expected_sizes = (12_288, 6_144, 6_144)
    sizes = (roles.audit["parent_n"], roles.audit["n_early_stopping"],
             roles.audit["n_calibration"])
    if sizes != expected_sizes:
        raise ValueError("Phase-26 validation-role split size drift")
    return roles


def verify_phase26_raw_train_outcomes(
        event_x: torch.Tensor | np.ndarray,
        poly_x: torch.Tensor | np.ndarray,
) -> dict:
    """Lock raw train-axis simulator outputs before attaching RF weights."""

    return verify_raw_train_outcome_hashes(
        event_x, poly_x,
        expected_event_sha256=EXPECTED_PHASE26_TRAIN_EVENT_X_FLOAT32_SHA256,
        expected_poly_sha256=EXPECTED_PHASE26_TRAIN_POLY_X_FLOAT32_SHA256)


@torch.no_grad()
def weighted_context_dependence_gate(
        model, theta: torch.Tensor, poly_x: torch.Tensor,
        event_x: torch.Tensor, validation_index: np.ndarray,
        validation_weights: np.ndarray, *,
        seed: int = PHASE26_CONTEXT_PERMUTATION_SEED,
        max_rows: int = PHASE26_CONTEXT_ROWS,
        minimum_margin: float = PHASE26_MIN_CONTEXT_NLL_MARGIN,
        device: str | torch.device = "cuda", batch_size: int = 256,
) -> dict:
    """Reject a conditional flow that has collapsed to an x-agnostic density.

    Held-out truths are scored once with their own simulated contexts and once
    with an outcome-blind fixed-point-free permutation of those contexts.  The
    diagnostic never consumes a real observation and is disjoint from the
    early-stopping rows.
    """

    val = np.asarray(validation_index, dtype=np.int64)
    weights = normalize_weights(validation_weights)
    if val.ndim != 1 or len(val) < 2 or len(weights) != len(val):
        raise ValueError("context gate requires aligned held-out rows and weights")
    if max_rows < 2 or batch_size < 1 or not math.isfinite(minimum_margin):
        raise ValueError("invalid context-gate configuration")
    order = np.random.default_rng(int(seed)).permutation(len(val))
    selected_local = np.sort(order[:min(int(max_rows), len(val))])
    selected = val[selected_local]
    source = np.roll(selected, 1)
    if np.any(source == selected):
        raise AssertionError("context permutation contains a fixed point")
    selected_weights = normalize_weights(weights[selected_local])
    dev = torch.device(device)
    model.to(dev).eval()
    correct_parts, wrong_parts = [], []
    for start in range(0, len(selected), int(batch_size)):
        stop = min(start + int(batch_size), len(selected))
        target = torch.as_tensor(selected[start:stop], dtype=torch.long)
        context = torch.as_tensor(source[start:stop], dtype=torch.long)
        truth = theta[target].to(dev)
        correct_parts.append((-model.log_prob(
            truth, poly_x[target].to(dev), event_x[target].to(dev)
        )).detach().cpu())
        wrong_parts.append((-model.log_prob(
            truth, poly_x[context].to(dev), event_x[context].to(dev)
        )).detach().cpu())
    model.cpu().eval()
    correct = torch.cat(correct_parts).double().numpy()
    wrong = torch.cat(wrong_parts).double().numpy()
    difference = wrong - correct
    finite = bool(np.isfinite(correct).all() and np.isfinite(wrong).all())
    margin = float(np.dot(selected_weights, difference)) if finite else None
    return {
        "scope": "weighted held-out simulation-pair context-collapse gate",
        "uses_real_outcomes": False,
        "assignment_uses_theta_outcomes_or_weights": False,
        "weights_used_only_after_assignment": True,
        "seed": int(seed), "rows": int(len(selected)),
        "selected_index_sha256": sha256_array(selected),
        "mismatched_context_index_sha256": sha256_array(source),
        "selected_weight_sha256": sha256_array(selected_weights),
        "correct_context_weighted_nll": (
            float(np.dot(selected_weights, correct)) if finite else None),
        "mismatched_context_weighted_nll": (
            float(np.dot(selected_weights, wrong)) if finite else None),
        "mismatched_minus_correct_weighted_nll": margin,
        "minimum_required_margin": float(minimum_margin),
        "finite": finite,
        "passed": bool(finite and margin is not None and margin >= minimum_margin),
    }


def strong_local_sbc_gate(sbc: dict) -> dict:
    """Preregistered Phase-26 calibration gate stronger than collapse checks.

    The inherited weighted-pair SBC gate intentionally catches only catastrophic
    collapse.  Phase 26 uses 200 held-out pairs and 600 posterior draws by
    default, so forecast authorization can require useful rank dispersion and
    coverage without claiming an exact finite-sample calibration test.
    """

    thresholds = {
        "minimum_sbc_pairs": 200,
        "minimum_posterior_draws": 600,
        "minimum_unique_pairs": 150,
        "minimum_occupied_rank_bins_per_parameter": 5,
        "mean_rank_interval": [0.20, 0.80],
        "minimum_rank_sd_per_parameter": 0.10,
        "minimum_coverage90_per_parameter": 0.50,
        "aggregate_coverage90_interval": [0.75, 0.98],
        "minimum_posterior_sd_over_local_theta_sd": 0.01,
    }
    failures: list[str] = []
    if sbc.get("gate", {}).get("passed") is not True:
        failures.append("inherited collapse gate failed")
    if int(sbc.get("n_sbc", -1)) < thresholds["minimum_sbc_pairs"]:
        failures.append("too few held-out SBC pairs")
    if int(sbc.get("n_posterior", -1)) < thresholds["minimum_posterior_draws"]:
        failures.append("too few posterior draws per SBC pair")
    if int(sbc.get("unique_selected_pairs", -1)) \
            < thresholds["minimum_unique_pairs"]:
        failures.append("too few unique held-out SBC pairs")

    rows = sbc.get("rank_result", {}).get("per_parameter", [])
    if len(rows) != 13:
        failures.append("SBC did not report all 13 Student-t parameters")
    for row in rows:
        name = str(row.get("parameter", "unknown"))
        occupied = int(row.get("occupied_rank_bins", -1))
        mean_rank = float(row.get("mean_rank", float("nan")))
        rank_sd = float(row.get("rank_sd", float("nan")))
        coverage90 = float(row.get("coverage90", float("nan")))
        scale_ratio = float(row.get(
            "median_posterior_sd_over_local_theta_sd", float("nan")))
        if occupied < thresholds["minimum_occupied_rank_bins_per_parameter"]:
            failures.append(f"{name}: insufficient occupied rank bins")
        if not thresholds["mean_rank_interval"][0] <= mean_rank \
                <= thresholds["mean_rank_interval"][1]:
            failures.append(f"{name}: mean rank outside frozen interval")
        if not rank_sd >= thresholds["minimum_rank_sd_per_parameter"]:
            failures.append(f"{name}: rank spread too small")
        if not coverage90 >= thresholds["minimum_coverage90_per_parameter"]:
            failures.append(f"{name}: 90% coverage below frozen minimum")
        if not scale_ratio \
                >= thresholds["minimum_posterior_sd_over_local_theta_sd"]:
            failures.append(f"{name}: posterior scale too contracted")

    aggregate90 = float(sbc.get("rank_result", {}).get(
        "aggregate", {}).get("coverage90", float("nan")))
    if not thresholds["aggregate_coverage90_interval"][0] <= aggregate90 \
            <= thresholds["aggregate_coverage90_interval"][1]:
        failures.append("aggregate 90% coverage outside frozen interval")
    return {
        "passed": not failures,
        "hard_failures": failures,
        "thresholds_preregistered_before_production_training": thresholds,
        "interpretation": (
            "weighted held-out-pair calibration safeguard; not a claim of "
            "exact finite-sample SBC calibration"),
    }


__all__ = [
    "file_sha256", "load_phase26_preconditioning", "local_weighted_pair_sbc",
    "phase26_validation_roles", "sample_with_generator",
    "screen_cross_split_duplicates", "student_bounds",
    "strong_local_sbc_gate",
    "summary_alignment_diagnostics", "train_weighted_npe",
    "verify_phase26_raw_train_outcomes", "weighted_context_dependence_gate",
]
