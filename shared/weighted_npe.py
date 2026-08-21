"""Artifact-locked weighted Student-t NPE training and local calibration.

The RF preconditioner assigns a strictly positive weight ``w(x)`` to each
prior-predictive pair.  Because the weight is a function of the outcome only,

    p_w(theta, x) proportional to w(x) p(theta, x)

has exactly the same conditional posterior as the original joint wherever
``w(x) > 0``.  The finite-bank uniform mixture in Phase 12 guarantees that
support condition.  This module therefore changes *where amortisation effort
is spent*, rather than defining a different posterior.

All learned preprocessing moments use normalized fit weights.  Variances are
probability-weighted population variances,

    variance_w(x) = sum_i w_i (x_i - mean_w(x))**2,

with no Bessel/ESS correction.  This is the convention matched by the weighted
likelihood objective and remains well-defined for non-integer RF weights.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn as nn

from .config import PARAM_NAMES, UNIFORM_BOUNDS
from .precondition import (
    effective_sample_size,
    normalize_weights,
    sha256_array,
)
from .robust_sim import NU_MAX, NU_MIN


T_PARAM_NAMES = tuple(PARAM_NAMES) + ("nu",)
PNPE_WEIGHT_TAG = "ess0250"

# The first reviewed full-bank pilot.  Production training fails closed if a
# regenerated or partially replaced artifact is supplied accidentally.
EXPECTED_PNPE_NPZ_SHA256 = \
    "8dd5ef0523fb68650fa04b3c05ff1e006e9029fbfcf354a7326a1224de6d3392"
EXPECTED_PNPE_AUDIT_SHA256 = \
    "adf13bd2d3f9173138bc1542e42e866af32ea78dd9b01612aac697219c63845d"
EXPECTED_SPLIT_SHA256 = \
    "32675a2f5e07b7de06c2fb64287733158e2d9840df6833b15a38fe6db75db022"
EXPECTED_THETA_SHA256 = \
    "5cad531c741a1e7a6acafedfc9becebdacc25c5d1056f5df81240900fb12e8c6"
EXPECTED_FIT_WEIGHT_SHA256 = \
    "8379875285bfddecbdd471eef2cdfa7ade77f06f1ec94a48da284045462fc761"
PNPE_VALIDATION_ROLE_SPLIT_SEED = 26021805
EXPECTED_VALIDATION_ROLE_SPLIT_SHA256 = \
    "136e7c7b83df8fc1e21d0dc3a5be1ea37530cd04bbd186e5ecac8c844a375f52"
EXPECTED_TRAIN_EVENT_X_FLOAT32_SHA256 = \
    "666e1732678e4a0931a56a9e62e21737825b6b99cfcf96649d0fd27df881d670"
EXPECTED_TRAIN_POLY_X_FLOAT32_SHA256 = \
    "36e4d07d59764646544556039016794300d532efa9d6e32b49498e55182b9bfa"
# NumPy's percentile/reduction kernels differ by up to 1.85e-7 between the
# reviewed macOS build and the CUDA pod's Linux build for these identical,
# raw-hash-locked float32 tensors.  This tolerance covers only that derived
# float64 arithmetic drift; exact event/poly outcome hashes remain mandatory.
SUMMARY_ALIGNMENT_ATOL = 5e-7
SUMMARY_ALIGNMENT_RTOL = 1e-10


def file_sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_raw_train_outcome_hashes(
        event_x: torch.Tensor | np.ndarray,
        poly_x: torch.Tensor | np.ndarray, *,
        expected_event_sha256: str = EXPECTED_TRAIN_EVENT_X_FLOAT32_SHA256,
        expected_poly_sha256: str = EXPECTED_TRAIN_POLY_X_FLOAT32_SHA256,
) -> dict:
    """Byte-lock aligned train outcomes before platform-sensitive summaries.

    The reviewed simulation bank is float32.  Hashing its already-aligned raw
    tensors is stable across NumPy math libraries because it performs no
    arithmetic.  Summary recomputation is retained as a schema/numerical audit,
    but is no longer asked to establish bank identity.
    """

    def _array(value, label: str) -> np.ndarray:
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        array = np.asarray(value)
        if array.ndim != 2 or array.dtype != np.dtype(np.float32):
            raise ValueError(f"{label} must be a two-dimensional float32 tensor")
        if not np.isfinite(array).all():
            raise ValueError(f"{label} contains non-finite values")
        return np.ascontiguousarray(array)

    event = _array(event_x, "train event_x")
    poly = _array(poly_x, "train poly_x")
    if event.shape[0] != poly.shape[0]:
        raise ValueError("train event_x and poly_x row counts differ")
    event_sha = sha256_array(event)
    poly_sha = sha256_array(poly)
    if event_sha != expected_event_sha256:
        raise ValueError(
            f"raw aligned train event_x hash drift: {event_sha}; expected "
            f"{expected_event_sha256}")
    if poly_sha != expected_poly_sha256:
        raise ValueError(
            f"raw aligned train poly_x hash drift: {poly_sha}; expected "
            f"{expected_poly_sha256}")
    return {
        "identity_gate": "exact SHA256 over aligned raw float32 tensors",
        "event_x_shape": list(event.shape),
        "poly_x_shape": list(poly.shape),
        "event_x_float32_sha256": event_sha,
        "poly_x_float32_sha256": poly_sha,
        "exact_raw_outcome_identity": True,
    }


def summary_alignment_diagnostics(
        current: np.ndarray, reference: np.ndarray, *,
        atol: float = SUMMARY_ALIGNMENT_ATOL,
        rtol: float = SUMMARY_ALIGNMENT_RTOL,
) -> dict:
    """Require finite, tightly equivalent summaries and report all drift.

    NumPy quantile/reduction kernels can differ by a few last-place bits across
    platforms even for byte-identical float32 inputs.  Raw hashes establish
    identity; this tolerance only checks that the deterministic summary schema
    retains the same numerical meaning.
    """

    value = np.asarray(current, dtype=np.float64)
    target = np.asarray(reference, dtype=np.float64)
    if value.shape != target.shape or value.ndim != 2:
        raise ValueError("current and reference summaries must be aligned matrices")
    if not np.isfinite(value).all() or not np.isfinite(target).all():
        raise ValueError("summary alignment requires finite values")
    if not (float(atol) >= 0 and float(rtol) >= 0):
        raise ValueError("summary tolerances must be non-negative")
    absolute = np.abs(value - target)
    allowed = float(atol) + float(rtol) * np.abs(target)
    outside = absolute > allowed
    exact = value != target
    relative_floor = np.maximum(np.abs(target), float(atol))
    report = {
        "comparison": "abs(current-reference) <= atol + rtol*abs(reference)",
        "atol": float(atol),
        "rtol": float(rtol),
        "max_absolute_difference": float(absolute.max()) if absolute.size else 0.0,
        "max_relative_difference_with_atol_floor": (
            float((absolute / relative_floor).max()) if absolute.size else 0.0),
        "exact_mismatched_entries": int(np.count_nonzero(exact)),
        "exact_mismatched_rows": int(np.count_nonzero(np.any(exact, axis=1))),
        "tolerance_mismatched_entries": int(np.count_nonzero(outside)),
        "tolerance_mismatched_rows": int(
            np.count_nonzero(np.any(outside, axis=1))),
        "within_declared_tolerance": not bool(np.any(outside)),
    }
    if np.any(outside):
        raise ValueError(
            "recomputed compact summaries exceed the platform tolerance: "
            f"{report['tolerance_mismatched_entries']} entries in "
            f"{report['tolerance_mismatched_rows']} rows; max abs "
            f"{report['max_absolute_difference']:.12g}")
    return report


@dataclass(frozen=True)
class FrozenPreconditioning:
    """Verified arrays from the preregistered Phase-12 RF pilot."""

    theta: np.ndarray
    summaries: np.ndarray
    fit_index: np.ndarray
    validation_index: np.ndarray
    fit_weights: np.ndarray
    validation_weights: np.ndarray
    artifact_npz: str
    artifact_audit: str
    npz_sha256: str
    audit_sha256: str
    split_sha256: str
    theta_sha256: str
    fit_weight_sha256: str
    target_ess: float
    audit: dict


@dataclass(frozen=True)
class ValidationRoleSplit:
    """Outcome-blind partition of frozen validation rows by evaluation role."""

    early_stopping_index: np.ndarray
    calibration_index: np.ndarray
    early_stopping_weights: np.ndarray
    calibration_weights: np.ndarray
    audit: dict


def _checked_index(index: np.ndarray, n: int, label: str) -> np.ndarray:
    idx = np.asarray(index, dtype=np.int64)
    if idx.ndim != 1 or len(idx) == 0:
        raise ValueError(f"{label} must be a non-empty vector")
    if np.any(idx < 0) or np.any(idx >= n) or len(np.unique(idx)) != len(idx):
        raise ValueError(f"{label} contains invalid or duplicate rows")
    return idx


def verify_preconditioning_arrays(
        theta: np.ndarray, summaries: np.ndarray,
        fit_index: np.ndarray, validation_index: np.ndarray,
        fit_weights: np.ndarray, validation_weights: np.ndarray,
        *, expected_fit_ess: float | None = None,
) -> dict:
    """Check alignment, partition integrity, strict support, and weighted ESS."""

    th = np.asarray(theta, dtype=np.float64)
    summaries = np.asarray(summaries, dtype=np.float64)
    if th.ndim != 2 or summaries.ndim != 2 or len(th) != len(summaries):
        raise ValueError("theta and summaries must be aligned matrices")
    fit = _checked_index(fit_index, len(th), "fit_index")
    val = _checked_index(validation_index, len(th), "validation_index")
    if len(fit) + len(val) != len(th):
        raise ValueError("fit and validation partitions do not cover the bank")
    if len(np.intersect1d(fit, val, assume_unique=True)):
        raise ValueError("a row index crosses the fit/validation boundary")
    if not np.array_equal(np.sort(np.concatenate((fit, val))),
                          np.arange(len(th))):
        raise ValueError("fit/validation split is not a complete partition")
    fw = normalize_weights(fit_weights)
    vw = normalize_weights(validation_weights)
    if len(fw) != len(fit) or len(vw) != len(val):
        raise ValueError("weight vectors do not align with their partitions")
    if np.any(fw <= 0) or np.any(vw <= 0):
        raise ValueError("preconditioned weights must preserve every row in support")
    fit_ess = effective_sample_size(fw)
    if expected_fit_ess is not None and not math.isclose(
            fit_ess, float(expected_fit_ess), rel_tol=1e-11, abs_tol=1e-8):
        raise ValueError(
            f"fit ESS {fit_ess:.12g} differs from expected {expected_fit_ess:.12g}")
    return {
        "n_rows": int(len(th)), "n_fit": int(len(fit)),
        "n_validation": int(len(val)), "fit_ess": float(fit_ess),
        "validation_ess": float(effective_sample_size(vw)),
        "fit_min_weight": float(fw.min()),
        "validation_min_weight": float(vw.min()),
        "strictly_positive_support": True,
    }


def split_validation_roles(
        validation_index: np.ndarray, validation_weights: np.ndarray, *,
        seed: int,
) -> ValidationRoleSplit:
    """Split frozen validation rows into disjoint early-stop/calibration sets.

    Assignment is a seeded permutation of row positions only.  Neither theta,
    outcome summaries, nor weights enter the assignment, so the split is
    outcome-blind.  The already-frozen weights are subset and independently
    renormalized only after roles have been assigned.
    """

    val = np.asarray(validation_index, dtype=np.int64)
    if val.ndim != 1 or len(val) < 4:
        raise ValueError("validation role split requires at least four rows")
    if np.any(val < 0) or len(np.unique(val)) != len(val):
        raise ValueError("validation_index contains invalid or duplicate rows")
    weights = normalize_weights(validation_weights)
    if len(weights) != len(val) or np.any(weights <= 0):
        raise ValueError(
            "validation weights must be positive and row-aligned before splitting")
    order = np.random.default_rng(int(seed)).permutation(len(val))
    n_early = len(val) // 2
    early_local = np.sort(order[:n_early])
    calibration_local = np.sort(order[n_early:])
    early = val[early_local]
    calibration = val[calibration_local]
    early_weights = normalize_weights(weights[early_local])
    calibration_weights = normalize_weights(weights[calibration_local])

    if len(np.intersect1d(early, calibration, assume_unique=True)):
        raise AssertionError("validation roles overlap")
    if not np.array_equal(
            np.sort(np.concatenate((early, calibration))), np.sort(val)):
        raise AssertionError("validation roles do not exactly cover the parent split")
    if len(early) + len(calibration) != len(val):
        raise AssertionError("validation role sizes do not sum to their parent")
    payload = np.concatenate(
        (early, np.asarray([-1], dtype=np.int64), calibration))
    audit = {
        "assignment": (
            "fixed seeded permutation of frozen validation row positions; "
            "first floor(n/2) early stopping, remainder calibration"),
        "assignment_uses_theta": False,
        "assignment_uses_outcomes_or_summaries": False,
        "assignment_uses_weights": False,
        "weights_subset_and_renormalized_after_assignment": True,
        "seed": int(seed),
        "parent_n": int(len(val)),
        "parent_index_sha256": sha256_array(val),
        "parent_weight_sha256": sha256_array(weights),
        "n_early_stopping": int(len(early)),
        "n_calibration": int(len(calibration)),
        "early_stopping_index_sha256": sha256_array(early),
        "calibration_index_sha256": sha256_array(calibration),
        "early_stopping_weight_sha256": sha256_array(early_weights),
        "calibration_weight_sha256": sha256_array(calibration_weights),
        "early_stopping_ess": float(effective_sample_size(early_weights)),
        "calibration_ess": float(effective_sample_size(calibration_weights)),
        "roles_split_sha256": sha256_array(payload),
        "disjoint": True,
        "full_parent_cover": True,
        "calibration_unused_for_early_stopping": True,
    }
    return ValidationRoleSplit(
        early_stopping_index=early,
        calibration_index=calibration,
        early_stopping_weights=early_weights,
        calibration_weights=calibration_weights,
        audit=audit)


def load_frozen_preconditioning(
        npz_path: Path | str, audit_path: Path | str, *,
        enforce_preregistered_hashes: bool = True,
) -> FrozenPreconditioning:
    """Load the reviewed 25%-ESS pilot and fail closed on provenance drift."""

    npz_path, audit_path = Path(npz_path), Path(audit_path)
    npz_sha, audit_sha = file_sha256(npz_path), file_sha256(audit_path)
    if enforce_preregistered_hashes:
        if npz_sha != EXPECTED_PNPE_NPZ_SHA256:
            raise ValueError(
                f"PNPE NPZ hash drift: {npz_sha}; expected {EXPECTED_PNPE_NPZ_SHA256}")
        if audit_sha != EXPECTED_PNPE_AUDIT_SHA256:
            raise ValueError(
                f"PNPE audit hash drift: {audit_sha}; expected "
                f"{EXPECTED_PNPE_AUDIT_SHA256}")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("scope", {}).get("uses_test_outcomes") is not False:
        raise ValueError("preconditioning audit does not prove train-only outcomes")
    if audit.get("split", {}).get("performed_before_forest_fit") is not True:
        raise ValueError("preconditioning audit does not prove a pre-fit split")
    mixture = next((row for row in audit.get("ess_mixtures", [])
                    if row.get("tag") == PNPE_WEIGHT_TAG), None)
    if mixture is None or mixture.get("requested_fraction") != 0.25:
        raise ValueError("audit lacks the preregistered 25%-ESS mixture")

    with np.load(npz_path, allow_pickle=False) as artifact:
        required = {
            "theta", "summaries", "fit_index", "validation_index",
            f"fit_weights_{PNPE_WEIGHT_TAG}",
            f"validation_weights_{PNPE_WEIGHT_TAG}",
        }
        missing = required - set(artifact.files)
        if missing:
            raise ValueError(f"PNPE NPZ is missing {sorted(missing)}")
        theta = np.asarray(artifact["theta"], dtype=np.float64)
        summaries = np.asarray(artifact["summaries"], dtype=np.float64)
        fit_index = np.asarray(artifact["fit_index"], dtype=np.int64)
        validation_index = np.asarray(
            artifact["validation_index"], dtype=np.int64)
        fit_weights = normalize_weights(
            artifact[f"fit_weights_{PNPE_WEIGHT_TAG}"])
        validation_weights = normalize_weights(
            artifact[f"validation_weights_{PNPE_WEIGHT_TAG}"])

    array_audit = verify_preconditioning_arrays(
        theta, summaries, fit_index, validation_index, fit_weights,
        validation_weights, expected_fit_ess=float(mixture["target_ess"]))
    split_payload = np.concatenate(
        (fit_index, np.asarray([-1], dtype=np.int64), validation_index))
    split_sha = sha256_array(split_payload)
    theta_sha = sha256_array(theta)
    fit_weight_sha = sha256_array(fit_weights)
    expected_from_audit = {
        "split": audit["split"]["split_sha256"],
        "theta": audit["bank"]["theta_sha256"],
        "fit weight": mixture["weight_sha256"],
    }
    actual = {"split": split_sha, "theta": theta_sha,
              "fit weight": fit_weight_sha}
    for label, value in actual.items():
        if value != expected_from_audit[label]:
            raise ValueError(f"{label} hash disagrees with pilot audit")
    if enforce_preregistered_hashes:
        locked = {"split": EXPECTED_SPLIT_SHA256,
                  "theta": EXPECTED_THETA_SHA256,
                  "fit weight": EXPECTED_FIT_WEIGHT_SHA256}
        for label, value in actual.items():
            if value != locked[label]:
                raise ValueError(f"preregistered {label} hash drift")

    # Keep the verification result in memory for callers' provenance reports.
    audit = dict(audit)
    audit["weighted_training_verification"] = array_audit
    return FrozenPreconditioning(
        theta=theta, summaries=summaries, fit_index=fit_index,
        validation_index=validation_index, fit_weights=fit_weights,
        validation_weights=validation_weights,
        artifact_npz=str(npz_path.resolve()),
        artifact_audit=str(audit_path.resolve()), npz_sha256=npz_sha,
        audit_sha256=audit_sha, split_sha256=split_sha,
        theta_sha256=theta_sha, fit_weight_sha256=fit_weight_sha,
        target_ess=float(mixture["target_ess"]), audit=audit)


def screen_cross_split_duplicates(
        theta: np.ndarray, summaries: np.ndarray,
        fit_index: np.ndarray, validation_index: np.ndarray,
) -> dict:
    """Prove that no exact pair can be duplicated across the frozen split.

    We screen the byte-exact concatenation of theta and deterministic outcome
    summaries.  An exact duplicated ``(theta, x)`` pair necessarily has the
    same key, so an empty key intersection is a sufficient no-crossing proof.
    Continuous theta makes non-pair summary collisions exceptionally unlikely;
    nevertheless any key collision fails closed instead of being ignored.
    """

    key_matrix = np.ascontiguousarray(np.concatenate(
        (np.asarray(theta, dtype=np.float64),
         np.asarray(summaries, dtype=np.float64)), axis=1))
    row_dtype = np.dtype((np.void, key_matrix.dtype.itemsize * key_matrix.shape[1]))
    keys = key_matrix.view(row_dtype).reshape(-1)
    overlap = np.intersect1d(keys[np.asarray(fit_index)],
                             keys[np.asarray(validation_index)])
    if len(overlap):
        raise ValueError(
            f"{len(overlap)} theta+summary keys cross the split; refusing training")
    return {
        "screen": "byte-exact theta plus deterministic compact outcome summary",
        "sufficient_for_exact_pair_duplicates": True,
        "cross_split_key_count": 0,
        "key_matrix_sha256": sha256_array(key_matrix),
    }


def weighted_population_moments(
        values: torch.Tensor, weights: torch.Tensor | np.ndarray, *,
        chunk_size: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stable two-pass weighted population mean/SD along axis zero.

    Accumulation is float64 on CPU and works for matrices or higher-rank event
    tensors.  Returned tensors are float64; callers explicitly cast when
    copying into float32 model buffers.
    """

    x = torch.as_tensor(values).detach().cpu()
    if x.ndim < 2 or len(x) == 0:
        raise ValueError("values must have a non-empty sample axis")
    w = torch.as_tensor(np.asarray(weights), dtype=torch.float64).flatten()
    if len(w) != len(x) or not torch.isfinite(w).all() or torch.any(w < 0):
        raise ValueError("weights must be finite, non-negative, and row-aligned")
    total = w.sum()
    if not total > 0:
        raise ValueError("weights have zero total")
    w = w / total
    mean = torch.zeros(x.shape[1:], dtype=torch.float64)
    weight_shape = (-1,) + (1,) * (x.ndim - 1)
    for start in range(0, len(x), chunk_size):
        stop = min(start + chunk_size, len(x))
        block = x[start:stop].to(torch.float64)
        mean += (block * w[start:stop].reshape(weight_shape)).sum(dim=0)
    variance = torch.zeros_like(mean)
    for start in range(0, len(x), chunk_size):
        stop = min(start + chunk_size, len(x))
        block = x[start:stop].to(torch.float64)
        delta = block - mean
        variance += (delta.square() * w[start:stop].reshape(weight_shape)).sum(dim=0)
    return mean, variance.clamp_min(0.0).sqrt()


def set_weighted_standardisation(
        model, theta: torch.Tensor, poly_x: torch.Tensor,
        event_x: torch.Tensor, fit_index: np.ndarray,
        fit_weights: np.ndarray,
) -> dict:
    """Set all train-only model moments with the weighted population convention."""

    fit = torch.as_tensor(fit_index, dtype=torch.long)
    w = normalize_weights(fit_weights)
    if len(fit) != len(w):
        raise ValueError("fit weights and indices are misaligned")
    embedding = model.embedding
    kept_poly = poly_x[fit][:, embedding.keep_poly]
    event_fit = event_x[fit]
    if event_fit.ndim == 2:
        event_fit = event_fit.unsqueeze(-1)
    poly_mean, poly_sd = weighted_population_moments(kept_poly, w)
    event_mean, event_sd = weighted_population_moments(event_fit, w)
    z, _ = model.flow.transform.forward(theta[fit].to(torch.float64))
    theta_mean, theta_sd = weighted_population_moments(z, w)
    poly_sd = poly_sd.clamp_min(1e-6)
    event_sd = event_sd.clamp_min(1e-6)
    theta_sd = theta_sd.clamp_min(1e-6)
    embedding.poly_x_mean.copy_(poly_mean.to(embedding.poly_x_mean.dtype))
    embedding.poly_x_std.copy_(poly_sd.to(embedding.poly_x_std.dtype))
    embedding.event_x_mean.copy_(event_mean.to(embedding.event_x_mean.dtype))
    embedding.event_x_std.copy_(event_sd.to(embedding.event_x_std.dtype))
    model.flow.z_mean.copy_(theta_mean.to(model.flow.z_mean.dtype))
    model.flow.z_std.copy_(theta_sd.to(model.flow.z_std.dtype))
    return {
        "variance_convention": (
            "normalized probability-weighted population variance; denominator "
            "sum(weights)=1; no Bessel or ESS correction"),
        "fit_only": True,
        "kept_polygon_count": int(kept_poly.shape[1]),
        "event_tensor_shape": list(event_mean.shape),
        "transformed_theta_dimension": int(theta_mean.numel()),
        "poly_mean_sha256_float64": sha256_array(poly_mean.numpy()),
        "poly_sd_sha256_float64": sha256_array(poly_sd.numpy()),
        "event_mean_sha256_float64": sha256_array(event_mean.numpy()),
        "event_sd_sha256_float64": sha256_array(event_sd.numpy()),
        "theta_mean_sha256_float64": sha256_array(theta_mean.numpy()),
        "theta_sd_sha256_float64": sha256_array(theta_sd.numpy()),
    }


def _weighted_nll(
        model, theta: torch.Tensor, poly_x: torch.Tensor,
        event_x: torch.Tensor, index: np.ndarray, weights: np.ndarray,
        device: torch.device, batch_size: int = 4096,
) -> float:
    idx = np.asarray(index, dtype=np.int64)
    w = normalize_weights(weights)
    if len(idx) != len(w):
        raise ValueError("validation weights and indices are misaligned")
    total = 0.0
    model.eval()
    with torch.no_grad():
        for start in range(0, len(idx), batch_size):
            stop = min(start + batch_size, len(idx))
            b_cpu = torch.as_tensor(idx[start:stop], dtype=torch.long)
            b = b_cpu.to(device)
            nll = -model.log_prob(theta[b], poly_x[b], event_x[b])
            total += float((nll.double().cpu() * torch.as_tensor(
                w[start:stop], dtype=torch.float64)).sum())
    return total


def train_weighted_npe(
        model, theta: torch.Tensor, poly_x: torch.Tensor,
        event_x: torch.Tensor, fit_index: np.ndarray,
        validation_index: np.ndarray, fit_weights: np.ndarray,
        validation_weights: np.ndarray, *, device: str | torch.device,
        sampling_seed: int, minibatch_seed: int, batch_size: int = 512,
        lr: float = 5e-4, max_epochs: int = 300, patience: int = 20,
        weight_decay: float = 1e-5, draws_per_epoch: int | None = None,
        verbose: bool = True, log_every: int = 5,
) -> tuple[dict, dict]:
    """Train with positive-weight resampling and exact weighted validation NLL."""

    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA production training requested but CUDA is unavailable")
    if int(sampling_seed) == int(minibatch_seed):
        raise ValueError("sampling and minibatch RNG streams must be distinct")
    fit = np.asarray(fit_index, dtype=np.int64)
    val = np.asarray(validation_index, dtype=np.int64)
    fw = normalize_weights(fit_weights)
    vw = normalize_weights(validation_weights)
    if np.any(fw <= 0) or np.any(vw <= 0):
        raise ValueError("weighted training requires strictly positive support")
    draws = len(fit) if draws_per_epoch is None else int(draws_per_epoch)
    if draws <= 0 or batch_size <= 0:
        raise ValueError("draws_per_epoch and batch_size must be positive")

    standardisation = set_weighted_standardisation(
        model, theta, poly_x, event_x, fit, fw)
    model.to(dev)
    theta_d = theta.to(dev)
    poly_d = poly_x.to(dev)
    event_d = event_x.to(dev)
    fit_t = torch.as_tensor(fit, dtype=torch.long)
    weight_t = torch.as_tensor(fw, dtype=torch.float64)
    sampling_generator = torch.Generator(device="cpu")
    sampling_generator.manual_seed(int(sampling_seed))
    minibatch_generator = torch.Generator(device="cpu")
    minibatch_generator.manual_seed(int(minibatch_seed))

    opt = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, factor=0.5, patience=8)
    initial_val = _weighted_nll(
        model, theta_d, poly_d, event_d, val, vw, dev)
    best_val, best_state, bad = math.inf, None, 0
    hist = {"train": [], "validation": [], "sample_unique_fraction": []}
    for epoch in range(int(max_epochs)):
        model.train()
        started = time.time()
        local = torch.multinomial(
            weight_t, draws, replacement=True, generator=sampling_generator)
        local = local[torch.randperm(
            draws, generator=minibatch_generator)]
        selected = fit_t[local]
        total_loss, seen = 0.0, 0
        for start in range(0, draws, batch_size):
            b = selected[start:start + batch_size].to(dev)
            loss = -model.log_prob(theta_d[b], poly_d[b], event_d[b]).mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite weighted training loss at epoch {epoch}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total_loss += float(loss.detach().cpu()) * len(b)
            seen += len(b)
        train_loss = total_loss / seen
        validation_loss = _weighted_nll(
            model, theta_d, poly_d, event_d, val, vw, dev)
        if not math.isfinite(validation_loss):
            raise RuntimeError(f"non-finite weighted validation NLL at epoch {epoch}")
        scheduler.step(validation_loss)
        hist["train"].append(train_loss)
        hist["validation"].append(validation_loss)
        hist["sample_unique_fraction"].append(
            float(torch.unique(local).numel() / len(fit)))
        if validation_loss < best_val - 1e-4:
            best_val, bad = validation_loss, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        if verbose and (epoch % log_every == 0 or bad >= patience):
            print(
                f"epoch {epoch:3d} weighted train {train_loss:.4f} "
                f"weighted val {validation_loss:.4f} (best {best_val:.4f}, "
                f"bad {bad}) [{time.time()-started:.1f}s]", flush=True)
        if bad >= patience:
            break
    if best_state is None:
        raise RuntimeError("weighted trainer did not produce a finite checkpoint")
    model.load_state_dict(best_state)
    model.cpu().eval()
    hist["initial_validation"] = float(initial_val)
    hist["best_validation"] = float(best_val)
    hist["epochs_run"] = len(hist["train"])
    training_audit = {
        "objective": "E_{positive RF-uniform mixture}[negative log q(theta|x)]",
        "sampler": "torch.multinomial with replacement from strictly positive fit weights",
        "draws_per_epoch": int(draws),
        "fit_weight_ess": effective_sample_size(fw),
        "fit_weight_min": float(fw.min()),
        "fit_weight_max": float(fw.max()),
        "validation_objective": "exact normalized weighted mean NLL over frozen validation split",
        "validation_weight_ess": effective_sample_size(vw),
        "sampling_seed": int(sampling_seed),
        "minibatch_seed": int(minibatch_seed),
        "standardisation": standardisation,
    }
    return hist, training_audit


@torch.no_grad()
def sample_with_generator(
        model, n: int, poly_observation: torch.Tensor,
        event_observation: torch.Tensor, generator: torch.Generator,
        *, device: str | torch.device, batch_size: int = 2000,
) -> torch.Tensor:
    """Posterior draws without touching Torch's global RNG stream."""

    dev = torch.device(device)
    model = model.to(dev).eval()
    poly = poly_observation.to(dev)
    event = event_observation.to(dev)
    context = model.embedding(poly, event)[0]
    out = []
    for start in range(0, int(n), batch_size):
        count = min(batch_size, int(n) - start)
        # CPU generator is reproducible and independent of CUDA's generator;
        # only the deterministic flow map executes on the accelerator.
        base = torch.randn(
            count, model.flow.dim, generator=generator,
            dtype=context.dtype, device="cpu").to(dev)
        out.append(model.flow.push_base(base, context).cpu())
    return torch.cat(out, dim=0)


def _rank_summary(ranks: np.ndarray, names: Sequence[str], bins: int = 10) -> dict:
    rows = []
    for column, name in enumerate(names):
        value = ranks[:, column]
        histogram = np.bincount(
            np.minimum((value * bins).astype(int), bins - 1), minlength=bins)
        rows.append({
            "parameter": name,
            "rank_values": value.tolist(),
            "mean_rank": float(value.mean()),
            "rank_sd": float(value.std()),
            "coverage50": float(np.mean((value >= 0.25) & (value <= 0.75))),
            "coverage80": float(np.mean((value >= 0.10) & (value <= 0.90))),
            "coverage90": float(np.mean((value >= 0.05) & (value <= 0.95))),
            "coverage95": float(np.mean((value >= 0.025) & (value <= 0.975))),
            "rank_histogram": histogram.tolist(),
            "occupied_rank_bins": int(np.sum(histogram > 0)),
        })
    return {
        "per_parameter": rows,
        "aggregate": {key: float(np.mean([row[key] for row in rows]))
                      for key in ("coverage50", "coverage80", "coverage90",
                                  "coverage95")},
    }


def local_weighted_pair_sbc(
        model, theta: torch.Tensor, poly_x: torch.Tensor,
        event_x: torch.Tensor, validation_index: np.ndarray,
        validation_weights: np.ndarray, *, n_sbc: int, n_posterior: int,
        selection_seed: int, posterior_seed: int,
        device: str | torch.device, progress: Callable[[str], None] | None = None,
) -> dict:
    """Local SBC by weighted replay of held-out ``(theta,x)`` pairs.

    Pair replay is essential: selecting weighted theta and freshly simulating x
    would create ``q_w(theta)p(x|theta)``, whose conditional generally differs
    from both the original and x-only weighted posterior.  The frozen bank's
    simulator draws are therefore replayed, while pair selection and posterior
    base noise use distinct explicit generators.
    """

    if n_sbc < 20 or n_posterior < 50:
        raise ValueError("local SBC requires at least 20 pairs and 50 posterior draws")
    if int(selection_seed) == int(posterior_seed):
        raise ValueError("SBC selection and posterior RNG streams must be distinct")
    val = np.asarray(validation_index, dtype=np.int64)
    vw = normalize_weights(validation_weights)
    selection_generator = torch.Generator(device="cpu")
    selection_generator.manual_seed(int(selection_seed))
    selected_local = torch.multinomial(
        torch.as_tensor(vw, dtype=torch.float64), int(n_sbc),
        replacement=True, generator=selection_generator).numpy()
    selected_global = val[selected_local]
    posterior_generator = torch.Generator(device="cpu")
    posterior_generator.manual_seed(int(posterior_seed))
    ranks = np.empty((n_sbc, theta.shape[1]), dtype=np.float64)
    posterior_sd = np.empty_like(ranks)
    finite = True
    for row, bank_row in enumerate(selected_global):
        draws = sample_with_generator(
            model, n_posterior, poly_x[bank_row:bank_row + 1],
            event_x[bank_row:bank_row + 1], posterior_generator,
            device=device)
        finite = finite and bool(torch.isfinite(draws).all())
        truth = theta[bank_row].cpu()
        ranks[row] = (draws < truth[None, :]).double().mean(dim=0).numpy()
        posterior_sd[row] = draws.double().std(dim=0, unbiased=False).numpy()
        if progress is not None and (row + 1) % 20 == 0:
            progress(f"local weighted SBC {row + 1}/{n_sbc}")
    model.cpu().eval()
    rank_result = _rank_summary(ranks, T_PARAM_NAMES[:theta.shape[1]])
    val_theta = theta[torch.as_tensor(val)].double()
    val_mean, val_sd = weighted_population_moments(val_theta, vw)
    sd_ratio = np.median(
        posterior_sd / np.maximum(val_sd.numpy()[None, :], 1e-12), axis=0)
    failures = []
    if not finite:
        failures.append("non-finite posterior draw")
    for column, row in enumerate(rank_result["per_parameter"]):
        if row["occupied_rank_bins"] < 3:
            failures.append(f"{row['parameter']}: fewer than 3 occupied rank bins")
        if abs(row["mean_rank"] - 0.5) > 0.45:
            failures.append(f"{row['parameter']}: all ranks at one extreme")
        if row["coverage90"] < 0.25:
            failures.append(f"{row['parameter']}: 90% coverage below 25%")
        if not np.isfinite(sd_ratio[column]) or sd_ratio[column] < 1e-3:
            failures.append(f"{row['parameter']}: posterior scale collapsed")
        row["median_posterior_sd_over_local_theta_sd"] = float(sd_ratio[column])
    gate = {
        "passed": not failures,
        "hard_failures": failures,
        "thresholds_preregistered_as_obvious_collapse_only": {
            "minimum_occupied_rank_bins": 3,
            "maximum_absolute_mean_rank_from_half": 0.45,
            "minimum_per_parameter_coverage90": 0.25,
            "minimum_median_posterior_sd_over_local_theta_sd": 1e-3,
        },
    }
    return {
        "method": "weighted held-out-pair local SBC for the x-only preconditioned joint",
        "calibration_joint": "p_w(theta,x) proportional to w(x)p(theta,x)",
        "fresh_simulation_used": False,
        "fresh_weighted_theta_simulation_is_not_a_calibration_test": True,
        "simulator_stream": (
            "frozen validation-bank simulator draws are replayed; no fresh "
            "simulator RNG is consumed because that would change the joint"),
        "n_sbc": int(n_sbc), "n_posterior": int(n_posterior),
        "selection_seed": int(selection_seed),
        "posterior_seed": int(posterior_seed),
        "streams_distinct": True,
        "selected_validation_local_indices": selected_local.tolist(),
        "selected_global_indices_sha256": sha256_array(selected_global),
        "unique_selected_pairs": int(len(np.unique(selected_global))),
        "rank_result": rank_result,
        "weighted_validation_theta_mean": val_mean.numpy().tolist(),
        "weighted_validation_theta_sd": val_sd.numpy().tolist(),
        "gate": gate,
    }


def student_bounds() -> dict[int, tuple[float, float]]:
    return {**UNIFORM_BOUNDS, 12: (NU_MIN, NU_MAX)}
