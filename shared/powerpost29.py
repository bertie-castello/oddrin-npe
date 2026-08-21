"""Phase-29 outcome-blind feasibility tools for likelihood power posteriors.

This module is intentionally isolated from :mod:`npe_oddrin.powerpost`.  It
implements only the pre-production question: can a held-out neural ratio
estimator supply calibrated, stable, non-degenerate likelihood-ratio weights
on the exact Student-t bank?  It contains no real-observation loader, no NPE
trainer, and no predictive scorer.

The balanced classifier distinguishes

    p(theta, x)  from  p(theta) p(x),

so a calibrated logit estimates ``log p(x|theta) - log p(x)``.  The screen
uses disjoint early-stop, affine-calibration, and final-audit roles carved from
the already frozen 49,152/12,288 bank split.  All normalisation is fitted only
on the 49,152 fit rows.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import UNIFORM_BOUNDS
from .embedding import HierarchicalEmbedding, mlp
from .flows import ParamTransform


SCHEMA = "phase29-student-powerpost-nre-feasibility-v1"
N_ROWS = 61_440
N_FILES = 120
CHUNK_ROWS = 512
N_THETA = 13
N_ALL_EVENTS = 170
N_ALL_POLYGONS = 1_225
N_TRAIN_EVENTS = 113
N_TRAIN_POLYGONS = 576
N_NONEMPTY_TRAIN_POLYGONS = 499

SPLIT_SEED = 26_021_804
ROLE_SEED = 29_012_002
N_FIT = 49_152
N_VALIDATION = 12_288
N_ROLE = 4_096

EXPECTED_REDACTED_SHA256 = (
    "6a4de0175055ecefb3def3876121f6dc655ae92fb61acdc156b62b5986b898a8")
EXPECTED_RECORDS_SHA256 = (
    "6eca04b991991724ad55c3d889949446e6f4c85a2f85d3a07b520c8a8d0fbaa9")
EXPECTED_BANK_MANIFEST_SHA256 = (
    "b3408bd002722bc870b6488399d6b651408e5e4d3ba6d055663919ebea85cfae")
EXPECTED_USED_TENSOR_STREAM_SHA256 = (
    "fd83daa7f6221f64b94629233e4e32f3abcff3bca404ffbc505f26333da17712")
EXPECTED_THETA64_SHA256 = (
    "a6bcbdceeeedf6e8aa215338645a71771ec553a422c12a3e5b134a134afb154d")
EXPECTED_TRAIN_TOTAL32_SHA256 = (
    "daec4deabc531d69209c425c5f5ce920bb13ef567bf72b472915fb14de90ecea")
EXPECTED_TRAIN_POLY32_SHA256 = (
    "367c53577015444cd6f313070bbd0cbf481a63c694f8f35efa8d980d0915823a")

EXPECTED_FIT_SHA256 = (
    "7a5649754002f3bffbea801d04a127baefa180505e3dd506e24fc441b38968d5")
EXPECTED_VALIDATION_SHA256 = (
    "68e94e0164772873432ac479af749425468d3c86fe9a4506d39146d6ff0be10d")
EXPECTED_SPLIT_SHA256 = (
    "32675a2f5e07b7de06c2fb64287733158e2d9840df6833b15a38fe6db75db022")
EXPECTED_EARLY_SHA256 = (
    "9f318d71c3dfc95d82faa424cd5158ce04c944dd66a9c872ce60a891bb343dc5")
EXPECTED_CALIBRATION_SHA256 = (
    "98a563f9f0d8d61a2b075928369577a2298567576df692152d5e049da6b7cfc2")
EXPECTED_AUDIT_SHA256 = (
    "5ef1ed34eca049d6129868fddda9dc141b1b0f18224a41f6f3de5973eb8fcc07")
EXPECTED_ROLES_SHA256 = (
    "7caf8fc2ecbd60749fe0deb3b948560d4e056360dfa4479e3950d9768b392e74")

# Imported implementation is locked because changing either class changes the
# ratio family even when this Phase-29 file is untouched.
EXPECTED_DEPENDENCY_SHA256 = {
    "embedding.py": "951dcfc8ed4805be004d423cd5b5470235b47cf20e2fd2f592dff817c9231db8",
    "flows.py": "ea076433a656386d2a2ce5b66e8fad5fb4a3f3ed77d140394d60bf6cdc6866f9",
    "config.py": "b2455b26ca482142c145c33e517698869db9f8d9189b7b8c73810f34593f8c0a",
}

BETA_GRID = (0.25, 0.50, 0.75, 1.00, 1.50, 2.00)
AUTHORIZATION_BETAS = (0.25, 0.50, 0.75, 1.00)

# Declared before production.  Passing authorises only a separately reviewed
# beta-NPE design; it never authorises reading or scoring real outcomes.
GATES = {
    "classification_auc_min": 0.60,
    "classification_bce_max": 0.68,
    "classification_ece_max": 0.035,
    "evaluation_calibration_intercept_abs_max": 0.20,
    "evaluation_calibration_slope_min": 0.75,
    "evaluation_calibration_slope_max": 1.35,
    "ratio_log_normalization_error_abs_max": 0.50,
    "absolute_logit_gt20_fraction_max": 0.01,
    "affine_calibrator_slope_min": 0.25,
    "affine_calibrator_slope_max": 4.00,
    "affine_calibrator_intercept_abs_max": 1.00,
    "retrieval_mean_percentile_min": 0.60,
    "replica_audit_logratio_correlation_min": 0.85,
    "replica_grid_logratio_correlation_min": 0.80,
    "replica_centered_rmse_max": 0.75,
    "global_relative_ess_min": 0.02,
    "global_max_weight_max": 0.05,
    "conditional_q10_relative_ess_min": 0.01,
    "conditional_median_relative_ess_min": 0.02,
    "conditional_q95_max_weight_max": 0.10,
}


def file_sha256(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value) -> str:
    array = np.ascontiguousarray(np.asarray(value))
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(json.dumps(array.shape).encode("ascii"))
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def json_sha256(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def assert_dependency_locks(package_dir: Path | str) -> dict:
    package = Path(package_dir)
    actual = {name: file_sha256(package / name)
              for name in EXPECTED_DEPENDENCY_SHA256}
    if actual != EXPECTED_DEPENDENCY_SHA256:
        drift = {name: {"expected": EXPECTED_DEPENDENCY_SHA256[name],
                        "actual": actual[name]}
                 for name in actual if actual[name] != EXPECTED_DEPENDENCY_SHA256[name]}
        raise RuntimeError(f"Phase29 dependency source drift: {drift}")
    return actual


@dataclass(frozen=True)
class BankRoles:
    fit: np.ndarray
    validation: np.ndarray
    early: np.ndarray
    calibration: np.ndarray
    audit: np.ndarray
    provenance: dict


def frozen_bank_roles(n_rows: int = N_ROWS) -> BankRoles:
    if n_rows != N_ROWS:
        raise ValueError(f"production split is locked to {N_ROWS} rows")
    order = np.random.default_rng(SPLIT_SEED).permutation(n_rows)
    validation = np.sort(order[:N_VALIDATION]).astype(np.int64)
    fit = np.sort(order[N_VALIDATION:]).astype(np.int64)
    role_order = np.random.default_rng(ROLE_SEED).permutation(validation)
    early = np.sort(role_order[:N_ROLE]).astype(np.int64)
    calibration = np.sort(role_order[N_ROLE:2 * N_ROLE]).astype(np.int64)
    audit = np.sort(role_order[2 * N_ROLE:]).astype(np.int64)
    split_payload = np.concatenate((fit, np.asarray([-1], np.int64), validation))
    role_payload = np.concatenate((early, np.asarray([-1], np.int64),
                                   calibration, np.asarray([-2], np.int64), audit))
    actual = {
        "fit": array_sha256(fit), "validation": array_sha256(validation),
        "split": array_sha256(split_payload), "early": array_sha256(early),
        "calibration": array_sha256(calibration), "audit": array_sha256(audit),
        "roles": array_sha256(role_payload),
    }
    expected = {
        "fit": EXPECTED_FIT_SHA256, "validation": EXPECTED_VALIDATION_SHA256,
        "split": EXPECTED_SPLIT_SHA256, "early": EXPECTED_EARLY_SHA256,
        "calibration": EXPECTED_CALIBRATION_SHA256,
        "audit": EXPECTED_AUDIT_SHA256, "roles": EXPECTED_ROLES_SHA256,
    }
    if actual != expected:
        raise RuntimeError("Phase29 frozen split/role identity drift")
    if len(np.intersect1d(fit, validation)) or len(np.unique(split_payload)) != n_rows + 1:
        raise AssertionError("fit/validation split is not a partition")
    if any(len(np.intersect1d(a, b)) for a, b in
           ((early, calibration), (early, audit), (calibration, audit))):
        raise AssertionError("validation roles overlap")
    if not np.array_equal(np.sort(np.concatenate((early, calibration, audit))),
                          validation):
        raise AssertionError("validation roles do not exhaust validation")
    provenance = {
        "created_before_any_fitted_normalization": True,
        "fit_normalization_only": True,
        "split_seed": SPLIT_SEED, "role_seed": ROLE_SEED,
        "n_fit": len(fit), "n_validation": len(validation),
        "n_early_stop": len(early), "n_calibration": len(calibration),
        "n_final_audit": len(audit), "hashes": actual,
    }
    return BankRoles(fit, validation, early, calibration, audit, provenance)


def deterministic_derangement(indices: Iterable[int], seed: int) -> np.ndarray:
    value = np.asarray(tuple(indices), dtype=np.int64)
    if value.ndim != 1 or len(value) < 2 or len(np.unique(value)) != len(value):
        raise ValueError("derangement requires at least two unique indices")
    order = np.random.default_rng(int(seed)).permutation(len(value))
    negative = np.empty_like(value)
    negative[order] = value[np.roll(order, 1)]
    if np.any(negative == value) or not np.array_equal(np.sort(negative),
                                                       np.sort(value)):
        raise AssertionError("failed to construct an exact derangement")
    return negative


def load_redacted_design(path: Path | str) -> tuple[list, dict, np.ndarray, np.ndarray]:
    path = Path(path)
    actual_sha = file_sha256(path)
    if actual_sha != EXPECTED_REDACTED_SHA256:
        raise RuntimeError("Phase29 redacted-design byte identity drift")
    artifact = torch.load(path, map_location="cpu", weights_only=False)
    if artifact.get("schema") != "phase21-redacted-design-v2" \
            or artifact.get("outcome_values_present") is not False \
            or artifact.get("records_sha256") != EXPECTED_RECORDS_SHA256:
        raise RuntimeError("Phase29 redacted-design semantic lock failed")
    events = artifact.get("events")
    if not isinstance(events, list) or len(events) != N_ALL_EVENTS:
        raise RuntimeError("Phase29 requires the frozen 170-event panel")
    for event in events:
        if not bool(torch.isnan(torch.as_tensor(event.total_mort)).all()) \
                or not bool(torch.isnan(event.poly_obs).all()):
            raise RuntimeError("Phase29 design contains a numeric observed outcome")
    train_event = np.asarray([event.flag == "Train" for event in events], bool)
    train_poly = np.concatenate([
        np.full(len(event.poly_cell_idx), event.flag == "Train", bool)
        for event in events])
    nonempty_train = sum(int((~event.poly_empty).sum()) for event in events
                         if event.flag == "Train")
    layout = (len(events), int(train_event.sum()), len(train_poly),
              int(train_poly.sum()), nonempty_train)
    expected_layout = (N_ALL_EVENTS, N_TRAIN_EVENTS, N_ALL_POLYGONS,
                       N_TRAIN_POLYGONS, N_NONEMPTY_TRAIN_POLYGONS)
    if layout != expected_layout:
        raise RuntimeError(f"Phase29 design layout drift: {layout}")
    provenance = {
        "path": str(path.resolve()), "sha256": actual_sha,
        "schema": artifact["schema"], "records_sha256": artifact["records_sha256"],
        "outcome_values_present": False, "n_all_events": len(events),
        "n_train_events": int(train_event.sum()),
        "n_all_polygons": len(train_poly), "n_train_polygons": int(train_poly.sum()),
        "n_nonempty_train_polygons": nonempty_train,
        "numeric_train_outcomes_referenced": False,
        "numeric_test_outcomes_referenced": False,
    }
    return events, provenance, train_event, train_poly


def load_locked_student_bank(bank_dir: Path | str, train_event: np.ndarray,
                             train_poly: np.ndarray) -> tuple[torch.Tensor,
                                                              torch.Tensor,
                                                              torch.Tensor, dict]:
    root = Path(bank_dir)
    files = sorted(root.glob("chunk_*.pt"))
    if len(files) != N_FILES or [p.name for p in files] != [
            f"chunk_{i:04d}.pt" for i in range(N_FILES)]:
        raise RuntimeError("Phase29 Student bank must contain exactly chunks 0000--0119")
    manifest = [{"name": path.name, "size": int(path.stat().st_size)}
                for path in files]
    manifest_sha = json_sha256(manifest)
    if manifest_sha != EXPECTED_BANK_MANIFEST_SHA256:
        raise RuntimeError("Phase29 Student bank manifest drift")
    theta_blocks, total_blocks, poly_blocks = [], [], []
    used = hashlib.sha256()
    for path in files:
        chunk = torch.load(path, map_location="cpu", weights_only=True)
        if set(chunk) != {"theta", "total", "poly"}:
            raise RuntimeError(f"unexpected fields in {path.name}")
        if tuple(chunk["theta"].shape) != (CHUNK_ROWS, N_THETA) \
                or tuple(chunk["total"].shape) != (CHUNK_ROWS, N_ALL_EVENTS) \
                or tuple(chunk["poly"].shape) != (CHUNK_ROWS, N_ALL_POLYGONS):
            raise RuntimeError(f"bank layout drift in {path.name}")
        theta = chunk["theta"].contiguous()
        total = chunk["total"][:, torch.as_tensor(train_event)].contiguous()
        poly = chunk["poly"][:, torch.as_tensor(train_poly)].contiguous()
        for label, tensor in (("theta", theta), ("train_total", total),
                              ("train_poly", poly)):
            array = np.ascontiguousarray(tensor.numpy())
            used.update(label.encode("ascii"))
            used.update(array.dtype.str.encode("ascii"))
            used.update(json.dumps(array.shape).encode("ascii"))
            used.update(memoryview(array).cast("B"))
        theta_blocks.append(theta)
        total_blocks.append(total)
        poly_blocks.append(poly)
    theta = torch.cat(theta_blocks)
    total = torch.cat(total_blocks)
    poly = torch.cat(poly_blocks)
    actual = {
        "file_manifest_sha256": manifest_sha,
        "used_tensor_stream_sha256": used.hexdigest(),
        "theta_float64_sha256": array_sha256(theta.numpy().astype(np.float64)),
        "train_total_float32_sha256": array_sha256(total.numpy()),
        "train_poly_float32_sha256": array_sha256(poly.numpy()),
    }
    expected = {
        "file_manifest_sha256": EXPECTED_BANK_MANIFEST_SHA256,
        "used_tensor_stream_sha256": EXPECTED_USED_TENSOR_STREAM_SHA256,
        "theta_float64_sha256": EXPECTED_THETA64_SHA256,
        "train_total_float32_sha256": EXPECTED_TRAIN_TOTAL32_SHA256,
        "train_poly_float32_sha256": EXPECTED_TRAIN_POLY32_SHA256,
    }
    if actual != expected:
        drift = {k: {"expected": expected[k], "actual": actual[k]}
                 for k in actual if actual[k] != expected[k]}
        raise RuntimeError(f"Phase29 Student bank tensor identity drift: {drift}")
    return theta, poly, total, {
        "path": str(root.resolve()), "n_files": len(files), "n_rows": len(theta),
        "layout": {"theta": list(theta.shape), "train_poly": list(poly.shape),
                   "train_total": list(total.shape)}, **actual,
    }


def student_transform() -> ParamTransform:
    return ParamTransform(N_THETA, {**UNIFORM_BOUNDS, 12: (2.0, 30.0)})


class Phase29RatioNetwork(nn.Module):
    """Interaction NRE with train-fit-only theta and observation scaling."""

    def __init__(self, events, *, d_joint: int = 96, hidden: int = 128):
        super().__init__()
        self.embedding = HierarchicalEmbedding(
            events, subset="Train", d_poly=48, d_event=64, d_out=d_joint,
            hidden=96, use_poly=True)
        self.transform = student_transform()
        self.theta_net = mlp(N_THETA, d_joint, hidden)
        self.head = mlp(4 * d_joint, 1, hidden, depth=2)
        self.register_buffer("theta_z_mean", torch.zeros(N_THETA))
        self.register_buffer("theta_z_std", torch.ones(N_THETA))
        self.d_joint = int(d_joint)
        self.hidden = int(hidden)

    def set_fit_standardisation(self, theta: torch.Tensor, poly: torch.Tensor,
                                total: torch.Tensor) -> None:
        z, _ = self.transform.forward(theta)
        self.theta_z_mean.copy_(z.mean(0))
        self.theta_z_std.copy_(z.std(0).clamp_min(1e-6))
        self.embedding.set_standardisation(poly, total)

    def theta_embedding(self, theta: torch.Tensor) -> torch.Tensor:
        z, _ = self.transform.forward(theta)
        return self.theta_net((z - self.theta_z_mean) / self.theta_z_std)

    def context(self, poly: torch.Tensor, total: torch.Tensor) -> torch.Tensor:
        return self.embedding(poly, total)

    @staticmethod
    def _interaction(theta_embedding: torch.Tensor,
                     context: torch.Tensor) -> torch.Tensor:
        return torch.cat((theta_embedding, context,
                          theta_embedding * context,
                          torch.abs(theta_embedding - context)), dim=-1)

    def log_ratio_pairs_from_context(self, theta: torch.Tensor,
                                     context: torch.Tensor) -> torch.Tensor:
        return self.head(self._interaction(
            self.theta_embedding(theta), context)).squeeze(-1)

    def log_ratio_pairs(self, theta: torch.Tensor, poly: torch.Tensor,
                        total: torch.Tensor) -> torch.Tensor:
        return self.log_ratio_pairs_from_context(theta, self.context(poly, total))

    def log_ratio_grid_from_context(self, theta_pool: torch.Tensor,
                                    context: torch.Tensor) -> torch.Tensor:
        te = self.theta_embedding(theta_pool)
        batch, pool = len(context), len(te)
        th = te[None].expand(batch, -1, -1)
        cx = context[:, None].expand(-1, pool, -1)
        interaction = self._interaction(th, cx)
        return self.head(interaction).squeeze(-1)

    def normalization_audit(self) -> dict:
        arrays = {
            "theta_z_mean": self.theta_z_mean.detach().cpu().numpy(),
            "theta_z_std": self.theta_z_std.detach().cpu().numpy(),
            "poly_x_mean": self.embedding.poly_x_mean.detach().cpu().numpy(),
            "poly_x_std": self.embedding.poly_x_std.detach().cpu().numpy(),
            "event_x_mean": self.embedding.event_x_mean.detach().cpu().numpy(),
            "event_x_std": self.embedding.event_x_std.detach().cpu().numpy(),
        }
        return {name + "_sha256": array_sha256(value)
                for name, value in arrays.items()}


def _fixed_role_logits(model: Phase29RatioNetwork, theta: torch.Tensor,
                       poly: torch.Tensor, total: torch.Tensor,
                       indices: np.ndarray, negative: np.ndarray,
                       *, device: torch.device, batch_size: int) -> tuple[np.ndarray,
                                                                            np.ndarray]:
    model.eval()
    positive, negative_score = [], []
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            idx = torch.as_tensor(indices[start:start + batch_size], device=device)
            neg = torch.as_tensor(negative[start:start + batch_size], device=device)
            context = model.context(poly[idx], total[idx])
            positive.append(model.log_ratio_pairs_from_context(
                theta[idx], context).detach().cpu())
            negative_score.append(model.log_ratio_pairs_from_context(
                theta[neg], context).detach().cpu())
    return torch.cat(positive).numpy(), torch.cat(negative_score).numpy()


def train_ratio_estimator(model: Phase29RatioNetwork, theta: torch.Tensor,
                          poly: torch.Tensor, total: torch.Tensor,
                          fit: np.ndarray, early: np.ndarray,
                          early_negative: np.ndarray, *, device: torch.device,
                          minibatch_seed: int, negative_seed: int,
                          batch_size: int = 512, lr: float = 5e-4,
                          max_epochs: int = 60, patience: int = 8,
                          verbose: bool = True) -> dict:
    """Fit one NRE; ``fit`` scaling is completed before any other role use."""

    model.set_fit_standardisation(theta[fit], poly[fit], total[fit])
    normalization = model.normalization_audit()
    model.to(device)
    theta_d, poly_d, total_d = theta.to(device), poly.to(device), total.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=3)
    order_rng = np.random.default_rng(int(minibatch_seed))
    best_loss, best_state, bad = math.inf, None, 0
    history = []

    def validation_loss() -> float:
        pos, neg = _fixed_role_logits(
            model, theta_d, poly_d, total_d, early, early_negative,
            device=device, batch_size=max(batch_size, 1024))
        logits = np.concatenate((pos, neg)).astype(np.float64)
        labels = np.concatenate((np.ones_like(pos), np.zeros_like(neg))).astype(np.float64)
        return float(np.mean(np.logaddexp(0.0, logits) - labels * logits))

    initial_validation = validation_loss()
    for epoch in range(int(max_epochs)):
        model.train()
        order = order_rng.permutation(fit)
        negative_map = deterministic_derangement(fit, int(negative_seed) + epoch)
        lookup = np.empty(N_ROWS, dtype=np.int64)
        lookup[fit] = negative_map
        loss_sum, count = 0.0, 0
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            if len(batch) < 8:
                continue
            idx = torch.as_tensor(batch, device=device)
            neg = torch.as_tensor(lookup[batch], device=device)
            context = model.context(poly_d[idx], total_d[idx])
            pos_score = model.log_ratio_pairs_from_context(theta_d[idx], context)
            neg_score = model.log_ratio_pairs_from_context(theta_d[neg], context)
            logits = torch.cat((pos_score, neg_score))
            labels = torch.cat((torch.ones_like(pos_score),
                                torch.zeros_like(neg_score)))
            loss = F.binary_cross_entropy_with_logits(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(batch)
            count += len(batch)
        val = validation_loss()
        train = loss_sum / max(count, 1)
        scheduler.step(val)
        history.append({"epoch": epoch, "train_bce": train,
                        "early_stop_bce": val,
                        "learning_rate": optimizer.param_groups[0]["lr"]})
        if val < best_loss - 1e-5:
            best_loss, bad = val, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        if verbose:
            print(f"nre epoch {epoch:03d} train={train:.5f} early={val:.5f} "
                  f"best={best_loss:.5f} bad={bad}", flush=True)
        if bad >= patience:
            break
    if best_state is None:
        raise RuntimeError("NRE training did not produce a finite checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    return {
        "initial_early_stop_bce": initial_validation,
        "best_early_stop_bce": best_loss,
        "epochs_completed": len(history), "history": history,
        "normalization": normalization,
        "normalization_fit_indices_sha256": array_sha256(fit),
        "normalization_used_validation_rows": False,
        "normalization_was_fit_before_early_stop_evaluation": True,
        "minibatch_seed": int(minibatch_seed),
        "negative_pair_seed": int(negative_seed),
    }


@dataclass(frozen=True)
class AffineCalibrator:
    intercept: float
    slope: float

    def __call__(self, logit) -> np.ndarray:
        return self.intercept + self.slope * np.asarray(logit, dtype=np.float64)


def binary_bce(logit: np.ndarray, label: np.ndarray) -> float:
    z = np.asarray(logit, dtype=np.float64)
    y = np.asarray(label, dtype=np.float64)
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def fit_affine_calibrator(logit: np.ndarray, label: np.ndarray,
                          *, max_iter: int = 100) -> AffineCalibrator:
    """Deterministic ridge-stabilised Newton fit of ``logit P(y=1)``."""

    z = np.asarray(logit, dtype=np.float64)
    y = np.asarray(label, dtype=np.float64)
    if z.ndim != 1 or y.shape != z.shape or len(z) < 20 \
            or not np.isfinite(z).all() or not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("invalid affine-calibration sample")
    design = np.column_stack((np.ones(len(z)), z))
    coefficient = np.asarray((0.0, 1.0), dtype=np.float64)
    ridge = np.diag((1e-8, 1e-8))
    for _ in range(max_iter):
        eta = design @ coefficient
        probability = np.where(eta >= 0, 1.0 / (1.0 + np.exp(-eta)),
                               np.exp(eta) / (1.0 + np.exp(eta)))
        weight = np.maximum(probability * (1.0 - probability), 1e-9)
        gradient = design.T @ (probability - y) + ridge @ coefficient
        hessian = (design.T * weight) @ design + ridge
        step = np.linalg.solve(hessian, gradient)
        old = binary_bce(eta, y)
        scale = 1.0
        while scale > 1e-6:
            proposal = coefficient - scale * step
            if binary_bce(design @ proposal, y) <= old + 1e-12:
                coefficient = proposal
                break
            scale *= 0.5
        if np.max(np.abs(scale * step)) < 1e-9:
            break
    if not np.isfinite(coefficient).all():
        raise RuntimeError("affine calibration did not converge finitely")
    return AffineCalibrator(float(coefficient[0]), float(coefficient[1]))


def _sigmoid(value: np.ndarray) -> np.ndarray:
    z = np.asarray(value, dtype=np.float64)
    return np.where(z >= 0, 1.0 / (1.0 + np.exp(-z)),
                    np.exp(z) / (1.0 + np.exp(z)))


def _auc(positive: np.ndarray, negative: np.ndarray) -> float:
    neg = np.sort(np.asarray(negative, dtype=np.float64))
    pos = np.asarray(positive, dtype=np.float64)
    below = np.searchsorted(neg, pos, side="left")
    equal = np.searchsorted(neg, pos, side="right") - below
    return float(np.mean((below + 0.5 * equal) / len(neg)))


def _logmeanexp(value: np.ndarray) -> float:
    x = np.asarray(value, dtype=np.float64)
    maximum = float(x.max())
    return maximum + math.log(float(np.exp(x - maximum).mean()))


def classifier_metrics(positive: np.ndarray, negative: np.ndarray,
                       *, bins: int = 15) -> dict:
    pos = np.asarray(positive, dtype=np.float64)
    neg = np.asarray(negative, dtype=np.float64)
    logit = np.concatenate((pos, neg))
    label = np.concatenate((np.ones(len(pos)), np.zeros(len(neg))))
    probability = _sigmoid(logit)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece, occupied = 0.0, 0
    for index in range(bins):
        member = ((probability >= edges[index])
                  & (probability < edges[index + 1] if index + 1 < bins
                     else probability <= edges[index + 1]))
        if member.any():
            occupied += 1
            ece += float(member.mean()) * abs(float(probability[member].mean())
                                              - float(label[member].mean()))
    secondary = fit_affine_calibrator(logit, label)
    return {
        "n_joint": len(pos), "n_independent": len(neg),
        "bce": binary_bce(logit, label),
        "brier": float(np.mean(np.square(probability - label))),
        "accuracy": float(np.mean((probability >= 0.5) == label)),
        "auc": _auc(pos, neg), "ece": ece, "ece_bins_occupied": occupied,
        "secondary_calibration_intercept": secondary.intercept,
        "secondary_calibration_slope": secondary.slope,
        "negative_log_mean_ratio": _logmeanexp(neg),
        "joint_log_mean_inverse_ratio": _logmeanexp(-pos),
        "absolute_logit_gt20_fraction": float(np.mean(np.abs(logit) > 20.0)),
        "logit_quantiles": {f"q{int(100*q):02d}": float(np.quantile(logit, q))
                            for q in (0.0, .01, .10, .50, .90, .99, 1.0)},
    }


def calibrated_role_logits(model: Phase29RatioNetwork, theta: torch.Tensor,
                           poly: torch.Tensor, total: torch.Tensor,
                           indices: np.ndarray, negative: np.ndarray,
                           calibrator: AffineCalibrator, *, device: torch.device,
                           batch_size: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    pos, neg = _fixed_role_logits(model, theta, poly, total, indices, negative,
                                  device=device, batch_size=batch_size)
    return calibrator(pos), calibrator(neg)


def calibrated_grid(model: Phase29RatioNetwork, theta: torch.Tensor,
                    poly: torch.Tensor, total: torch.Tensor,
                    context_indices: np.ndarray, pool_indices: np.ndarray,
                    calibrator: AffineCalibrator, *, device: torch.device,
                    context_batch: int = 4) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    pool = theta[torch.as_tensor(pool_indices, device=device)]
    grids, truth = [], []
    with torch.no_grad():
        for start in range(0, len(context_indices), context_batch):
            selected = context_indices[start:start + context_batch]
            idx = torch.as_tensor(selected, device=device)
            context = model.context(poly[idx], total[idx])
            grids.append(model.log_ratio_grid_from_context(
                pool, context).detach().cpu().numpy())
            truth.append(model.log_ratio_pairs_from_context(
                theta[idx], context).detach().cpu().numpy())
    return calibrator(np.concatenate(grids)), calibrator(np.concatenate(truth))


def _softmax_weights(log_weight: np.ndarray, axis: int = -1) -> np.ndarray:
    value = np.asarray(log_weight, dtype=np.float64)
    maximum = np.max(value, axis=axis, keepdims=True)
    weight = np.exp(value - maximum)
    return weight / weight.sum(axis=axis, keepdims=True)


def snis_diagnostics(audit_joint_logratio: np.ndarray,
                     conditional_logratio: np.ndarray,
                     betas: Iterable[float] = BETA_GRID) -> dict:
    diagonal = np.asarray(audit_joint_logratio, dtype=np.float64)
    grid = np.asarray(conditional_logratio, dtype=np.float64)
    if diagonal.ndim != 1 or grid.ndim != 2:
        raise ValueError("SNIS inputs must be diagonal vector and context/pool matrix")
    rows = []
    for beta in betas:
        beta = float(beta)
        global_weight = _softmax_weights((beta - 1.0) * diagonal)
        conditional_weight = _softmax_weights(beta * grid, axis=1)
        global_ess = float(1.0 / np.square(global_weight).sum())
        conditional_ess = 1.0 / np.square(conditional_weight).sum(axis=1)
        conditional_max = conditional_weight.max(axis=1)
        rows.append({
            "beta": beta,
            "global": {"n": len(diagonal), "ess": global_ess,
                       "relative_ess": global_ess / len(diagonal),
                       "max_weight": float(global_weight.max())},
            "conditional": {
                "n_contexts": grid.shape[0], "pool_size": grid.shape[1],
                "ess_min": float(conditional_ess.min()),
                "ess_q05": float(np.quantile(conditional_ess, .05)),
                "ess_q10": float(np.quantile(conditional_ess, .10)),
                "ess_median": float(np.median(conditional_ess)),
                "ess_mean": float(conditional_ess.mean()),
                "relative_ess_q10": float(np.quantile(
                    conditional_ess / grid.shape[1], .10)),
                "relative_ess_median": float(np.median(
                    conditional_ess / grid.shape[1])),
                "max_weight_q95": float(np.quantile(conditional_max, .95)),
                "max_weight_max": float(conditional_max.max()),
            },
        })
    return {"weights_truncated_or_clipped": False, "rows": rows}


def retrieval_metrics(truth_logratio: np.ndarray,
                      independent_grid_logratio: np.ndarray) -> dict:
    truth = np.asarray(truth_logratio, dtype=np.float64)
    grid = np.asarray(independent_grid_logratio, dtype=np.float64)
    percentile = (np.sum(grid < truth[:, None], axis=1)
                  + 0.5 * np.sum(grid == truth[:, None], axis=1)) / grid.shape[1]
    return {
        "n_contexts": len(truth), "pool_size": grid.shape[1],
        "mean_percentile": float(percentile.mean()),
        "median_percentile": float(np.median(percentile)),
        "q10_percentile": float(np.quantile(percentile, .10)),
        "q90_percentile": float(np.quantile(percentile, .90)),
        "top_10pct_fraction": float(np.mean(percentile >= .90)),
        "truth_logratio_mean": float(truth.mean()),
        "independent_logratio_mean": float(grid.mean()),
    }


def correlation_audit(first: np.ndarray, second: np.ndarray) -> dict:
    a = np.asarray(first, dtype=np.float64).reshape(-1)
    b = np.asarray(second, dtype=np.float64).reshape(-1)
    if a.shape != b.shape or len(a) < 3:
        raise ValueError("replica arrays are not aligned")
    centered = (a - a.mean()) - (b - b.mean())
    return {
        "n": len(a), "pearson": float(np.corrcoef(a, b)[0, 1]),
        "centered_rmse": float(np.sqrt(np.mean(np.square(centered)))),
        "mean_difference": float((a - b).mean()),
        "sd_first": float(a.std()), "sd_second": float(b.std()),
    }


def evaluate_release_gate(replica: list[dict], ensemble: dict,
                          stability: dict) -> dict:
    checks = {}
    for label, result in [(f"replica_{i}", value)
                          for i, value in enumerate(replica)] + [("ensemble", ensemble)]:
        metric = result["classification"]
        calibrator = result.get("calibrator", {"intercept": 0.0, "slope": 1.0})
        checks[label + "_auc"] = metric["auc"] >= GATES["classification_auc_min"]
        checks[label + "_bce"] = metric["bce"] <= GATES["classification_bce_max"]
        checks[label + "_ece"] = metric["ece"] <= GATES["classification_ece_max"]
        checks[label + "_secondary_intercept"] = abs(
            metric["secondary_calibration_intercept"]) <= GATES[
                "evaluation_calibration_intercept_abs_max"]
        checks[label + "_secondary_slope"] = GATES[
            "evaluation_calibration_slope_min"] <= metric[
                "secondary_calibration_slope"] <= GATES[
                    "evaluation_calibration_slope_max"]
        checks[label + "_ratio_normalization"] = max(
            abs(metric["negative_log_mean_ratio"]),
            abs(metric["joint_log_mean_inverse_ratio"])) <= GATES[
                "ratio_log_normalization_error_abs_max"]
        checks[label + "_not_saturated"] = metric[
            "absolute_logit_gt20_fraction"] <= GATES[
                "absolute_logit_gt20_fraction_max"]
        checks[label + "_retrieval"] = result["retrieval"][
            "mean_percentile"] >= GATES["retrieval_mean_percentile_min"]
        if label != "ensemble":
            checks[label + "_calibrator_slope"] = GATES[
                "affine_calibrator_slope_min"] <= calibrator["slope"] <= GATES[
                    "affine_calibrator_slope_max"]
            checks[label + "_calibrator_intercept"] = abs(
                calibrator["intercept"]) <= GATES[
                    "affine_calibrator_intercept_abs_max"]

    audit_stability = stability["audit_pairs"]
    grid_stability = stability["conditional_grid"]
    checks["replica_audit_correlation"] = audit_stability["pearson"] >= GATES[
        "replica_audit_logratio_correlation_min"]
    checks["replica_grid_correlation"] = grid_stability["pearson"] >= GATES[
        "replica_grid_logratio_correlation_min"]
    checks["replica_audit_centered_rmse"] = audit_stability[
        "centered_rmse"] <= GATES["replica_centered_rmse_max"]
    checks["replica_grid_centered_rmse"] = grid_stability[
        "centered_rmse"] <= GATES["replica_centered_rmse_max"]

    route_checks = {}
    for label, result in [(f"replica_{i}", value)
                          for i, value in enumerate(replica)] + [("ensemble", ensemble)]:
        rows = {row["beta"]: row for row in result["snis"]["rows"]}
        for beta in AUTHORIZATION_BETAS:
            row = rows[beta]
            prefix = f"{label}_beta_{beta:g}"
            route_checks[prefix + "_global"] = (
                row["global"]["relative_ess"] >= GATES["global_relative_ess_min"]
                and row["global"]["max_weight"] <= GATES["global_max_weight_max"])
            route_checks[prefix + "_conditional"] = (
                row["conditional"]["relative_ess_q10"] >= GATES[
                    "conditional_q10_relative_ess_min"]
                and row["conditional"]["relative_ess_median"] >= GATES[
                    "conditional_median_relative_ess_min"]
                and row["conditional"]["max_weight_q95"] <= GATES[
                    "conditional_q95_max_weight_max"])
    global_pass = all(value for key, value in route_checks.items()
                      if key.endswith("_global"))
    conditional_pass = all(value for key, value in route_checks.items()
                           if key.endswith("_conditional"))
    ratio_pass = all(checks.values())
    passed = ratio_pass and (global_pass or conditional_pass)
    return {
        "thresholds": GATES, "authorization_betas": list(AUTHORIZATION_BETAS),
        "ratio_checks": checks, "route_checks": route_checks,
        "ratio_reliability_passed": ratio_pass,
        "global_snis_passed": global_pass,
        "conditional_snis_passed": conditional_pass,
        "passed": passed,
        "decision": "GO_REVIEW_BETA_NPE" if passed else "NO_GO",
        "scope_if_passed": "independent review only; no real-outcome access",
    }


__all__ = [
    "AffineCalibrator", "AUTHORIZATION_BETAS", "BETA_GRID", "BankRoles",
    "GATES", "N_ROWS", "Phase29RatioNetwork", "SCHEMA", "array_sha256",
    "assert_dependency_locks", "calibrated_grid", "calibrated_role_logits",
    "classifier_metrics", "correlation_audit", "deterministic_derangement",
    "evaluate_release_gate", "file_sha256", "fit_affine_calibrator",
    "frozen_bank_roles", "load_locked_student_bank", "load_redacted_design",
    "retrieval_metrics", "snis_diagnostics", "train_ratio_estimator",
]
