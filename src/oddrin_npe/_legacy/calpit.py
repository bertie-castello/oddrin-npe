"""Train-only Phase-16 forecast firewall and bounded beta recalibration.

The helpers here contain no dataset loader and cannot access test outcomes.
Callers explicitly supply legacy Event objects.  ``EventLOOFirewall`` enforces
the important ordering invariant within each event forecast session:

1. build a context while refusing access to the held-out event's outcome;
2. atomically persist and hash its forecast;
3. only then release that held-out train label for PIT/score computation.

The calibration family is the bounded beta CDF H(u; a,b), a,b in [0.25,4].
It contains identity exactly at a=b=1.  Cross-fitting is handled by the stage-2
gate script; this module only supplies deterministic fitting and proper CRPS.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import betainc, betaln

from .config import LOG_OFFSET


BETA_LOWER = 0.25
BETA_UPPER = 4.0
TWCRPS_THRESHOLD_COUNT = 100


def file_sha256(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path | str, value: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    os.replace(temporary, path)


def atomic_npz(path: Path | str, **arrays) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


class EventLOOFirewall:
    """Stateful per-event ordering guard over train outcomes.

    Outcome-bearing objects have necessarily been deserialized by the legacy
    loader.  The guarantee is therefore about direct numeric field reference
    and use in the active forecast session, not about bytes being absent from
    process memory.  Other train-event labels are valid LOO context; test-event
    numeric fields are never referenced.
    """

    def __init__(self, events: Sequence) -> None:
        self.events = list(events)
        self.train_global = [index for index, event in enumerate(events)
                             if event.flag == "Train"]
        self._heldout = None
        self._context_reads: list[int] = []
        self._persisted: dict | None = None

    @property
    def n_train(self) -> int:
        return len(self.train_global)

    def begin(self, heldout_train_local: int) -> None:
        if not 0 <= int(heldout_train_local) < self.n_train:
            raise IndexError("held-out train-event index is out of range")
        self._heldout = int(heldout_train_local)
        self._context_reads = []
        self._persisted = None

    def _active(self) -> int:
        if self._heldout is None:
            raise RuntimeError("begin() must start an event forecast session")
        return self._heldout

    def build_context(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        heldout = self._active()
        totals, polygons = [], []
        observed = torch.ones(self.n_train, dtype=torch.bool)
        observed[heldout] = False
        for local, global_index in enumerate(self.train_global):
            event = self.events[global_index]
            polygon_count = len(event.poly_cell_idx)  # fixed design only
            if local == heldout:
                totals.append(torch.tensor(float(np.log(LOG_OFFSET))))
                polygons.append(torch.full(
                    (polygon_count,), float(np.log(LOG_OFFSET))))
                continue
            # Direct numeric outcome access is confined to non-heldout train
            # events, which are precisely the valid LOO conditioning set.
            totals.append(torch.log(torch.as_tensor(
                float(event.total_mort), dtype=torch.float32) + LOG_OFFSET))
            polygon_value = torch.as_tensor(event.poly_obs, dtype=torch.float32)
            if len(polygon_value) != polygon_count:
                raise ValueError("polygon outcome/design length mismatch")
            polygons.append(torch.log(polygon_value + LOG_OFFSET))
            self._context_reads.append(local)
        if heldout in self._context_reads:
            raise AssertionError("held-out outcome was referenced in LOO context")
        if len(self._context_reads) != self.n_train - 1:
            raise AssertionError("LOO context did not read exactly E-1 train labels")
        return torch.cat(polygons), torch.stack(totals), observed

    def accept_persisted_forecast(
            self, path: Path | str, *, expected_event_id: int,
            expected_checkpoint_sha256: str,
    ) -> dict:
        """Validate an atomically visible forecast before unlocking the label."""

        heldout = self._active()
        path = Path(path)
        if not path.is_file() or path.suffix != ".npz":
            raise RuntimeError("held-out label remains locked: forecast is absent")
        with np.load(path, allow_pickle=False) as artifact:
            local = int(artifact["heldout_train_local"])
            event_id = int(artifact["event_id"])
            checkpoint = str(artifact["checkpoint_sha256"].item())
            complete = bool(artifact["forecast_complete"].item())
        if local != heldout or event_id != int(expected_event_id):
            raise RuntimeError("held-out label remains locked: forecast identity mismatch")
        if checkpoint != expected_checkpoint_sha256 or not complete:
            raise RuntimeError("held-out label remains locked: forecast provenance mismatch")
        self._persisted = {
            "path": str(path), "sha256": file_sha256(path),
            "heldout_train_local": heldout, "event_id": event_id,
            "checkpoint_sha256": checkpoint,
        }
        return dict(self._persisted)

    def release_heldout_label(self) -> tuple[float, np.ndarray, dict]:
        heldout = self._active()
        if self._persisted is None:
            raise RuntimeError(
                "held-out label access denied until forecast is persisted and verified")
        event = self.events[self.train_global[heldout]]
        # This is the first direct numeric reference to this label in the
        # active session.  It occurs after accept_persisted_forecast().
        total = float(event.total_mort)
        polygon = torch.as_tensor(event.poly_obs).detach().cpu().numpy().copy()
        if len(polygon) != len(event.poly_cell_idx):
            raise ValueError("held-out polygon outcome/design length mismatch")
        audit = {
            "forecast_persisted_before_heldout_numeric_field_reference": True,
            "forecast": dict(self._persisted),
            "context_train_event_local_indices": self._context_reads,
            "heldout_train_event_local": heldout,
            "test_outcome_fields_referenced": False,
            "legacy_outcome_bearing_objects_were_deserialized": True,
        }
        return total, polygon, audit


def randomized_pit(
        predictive: np.ndarray, observed: np.ndarray | float,
        generator: np.random.Generator,
) -> np.ndarray:
    """Finite-ensemble randomized ranks, valid for discrete predictive laws."""

    sample = np.asarray(predictive, dtype=np.float64)
    value = np.asarray(observed, dtype=np.float64)
    if sample.ndim == 1:
        sample = sample[:, None]
    value = value.reshape(-1)
    if sample.shape[0] < 1 or sample.shape[1] != len(value):
        raise ValueError("predictive and observed dimensions differ")
    if not np.isfinite(sample).all() or not np.isfinite(value).all():
        raise ValueError("randomized PIT requires finite predictive values and labels")
    less = (sample < value[None, :]).sum(axis=0)
    equal = (sample == value[None, :]).sum(axis=0)
    # Include the observed member itself among the randomized tie block.  This
    # is a randomized rank in {0,...,M}/(M+1), not a plug-in continuous PIT.
    result = (less + generator.random(len(value)) * (equal + 1)) / (len(sample) + 1)
    return np.clip(result, 1e-6, 1 - 1e-6)


def beta_cdf(u: np.ndarray, a: float, b: float) -> np.ndarray:
    if not np.isfinite(a) or not np.isfinite(b) or a <= 0 or b <= 0:
        raise ValueError("beta-map shape parameters must be finite and positive")
    value = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    return betainc(float(a), float(b), value)


def fit_beta_map(
        pits: np.ndarray, weights: np.ndarray | None = None,
        *, lower: float = BETA_LOWER, upper: float = BETA_UPPER,
) -> dict:
    """Weighted bounded beta MLE; identity is exactly nested at (1,1)."""

    value = np.clip(np.asarray(pits, dtype=np.float64).reshape(-1), 1e-6, 1 - 1e-6)
    if len(value) < 10 or not np.isfinite(value).all():
        raise ValueError("beta calibration requires at least ten finite PITs")
    if not (0 < lower <= 1 <= upper) or not np.isfinite([lower, upper]).all():
        raise ValueError("beta bounds must be finite, positive, and contain identity")
    if weights is None:
        weight = np.full(len(value), 1 / len(value), dtype=np.float64)
    else:
        weight = np.asarray(weights, dtype=np.float64).reshape(-1)
        if len(weight) != len(value) or not np.isfinite(weight).all() \
                or np.any(weight < 0) or weight.sum() <= 0:
            raise ValueError("invalid beta calibration weights")
        weight = weight / weight.sum()
    log_bounds = (float(np.log(lower)), float(np.log(upper)))

    def objective(log_ab):
        a, b = np.exp(log_ab)
        log_density = ((a - 1) * np.log(value)
                       + (b - 1) * np.log1p(-value) - betaln(a, b))
        return -float(np.dot(weight, log_density))

    result = minimize(
        objective, np.zeros(2), method="L-BFGS-B",
        bounds=[log_bounds, log_bounds], options={"maxiter": 500, "ftol": 1e-12})
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError(f"bounded beta fit failed: {result.message}")
    a, b = np.exp(result.x)
    return {
        "family": "beta_cdf", "a": float(a), "b": float(b),
        "lower_bound": float(lower), "upper_bound": float(upper),
        "identity_nested_at": {"a": 1.0, "b": 1.0},
        "weighted_negative_log_likelihood": float(result.fun),
        "n_pits": int(len(value)), "optimizer": "L-BFGS-B",
        "converged": True,
    }


def beta_ensemble_weights(n: int, mapping: dict) -> np.ndarray:
    if n < 2:
        raise ValueError("at least two predictive draws are required")
    boundary = np.linspace(0.0, 1.0, int(n) + 1)
    cdf = beta_cdf(boundary, mapping["a"], mapping["b"])
    weight = np.diff(cdf)
    weight = np.maximum(weight, 0.0)
    total = weight.sum()
    if not np.isfinite(weight).all() or not np.isfinite(total) or total <= 0:
        raise ValueError("beta map produced invalid ensemble masses")
    weight /= total
    return weight


def weighted_crps(
        predictive: np.ndarray, observed: float,
        weights: np.ndarray | None = None,
) -> float:
    """Exact empirical CRPS; arbitrary fixed nonnegative ensemble weights."""

    sample = np.asarray(predictive, dtype=np.float64).reshape(-1)
    if len(sample) < 2 or not np.isfinite(sample).all() or not np.isfinite(observed):
        raise ValueError("CRPS requires finite observation and >=2 finite draws")
    order = np.argsort(sample, kind="stable")
    x = sample[order]
    if weights is None:
        weight = np.full(len(x), 1 / len(x))
    else:
        weight = np.asarray(weights, dtype=np.float64).reshape(-1)[order]
        if len(weight) != len(x) or not np.isfinite(weight).all() \
                or np.any(weight < 0) or weight.sum() <= 0:
            raise ValueError("invalid CRPS weights")
        weight = weight / weight.sum()
    previous = np.cumsum(weight) - weight
    first = np.dot(weight, np.abs(x - float(observed)))
    half_pairwise = np.dot(weight * x, 2 * previous + weight - 1)
    return float(first - half_pairwise)


def transformed_crps(
        predictive: np.ndarray, observed: float, mapping: dict,
) -> float:
    sample = np.asarray(predictive, dtype=np.float64).reshape(-1)
    order = np.argsort(sample, kind="stable")
    x = sample[order]
    weight = beta_ensemble_weights(len(x), mapping)
    # beta_ensemble_weights are masses assigned in ascending quantile order.
    return weighted_crps(x, observed, weight)


def transformed_zero_brier(
        predictive_count: np.ndarray, observed_count: float, mapping: dict,
) -> float:
    """Brier score for Y=0 under G(y)=H(F(y)); counts are nonnegative."""

    count = np.asarray(predictive_count).reshape(-1)
    base_probability = float(np.mean(count <= 0))
    calibrated_probability = float(beta_cdf(
        np.asarray([base_probability]), mapping["a"], mapping["b"])[0])
    target = float(float(observed_count) == 0.0)
    return float((calibrated_probability - target) ** 2)


def marginal_compound_score(
        predictive_count: np.ndarray, observed_count: float, mapping: dict,
) -> dict:
    """Preregistered CRPS + twCRPS@100 + 0.25 Brier(Y=0)."""

    count = np.asarray(predictive_count, dtype=np.float64).reshape(-1)
    observed = float(observed_count)
    if np.any(count < 0) or observed < 0:
        raise ValueError("death-count scores require nonnegative counts")
    log_count = np.log(count + LOG_OFFSET)
    log_observed = float(np.log(observed + LOG_OFFSET))
    crps = transformed_crps(log_count, log_observed, mapping)
    threshold = float(np.log(TWCRPS_THRESHOLD_COUNT + LOG_OFFSET))
    twcrps = transformed_crps(
        np.maximum(log_count, threshold), max(log_observed, threshold), mapping)
    brier_zero = transformed_zero_brier(count, observed, mapping)
    return {
        "compound": float(crps + twcrps + 0.25 * brier_zero),
        "crps": crps, "twcrps_at_100": twcrps,
        "brier_y_equals_zero": brier_zero,
        "fixed_weights": {"crps": 1.0, "twcrps_at_100": 1.0,
                          "brier_y_equals_zero": 0.25},
    }


def event_equal_compound_score(
        total_predictive: np.ndarray, polygon_predictive: np.ndarray,
        total_observed: float, polygon_observed: np.ndarray,
        *, total_mapping: dict, polygon_mapping: dict,
        polygon_keep: np.ndarray | None = None,
) -> dict:
    """Event score with equal total and within-event polygon components.

    Each marginal component is the preregistered
    CRPS + twCRPS@100 + 0.25*Brier(Y=0).  CRPS is evaluated on log(count+10),
    twCRPS uses the fixed count threshold 100, and zero Brier uses count scale.
    """

    polygon_predictive = np.asarray(polygon_predictive)
    polygon_observed = np.asarray(polygon_observed).reshape(-1)
    if polygon_predictive.ndim != 2 \
            or polygon_predictive.shape[1] != len(polygon_observed):
        raise ValueError("polygon predictive/observation shape mismatch")
    if polygon_keep is None:
        keep = np.ones(len(polygon_observed), dtype=bool)
    else:
        raw_keep = np.asarray(polygon_keep)
        if raw_keep.shape != (len(polygon_observed),) \
                or not np.issubdtype(raw_keep.dtype, np.bool_):
            raise ValueError("polygon_keep must be a boolean vector matching polygons")
        keep = raw_keep.astype(bool, copy=False)
    if not keep.any():
        raise ValueError("event has no scored polygons")
    total_score = marginal_compound_score(
        total_predictive, total_observed, total_mapping)
    polygon_scores = [marginal_compound_score(
        polygon_predictive[:, column], polygon_observed[column], polygon_mapping)
        for column in np.flatnonzero(keep)]
    polygon_score = {
        key: float(np.mean([score[key] for score in polygon_scores]))
        for key in ("compound", "crps", "twcrps_at_100", "brier_y_equals_zero")}
    return {
        "compound": float(
            0.5 * total_score["compound"] + 0.5 * polygon_score["compound"]),
        "total_component": total_score,
        "mean_polygon_component": polygon_score,
        "fixed_total_polygon_weights": {
            "total": 0.5, "within_event_nonempty_polygon_mean": 0.5},
        "marginal_score": "CRPS + twCRPS@100 + 0.25*Brier(Y=0)",
        "crps_scale": "log(deaths+10)",
        "twcrps_threshold_count": TWCRPS_THRESHOLD_COUNT,
        "n_scored_polygons": int(keep.sum()),
    }


IDENTITY_BETA_MAP = {
    "family": "beta_cdf", "a": 1.0, "b": 1.0,
    "lower_bound": BETA_LOWER, "upper_bound": BETA_UPPER,
    "identity": True,
}


def preregistered_event_gate(
        event_results: Sequence[dict], *, bootstrap_seed: int = 260_815,
        bootstrap_replicates: int = 10_000,
) -> dict:
    """Apply the frozen paired-event Phase-16 beta-vs-identity gate."""

    if len(event_results) < 10 or bootstrap_replicates < 1_000:
        raise ValueError("event gate requires >=10 events and >=1000 replicates")

    def block_delta(row, block, key="compound"):
        return (row["crossfit_beta"][block][key]
                - row["identity"][block][key])

    total_delta = np.asarray([
        block_delta(row, "total_component") for row in event_results])
    polygon_delta = np.asarray([
        block_delta(row, "mean_polygon_component") for row in event_results])
    compound_delta = 0.5 * (total_delta + polygon_delta)
    if not np.isfinite(total_delta).all() or not np.isfinite(polygon_delta).all():
        raise ValueError("event gate received non-finite score deltas")
    generator = np.random.default_rng(int(bootstrap_seed))
    bootstrap_index = generator.integers(
        0, len(event_results),
        size=(int(bootstrap_replicates), len(event_results)))
    total_upper = float(np.quantile(total_delta[bootstrap_index].mean(1), 0.90))
    polygon_upper = float(np.quantile(
        polygon_delta[bootstrap_index].mean(1), 0.90))

    def mean_component_delta(block, key):
        return float(np.mean([
            block_delta(row, block, key) for row in event_results]))

    total_crps_delta = mean_component_delta("total_component", "crps")
    polygon_crps_delta = mean_component_delta("mean_polygon_component", "crps")
    polygon_brier_delta = mean_component_delta(
        "mean_polygon_component", "brier_y_equals_zero")
    total_tw_delta = mean_component_delta("total_component", "twcrps_at_100")
    polygon_tw_delta = mean_component_delta(
        "mean_polygon_component", "twcrps_at_100")
    tail_average_delta = float(0.5 * (total_tw_delta + polygon_tw_delta))
    conditions = {
        "total_block_one_sided_90_upper_below_zero": total_upper < 0,
        "polygon_block_one_sided_90_upper_below_zero": polygon_upper < 0,
        "point_total_crps_non_worse": total_crps_delta <= 0,
        "point_event_equal_polygon_crps_non_worse": polygon_crps_delta <= 0,
        "point_polygon_zero_brier_strictly_lower": polygon_brier_delta < 0,
        "point_half_total_plus_polygon_twcrps_strictly_lower": tail_average_delta < 0,
    }
    return {
        "beta_selected": bool(all(conditions.values())),
        "selection_conditions": conditions,
        "event_cluster_bootstrap": {
            "seed": int(bootstrap_seed),
            "replicates": int(bootstrap_replicates),
            "resampling_unit": "whole train event",
            "mean_beta_minus_identity": float(compound_delta.mean()),
            "total_block_mean_delta": float(total_delta.mean()),
            "total_block_one_sided_90_percent_upper": total_upper,
            "polygon_block_mean_delta": float(polygon_delta.mean()),
            "polygon_block_one_sided_90_percent_upper": polygon_upper,
            "paired_resample_indices_for_total_and_polygon": True,
        },
        "point_constraints": {
            "total_crps_delta": total_crps_delta,
            "event_equal_polygon_crps_delta": polygon_crps_delta,
            "event_equal_polygon_zero_brier_delta": polygon_brier_delta,
            "total_twcrps_delta": total_tw_delta,
            "event_equal_polygon_twcrps_delta": polygon_tw_delta,
            "half_total_plus_polygon_twcrps_delta": tail_average_delta,
        },
    }
