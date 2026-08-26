"""Observation-local RF preconditioning for an existing NPE simulation bank.

This module implements only the *preconditioning* part of Kelly et al. (2026):
it maps an existing prior-predictive bank to non-negative, observation-local
weights.  It does not train an NPE and it deliberately does not implement the
RNPE denoiser.

The key constraint is that, after the forests have been fitted, the weight of a
bank row is a function of its simulated outcome summary only.  Thus

    p_w(theta, x) propto w(S(x); S(x_obs)) p(theta, x)

has the same conditional p_w(theta | x) = p(theta | x) wherever w is positive.
Uniform mixing is provided to keep every finite-bank row in support while
controlling effective sample size (ESS).

Primary method references:
  Kelly et al. (2026), https://arxiv.org/abs/2602.18004
  Wang et al. (2024), https://arxiv.org/abs/2404.13557
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import torch

from .config import LOG_OFFSET, PARAM_NAMES
from .zerohurdle import corrected_dead_event_share


T_PARAM_NAMES = tuple(PARAM_NAMES) + ("nu",)
SUMMARY_QUANTILES = (0.25, 0.50, 0.75, 0.90, 0.99)
MMI_EDGES = (6.0, 7.0, 8.0)


class SklearnUnavailable(RuntimeError):
    """Raised with an actionable message when the optional RF dependency is absent."""


def require_sklearn():
    """Return sklearn's RF class/version, or fail with a clear installation hint."""

    try:
        import sklearn
        from sklearn.ensemble import RandomForestRegressor
    except ImportError as exc:  # pragma: no cover - exercised only without sklearn
        raise SklearnUnavailable(
            "RF preconditioning requires scikit-learn. Install the NPE "
            "environment dependencies (for example `python -m pip install "
            "scikit-learn`) and rerun; no fallback weights were written."
        ) from exc
    return RandomForestRegressor, sklearn.__version__


def sha256_array(array: np.ndarray) -> str:
    """Stable SHA-256 over an array's dtype, shape, and C-order bytes."""

    a = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(a.dtype.str.encode("ascii"))
    h.update(json.dumps(a.shape).encode("ascii"))
    h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def sha256_json(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def normalize_weights(weights: np.ndarray) -> np.ndarray:
    """Validate and normalize a finite, non-negative weight vector."""

    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1 or not len(w):
        raise ValueError("weights must be a non-empty one-dimensional array")
    if not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError("weights must be finite and non-negative")
    total = float(w.sum(dtype=np.float64))
    if not total > 0:
        raise ValueError("at least one weight must be positive")
    out = w / total
    # Normalize once more to make the invariant robust to long-vector rounding.
    out /= out.sum(dtype=np.float64)
    return out


def effective_sample_size(weights: np.ndarray) -> float:
    w = normalize_weights(weights)
    return float(1.0 / np.square(w).sum(dtype=np.float64))


def uniform_mix_for_target_ess(
        weights: np.ndarray, target_ess: float,
) -> tuple[np.ndarray, float, float]:
    """Mix normalized ``weights`` with uniform mass to attain ``target_ess``.

    For ``w_rho = (1-rho)/N + rho*w``, orthogonality to the uniform vector gives

        sum(w_rho**2) = 1/N + rho**2 * (sum(w**2) - 1/N),

    so the ESS target has a closed-form solution.  If the raw weights are not
    concentrated enough to attain a requested low ESS, ``rho=1`` is returned
    and the achieved ESS is reported honestly.
    """

    w = normalize_weights(weights)
    n = len(w)
    target = float(target_ess)
    if not math.isfinite(target) or target <= 0:
        raise ValueError("target_ess must be positive and finite")
    target = min(target, float(n))
    raw_sq = float(np.square(w).sum(dtype=np.float64))
    uniform_sq = 1.0 / n
    denom = raw_sq - uniform_sq
    if target >= n or denom <= np.finfo(np.float64).eps:
        rho = 0.0
    else:
        rho_sq = (1.0 / target - uniform_sq) / denom
        rho = float(np.sqrt(np.clip(rho_sq, 0.0, 1.0)))
    # A literal rho=1 would reinstate zeros in a sparse RF proximity vector.
    # Keep an explicit (tiny) uniform component even when the requested target
    # is more concentrated than the raw forest can attain.  The returned ESS
    # records that clipping honestly.
    rho = min(rho, 1.0 - 1e-6)
    mixed = (1.0 - rho) / n + rho * w
    mixed = normalize_weights(mixed)
    return mixed, rho, effective_sample_size(mixed)


def leaf_normalized_proximity(
        bank_leaves: np.ndarray, observation_leaves: np.ndarray,
) -> np.ndarray:
    """Exact leaf-normalized RF proximity weights for one forest.

    ``bank_leaves`` has shape ``(N, B)`` and ``observation_leaves`` shape
    ``(B,)``.  Each tree contributes mass ``1 / |L_b(x_obs)|`` to the bank rows
    in the observation's leaf and zero elsewhere; contributions are averaged
    over trees.  Bootstrap multiplicities are intentionally ignored, matching
    the simplified formula in Kelly et al. (2026, Appendix B).
    """

    leaves = np.asarray(bank_leaves)
    obs = np.asarray(observation_leaves)
    if leaves.ndim != 2 or obs.shape != (leaves.shape[1],):
        raise ValueError("leaf arrays must have shapes (N, B) and (B,)")
    if leaves.shape[0] == 0 or leaves.shape[1] == 0:
        raise ValueError("leaf arrays must be non-empty")
    matches = leaves == obs[None, :]
    counts = matches.sum(axis=0, dtype=np.int64)
    if np.any(counts <= 0):
        raise ValueError("every observation leaf must contain a bank row")
    weights = (matches / counts[None, :]).mean(axis=1, dtype=np.float64)
    return normalize_weights(weights)


def observation_leaf_scores(
        query_leaves: np.ndarray, observation_leaves: np.ndarray,
        fit_leaves: np.ndarray,
) -> np.ndarray:
    """Evaluate the fitted observation-neighbourhood kernel on held-out rows.

    Unlike :func:`leaf_normalized_proximity`, these scores need not sum to one:
    leaf denominators come only from the fit partition.  Normalize them after
    aggregating all parameter forests if a held-out sampling distribution is
    needed.
    """

    q = np.asarray(query_leaves)
    obs = np.asarray(observation_leaves)
    fit = np.asarray(fit_leaves)
    if q.ndim != 2 or fit.ndim != 2 or q.shape[1] != fit.shape[1]:
        raise ValueError("query and fit leaf arrays must share their tree axis")
    if obs.shape != (fit.shape[1],):
        raise ValueError("observation leaf vector has the wrong shape")
    fit_counts = (fit == obs[None, :]).sum(axis=0, dtype=np.int64)
    if np.any(fit_counts <= 0):
        raise ValueError("every observation leaf must contain a fit row")
    return ((q == obs[None, :]) / fit_counts[None, :]).mean(
        axis=1, dtype=np.float64)


@dataclass(frozen=True)
class PilotDesign:
    """Fixed train-only outcome axes and design-derived strata."""

    train_event_global: np.ndarray
    train_poly_global: np.ndarray
    train_poly_nonempty_local: np.ndarray
    nonempty_event_local: np.ndarray
    event_log_exposure: np.ndarray
    event_exposure_bin: np.ndarray
    polygon_mmi_bin: np.ndarray
    polygon_population_bin: np.ndarray
    metadata: dict

    @property
    def n_train_events(self) -> int:
        return int(len(self.train_event_global))

    @property
    def n_train_polygons(self) -> int:
        return int(len(self.train_poly_global))

    @property
    def n_nonempty_polygons(self) -> int:
        return int(len(self.train_poly_nonempty_local))


def _quartile_bins(values: np.ndarray) -> tuple[np.ndarray, list[float]]:
    v = np.asarray(values, dtype=np.float64)
    edges = np.quantile(v, (0.25, 0.50, 0.75)).astype(np.float64)
    bins = np.searchsorted(edges, v, side="right").astype(np.int64)
    return bins, edges.tolist()


def build_pilot_design(events: Sequence) -> PilotDesign:
    """Build train-only axes and strata using design variables, never outcomes."""

    train_event_global: list[int] = []
    train_poly_global: list[int] = []
    nonempty_local: list[int] = []
    nonempty_event_local: list[int] = []
    event_exposure: list[float] = []
    polygon_mmi: list[float] = []
    polygon_population: list[float] = []

    global_poly_offset = 0
    train_poly_offset = 0
    for global_event, event in enumerate(events):
        if event.flag != "Train":
            global_poly_offset += event.n_poly
            continue
        local_event = len(train_event_global)
        train_event_global.append(global_event)
        train_poly_global.extend(
            range(global_poly_offset, global_poly_offset + event.n_poly))

        cell_mmi = torch.nan_to_num(event.haz_mmi, nan=-1e9).max(
            dim=1).values
        exposed = float(event.pop[cell_mmi >= 6.0].sum())
        event_exposure.append(math.log(exposed + LOG_OFFSET))
        for polygon, cell_index in enumerate(event.poly_cell_idx):
            if len(cell_index) == 0:
                continue
            nonempty_local.append(train_poly_offset + polygon)
            nonempty_event_local.append(local_event)
            polygon_mmi.append(float(cell_mmi[cell_index].max()))
            polygon_population.append(float(event.pop[cell_index].sum()))

        train_poly_offset += event.n_poly
        global_poly_offset += event.n_poly

    if not train_event_global or not nonempty_local:
        raise ValueError("pilot design requires train events and non-empty polygons")

    event_exposure_array = np.asarray(event_exposure, dtype=np.float64)
    event_bins, event_edges = _quartile_bins(event_exposure_array)
    polygon_log_population = np.log(
        np.maximum(np.asarray(polygon_population, dtype=np.float64), 1e-3))
    population_bins, population_edges = _quartile_bins(polygon_log_population)
    mmi_bins = np.searchsorted(
        np.asarray(MMI_EDGES), np.asarray(polygon_mmi), side="right").astype(
            np.int64)

    event_counts = np.bincount(
        np.asarray(nonempty_event_local), minlength=len(train_event_global))
    metadata = {
        "uses_test_outcomes": False,
        "event_exposure_definition": "log(sum(population where max cell MMI >= 6)+10)",
        "event_exposure_quartile_edges": event_edges,
        "event_exposure_bin_counts": np.bincount(event_bins, minlength=4).tolist(),
        "polygon_mmi_edges": list(MMI_EDGES),
        "polygon_mmi_bin_counts": np.bincount(mmi_bins, minlength=4).tolist(),
        "polygon_log_population_quartile_edges": population_edges,
        "polygon_population_bin_counts": np.bincount(
            population_bins, minlength=4).tolist(),
        "eligible_dead_events": int((event_counts >= 2).sum()),
        "nonempty_polygons_per_event": event_counts.tolist(),
    }
    return PilotDesign(
        train_event_global=np.asarray(train_event_global, dtype=np.int64),
        train_poly_global=np.asarray(train_poly_global, dtype=np.int64),
        train_poly_nonempty_local=np.asarray(nonempty_local, dtype=np.int64),
        nonempty_event_local=np.asarray(nonempty_event_local, dtype=np.int64),
        event_log_exposure=event_exposure_array,
        event_exposure_bin=event_bins,
        polygon_mmi_bin=mmi_bins,
        polygon_population_bin=population_bins,
        metadata=metadata,
    )


def _jeffreys_logit(success: np.ndarray, n: int) -> np.ndarray:
    """Finite logit of a row-wise count using Jeffreys 1/2 smoothing."""

    p = (np.asarray(success, dtype=np.float64) + 0.5) / (float(n) + 1.0)
    return np.log(p) - np.log1p(-p)


def _append(columns: list[np.ndarray], names: list[str], name: str,
            value: np.ndarray) -> None:
    v = np.asarray(value, dtype=np.float64)
    if v.ndim != 1:
        raise ValueError(f"summary {name} is not row-wise scalar")
    columns.append(v)
    names.append(name)


def compact_outcome_summaries(
        log_total: np.ndarray, log_poly: np.ndarray, design: PilotDesign,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Compute a compact deterministic train-outcome summary matrix.

    Inputs must already be restricted to the train event and train polygon
    axes described by ``design``.  Fixed strata depend only on exposure, MMI,
    and population.  The corrected dead-event statistic is imported from its
    authoritative Phase-11 implementation.
    """

    total = np.asarray(log_total, dtype=np.float64)
    poly = np.asarray(log_poly, dtype=np.float64)
    if total.ndim == 1:
        total = total[None, :]
    if poly.ndim == 1:
        poly = poly[None, :]
    if total.shape[0] != poly.shape[0]:
        raise ValueError("total and polygon batches must have equal row counts")
    if total.shape[1] != design.n_train_events:
        raise ValueError("total input does not match the train-event design")
    if poly.shape[1] != design.n_train_polygons:
        raise ValueError("polygon input does not match the train-polygon design")
    if not np.isfinite(total).all() or not np.isfinite(poly).all():
        raise ValueError("pilot summaries require finite log outcomes")

    columns: list[np.ndarray] = []
    names: list[str] = []
    n_rows = total.shape[0]

    # Event-total distribution on the project's log(y+10) scale.
    _append(columns, names, "total_log_mean", total.mean(axis=1))
    _append(columns, names, "total_log_sd", total.std(axis=1))
    total_q = np.quantile(total, SUMMARY_QUANTILES, axis=1)
    for k, q in enumerate(SUMMARY_QUANTILES):
        _append(columns, names, f"total_log_q{int(round(100*q)):02d}", total_q[k])
    _append(columns, names, "total_log_max", total.max(axis=1))
    total_count = np.maximum(np.exp(total) - LOG_OFFSET, 0.0)
    _append(columns, names, "total_zero_logit",
            _jeffreys_logit((total_count < 0.5).sum(axis=1), total.shape[1]))

    # Remove fixed exposure scale, then summarize globally and within fixed
    # design-only event-exposure quartiles.
    event_log_rate = total - design.event_log_exposure[None, :]
    _append(columns, names, "event_lograte_mean", event_log_rate.mean(axis=1))
    _append(columns, names, "event_lograte_sd", event_log_rate.std(axis=1))
    _append(columns, names, "event_lograte_q50",
            np.quantile(event_log_rate, 0.50, axis=1))
    _append(columns, names, "event_lograte_q90",
            np.quantile(event_log_rate, 0.90, axis=1))
    for stratum in range(4):
        mask = design.event_exposure_bin == stratum
        if not np.any(mask):
            raise ValueError(f"empty event-exposure stratum {stratum}")
        _append(columns, names, f"event_exposure_q{stratum + 1}_lograte_mean",
                event_log_rate[:, mask].mean(axis=1))

    # Polygon summaries exclude structurally empty polygons.  Their permanent
    # zeros are design facts, not evidence for an observation-local region.
    nonempty = design.train_poly_nonempty_local
    poly_ne = poly[:, nonempty]
    _append(columns, names, "poly_log_mean", poly_ne.mean(axis=1))
    _append(columns, names, "poly_log_sd", poly_ne.std(axis=1))
    poly_q = np.quantile(poly_ne, SUMMARY_QUANTILES, axis=1)
    for k, q in enumerate(SUMMARY_QUANTILES):
        _append(columns, names, f"poly_log_q{int(round(100*q)):02d}", poly_q[k])
    _append(columns, names, "poly_log_max", poly_ne.max(axis=1))
    poly_count = np.maximum(np.exp(poly_ne) - LOG_OFFSET, 0.0)
    _append(columns, names, "poly_zero_logit",
            _jeffreys_logit((poly_count < 0.5).sum(axis=1), poly_ne.shape[1]))
    _append(columns, names, "poly_gt100_logit",
            _jeffreys_logit((poly_count > 100.0).sum(axis=1), poly_ne.shape[1]))

    mmi_labels = ("lt6", "6to7", "7to8", "ge8")
    for stratum, label in enumerate(mmi_labels):
        mask = design.polygon_mmi_bin == stratum
        if not np.any(mask):
            raise ValueError(f"empty polygon MMI stratum {label}")
        _append(columns, names, f"poly_mmi_{label}_log_mean",
                poly_ne[:, mask].mean(axis=1))
        _append(columns, names, f"poly_mmi_{label}_zero_logit",
                _jeffreys_logit((poly_count[:, mask] < 0.5).sum(axis=1),
                                 int(mask.sum())))

    for stratum in range(4):
        mask = design.polygon_population_bin == stratum
        if not np.any(mask):
            raise ValueError(f"empty polygon-population stratum {stratum}")
        _append(columns, names, f"poly_population_q{stratum + 1}_log_mean",
                poly_ne[:, mask].mean(axis=1))

    dead = corrected_dead_event_share(
        torch.as_tensor(poly, dtype=torch.float32),
        torch.as_tensor(
            np.isin(np.arange(poly.shape[1]), nonempty), dtype=torch.bool),
        torch.as_tensor(design.nonempty_event_local, dtype=torch.long),
        n_events=design.n_train_events,
    ).cpu().numpy()
    _append(columns, names, "dead_event_share", dead)

    matrix = np.column_stack(columns)
    if matrix.shape != (n_rows, len(names)) or not np.isfinite(matrix).all():
        raise ValueError("non-finite or malformed compact pilot summaries")
    if len(set(names)) != len(names):
        raise AssertionError("pilot summary names must be unique")
    return matrix, tuple(names)


def fit_standardizer(
        summaries: np.ndarray, fit_index: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Fit ordinary mean/SD standardization on the fit split only."""

    x = np.asarray(summaries, dtype=np.float64)
    idx = np.asarray(fit_index, dtype=np.int64)
    mean = x[idx].mean(axis=0)
    scale = x[idx].std(axis=0)
    constant = np.flatnonzero(scale < 1e-10).tolist()
    scale[scale < 1e-10] = 1.0
    return mean, scale, constant


def fit_rf_proximity_weights(
        summaries_z: np.ndarray, theta: np.ndarray, observation_z: np.ndarray,
        fit_index: np.ndarray, validation_index: np.ndarray, *,
        n_estimators: int = 800, max_depth: int = 10,
        min_samples_leaf: int = 40, random_seed: int = 260218004,
        n_jobs: int = -1,
        progress: Callable[[str], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[dict], str]:
    """Fit per-parameter forests and return exact fit/validation proximities."""

    RandomForestRegressor, sklearn_version = require_sklearn()
    x = np.asarray(summaries_z, dtype=np.float64)
    th = np.asarray(theta, dtype=np.float64)
    obs = np.asarray(observation_z, dtype=np.float64)
    fit = np.asarray(fit_index, dtype=np.int64)
    val = np.asarray(validation_index, dtype=np.int64)
    if x.ndim != 2 or th.ndim != 2 or x.shape[0] != th.shape[0]:
        raise ValueError("summaries and theta must be aligned matrices")
    if obs.shape != (x.shape[1],):
        raise ValueError("observation summary has the wrong shape")
    if len(fit) == 0 or len(val) == 0:
        raise ValueError("fit and validation partitions must both be non-empty")
    if n_estimators <= 0 or min_samples_leaf <= 0:
        raise ValueError("forest size and minimum leaf size must be positive")

    raw_fit = np.zeros(len(fit), dtype=np.float64)
    raw_val = np.zeros(len(val), dtype=np.float64)
    forest_audit: list[dict] = []
    theta_fit = th[fit]
    theta_mean = theta_fit.mean(axis=0)
    theta_scale = theta_fit.std(axis=0)
    theta_scale[theta_scale < 1e-12] = 1.0

    for parameter in range(th.shape[1]):
        name = T_PARAM_NAMES[parameter] if parameter < len(T_PARAM_NAMES) \
            else f"theta_{parameter}"
        if progress is not None:
            progress(f"RF {parameter + 1}/{th.shape[1]}: {name}")
        forest = RandomForestRegressor(
            n_estimators=int(n_estimators), max_depth=int(max_depth),
            min_samples_leaf=int(min_samples_leaf), max_features=None,
            bootstrap=True, oob_score=False, n_jobs=int(n_jobs),
            random_state=int(random_seed + 1009 * parameter),
        )
        response = (theta_fit[:, parameter] - theta_mean[parameter]) \
            / theta_scale[parameter]
        forest.fit(x[fit], response)
        fit_leaves = forest.apply(x[fit]).astype(np.int64, copy=False)
        obs_leaves = forest.apply(obs[None, :])[0].astype(
            np.int64, copy=False)
        val_leaves = forest.apply(x[val]).astype(np.int64, copy=False)
        one_fit = leaf_normalized_proximity(fit_leaves, obs_leaves)
        one_val = observation_leaf_scores(val_leaves, obs_leaves, fit_leaves)
        raw_fit += one_fit / th.shape[1]
        raw_val += one_val / th.shape[1]
        leaf_sizes = (fit_leaves == obs_leaves[None, :]).sum(axis=0)
        forest_audit.append({
            "parameter": name,
            "random_seed": int(random_seed + 1009 * parameter),
            "observation_leaf_size_min": int(leaf_sizes.min()),
            "observation_leaf_size_median": float(np.median(leaf_sizes)),
            "observation_leaf_size_max": int(leaf_sizes.max()),
            "fit_weight_ess": effective_sample_size(one_fit),
            "fit_weight_max": float(one_fit.max()),
            "validation_positive_fraction": float(np.mean(one_val > 0)),
        })

    raw_fit = normalize_weights(raw_fit)
    if not np.any(raw_val > 0):
        raise RuntimeError(
            "no validation row shares an observation leaf; the RF neighbourhood "
            "is too narrow for honest local validation")
    raw_val = normalize_weights(raw_val)
    return raw_fit, raw_val, forest_audit, sklearn_version


def rms_summary_distance(summaries_z: np.ndarray,
                         observation_z: np.ndarray) -> np.ndarray:
    x = np.asarray(summaries_z, dtype=np.float64)
    obs = np.asarray(observation_z, dtype=np.float64)
    return np.sqrt(np.square(x - obs[None, :]).mean(axis=1))


def weighted_quantile(values: np.ndarray, weights: np.ndarray,
                      probabilities: Iterable[float]) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    w = normalize_weights(weights)
    p = np.asarray(tuple(probabilities), dtype=np.float64)
    if v.shape != w.shape or np.any((p < 0) | (p > 1)):
        raise ValueError("weighted quantile inputs have incompatible shapes")
    order = np.argsort(v, kind="mergesort")
    cumulative = np.cumsum(w[order])
    cumulative[-1] = 1.0
    return np.interp(p, cumulative, v[order])


def quantile_dict(values: np.ndarray,
                  probabilities=(0.0, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0)) -> dict:
    q = np.quantile(np.asarray(values, dtype=np.float64), probabilities)
    return {f"q{int(round(100*p)):02d}": float(v)
            for p, v in zip(probabilities, q)}


def theta_shift_audit(theta: np.ndarray, fit_index: np.ndarray,
                      weights: np.ndarray) -> list[dict]:
    th = np.asarray(theta, dtype=np.float64)[np.asarray(fit_index)]
    w = normalize_weights(weights)
    baseline_mean = th.mean(axis=0)
    baseline_sd = th.std(axis=0)
    weighted_mean = np.sum(w[:, None] * th, axis=0)
    weighted_sd = np.sqrt(np.sum(w[:, None] * np.square(
        th - weighted_mean[None, :]), axis=0))
    scale = np.where(baseline_sd > 1e-12, baseline_sd, 1.0)
    out = []
    for j in range(th.shape[1]):
        name = T_PARAM_NAMES[j] if j < len(T_PARAM_NAMES) else f"theta_{j}"
        out.append({
            "parameter": name,
            "unweighted_mean": float(baseline_mean[j]),
            "unweighted_sd": float(baseline_sd[j]),
            "weighted_mean": float(weighted_mean[j]),
            "weighted_sd": float(weighted_sd[j]),
            "mean_shift_in_unweighted_sd": float(
                (weighted_mean[j] - baseline_mean[j]) / scale[j]),
        })
    return out


def split_indices(n_rows: int, validation_fraction: float,
                  seed: int) -> tuple[np.ndarray, np.ndarray]:
    if n_rows < 2:
        raise ValueError("at least two bank rows are needed")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must lie strictly between zero and one")
    rng = np.random.default_rng(int(seed))
    order = rng.permutation(n_rows)
    n_validation = int(round(validation_fraction * n_rows))
    n_validation = min(max(n_validation, 1), n_rows - 1)
    validation = np.sort(order[:n_validation])
    fit = np.sort(order[n_validation:])
    return fit.astype(np.int64), validation.astype(np.int64)


def bank_chunk_files(bank_dir: Path | str, max_sims: int | None = None,
                     chunk_size: int = 512) -> list[Path]:
    root = Path(bank_dir)
    files = sorted(root.glob("chunk_*.pt"))
    if max_sims is not None:
        files = files[: (int(max_sims) + chunk_size - 1) // chunk_size]
    if not files:
        raise FileNotFoundError(f"no simulation chunks found in {root}")
    return files


def load_bank_pilot_arrays(
        bank_dir: Path | str, design: PilotDesign, max_sims: int | None = 61_440,
        progress: Callable[[str], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], dict]:
    """Load only theta/train outcomes chunkwise and compute compact summaries."""

    files = bank_chunk_files(bank_dir, max_sims=max_sims)
    theta_chunks: list[np.ndarray] = []
    summary_chunks: list[np.ndarray] = []
    names: tuple[str, ...] | None = None
    used_hash = hashlib.sha256()
    file_manifest = []
    n_loaded = 0
    for file_number, path in enumerate(files):
        chunk = torch.load(path, weights_only=True, map_location="cpu")
        missing = {"theta", "total", "poly"} - set(chunk)
        if missing:
            raise ValueError(f"{path} is missing bank fields {sorted(missing)}")
        remaining = None if max_sims is None else int(max_sims) - n_loaded
        take = len(chunk["theta"]) if remaining is None else min(
            len(chunk["theta"]), remaining)
        if take <= 0:
            break
        theta = chunk["theta"][:take].cpu().numpy()
        total = chunk["total"][:take, design.train_event_global].cpu().numpy()
        poly = chunk["poly"][:take, design.train_poly_global].cpu().numpy()
        summary, chunk_names = compact_outcome_summaries(total, poly, design)
        if names is None:
            names = chunk_names
        elif names != chunk_names:
            raise AssertionError("summary schema changed between chunks")
        theta_chunks.append(np.asarray(theta, dtype=np.float64))
        summary_chunks.append(summary)
        for label, value in (("theta", theta), ("train_total", total),
                             ("train_poly", poly)):
            a = np.ascontiguousarray(value)
            used_hash.update(label.encode("ascii"))
            used_hash.update(a.dtype.str.encode("ascii"))
            used_hash.update(json.dumps(a.shape).encode("ascii"))
            used_hash.update(memoryview(a).cast("B"))
        stat = path.stat()
        file_manifest.append({"name": path.name, "size": int(stat.st_size)})
        n_loaded += take
        if progress is not None and (file_number + 1) % 10 == 0:
            progress(f"summaries: {n_loaded} bank rows")
        if max_sims is not None and n_loaded >= int(max_sims):
            break
    theta_all = np.concatenate(theta_chunks, axis=0)
    summary_all = np.concatenate(summary_chunks, axis=0)
    if max_sims is not None and len(theta_all) != int(max_sims):
        raise ValueError(
            f"requested {max_sims} simulations but loaded {len(theta_all)}")
    if theta_all.shape[1] != len(T_PARAM_NAMES):
        raise ValueError(
            f"Student-t bank must have {len(T_PARAM_NAMES)} parameters, got "
            f"{theta_all.shape[1]}")
    provenance = {
        "bank_dir": str(Path(bank_dir).resolve()),
        "n_files": len(file_manifest),
        "n_rows": int(len(theta_all)),
        "file_manifest": file_manifest,
        "file_manifest_sha256": sha256_json(file_manifest),
        "used_tensor_stream_sha256": used_hash.hexdigest(),
        "theta_sha256": sha256_array(theta_all),
        "summary_sha256": sha256_array(summary_all),
    }
    return theta_all, summary_all, names or (), provenance
