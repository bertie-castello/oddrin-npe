"""Standalone numerical helpers for the one-shot Phase-16 finalizer."""

from __future__ import annotations

import hashlib
import json
from typing import Sequence

import numpy as np
from scipy.special import betainc, betaincinv


def array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(json.dumps(array.shape).encode("ascii"))
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def integer_counts(value: np.ndarray) -> np.ndarray:
    array = np.asarray(value)
    rounded = np.rint(array)
    if not np.isfinite(array).all() or np.any(rounded < 0) \
            or np.max(np.abs(array.astype(np.float64) - rounded), initial=0) > 0:
        raise ValueError("predictive values are not finite nonnegative integer counts")
    return rounded.astype(np.int64)


def beta_rank_weights(n: int, mapping: dict) -> np.ndarray:
    if int(n) < 2:
        raise ValueError("rank weights need at least two draws")
    a, b = float(mapping["a"]), float(mapping["b"])
    if not np.isfinite([a, b]).all() or a <= 0 or b <= 0:
        raise ValueError("rank-map parameters must be finite and positive")
    if a == 1.0 and b == 1.0:
        # The selected fallback is literally the unweighted empirical law.
        # Avoid tiny linspace/difference roundoff masquerading as rank weights.
        return np.full(int(n), 1.0 / int(n), dtype=np.float64)
    boundary = np.linspace(0.0, 1.0, int(n) + 1)
    cdf = betainc(a, b, boundary)
    weight = np.maximum(np.diff(cdf), 0.0)
    total = weight.sum()
    if not np.isfinite(weight).all() or not np.isfinite(total) or total <= 0:
        raise ValueError("rank map produced invalid weights")
    weight /= total
    return weight


def rank_remap(
        predictive_count: np.ndarray, mapping: dict, *, chunk_columns: int = 256,
) -> np.ndarray:
    """Deterministic marginal beta remap preserving stable empirical copula ranks.

    Each row keeps its stable empirical rank in every marginal.  Its new value
    is the base empirical quantile at H^{-1}(u), where H is the selected beta
    P-P map.  Identity therefore returns the input bit-for-bit.  Stable row
    order is the explicit tie breaker for discrete counts.
    """

    original = np.asarray(predictive_count)
    squeeze = original.ndim == 1
    matrix = original[:, None] if squeeze else original
    if matrix.ndim != 2 or len(matrix) < 2 \
            or not np.issubdtype(matrix.dtype, np.integer) \
            or np.any(matrix < 0):
        raise ValueError("rank remap requires a nonnegative integer matrix")
    n, columns = matrix.shape
    u = (np.arange(n, dtype=np.float64) + 0.5) / n
    base_quantile = np.clip(
        betaincinv(float(mapping["a"]), float(mapping["b"]), u),
        0.0, np.nextafter(1.0, 0.0))
    target_rank = np.floor(base_quantile * n).astype(np.int64)
    output = np.empty_like(matrix)
    ranks = np.arange(n, dtype=np.int64)[:, None]
    for start in range(0, columns, int(chunk_columns)):
        stop = min(start + int(chunk_columns), columns)
        block = matrix[:, start:stop]
        order = np.argsort(block, axis=0, kind="stable")
        sorted_block = np.take_along_axis(block, order, axis=0)
        inverse = np.empty_like(order)
        np.put_along_axis(inverse, order, np.broadcast_to(
            ranks, order.shape), axis=0)
        output[:, start:stop] = np.take_along_axis(
            sorted_block, target_rank[inverse], axis=0)
    return output[:, 0] if squeeze else output


def weighted_quantile(
        predictive: np.ndarray, probability: float, rank_weights: np.ndarray,
) -> float:
    value = np.asarray(predictive).reshape(-1)
    weight = np.asarray(rank_weights, dtype=np.float64).reshape(-1)
    if len(value) != len(weight) or not 0 <= probability <= 1 \
            or not np.isfinite(value).all() or not np.isfinite(weight).all() \
            or np.any(weight < 0) or weight.sum() <= 0:
        raise ValueError("invalid weighted quantile input")
    weight = weight / weight.sum()
    order = np.argsort(value, kind="stable")
    cumulative = np.cumsum(weight)
    index = min(int(np.searchsorted(cumulative, probability, side="left")),
                len(value) - 1)
    return float(value[order[index]])


def weighted_randomized_pit(
        predictive_count: np.ndarray, observed_count: float,
        rank_weights: np.ndarray, generator: np.random.Generator,
) -> float:
    value = np.asarray(predictive_count).reshape(-1)
    order = np.argsort(value, kind="stable")
    sorted_value = value[order]
    weight = np.asarray(rank_weights, dtype=np.float64).reshape(-1)
    if len(value) != len(weight) or not np.isfinite(value).all() \
            or not np.isfinite(observed_count) \
            or not np.isfinite(weight).all() or np.any(weight < 0) \
            or weight.sum() <= 0:
        raise ValueError("PIT value/weight length mismatch")
    weight = weight / weight.sum()
    # rank weights attach to ascending order statistics, not original rows.
    less = float(weight[sorted_value < observed_count].sum())
    equal = float(weight[sorted_value == observed_count].sum())
    return float(np.clip(less + generator.random() * equal, 1e-8, 1 - 1e-8))


def central_coverage(
        predictive: np.ndarray, observed: float, rank_weights: np.ndarray,
        levels: Sequence[float] = (0.5, 0.8, 0.9, 0.95),
) -> dict[str, bool]:
    return {
        f"central_{int(level * 100)}": bool(
            weighted_quantile(predictive, (1 - level) / 2, rank_weights)
            <= observed <= weighted_quantile(
                predictive, 1 - (1 - level) / 2, rank_weights))
        for level in levels
    }


def paired_event_bootstrap(
        event_rows: Sequence[dict], metric_paths: dict[str, tuple[str, ...]],
        *, seed: int = 360_815, replicates: int = 10_000,
        minuend_root: str = "selected", subtrahend_root: str = "identity",
) -> dict:
    """Cluster CIs for paired whole-event metric differences."""

    if len(event_rows) < 2 or replicates < 1_000:
        raise ValueError("bootstrap requires >=2 events and >=1000 replicates")

    def nested(row, root, path):
        value = row[root]
        for key in path:
            value = value[key]
        return float(value)

    generator = np.random.default_rng(int(seed))
    index = generator.integers(
        0, len(event_rows), size=(int(replicates), len(event_rows)))
    output = {}
    for name, path in metric_paths.items():
        delta = np.asarray([
            nested(row, minuend_root, path) - nested(row, subtrahend_root, path)
            for row in event_rows])
        draw = delta[index].mean(1)
        output[name] = {
            "mean_difference": float(delta.mean()),
            "percentile_95_interval": [
                float(np.quantile(draw, 0.025)),
                float(np.quantile(draw, 0.975))],
            "bootstrap_probability_delta_below_zero": float(np.mean(draw < 0)),
        }
        if minuend_root == "selected" and subtrahend_root == "identity":
            output[name]["mean_selected_minus_identity"] = float(delta.mean())
    return {
        "seed": int(seed), "replicates": int(replicates),
        "resampling_unit": "whole test event",
        "difference_definition": f"{minuend_root}_minus_{subtrahend_root}",
        "paired_resample_indices_for_all_metrics": True,
        "metrics": output,
    }
