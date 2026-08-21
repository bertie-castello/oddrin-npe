#!/usr/bin/env python3
"""Tail-aware, event-clustered audit of saved predictive ensembles.

This script evaluates predictive Parquets without refitting a model.  Its main
purpose is to keep three questions separate:

* average predictive quality (ordinary CRPS);
* upper-tail predictive quality (proper threshold-weighted CRPS); and
* residual/PIT diagnostics on one common ex-ante risk stratum fixed by the
  named reference forecast, separated from the historical, outcome-selected
  ``observed y > 100`` residual and its same-law predictive-selection null.

Examples
--------
python scripts/phase11_metric_audit.py \
  --model student=outputs/phase2_npe_student_predictive_poly.parquet \
  --model rho0050_t=outputs_cuda/phase7_npe_rho0050_t_predictive_poly.parquet \
  --total rho0050_t=outputs_cuda/phase7_npe_rho0050_t_predictive_total.parquet \
  --reference student --output-prefix outputs/phase11_metric_audit

Each predictive file may be either a numeric ``draw x observation`` table or
the project's usual one-column ``tensor`` table, where every row contains one
prediction vector.  Files may contain all observations or only the selected
split.  Polygon and total files are supplied separately because some historical
runs saved only polygon predictions.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from npe_oddrin.config import LOG_OFFSET  # noqa: E402
from npe_oddrin.data import load_events_cached, observed_vectors  # noqa: E402
from _common import crps_ensemble, threshold_weighted_crps  # noqa: E402


@dataclass(frozen=True)
class MetricResult:
    """One scalar estimate and its event-cluster bootstrap replicates."""

    metric: str
    domain: str
    estimate: float
    bootstrap: np.ndarray | None
    n_units: int
    n_events: int
    note: str
    interval_type: str = "event_cluster_bootstrap"
    null_observed_stat: float | None = None
    null_mean: float | None = None
    null_q025: float | None = None
    null_q975: float | None = None
    null_p_upper: float | None = None
    null_p_two_sided: float | None = None
    null_n_valid: int | None = None
    null_n_total: int | None = None
    null_selected_n_mean: float | None = None


def _parse_label_path(values: Iterable[str], flag: str) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"{flag} must be LABEL=PATH, got {value!r}")
        label, raw_path = value.split("=", 1)
        label, raw_path = label.strip(), raw_path.strip()
        if not label or not raw_path:
            raise ValueError(f"{flag} must be LABEL=PATH, got {value!r}")
        if label in out:
            raise ValueError(f"duplicate label {label!r} in {flag}")
        path = Path(raw_path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"{flag} file does not exist: {path}")
        out[label] = path
    return out


def _load_ensemble(path: Path) -> np.ndarray:
    """Read either the project's vector-cell Parquet or a numeric matrix."""
    frame = pd.read_parquet(path)
    if frame.empty:
        raise ValueError(f"empty predictive file: {path}")

    if frame.shape[1] == 1:
        cells = frame.iloc[:, 0].tolist()
        if all(isinstance(x, (list, tuple, np.ndarray)) for x in cells):
            lengths = {np.asarray(x).size for x in cells}
            if len(lengths) != 1:
                raise ValueError(f"ragged predictive vectors in {path}")
            arr = np.stack([np.asarray(x, dtype=np.float64).reshape(-1)
                            for x in cells])
        else:
            arr = frame.to_numpy(dtype=np.float64)
    else:
        try:
            arr = frame.to_numpy(dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"predictive table is not numeric: {path}") from exc

    if arr.ndim != 2 or min(arr.shape) == 0:
        raise ValueError(f"expected a non-empty draw x observation matrix: {path}")
    if not np.isfinite(arr).all():
        raise ValueError(f"non-finite predictive values in {path}")
    if arr.shape[0] < 2:
        raise ValueError(f"CRPS needs at least two predictive draws: {path}")
    return arr


def _select_columns(pred: np.ndarray, full_size: int, split_mask: np.ndarray,
                    path: Path) -> np.ndarray:
    """Accept an all-data ensemble or one already restricted to the split."""
    split_size = int(split_mask.sum())
    if pred.shape[1] == full_size:
        return pred[:, split_mask]
    if pred.shape[1] == split_size:
        return pred
    raise ValueError(
        f"{path} has {pred.shape[1]} columns; expected {full_size} (all data) "
        f"or {split_size} (selected split)"
    )


def _stable_top_fraction(risk: np.ndarray, fraction: float) -> np.ndarray:
    if not 0 < fraction <= 1:
        raise ValueError("risk fraction must be in (0, 1]")
    k = max(1, int(math.ceil(fraction * risk.size)))
    # Forecast risk is the only selection variable.  Observation index breaks
    # median ties deterministically; realised outcomes never enter the ranking.
    order = np.lexsort((np.arange(risk.size), -risk))
    mask = np.zeros(risk.size, dtype=bool)
    mask[order[:k]] = True
    return mask


def _expected_randomized_pit(y: np.ndarray, pred: np.ndarray,
                             upper: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    """Exact tie-randomization expectation and upper-tail probability.

    For the discrete randomized PIT ``Q = lo + U * eq``, this returns
    ``E[Q]`` and ``P(Q > upper)`` analytically over ``U ~ Uniform(0,1)``.
    Counts use exactly the same round-from-``log(y+10)`` convention as
    :func:`_common.randomized_pit`.  In particular, no auxiliary random draw or
    seed enters either reported diagnostic.
    """
    y = np.asarray(y, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    if (y.ndim != 1 or pred.ndim != 2 or pred.shape[1] != y.size
            or not 0 < upper < 1):
        raise ValueError("expected y (D,), pred (S,D), and upper in (0,1)")
    observed_count = np.round(np.exp(y) - LOG_OFFSET)
    predictive_count = np.round(np.exp(pred) - LOG_OFFSET)
    lo = (predictive_count < observed_count[None, :]).mean(axis=0)
    eq = (predictive_count == observed_count[None, :]).mean(axis=0)
    expected = lo + 0.5 * eq

    exceed = np.empty_like(expected)
    tied = eq > 0
    exceed[tied] = np.clip(
        (lo[tied] + eq[tied] - upper) / eq[tied], 0.0, 1.0)
    # With no tie mass Q is deterministic, so strict exceedance is an indicator.
    exceed[~tied] = (lo[~tied] > upper).astype(np.float64)
    return expected, exceed


def _pit_expectation_self_test() -> None:
    """Check the analytic tie integration against grid and Monte Carlo truth."""
    n_draw = 20
    observed_count = np.array([0, 2, 10, 100, 100, 100, 100, 100], dtype=float)
    predictive_count = np.empty((n_draw, observed_count.size), dtype=float)
    predictive_count[:, 0] = 0                 # lo=0.00, eq=1.00
    predictive_count[:, 1] = np.arange(n_draw) % 2  # lo=1.00, eq=0.00
    predictive_count[:, 2] = 20                # lo=0.00, eq=0.00
    predictive_count[:, 3] = np.r_[np.full(18, 50), np.full(2, 100)]
    predictive_count[:, 4] = np.r_[np.full(19, 50), 100]
    predictive_count[:, 5] = np.r_[np.full(17, 50), 100, 100, 150]
    predictive_count[:, 6] = np.r_[np.full(19, 50), 150]
    predictive_count[:, 7] = 50                # lo=1.00, eq=0.00
    y = np.log(observed_count + LOG_OFFSET)
    pred = np.log(predictive_count + LOG_OFFSET)

    got_mean, got_gt95 = _expected_randomized_pit(y, pred)
    want_mean = np.array([0.5, 1.0, 0.0, 0.95, 0.975, 0.90, 0.95, 1.0])
    want_gt95 = np.array([0.05, 1.0, 0.0, 0.50, 1.0, 0.0, 0.0, 1.0])
    np.testing.assert_allclose(got_mean, want_mean, atol=1e-14, rtol=0)
    np.testing.assert_allclose(got_gt95, want_gt95, atol=1e-14, rtol=0)

    rounded_y = np.round(np.exp(y) - LOG_OFFSET)
    rounded_pred = np.round(np.exp(pred) - LOG_OFFSET)
    lo = (rounded_pred < rounded_y[None, :]).mean(0)
    eq = (rounded_pred == rounded_y[None, :]).mean(0)

    # Midpoint quadrature is a deterministic brute-force integration over U.
    u_grid = (np.arange(200_000, dtype=float) + 0.5) / 200_000
    q_grid = lo[None, :] + u_grid[:, None] * eq[None, :]
    np.testing.assert_allclose(q_grid.mean(0), got_mean, atol=5e-12, rtol=0)
    np.testing.assert_allclose((q_grid > 0.95).mean(0), got_gt95,
                               atol=1e-5, rtol=0)

    # Fixed-seed Monte Carlo independently checks the same expectations.
    u_mc = np.random.default_rng(20260815).uniform(size=(500_000, 1))
    q_mc = lo[None, :] + u_mc * eq[None, :]
    np.testing.assert_allclose(q_mc.mean(0), got_mean, atol=1.5e-3, rtol=0)
    np.testing.assert_allclose((q_mc > 0.95).mean(0), got_gt95,
                               atol=1.5e-3, rtol=0)
    print("PIT expectation self-test passed (closed form, grid, Monte Carlo)")


def _leave_one_out_median(samples: np.ndarray) -> np.ndarray:
    """Median of all rows except the corresponding row, per column.

    This keeps a predictive draw used as a pseudo-observation out of its own
    plug-in forecast median.  The implementation is exact for NumPy's usual
    midpoint median and is vectorized over all observations.
    """
    n_draw, n_obs = samples.shape
    if n_draw < 2:
        raise ValueError("leave-one-out median needs at least two draws")
    order = np.argsort(samples, axis=0, kind="stable")
    sorted_samples = np.take_along_axis(samples, order, axis=0)
    rank = np.empty_like(order)
    np.put_along_axis(
        rank, order, np.broadcast_to(np.arange(n_draw)[:, None],
                                     (n_draw, n_obs)), axis=0)

    if n_draw % 2 == 0:
        # Removing one row leaves an odd number: select one middle order stat.
        k = (n_draw - 1) // 2
        return np.where(rank <= k, sorted_samples[k + 1], sorted_samples[k])

    # Removing one row leaves an even number: average its two middle stats.
    k = (n_draw - 1) // 2
    below = 0.5 * (sorted_samples[k] + sorted_samples[k + 1])
    at = 0.5 * (sorted_samples[k - 1] + sorted_samples[k + 1])
    above = 0.5 * (sorted_samples[k - 1] + sorted_samples[k])
    return np.where(rank < k, below, np.where(rank == k, at, above))


def _cluster_mean(values: np.ndarray, use: np.ndarray, event_pos: np.ndarray,
                  multiplicity: np.ndarray, equal_event: bool = False,
                  metric: str = "metric") -> tuple[float, np.ndarray, int, int]:
    """Mean and paired event-cluster bootstrap replicates.

    ``equal_event=False`` averages units, preserving the ordinary per-polygon
    estimand.  ``equal_event=True`` first averages within event and gives every
    event with an eligible unit equal weight.
    """
    values = np.asarray(values, dtype=np.float64)
    use = np.asarray(use, dtype=bool)
    if values.ndim != 1 or use.shape != values.shape or event_pos.shape != values.shape:
        raise ValueError(f"invalid arrays for {metric}")
    if not use.any():
        raise ValueError(f"no eligible observations for {metric}")

    n_event = multiplicity.shape[1]
    sums = np.bincount(event_pos[use], weights=values[use], minlength=n_event)
    counts = np.bincount(event_pos[use], minlength=n_event).astype(np.float64)
    valid_event = counts > 0

    if equal_event:
        event_values = np.zeros(n_event, dtype=np.float64)
        event_values[valid_event] = sums[valid_event] / counts[valid_event]
        denom = multiplicity[:, valid_event].sum(axis=1)
        numer = multiplicity[:, valid_event] @ event_values[valid_event]
        estimate = float(event_values[valid_event].mean())
    else:
        denom = multiplicity @ counts
        numer = multiplicity @ sums
        estimate = float(values[use].mean())

    boot = np.full(multiplicity.shape[0], np.nan, dtype=np.float64)
    np.divide(numer, denom, out=boot, where=denom > 0)
    return estimate, boot, int(use.sum()), int(valid_event.sum())


def _metric(values: np.ndarray, use: np.ndarray, event_pos: np.ndarray,
            multiplicity: np.ndarray, *, name: str, domain: str, note: str,
            equal_event: bool = False) -> MetricResult:
    estimate, boot, n_units, n_events = _cluster_mean(
        values, use, event_pos, multiplicity, equal_event=equal_event,
        metric=name)
    return MetricResult(name, domain, estimate, boot, n_units, n_events, note)


def _same_law_selected_tail_calibration(
        y: np.ndarray, pred: np.ndarray, event_pos: np.ndarray, *,
        domain: str, threshold_count: int = 100) -> MetricResult | None:
    """Calibrate the outcome-selected residual against predictive pseudo-data.

    Every saved *joint* predictive row is treated once as a same-law
    pseudo-observation.  The historical selection rule is then repeated on that
    row, without consulting the realised observation.  The empirical predictive
    median is a plug-in estimate of the forecast median.  Quantiles below are a
    selected-tail predictive null distribution, not confidence intervals.
    """
    threshold = np.log(float(threshold_count) + LOG_OFFSET)
    median = np.median(pred, axis=0)
    observed_select = y > threshold
    if not observed_select.any():
        return None
    observed_stat = float((y[observed_select] - median[observed_select]).mean())

    pseudo_select = pred > threshold
    selected_n = pseudo_select.sum(axis=1)
    valid = selected_n > 0
    if not valid.any():
        return None
    # Leave the pseudo-observation out of its own forecast summary.  This
    # removes the small self-inclusion shrinkage of a naive plug-in null.
    pseudo_resid = pred - _leave_one_out_median(pred)
    null = ((pseudo_resid * pseudo_select).sum(axis=1)[valid]
            / selected_n[valid])
    null_mean = float(null.mean())
    q025, q975 = np.quantile(null, [0.025, 0.975])
    # Add-one predictive p-values avoid a reported zero at finite ensemble size.
    p_upper = float((1 + np.count_nonzero(null >= observed_stat))
                    / (null.size + 1))
    p_lower = float((1 + np.count_nonzero(null <= observed_stat))
                    / (null.size + 1))
    p_two = min(1.0, 2.0 * min(p_upper, p_lower))
    n_events = int(np.unique(event_pos[observed_select]).size)
    note = (
        "observed outcome-selected y>100 residual minus its own same-law "
        "predictive-selection null mean; each saved joint predictive draw is a "
        "pseudo-observation, is left out of its own forecast median, and "
        "re-applies y*>100; realised y is not used to construct the null; null "
        "quantiles are predictive reference quantiles, NOT confidence "
        "intervals; no sampling CI is reported"
    )
    return MetricResult(
        metric=f"{domain}_historical_y_gt100_resid_excess_vs_same_law_null",
        domain=domain,
        estimate=observed_stat - null_mean,
        bootstrap=None,
        n_units=int(observed_select.sum()),
        n_events=n_events,
        note=note,
        interval_type="none_null_reference_only",
        null_observed_stat=observed_stat,
        null_mean=null_mean,
        null_q025=float(q025),
        null_q975=float(q975),
        null_p_upper=p_upper,
        null_p_two_sided=p_two,
        null_n_valid=int(valid.sum()),
        null_n_total=int(pred.shape[0]),
        null_selected_n_mean=float(selected_n[valid].mean()),
    )


def _domain_metrics(y: np.ndarray, pred: np.ndarray, event_pos: np.ndarray,
                    multiplicity: np.ndarray, *, domain: str,
                    nonempty: np.ndarray | None,
                    common_risk: np.ndarray | None,
                    risk_fraction: float,
                    risk_reference: str) -> list[MetricResult]:
    n = y.size
    all_units = np.ones(n, dtype=bool)
    med = np.median(pred, axis=0)
    resid = y - med
    crps = crps_ensemble(y, pred)
    twcrps = threshold_weighted_crps(y, pred, threshold_count=100)
    expected_pit, pit_gt95_probability = _expected_randomized_pit(y, pred)
    historical = y > np.log(100.0 + LOG_OFFSET)
    hist_above = (resid > 0).astype(np.float64)

    common = "log(y+10) scale; paired bootstrap resamples events"
    results = [
        _metric(crps, all_units, event_pos, multiplicity,
                name=f"{domain}_crps_overall", domain=domain,
                note=f"ordinary proper CRPS; unit-weighted; {common}"),
        _metric(crps, all_units, event_pos, multiplicity, equal_event=True,
                name=f"{domain}_crps_equal_event", domain=domain,
                note=f"ordinary proper CRPS; event-weighted; {common}"),
        _metric(twcrps, all_units, event_pos, multiplicity,
                name=f"{domain}_twcrps100_overall", domain=domain,
                note=("proper upper-tail twCRPS using v(z)=max(z-log(110),0); "
                      f"unit-weighted; {common}")),
    ]

    if common_risk is not None:
        common_risk = np.asarray(common_risk, dtype=bool)
        if common_risk.shape != y.shape:
            raise ValueError(f"common {domain} risk mask has the wrong shape")
        selector = (f"common ex-ante top {100*risk_fraction:g}% stratum selected "
                    f"only by reference model {risk_reference!r}'s predictive "
                    "median")
        results.extend([
            _metric(resid, common_risk, event_pos, multiplicity,
                    name=f"{domain}_risk10_reference_resid", domain=domain,
                    note=f"{selector}; obs-median(pred); {common}"),
            _metric(expected_pit, common_risk, event_pos, multiplicity,
                    name=(f"{domain}_risk10_reference_"
                          "expected_randomized_pit"), domain=domain,
                    note=(f"exact E[randomized PIT] over the tie variable in "
                          f"{selector}; seed-invariant; {common}")),
            _metric(pit_gt95_probability, common_risk, event_pos, multiplicity,
                    name=(f"{domain}_risk10_reference_"
                          "expected_randomized_pit_gt95"), domain=domain,
                    note=("exact expected fraction of randomized PIT>0.95 over "
                          f"the tie variable in {selector}; seed-invariant; "
                          f"{common}")),
        ])

    if historical.any():
        results.extend([
            _metric(resid, historical, event_pos, multiplicity,
                    name=f"{domain}_historical_y_gt100_resid_descriptive",
                    domain=domain,
                    note=("DESCRIPTIVE ONLY: selected after observing y>100; "
                          "not a proper bias estimate and not centered at zero; "
                          f"{common}")),
            _metric(hist_above, historical, event_pos, multiplicity,
                    name=f"{domain}_historical_y_gt100_frac_above_descriptive",
                    domain=domain,
                    note=("DESCRIPTIVE ONLY: selected after observing y>100; "
                          "fraction observed above predictive median; "
                          f"{common}")),
        ])
        null_result = _same_law_selected_tail_calibration(
            y, pred, event_pos, domain=domain, threshold_count=100)
        if null_result is not None:
            results.append(null_result)

    if nonempty is not None:
        nonempty = np.asarray(nonempty, dtype=bool)
        results.extend([
            _metric(crps, nonempty, event_pos, multiplicity,
                    name=f"{domain}_crps_structurally_nonempty", domain=domain,
                    note=f"ordinary proper CRPS; empty polygons excluded; {common}"),
            _metric(crps, nonempty, event_pos, multiplicity, equal_event=True,
                    name=f"{domain}_crps_nonempty_equal_event", domain=domain,
                    note=("ordinary proper CRPS; empty polygons excluded, then "
                          f"events weighted equally; {common}")),
        ])
    return results


def _percentile_interval(x: np.ndarray, ci: float) -> tuple[float, float]:
    finite = np.asarray(x, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return math.nan, math.nan
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(finite, [alpha, 1.0 - alpha])
    return float(lo), float(hi)


def _json_value(value):
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (int, np.integer)):
        return int(value)
    return value


def _markdown(rows: list[dict], metadata: dict) -> str:
    ci_pct = int(round(100 * metadata["ci"]))
    lines = [
        "# Phase 11 predictive metric audit",
        "",
        (f"Split: **{metadata['split']}**; reference: "
         f"**{metadata['reference']}**; {metadata['n_bootstrap']:,} paired "
         f"event-cluster bootstrap replicates; bootstrap seed "
         f"{metadata['bootstrap_seed']}."),
        "",
        "All scores and residuals are on the project's `log(y+10)` scale. "
        "Lower CRPS/twCRPS is better. Differences are model minus reference.",
        "",
        "| model | metric | estimate (CI) | difference vs reference (CI) | n | events |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        if row["ci_low"] is None:
            est = f"{row['estimate']:.5f} (no sampling CI)"
        else:
            est = (f"{row['estimate']:.5f} [{row['ci_low']:.5f}, "
                   f"{row['ci_high']:.5f}]")
        if row["difference"] is None:
            diff = "—"
        elif row["diff_ci_low"] is None:
            diff = f"{row['difference']:+.5f} (no sampling CI)"
        else:
            diff = (f"{row['difference']:+.5f} [{row['diff_ci_low']:+.5f}, "
                    f"{row['diff_ci_high']:+.5f}]")
        lines.append(
            f"| {row['model']} | `{row['metric']}` | {est} | {diff} | "
            f"{row['n_units']} | {row['n_events']} |"
        )
    lines.extend([
        "",
        f"Intervals are percentile {ci_pct}% cluster-bootstrap intervals. "
        "The same sampled event multiplicities are used for all models.",
        "",
        "The `historical_y_gt100_*_descriptive` rows condition on the realised "
        "outcome and therefore are descriptive, not proper bias estimates. The "
        "`risk10_reference_*` rows instead use one common ex-ante stratum, "
        "selected only by the named reference model's predictive median. "
        "Their expected randomized-PIT rows integrate the discrete tie variable "
        "analytically and are seed-invariant. `twcrps100` is a proper score.",
        "",
        "The `excess_vs_same_law_null` estimate subtracts the mean of a "
        "same-law, outcome-selected predictive null. Its null quantiles are "
        "stored in CSV/JSON as predictive reference quantiles—not confidence "
        "intervals—so no sampling CI is shown for that row.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", action="append", default=[], metavar="LABEL=POLY_PARQUET",
        help="model label and polygon predictive Parquet; repeat per model")
    parser.add_argument(
        "--total", action="append", default=[], metavar="LABEL=TOTAL_PARQUET",
        help="optional event-total predictive Parquet for an existing model label")
    parser.add_argument(
        "--reference",
        help="model label used for paired model-minus-reference differences")
    parser.add_argument("--self-test-pit", action="store_true",
                        help="run closed-form/grid/Monte-Carlo PIT tests and exit")
    parser.add_argument("--split", choices=("train", "test", "all"), default="test")
    parser.add_argument("--bootstrap", type=int, default=4000,
                        help="number of event-cluster bootstrap replicates")
    parser.add_argument("--ci", type=float, default=0.95,
                        help="central percentile interval probability")
    parser.add_argument("--seed", type=int, default=11011,
                        help="deterministic event-cluster bootstrap seed; PIT "
                             "tie expectations are analytic and seed-invariant")
    parser.add_argument("--risk-fraction", type=float, default=0.10,
                        help="forecast-median fraction defining ex-ante high risk")
    parser.add_argument("--output-prefix", type=Path,
                        default=Path("outputs/phase11_metric_audit"),
                        help="path prefix for .csv, .md and .json outputs")
    args = parser.parse_args()

    if args.self_test_pit:
        _pit_expectation_self_test()
        return
    if not args.model:
        parser.error("at least one --model LABEL=POLY_PARQUET is required")
    if not args.reference:
        parser.error("--reference is required unless --self-test-pit is used")
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    if not 0 < args.ci < 1:
        parser.error("--ci must lie in (0,1)")
    if not 0 < args.risk_fraction <= 1:
        parser.error("--risk-fraction must lie in (0,1]")

    try:
        poly_paths = _parse_label_path(args.model, "--model")
        total_paths = _parse_label_path(args.total, "--total")
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    if args.reference not in poly_paths:
        parser.error("--reference must name one of the --model labels")
    unknown_total = sorted(set(total_paths) - set(poly_paths))
    if unknown_total:
        parser.error("--total labels missing from --model: " + ", ".join(unknown_total))

    events = load_events_cached()
    (log_total_t, log_poly_t, poly_event_t, poly_empty_t,
     train_event_t, train_poly_t) = observed_vectors(events)
    log_total = log_total_t.numpy().astype(np.float64)
    log_poly = log_poly_t.numpy().astype(np.float64)
    poly_event = poly_event_t.numpy().astype(np.int64)
    poly_empty = poly_empty_t.numpy().astype(bool)
    train_event = train_event_t.numpy().astype(bool)
    train_poly = train_poly_t.numpy().astype(bool)

    if args.split == "train":
        event_mask, poly_mask = train_event, train_poly
    elif args.split == "test":
        event_mask, poly_mask = ~train_event, ~train_poly
    else:
        event_mask = np.ones_like(train_event, dtype=bool)
        poly_mask = np.ones_like(train_poly, dtype=bool)

    selected_event_ids = np.flatnonzero(event_mask)
    event_lookup = np.full(len(events), -1, dtype=np.int64)
    event_lookup[selected_event_ids] = np.arange(selected_event_ids.size)
    poly_event_pos = event_lookup[poly_event[poly_mask]]
    if (poly_event_pos < 0).any():
        raise RuntimeError("polygon/event split masks are inconsistent")
    total_event_pos = np.arange(selected_event_ids.size, dtype=np.int64)

    rng = np.random.default_rng(args.seed)
    multiplicity = rng.multinomial(
        selected_event_ids.size,
        np.full(selected_event_ids.size, 1.0 / selected_event_ids.size),
        size=args.bootstrap,
    ).astype(np.float64)

    poly_predictions: dict[str, np.ndarray] = {}
    total_predictions: dict[str, np.ndarray] = {}
    input_meta: dict[str, dict] = {}
    for label, poly_path in poly_paths.items():
        poly_all = _load_ensemble(poly_path)
        poly_predictions[label] = _select_columns(
            poly_all, log_poly.size, poly_mask, poly_path)
        input_meta[label] = {
            "poly_path": str(poly_path.resolve()),
            "poly_draws": int(poly_predictions[label].shape[0]),
            "total_path": None,
            "total_draws": None,
        }

        if label in total_paths:
            total_path = total_paths[label]
            total_all = _load_ensemble(total_path)
            total_predictions[label] = _select_columns(
                total_all, log_total.size, event_mask, total_path)
            input_meta[label]["total_path"] = str(total_path.resolve())
            input_meta[label]["total_draws"] = int(
                total_predictions[label].shape[0])

    # Fix the high-risk strata once from the named reference forecast.  Every
    # candidate is then scored on exactly the same observations and event
    # bootstrap multiplicities.  A total stratum is unavailable unless the
    # caller supplies a total ensemble for the reference model.
    poly_reference_median = np.median(poly_predictions[args.reference], axis=0)
    poly_common_risk = _stable_top_fraction(poly_reference_median,
                                            args.risk_fraction)
    total_common_risk = None
    if args.reference in total_predictions:
        total_reference_median = np.median(
            total_predictions[args.reference], axis=0)
        total_common_risk = _stable_top_fraction(total_reference_median,
                                                 args.risk_fraction)

    by_model: dict[str, dict[str, MetricResult]] = {}
    for label in poly_paths:
        metrics = _domain_metrics(
            log_poly[poly_mask], poly_predictions[label], poly_event_pos,
            multiplicity, domain="poly", nonempty=~poly_empty[poly_mask],
            common_risk=poly_common_risk, risk_fraction=args.risk_fraction,
            risk_reference=args.reference)

        if label in total_predictions:
            metrics.extend(_domain_metrics(
                log_total[event_mask], total_predictions[label], total_event_pos,
                multiplicity, domain="total", nonempty=None,
                common_risk=total_common_risk,
                risk_fraction=args.risk_fraction,
                risk_reference=args.reference))

        by_model[label] = {m.metric: m for m in metrics}

    reference = by_model[args.reference]
    rows: list[dict] = []
    for label, metrics in by_model.items():
        for metric_name, result in metrics.items():
            if result.bootstrap is None:
                ci_low = ci_high = None
                n_bootstrap_valid = 0
            else:
                ci_low, ci_high = _percentile_interval(result.bootstrap, args.ci)
                n_bootstrap_valid = int(np.isfinite(result.bootstrap).sum())
            ref = reference.get(metric_name)
            if ref is None:
                difference = diff_ci_low = diff_ci_high = None
                n_diff_bootstrap_valid = 0
            else:
                difference = float(result.estimate - ref.estimate)
                if result.bootstrap is None or ref.bootstrap is None:
                    diff_ci_low = diff_ci_high = None
                    n_diff_bootstrap_valid = 0
                else:
                    diff_bootstrap = result.bootstrap - ref.bootstrap
                    diff_ci_low, diff_ci_high = _percentile_interval(
                        diff_bootstrap, args.ci)
                    n_diff_bootstrap_valid = int(
                        np.isfinite(diff_bootstrap).sum())
            rows.append({
                "model": label,
                "domain": result.domain,
                "metric": metric_name,
                "estimate": result.estimate,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "reference": args.reference,
                "difference": difference,
                "diff_ci_low": diff_ci_low,
                "diff_ci_high": diff_ci_high,
                "n_units": result.n_units,
                "n_events": result.n_events,
                "n_bootstrap_valid": n_bootstrap_valid,
                "n_diff_bootstrap_valid": n_diff_bootstrap_valid,
                "interval_type": result.interval_type,
                "null_observed_stat": result.null_observed_stat,
                "null_mean": result.null_mean,
                "null_q025": result.null_q025,
                "null_q975": result.null_q975,
                "null_p_upper": result.null_p_upper,
                "null_p_two_sided": result.null_p_two_sided,
                "null_n_valid": result.null_n_valid,
                "null_n_total": result.null_n_total,
                "null_selected_n_mean": result.null_selected_n_mean,
                "note": result.note,
            })

    metadata = {
        "split": args.split,
        "reference": args.reference,
        "n_bootstrap": args.bootstrap,
        "ci": args.ci,
        "bootstrap_seed": args.seed,
        "pit_tie_method": "exact expectation; no auxiliary PIT seed",
        "risk_fraction": args.risk_fraction,
        "n_events": int(selected_event_ids.size),
        "n_polygons": int(poly_mask.sum()),
        "n_structurally_nonempty_polygons": int((~poly_empty[poly_mask]).sum()),
        "n_observed_poly_gt100": int(
            (log_poly[poly_mask] > np.log(100.0 + LOG_OFFSET)).sum()),
        "n_observed_total_gt100": int(
            (log_total[event_mask] > np.log(100.0 + LOG_OFFSET)).sum()),
        "risk_selection": {
            "selector_model": args.reference,
            "basis": "predictive_median_only",
            "tie_break": "ascending observation index",
            "uses_realized_observation": False,
            "polygon": {
                "available": True,
                "n_selected": int(poly_common_risk.sum()),
                "n_selected_events": int(
                    np.unique(poly_event_pos[poly_common_risk]).size),
                "selected_split_column_indices": np.flatnonzero(
                    poly_common_risk).tolist(),
                "selected_global_polygon_indices": np.flatnonzero(poly_mask)[
                    poly_common_risk].tolist(),
                "selected_global_event_indices": np.unique(
                    poly_event[poly_mask][poly_common_risk]).tolist(),
                "selected_event_names": [
                    events[i].name for i in np.unique(
                        poly_event[poly_mask][poly_common_risk])
                ],
            },
            "total": {
                "available": total_common_risk is not None,
                "reason_unavailable": (None if total_common_risk is not None
                                       else "reference total parquet not supplied"),
                "n_selected": (int(total_common_risk.sum())
                               if total_common_risk is not None else None),
                "selected_split_column_indices": (
                    np.flatnonzero(total_common_risk).tolist()
                    if total_common_risk is not None else []),
                "selected_global_event_indices": (
                    selected_event_ids[total_common_risk].tolist()
                    if total_common_risk is not None else []),
                "selected_event_names": (
                    [events[i].name
                     for i in selected_event_ids[total_common_risk]]
                    if total_common_risk is not None else []),
            },
        },
        "selected_tail_null": {
            "method": ("each saved joint predictive row is treated as a "
                       "same-law pseudo-observation and is left out of its own "
                       "forecast median; y*>100 selection is re-applied"),
            "uses_realized_observation_to_construct_null": False,
            "quantiles_are_confidence_intervals": False,
            "sampling_ci_reported_for_excess": False,
        },
        "inputs": input_meta,
    }

    prefix = args.output_prefix.expanduser()
    if prefix.suffix.lower() in {".csv", ".json", ".md"}:
        prefix = prefix.with_suffix("")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    csv_path = prefix.with_suffix(".csv")
    md_path = prefix.with_suffix(".md")
    json_path = prefix.with_suffix(".json")

    pd.DataFrame(rows).to_csv(csv_path, index=False)
    md_path.write_text(_markdown(rows, metadata))
    payload = {
        "metadata": metadata,
        "results": [{k: _json_value(v) for k, v in row.items()} for row in rows],
    }
    json_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")

    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")
    print(f"Wrote {json_path}")
    print(f"Models: {', '.join(poly_paths)}; reference: {args.reference}")


if __name__ == "__main__":
    main()
