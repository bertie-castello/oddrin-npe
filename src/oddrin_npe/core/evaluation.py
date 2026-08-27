"""Common proper scores and calibration metrics for every mortality model.

The historical experiment scripts are intentionally frozen for provenance.
New evaluation and plotting code imports this module so metric definitions are
implemented once and applied consistently across model families.
"""

from __future__ import annotations

import numpy as np

from .config import LOG_OFFSET


METRIC_DEFINITIONS = [
    {
        "metric": "CRPS",
        "direction": "lower is better",
        "definition": (
            "Continuous ranked probability score computed from the predictive "
            "ensemble as E|X-y| - 0.5 E|X-X'| on log(y+10)."
        ),
    },
    {
        "metric": "Event-total CRPS",
        "direction": "lower is better",
        "definition": (
            "Mean CRPS across held-out earthquake event totals; every event "
            "receives equal weight and predictions are scored on log(y+10)."
        ),
    },
    {
        "metric": "Polygon CRPS",
        "direction": "lower is better",
        "definition": (
            "Mean CRPS across held-out structurally non-empty observation "
            "polygons; the headline polygon_crps column weights polygons equally."
        ),
    },
    {
        "metric": "Polygon CRPS (event-equal)",
        "direction": "lower is better",
        "definition": (
            "CRPS first averaged over non-empty polygons within each event, "
            "then averaged equally across held-out events."
        ),
    },
    {
        "metric": "Coverage 50/90/95",
        "direction": "closer to the nominal rate is better",
        "definition": (
            "Fraction of observations inside the corresponding central "
            "predictive interval, using randomized ties for discrete counts."
        ),
    },
    {
        "metric": "Mean residual",
        "direction": "closer to zero is better",
        "definition": "Mean observed log(y+10) minus predictive-median log(y+10).",
    },
    {
        "metric": "Randomized PIT",
        "direction": "uniform on [0,1] is calibrated",
        "definition": (
            "Discrete probability-integral transform: predictive mass below "
            "the observation plus a seeded uniform fraction of tied mass."
        ),
    },
    {
        "metric": "twCRPS@100",
        "direction": "lower is better",
        "definition": (
            "Proper upper-tail-weighted CRPS after transforming z to "
            "max(z-log(110), 0); evaluated over all units."
        ),
    },
    {
        "metric": "Zero Brier",
        "direction": "lower is better",
        "definition": (
            "Brier score for the event or polygon having zero observed deaths; "
            "the predictive probability is the zero share of ensemble draws."
        ),
    },
    {
        "metric": "C",
        "direction": "lower is better",
        "definition": (
            "Event-equal compound accuracy component: 0.5 total-count CRPS + "
            "0.5 within-event mean CRPS over structurally non-empty polygons."
        ),
    },
    {
        "metric": "T",
        "direction": "lower is better",
        "definition": (
            "Event-equal tail component analogous to C, using proper "
            "twCRPS@100 for totals and non-empty polygons."
        ),
    },
    {
        "metric": "Z",
        "direction": "lower is better",
        "definition": (
            "Event-equal occurrence component analogous to C, using zero-count "
            "Brier scores for totals and non-empty polygons."
        ),
    },
    {
        "metric": "S",
        "direction": "lower is better",
        "definition": "Frozen compound proper score S = C + T + 0.25 Z.",
    },
    {
        "metric": "Zero-fraction CRPS",
        "direction": "lower is better",
        "definition": (
            "Within each held-out event, CRPS for the fraction of structurally "
            "non-empty polygons with zero deaths."
        ),
    },
    {
        "metric": "Variogram",
        "direction": "lower is better",
        "definition": (
            "Order-0.5 equal-pair variogram score across four within-event "
            "features: log total, log polygon sum, zero fraction, and fraction "
            "with at most five deaths; features use simulation-bank standardization."
        ),
    },
    {
        "metric": "Gate delta",
        "direction": "negative favors the candidate",
        "definition": (
            "Candidate score minus the frozen Student-t reference score, "
            "averaged across held-out events."
        ),
    },
    {
        "metric": "Gate delta 95% interval",
        "direction": "an upper bound below zero supports improvement",
        "definition": (
            "Percentile interval from the frozen paired event bootstrap; the "
            "same resampled event indices are applied to candidate and reference."
        ),
    },
    {
        "metric": "Simulation budget fraction",
        "direction": "lower is cheaper",
        "definition": "Simulator calls divided by the 2,500,000-call ABC-SMC budget.",
    },
]


def crps_ensemble(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """CRPS per dimension for observations ``(D,)`` and ensemble ``(S,D)``."""
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    if y.ndim != 1 or pred.ndim != 2 or pred.shape[1] != y.size:
        raise ValueError("expected y (D,) and pred (S,D)")
    sample_count = pred.shape[0]
    first = np.abs(pred - y[None, :]).mean(axis=0)
    ordered = np.sort(pred, axis=0)
    weights = (2 * np.arange(1, sample_count + 1) - sample_count - 1)[:, None]
    pairwise = (weights * ordered).sum(axis=0) * 2 / (sample_count * sample_count)
    return first - 0.5 * pairwise


def threshold_weighted_crps(
    y: np.ndarray, pred: np.ndarray, threshold_count: float = 100.0
) -> np.ndarray:
    """Proper upper-tail CRPS through the standard chaining transformation."""
    threshold = np.log(threshold_count + LOG_OFFSET)
    return crps_ensemble(
        np.maximum(np.asarray(y) - threshold, 0.0),
        np.maximum(np.asarray(pred) - threshold, 0.0),
    )


def randomized_pit(
    y: np.ndarray, pred: np.ndarray, *, seed: int = 20260821
) -> np.ndarray:
    """Randomized probability integral transform for discrete mortality counts."""
    y_count = np.rint(np.exp(np.asarray(y)) - LOG_OFFSET)
    pred_count = np.rint(np.exp(np.asarray(pred)) - LOG_OFFSET)
    below = (pred_count < y_count[None, :]).mean(axis=0)
    tied = (pred_count == y_count[None, :]).mean(axis=0)
    return below + np.random.default_rng(seed).uniform(size=y_count.size) * tied


def zero_brier(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Brier score per dimension for the zero-count occurrence event."""
    y_zero = np.rint(np.exp(np.asarray(y)) - LOG_OFFSET) == 0
    pred_zero = (
        np.rint(np.exp(np.asarray(pred)) - LOG_OFFSET) == 0
    ).mean(axis=0)
    return (pred_zero - y_zero.astype(float)) ** 2


def central_coverage(y: np.ndarray, pred: np.ndarray, level: float, seed: int) -> float:
    pit = randomized_pit(y, pred, seed=seed)
    tail = (1.0 - level) / 2.0
    return float(((pit >= tail) & (pit <= 1.0 - tail)).mean())


def _block_metrics(y: np.ndarray, pred: np.ndarray, *, seed: int) -> dict:
    residual = np.asarray(y) - np.median(np.asarray(pred), axis=0)
    return {
        "n": int(np.asarray(y).size),
        "crps": float(crps_ensemble(y, pred).mean()),
        "coverage50": central_coverage(y, pred, 0.50, seed),
        "coverage90": central_coverage(y, pred, 0.90, seed + 1),
        "coverage95": central_coverage(y, pred, 0.95, seed + 2),
        "residual_mean": float(residual.mean()),
        "twcrps100": float(threshold_weighted_crps(y, pred).mean()),
        "zero_brier": float(zero_brier(y, pred).mean()),
    }


def score_mortality_predictions(
    events,
    pred_total: np.ndarray,
    pred_poly: np.ndarray,
    *,
    split: str = "Test",
    seed: int = 20260821,
) -> dict:
    """Score paired total/polygon mortality forecasts using one fixed protocol.

    ``pred_total`` and ``pred_poly`` are on log(y+10), cover all events in
    project order, and share predictive rows.  Structurally empty polygons are
    excluded from primary polygon and compound scores, but their count is
    reported explicitly.
    """
    from .data import observed_vectors

    pred_total = np.asarray(pred_total, dtype=float)
    pred_poly = np.asarray(pred_poly, dtype=float)
    if pred_total.ndim != 2 or pred_poly.ndim != 2:
        raise ValueError("predictive arrays must both be two-dimensional")
    if pred_total.shape[0] != pred_poly.shape[0]:
        raise ValueError("total and polygon predictive rows must be paired")

    log_total, log_poly, poly_event, poly_empty, train_event, _ = observed_vectors(events)
    y_total = log_total.numpy()
    y_poly = log_poly.numpy()
    event_index = poly_event.numpy()
    empty = poly_empty.numpy().astype(bool)
    event_mask = train_event.numpy() if split == "Train" else ~train_event.numpy()
    polygon_mask = event_mask[event_index]
    primary_polygon_mask = polygon_mask & ~empty

    if pred_total.shape[1] != y_total.size or pred_poly.shape[1] != y_poly.size:
        raise ValueError(
            f"prediction layout mismatch: total {pred_total.shape}, polygon "
            f"{pred_poly.shape}; expected (*,{y_total.size}) and (*,{y_poly.size})"
        )

    total = _block_metrics(
        y_total[event_mask], pred_total[:, event_mask], seed=seed)
    polygon = _block_metrics(
        y_poly[primary_polygon_mask], pred_poly[:, primary_polygon_mask], seed=seed + 10)

    total_crps = crps_ensemble(y_total, pred_total)
    total_tail = threshold_weighted_crps(y_total, pred_total)
    total_zero = zero_brier(y_total, pred_total)
    polygon_crps = crps_ensemble(y_poly, pred_poly)
    polygon_tail = threshold_weighted_crps(y_poly, pred_poly)
    polygon_zero = zero_brier(y_poly, pred_poly)

    per_event = []
    for event_id in np.flatnonzero(event_mask):
        polygon_ids = np.flatnonzero((event_index == event_id) & ~empty)
        if polygon_ids.size:
            p_crps = float(polygon_crps[polygon_ids].mean())
            p_tail = float(polygon_tail[polygon_ids].mean())
            p_zero = float(polygon_zero[polygon_ids].mean())
            c_score = 0.5 * float(total_crps[event_id]) + 0.5 * p_crps
            t_score = 0.5 * float(total_tail[event_id]) + 0.5 * p_tail
            z_score = 0.5 * float(total_zero[event_id]) + 0.5 * p_zero
        else:
            p_crps = p_tail = p_zero = np.nan
            c_score = float(total_crps[event_id])
            t_score = float(total_tail[event_id])
            z_score = float(total_zero[event_id])
        per_event.append((c_score, t_score, z_score, p_crps, p_tail, p_zero))

    per_event = np.asarray(per_event, dtype=float)
    c_mean = float(per_event[:, 0].mean())
    t_mean = float(per_event[:, 1].mean())
    z_mean = float(per_event[:, 2].mean())
    return {
        "split": split,
        "predictive_draws": int(pred_total.shape[0]),
        "event": total,
        "polygon_nonempty": polygon,
        "structurally_empty_polygons": int((polygon_mask & empty).sum()),
        "C": c_mean,
        "T": t_mean,
        "Z": z_mean,
        "S": c_mean + t_mean + 0.25 * z_mean,
        "polygon_crps_equal_event": float(np.nanmean(per_event[:, 3])),
        "polygon_twcrps100_equal_event": float(np.nanmean(per_event[:, 4])),
        "polygon_zero_brier_equal_event": float(np.nanmean(per_event[:, 5])),
    }


def score_multivariate_predictions(
    events,
    multi,
    pred_total: np.ndarray,
    pred_poly: np.ndarray,
    *,
    split: str = "Test",
    seed: int = 20260821,
) -> dict:
    """Score all three joint-model impacts through one common protocol.

    Event totals are restricted to available observations. Polygon scores use
    the public ``usable`` mask: structurally non-empty observations, with
    building damage additionally requiring a building-exposure layer. Every
    impact is scored on log(count+10) with the same ensemble CRPS estimator.
    """
    from .data import (IMPACT_TYPES, multi_event_totals,
                       multi_observed_vectors)

    pred_total = np.asarray(pred_total, dtype=float)
    pred_poly = np.asarray(pred_poly, dtype=float)
    if pred_total.ndim != 3 or pred_total.shape[2] != len(IMPACT_TYPES):
        raise ValueError(
            f"expected total predictions (draw,event,{len(IMPACT_TYPES)}), "
            f"got {pred_total.shape}"
        )
    if pred_poly.ndim != 2 or pred_poly.shape[0] != pred_total.shape[0]:
        raise ValueError("polygon predictions must be paired (draw,polygon)")

    observation = multi_observed_vectors(multi)
    log_total, available = multi_event_totals(events, multi)
    if pred_total.shape[1] != len(events) or pred_poly.shape[1] != len(
            observation["log_obs"]):
        raise ValueError("multivariate prediction layout does not match observations")

    test_event = np.asarray([event.flag == split for event in events], dtype=bool)
    train_polygon = observation["train"].numpy().astype(bool)
    split_polygon = train_polygon if split == "Train" else ~train_polygon
    y_polygon = observation["log_obs"].numpy()
    polygon_event = observation["event_index"].numpy()
    y_total = log_total.numpy()
    impact_index = observation["impact_index"].numpy()
    usable = observation["usable"].numpy().astype(bool)

    scores = {}
    for impact, name in enumerate(IMPACT_TYPES):
        polygon_mask = split_polygon & usable & (impact_index == impact)
        event_mask = test_event & available[:, impact].numpy().astype(bool)
        if not polygon_mask.any() or not event_mask.any():
            raise ValueError(f"{split} split has no usable {name} observations")
        polygon_crps = crps_ensemble(
            y_polygon[polygon_mask], pred_poly[:, polygon_mask],
        )
        polygon_events = polygon_event[polygon_mask]
        event_balanced_polygon_crps = float(np.mean([
            polygon_crps[polygon_events == event_id].mean()
            for event_id in np.unique(polygon_events)
        ]))
        scores[name] = {
            "event": _block_metrics(
                y_total[event_mask, impact],
                pred_total[:, event_mask, impact],
                seed=seed + impact * 100,
            ),
            "polygon": _block_metrics(
                y_polygon[polygon_mask], pred_poly[:, polygon_mask],
                seed=seed + impact * 100 + 10,
            ),
            "polygon_crps_equal_event": event_balanced_polygon_crps,
        }
    return {
        "split": split,
        "predictive_draws": int(pred_total.shape[0]),
        "polygon_mask": "usable",
        "impacts": scores,
    }
