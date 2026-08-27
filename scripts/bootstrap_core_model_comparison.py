#!/usr/bin/env python3
"""Paired held-out-event bootstrap for seed-ensemble mortality CRPS vs ABC."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from oddrin_npe.core.config import COMPARISON_DIR, OUTPUT_DIR  # noqa: E402
from oddrin_npe.core.data import (  # noqa: E402
    load_events_cached,
    load_multi_impacts_cached,
    multi_event_totals,
    multi_observed_vectors,
)
from oddrin_npe.core.evaluation import crps_ensemble  # noqa: E402


def _bootstrap_interval(
    event_delta: np.ndarray,
    polygon_delta: np.ndarray,
    polygon_event: np.ndarray,
    event_ids: np.ndarray,
    bootstrap_indices: np.ndarray,
) -> list[dict]:
    """Return event-mean and event-clustered polygon-equal delta summaries."""
    event_bootstrap = event_delta[bootstrap_indices].mean(axis=1)
    polygon_sums = np.asarray([
        polygon_delta[polygon_event == event_id].sum() for event_id in event_ids
    ])
    polygon_counts = np.asarray([
        (polygon_event == event_id).sum() for event_id in event_ids
    ])
    polygon_bootstrap = (
        polygon_sums[bootstrap_indices].sum(axis=1)
        / polygon_counts[bootstrap_indices].sum(axis=1)
    )
    rows = []
    for level, point, samples, n_units in (
        ("event", event_delta.mean(), event_bootstrap, len(event_delta)),
        ("polygon", polygon_delta.mean(), polygon_bootstrap, len(polygon_delta)),
    ):
        lower, upper = np.quantile(samples, (0.025, 0.975))
        rows.append({
            "level": level,
            "n_units": int(n_units),
            "delta_vs_abc": float(point),
            "delta_lower95": float(lower),
            "delta_upper95": float(upper),
            "bootstrap_fraction_npe_better": float((samples < 0).mean()),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary",
        type=Path,
        default=COMPARISON_DIR / "core_model_benchmark_all_seeds.csv",
    )
    parser.add_argument(
        "--abc-predictive",
        type=Path,
        default=(
            OUTPUT_DIR / "benchmarks" / "core_models_seed0" / "runs"
            / "abc_smc__joint_reference" / "predictive.pt"
        ),
    )
    parser.add_argument(
        "--ensemble-root",
        type=Path,
        default=OUTPUT_DIR / "benchmarks" / "core_models_multiseed" / "ensembles",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=COMPARISON_DIR / "core_model_benchmark_paired_bootstrap.csv",
    )
    parser.add_argument("--resamples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20_260_827)
    args = parser.parse_args()
    if args.resamples <= 0:
        raise SystemExit("--resamples must be positive")

    summary = pd.read_csv(args.summary)
    ensembles = summary.loc[summary["result_type"].eq("seed_ensemble")]
    if ensembles.empty:
        raise RuntimeError(f"{args.summary}: no seed_ensemble rows")

    events = load_events_cached()
    multi = load_multi_impacts_cached(events)
    observation = multi_observed_vectors(multi)
    total_observed, available = multi_event_totals(events, multi)
    test_event = np.asarray([event.flag == "Test" for event in events])
    test_event &= available[:, 0].numpy().astype(bool)
    event_ids = np.flatnonzero(test_event)

    impact = observation["impact_index"].numpy()
    train = observation["train"].numpy().astype(bool)
    usable = observation["usable"].numpy().astype(bool)
    mortality = impact == 0
    polygon_mask = (~train) & usable & mortality
    polygon_event = observation["event_index"].numpy()[polygon_mask]
    y_event = total_observed.numpy()[test_event, 0]
    y_polygon = observation["log_obs"].numpy()[polygon_mask]

    abc = torch.load(args.abc_predictive, map_location="cpu", weights_only=False)
    abc_event_prediction = abc["total_log"].numpy()[:, test_event, 0]
    abc_polygon_prediction = abc["polygon_log"].numpy()[:, polygon_mask]
    abc_event_crps = crps_ensemble(y_event, abc_event_prediction)
    abc_polygon_crps = crps_ensemble(y_polygon, abc_polygon_prediction)

    rng = np.random.default_rng(args.seed)
    bootstrap_indices = rng.integers(
        0, len(event_ids), size=(args.resamples, len(event_ids))
    )
    rows = []
    mortality_only_polygon_mask = ((~train) & usable)[mortality]
    for item in ensembles.itertuples(index=False):
        portable_path = args.ensemble_root / item.run_id / "predictive.pt"
        source = (
            portable_path
            if portable_path.is_file()
            else Path(item.run_directory) / "predictive.pt"
        )
        payload = torch.load(source, map_location="cpu", weights_only=False)
        if item.scope == "multivariate":
            event_prediction = payload["total_log"].numpy()[:, test_event, 0]
            polygon_prediction = payload["polygon_log"].numpy()[:, polygon_mask]
        else:
            event_prediction = payload["total_log"].numpy()[:, test_event]
            polygon_prediction = payload["polygon_log"].numpy()[:, mortality_only_polygon_mask]
        event_crps = crps_ensemble(y_event, event_prediction)
        polygon_crps = crps_ensemble(y_polygon, polygon_prediction)
        intervals = _bootstrap_interval(
            event_crps - abc_event_crps,
            polygon_crps - abc_polygon_crps,
            polygon_event,
            event_ids,
            bootstrap_indices,
        )
        for interval in intervals:
            model_crps = event_crps.mean() if interval["level"] == "event" else polygon_crps.mean()
            reference_crps = (
                abc_event_crps.mean()
                if interval["level"] == "event"
                else abc_polygon_crps.mean()
            )
            rows.append({
                "schema": "core-model-paired-bootstrap-v1",
                "model_id": item.model_id,
                "encoder": item.encoder,
                "bank_size": int(item.bank_size),
                "seed_list": item.seed_list,
                "bootstrap_seed": args.seed,
                "bootstrap_resamples": args.resamples,
                "cluster_unit": "held-out event",
                "model_crps": float(model_crps),
                "abc_smc_crps": float(reference_crps),
                **interval,
            })

    result = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    definitions = pd.DataFrame([
        (
            "delta_vs_abc", "negative favors NPE",
            "NPE seed-ensemble CRPS minus joint ABC-SMC CRPS.",
        ),
        (
            "delta_lower95", "negative favors NPE",
            "2.5th percentile of the paired held-out-event bootstrap delta.",
        ),
        (
            "delta_upper95", "negative favors NPE",
            "97.5th percentile of the paired held-out-event bootstrap delta.",
        ),
        (
            "bootstrap_fraction_npe_better", "closer to one favors NPE",
            "Fraction of paired bootstrap resamples with CRPS delta below zero; "
            "descriptive, not a posterior probability.",
        ),
        (
            "cluster_unit", "not a metric",
            "Events are resampled as clusters; every selected polygon for a "
            "sampled event is retained.",
        ),
    ], columns=["column", "direction", "definition"])
    definitions.to_csv(args.output.with_name(f"{args.output.stem}_definitions.csv"), index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
