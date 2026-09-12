"""Generate fresh simulator studies compatible with the report plotting commands.

SBC shares synthetic observations and posterior base draws between the two
historical per-impact Gaussian fits. Mortality-only calibration is simulated
fresh as well. Predictive recovery uses the reported fixed generating theta
and the retained pooled Gaussian checkpoint. This command writes data; plots
are rendered separately by ``python -m plots.calibration``.
"""
from __future__ import annotations
from oddrin_npe.core.config import PROJECT_ROOT as ROOT, MULTI_PARAM_NAMES, PARAM_NAMES
from pathlib import Path
import argparse
import hashlib
import json
import time
from oddrin_npe.core.sbc import randomized_normalized_ranks
from oddrin_npe.core.priors import Prior, MultiPrior
from oddrin_npe.core.data import load_events_cached, load_multi_impacts_cached, multi_event_totals
from oddrin_npe.simulation.mortality import MortalitySimulator
from oddrin_npe.strategies.npe import load_model

import torch
from oddrin_npe.simulation.multivariate import MultiImpactSimulator

def _simulate_multivariate_batched(
    simulator: MultiImpactSimulator,
    theta: torch.Tensor,
    *,
    batch_size: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate deterministic, independent simulator batches on one shared theta set."""

    polygons, totals = [], []
    for start in range(0, len(theta), batch_size):
        stop = min(len(theta), start + batch_size)
        out = simulator.simulate(
            theta[start:stop], subset="Train", seed=int(seed + start * 104_729)
        )
        polygons.append(out["poly"])
        totals.append(out["total"])
        print(f"multivariate simulation {stop}/{len(theta)}", flush=True)
    return torch.cat(polygons), torch.cat(totals)

@torch.no_grad()
def _posterior_diagnostics(
    model,
    polygon: torch.Tensor,
    total: torch.Tensor,
    truth: torch.Tensor,
    *,
    n_draws: int,
    levels: torch.Tensor,
    base_seed: int,
    tie_seed: int,
    observation_batch: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Stream posterior ensembles into ranks, coverage and posterior moments."""

    model.to(device).eval()
    n_observations, n_parameters = truth.shape
    ranks = torch.empty(n_observations, n_parameters, dtype=torch.float64)
    means = torch.empty(n_observations, n_parameters, dtype=torch.float32)
    sds = torch.empty_like(means)
    coverage = torch.empty(
        len(levels), n_observations, n_parameters, dtype=torch.bool
    )
    base_generator = torch.Generator(device="cpu").manual_seed(int(base_seed))
    tie_generator = torch.Generator(device="cpu").manual_seed(int(tie_seed))
    tails = (1.0 - levels.to(torch.float64)) / 2.0
    probabilities = torch.cat([tails, 1.0 - tails])

    for start in range(0, n_observations, observation_batch):
        stop = min(n_observations, start + observation_batch)
        batch = stop - start
        context = model.embedding(
            polygon[start:stop].to(device), total[start:stop].to(device)
        )
        # Base draws are generated on CPU so a CPU/CUDA execution choice does
        # not alter the posterior Monte Carlo stream.
        base = torch.randn(
            batch, n_draws, n_parameters, generator=base_generator
        ).to(device)
        expanded_context = context[:, None, :].expand(
            batch, n_draws, context.shape[-1]
        )
        draws = model.flow.push_base(
            base.reshape(-1, n_parameters),
            expanded_context.reshape(-1, context.shape[-1]),
        ).reshape(batch, n_draws, n_parameters).cpu()

        means[start:stop] = draws.mean(1)
        sds[start:stop] = draws.std(1, unbiased=True)
        ranks[start:stop] = randomized_normalized_ranks(
            draws, truth[start:stop], tie_generator=tie_generator
        )
        quantiles = torch.quantile(draws, probabilities.to(draws.dtype), dim=1)
        lo, hi = quantiles[: len(levels)], quantiles[len(levels) :]
        batch_truth = truth[start:stop][None, :, :]
        coverage[:, start:stop] = (batch_truth >= lo) & (batch_truth <= hi)
        print(f"posterior diagnostics {stop}/{n_observations}", flush=True)

    model.cpu().eval()
    return {
        "randomized_normalized_ranks": ranks,
        "posterior_mean": means,
        "posterior_sd": sds,
        "coverage": coverage,
    }


import numpy as np
import pandas as pd
import torch
from oddrin_npe.core.config import LOG_OFFSET
from oddrin_npe.core.data import IMPACT_TYPES
from oddrin_npe.core.evaluation import crps_ensemble
from oddrin_npe.simulation.multivariate import MultiImpactSimulator

THESIS_THETA = torch.tensor([
    0.40, 0.30, 12.30, 1.40,
    0.00, -0.15, -0.03, -0.03, -0.05, 0.00, 0.05, 0.15,
    0.55, 0.50, 0.60, 7.50, 0.60, 7.90, 0.68,
], dtype=torch.float32)

IMPACT_LABELS = {
    "mortality": "Mortality",
    "displacement": "Displacement",
    "buildDam": "Building damage",
}

DEFAULT_DISPLAY_EVENTS = {
    "mortality": 25,
    "displacement": 25,
    # Only 14 distinct observed values exist among the 17 usable held-out
    # building-damage events. Eight retains the range with clearer spacing.
    "buildDam": 8,
}

def _pseudo_log(values, sigma: float = 2.0, base: float = 10.0):
    values = np.asarray(values)
    return np.arcsinh(values / (2.0 * sigma)) / np.log(base)

def _nearest_interval(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Thesis-style 2.5%, 50%, 97.5% order-statistic summaries."""
    samples = np.asarray(samples, dtype=float)
    if samples.ndim != 2 or samples.shape[0] < 2:
        raise ValueError("samples must have shape (draws, events)")
    lo, median, hi = np.quantile(
        samples, [0.025, 0.5, 0.975], axis=0, method="nearest",
    )
    return lo, median, hi

def _simulate_totals_batched(
    simulator: MultiImpactSimulator,
    theta: torch.Tensor,
    *,
    subset: str,
    seed: int,
    batch_size: int,
    label: str,
) -> torch.Tensor:
    """Simulate raw-count totals while bounding the largest-event footprint."""
    if theta.ndim != 2 or not len(theta):
        raise ValueError("theta must contain at least one parameter row")
    chunks = []
    total_batches = (len(theta) + batch_size - 1) // batch_size
    for batch_index, start in enumerate(range(0, len(theta), batch_size)):
        stop = min(start + batch_size, len(theta))
        result = simulator.simulate(
            theta[start:stop], subset=subset,
            seed=seed + batch_index, log_scale=False,
        )
        chunks.append(result["total"])
        print(
            f"{label}: {stop:,}/{len(theta):,} draws "
            f"(batch {batch_index + 1}/{total_batches})",
            flush=True,
        )
    return torch.cat(chunks, dim=0)

def _maximin_indices(values: np.ndarray, maximum: int) -> np.ndarray:
    """Choose up to ``maximum`` ordered values with broad range coverage."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values):
        raise ValueError("values must be a non-empty vector")
    if maximum <= 0:
        raise ValueError("maximum must be positive")
    if len(values) <= maximum:
        return np.arange(len(values), dtype=int)
    if maximum == 1:
        midpoint = (values[0] + values[-1]) / 2.0
        return np.array([int(np.argmin(np.abs(values - midpoint)))])

    chosen = [0, len(values) - 1]
    while len(chosen) < maximum:
        distances = np.min(
            np.abs(values[:, None] - values[np.asarray(chosen)][None, :]),
            axis=1,
        )
        distances[np.asarray(chosen)] = -np.inf
        chosen.append(int(np.argmax(distances)))
    return np.asarray(sorted(chosen), dtype=int)

def _select_display_subset(
    block: pd.DataFrame,
    *,
    maximum: int = 25,
) -> tuple[pd.DataFrame, dict]:
    """Select sparse representatives across the observed pseudo-log range.

    Exact observed-count ties are collapsed deterministically by retaining the
    lowest event index. Endpoint-seeded maximin selection on the plotted
    pseudo-log coordinate then preserves the full range while reducing local
    crowding. Predictions and interval widths never enter the selection.
    """
    if maximum <= 0:
        raise ValueError("maximum display events must be positive")
    required = {"observed", "event_index"}
    missing = required - set(block.columns)
    if missing:
        raise ValueError(f"display selection is missing columns: {sorted(missing)}")
    if block.empty:
        raise ValueError("cannot select from an empty impact block")

    ordered = block.sort_values(
        ["observed", "event_index"], kind="stable",
    ).drop_duplicates("observed", keep="first").copy()
    transformed = _pseudo_log(ordered["observed"].to_numpy(float))
    keep = _maximin_indices(transformed, maximum)
    selected = ordered.iloc[keep].copy()
    selected = selected.sort_values(["observed", "event_index"], kind="stable")
    selected_transformed = _pseudo_log(selected["observed"].to_numpy(float))
    gaps = np.diff(selected_transformed)
    details = {
        "candidate_events": len(block),
        "distinct_observed_values": len(ordered),
        "displayed_events": len(selected),
        "maximum_display_events": int(maximum),
        "observed_min": float(selected["observed"].min()),
        "observed_max": float(selected["observed"].max()),
        "minimum_pseudo_log_gap": float(gaps.min()) if len(gaps) else None,
        "median_pseudo_log_gap": float(np.median(gaps)) if len(gaps) else None,
        "selection_rule": (
            "collapse exact observed-count ties by lowest event_index, then "
            "endpoint-seeded maximin on pseudo-log(observed)"
        ),
        "selection_is_display_only": True,
    }
    return selected, details

def _mark_display_subsets(
    frame: pd.DataFrame,
    *,
    maximum_by_impact: dict[str, int],
) -> tuple[pd.DataFrame, dict]:
    marked = frame.copy()
    marked["display_selected"] = False
    marked["display_rank"] = pd.Series(pd.NA, index=marked.index, dtype="Int64")
    details = {}
    for impact in IMPACT_TYPES:
        selected, impact_details = _select_display_subset(
            marked.loc[marked["impact"] == impact],
            maximum=maximum_by_impact[impact],
        )
        marked.loc[selected.index, "display_selected"] = True
        marked.loc[selected.index, "display_rank"] = np.arange(1, len(selected) + 1)
        impact_details["selected_event_indices"] = (
            selected["event_index"].astype(int).tolist()
        )
        if "event_id" in selected:
            impact_details["selected_event_ids"] = (
                selected["event_id"].astype(int).tolist()
            )
        impact_details["selected_observed_counts"] = (
            selected["observed"].astype(float).tolist()
        )
        details[impact] = impact_details
    return marked, details

def _summarise(
    events,
    event_indices: torch.Tensor,
    available: torch.Tensor,
    observed: torch.Tensor,
    posterior_predictive: torch.Tensor,
    true_predictive: torch.Tensor,
) -> tuple[pd.DataFrame, dict]:
    rows = []
    metrics = {}
    for impact_index, impact in enumerate(IMPACT_TYPES):
        usable = available[event_indices, impact_index].numpy()
        y = observed[0, :, impact_index].numpy()[usable]
        post = posterior_predictive[:, :, impact_index].numpy()[:, usable]
        truth = true_predictive[:, :, impact_index].numpy()[:, usable]
        global_indices = event_indices.numpy()[usable]

        post_lo, post_median, post_hi = _nearest_interval(post)
        true_lo, true_median, true_hi = _nearest_interval(truth)
        log_y = np.log(y + LOG_OFFSET)
        log_post = np.log(post + LOG_OFFSET)
        log_true = np.log(truth + LOG_OFFSET)
        metrics[impact] = {
            "test_events": len(y),
            "posterior_predictive_crps_log_count_plus_10": float(
                crps_ensemble(log_y, log_post).mean()
            ),
            "true_predictive_crps_log_count_plus_10": float(
                crps_ensemble(log_y, log_true).mean()
            ),
            "posterior_predictive_coverage95": float(
                ((y >= post_lo) & (y <= post_hi)).mean()
            ),
            "true_predictive_coverage95": float(
                ((y >= true_lo) & (y <= true_hi)).mean()
            ),
            "posterior_predictive_mean_log_residual": float(
                (log_y - np.log(post_median + LOG_OFFSET)).mean()
            ),
            "true_predictive_mean_log_residual": float(
                (log_y - np.log(true_median + LOG_OFFSET)).mean()
            ),
        }
        for column, global_index in enumerate(global_indices):
            event = events[int(global_index)]
            rows.append({
                "impact": impact,
                "impact_label": IMPACT_LABELS[impact],
                "event_index": int(global_index),
                "event_id": int(event.event_id),
                "event_name": event.name,
                "split": event.flag,
                "observed": float(y[column]),
                "posterior_lower95": float(post_lo[column]),
                "posterior_median": float(post_median[column]),
                "posterior_upper95": float(post_hi[column]),
                "true_lower95": float(true_lo[column]),
                "true_median": float(true_median[column]),
                "true_upper95": float(true_hi[column]),
            })
    return pd.DataFrame(rows), metrics

SBC_NAME = "multivariate_gaussian_sbc_compact.pt"
PREDICTIVE_NAME = "npe_245k_pooled_simulated_predictive_vs_true"


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _record(path, expected_dim, expected_pooling=None):
    path = Path(path).resolve()
    events = load_events_cached()
    model = load_model(events, path=path)
    if model.hparams["dim"] != expected_dim:
        raise ValueError(f"{path}: expected {expected_dim} parameters")
    if expected_pooling and getattr(model.embedding, "pooling", None) != expected_pooling:
        raise ValueError(f"{path}: expected {expected_pooling} encoder")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    metadata = payload.get("meta", {})
    return model, {"path": str(path), "sha256": _hash(path), "bank_rows": metadata.get("n_sims", metadata.get("bank_rows")), "name": path.stem}


def generate_sbc(args):
    """Create the compact artifact used by report Figures 3.1–3.3."""
    started = time.monotonic()
    events = load_events_cached()
    multi = load_multi_impacts_cached(events)
    small_model, small_meta = _record(args.small_checkpoint, 19, "per_impact")
    large_model, large_meta = _record(args.large_checkpoint, 19, "per_impact")
    mortality_model, mortality_meta = _record(args.mortality_checkpoint, 12)
    if small_meta["bank_rows"] != 61440 or large_meta["bank_rows"] != 245760 or mortality_meta["bank_rows"] != 245760:
        raise ValueError("These report panels compare 61,440 and 245,760 simulation fits; checkpoint metadata must record those budgets")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(args.seed)
        truth = MultiPrior().sample(args.observations).cpu()
        torch.manual_seed(args.seed + 101)
        mortality_truth = Prior().sample(args.observations).cpu()
    simulator = MultiImpactSimulator(events, multi, device=args.sim_device)
    poly, total = _simulate_multivariate_batched(simulator, truth, batch_size=args.simulation_batch, seed=args.seed + 1_000_003)
    levels = torch.arange(0.05, 1.0, 0.05, dtype=torch.float64)
    opts = dict(n_draws=args.posterior_draws, levels=levels, base_seed=args.seed + 2_000_003,
                tie_seed=args.seed + 3_000_017, observation_batch=args.posterior_batch, device=torch.device(args.device))
    small = _posterior_diagnostics(small_model, poly, total, truth, **opts)
    large = _posterior_diagnostics(large_model, poly, total, truth, **opts)
    mortality_simulator = MortalitySimulator(events, device=args.sim_device)
    mpoly, mtotal = _simulate_multivariate_batched(mortality_simulator, mortality_truth,
        batch_size=args.simulation_batch, seed=args.seed + 1_000_104)
    mortality = _posterior_diagnostics(mortality_model, mpoly, mtotal, mortality_truth,
        **(opts | {"base_seed": args.seed + 2_000_104, "tie_seed": args.seed + 3_000_118}))
    mortality.update(theta_true=mortality_truth, checkpoint_sha256=mortality_meta["sha256"])
    artifact = {
        "schema": "gaussian-npe-publication-sbc-v1", "levels": levels,
        "parameter_names": {"mortality": list(PARAM_NAMES), "multivariate": list(MULTI_PARAM_NAMES)},
        "procedure": {"n_sbc": args.observations, "n_posterior": args.posterior_draws,
            "central_intervals": True, "rank_definition": "(below truth + U*(ties+1))/(L+1)",
            "paired_bank_comparison": True, "real_outcomes_used": False,
            "mortality_protocol": "Fresh prior-predictive calibration; report archive combined two replications"},
        "seeds": {"base": args.seed, "mortality_offset": 101, "simulator_offset": 1_000_003,
                  "posterior_offset": 2_000_003, "tie_offset": 3_000_017},
        "checkpoints": {"multivariate_61k": small_meta, "multivariate_245k": large_meta, "mortality_245k": mortality_meta},
        "multivariate": {"theta_true": truth, "small": small, "large": large},
        "mortality_245k": mortality,
        "runtime": {"seconds": time.monotonic()-started, "torch": str(torch.__version__),
                    "device": args.device, "sim_device": args.sim_device},
    }
    path = args.output_dir / SBC_NAME
    torch.save(artifact, path)
    print(f"Saved {path}", flush=True)
    return path


def generate_predictive(args):
    """Create the per-event summaries and raw draws used by report Figure 3.4."""
    events = load_events_cached()
    multi = load_multi_impacts_cached(events)
    model, checkpoint = _record(args.predictive_checkpoint, len(THESIS_THETA), "pooled_across_impacts")
    simulator = MultiImpactSimulator(events, multi, device=args.sim_device)
    train = torch.tensor([event.flag == "Train" for event in events])
    test = ~train
    poly_train = train[simulator.poly_event_index("All")]
    observed = simulator.simulate(THESIS_THETA, subset="All", seed=args.seed + 4_000_037, log_scale=True)
    model.to(args.device).eval()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(args.seed + 5_000_081)
        theta = model.sample(args.predictive_draws, observed["poly"][:, poly_train].to(args.device),
                             observed["total"][:, train, :].to(args.device)).cpu()
    model.cpu()
    if not torch.isfinite(theta).all():
        raise RuntimeError("non-finite posterior draws")
    posterior = _simulate_totals_batched(simulator, theta, subset="Test", seed=args.seed + 6_000_089,
        batch_size=args.simulation_batch, label="posterior predictive")
    truth = _simulate_totals_batched(simulator, THESIS_THETA.repeat(args.predictive_draws,1),
        subset="Test", seed=args.seed + 7_000_103, batch_size=args.simulation_batch, label="true predictive")
    y = (observed["total"][:, test, :].exp()-LOG_OFFSET).clamp_min(0.0).round()
    ids = torch.where(test)[0]
    _, available = multi_event_totals(events, multi)
    frame, metrics = _summarise(events, ids, available, y, posterior, truth)
    frame, selection = _mark_display_subsets(frame, maximum_by_impact=DEFAULT_DISPLAY_EVENTS)
    metadata = {"schema": "simulated-predictive-comparison-v3", "checkpoint": checkpoint,
                "synthetic_truth": dict(zip(MULTI_PARAM_NAMES, THESIS_THETA.tolist())),
                "draws": args.predictive_draws, "seed": args.seed, "metrics": metrics,
                "display_selection": selection, "scope": "held-out synthetic event totals; all three impacts"}
    stem = args.output_dir / PREDICTIVE_NAME
    frame.to_csv(stem.with_suffix(".csv"), index=False)
    stem.with_suffix(".json").write_text(json.dumps(metadata, indent=2, allow_nan=False)+"\n")
    torch.save({"theta_true": THESIS_THETA, "posterior_theta": theta, "observed_test_total": y,
                "posterior_predictive_total": posterior, "true_predictive_total": truth,
                "test_event_index": ids, "metadata": metadata}, args.output_dir / f"{PREDICTIVE_NAME}_samples.pt")
    print(f"Saved {stem.with_suffix('.csv')}", flush=True)
    return stem.with_suffix(".csv")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", choices=("sbc","predictive","all"), default="all")
    p.add_argument("--output-dir", type=Path, default=ROOT / "results/generated/simulated_studies")
    p.add_argument("--small-checkpoint", type=Path, default=ROOT / "checkpoints/sbc/multivariate_gaussian_per_impact_61k.pt")
    p.add_argument("--large-checkpoint", type=Path, default=ROOT / "checkpoints/sbc/multivariate_gaussian_per_impact_245k.pt")
    p.add_argument("--mortality-checkpoint", type=Path, default=ROOT / "checkpoints/sbc/mortality_gaussian_245k.pt")
    p.add_argument("--predictive-checkpoint", type=Path, default=ROOT / "checkpoints/core_models/multivariate_gaussian__pooled_across_impacts__n245760__seed0.pt")
    p.add_argument("--observations", type=int, default=1000)
    p.add_argument("--posterior-draws", type=int, default=1000)
    p.add_argument("--predictive-draws", type=int, default=200)
    p.add_argument("--simulation-batch", type=int, default=20)
    p.add_argument("--posterior-batch", type=int, default=10)
    p.add_argument("--seed", type=int, default=41000021)
    p.add_argument("--device", default="cpu")
    p.add_argument("--sim-device", default="cpu")
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args(argv)
    if args.observations < 2 or args.posterior_draws < 2 or args.predictive_draws < 2:
        p.error("at least two synthetic observations and posterior/predictive draws are required")
    if min(args.simulation_batch,args.posterior_batch,args.threads) < 1:
        p.error("batch sizes and thread count must be positive")
    torch.set_num_threads(args.threads)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.study in ("sbc","all"):
        generate_sbc(args)
    if args.study in ("predictive","all"):
        generate_predictive(args)


if __name__ == "__main__":
    main()
