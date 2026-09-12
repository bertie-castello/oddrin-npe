from __future__ import annotations
from plots._paths import ROOT, RESULTS, FIGURES, TABLES
from oddrin_npe.core.plotting import save_publication_figure

from dataclasses import dataclass
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from oddrin_npe.core.plotting import PUBLICATION_RCPARAMS
from oddrin_npe.core.config import ABCSMC_FILE, LAPLACE_SCALE, LOG_OFFSET, MULTI_PARAM_NAMES, MULTI_UNIFORM_BOUNDS
from oddrin_npe.core.data import load_events_cached, load_multi_impacts_cached, multi_event_totals, multi_observed_vectors
from oddrin_npe.core.reference import ABC_JOINT_PARAMETER_INDEX

SCHEMA = "real-data-multivariate-gaussian-245k-v1"

NPE_LABEL = "Multivariate Gaussian NPE"

ABC_LABEL = "ABC-SMC"

METHOD_ORDER = (NPE_LABEL, ABC_LABEL)

NPE_COLOUR = "#0072B2"

ABC_COLOUR = "#D55E00"

PRIOR_COLOUR = "#B8B8B8"

GRID_COLOUR = "#E1E1E1"

ZERO_COLOUR = "#333333"

DOTS = (0, (1.4, 1.6))

DEFAULT_NPE_PREDICTIVE = RESULTS / "benchmarks/core_models_multiseed/ensembles/multivariate_gaussian__pooled_across_impacts__n245760__seed_ensemble/predictive.pt"

DEFAULT_ABC_PREDICTIVE = RESULTS / "benchmarks/core_models_seed0/runs/abc_smc__joint_reference/predictive.pt"

DEFAULT_NPE_POSTERIORS = tuple(RESULTS / "benchmarks" / f"core_models_seed{seed}" / "runs" / f"multivariate_gaussian__pooled_across_impacts__n245760__seed{seed}" / "posterior.pt" for seed in range(3))

DISPLAY_LABELS = {
    "sigma": r"$\sigma$",
    "tau": r"$\tau$",
    "mu": r"$\mu$",
    "kappa": r"$\kappa$",
    "b_PDens": r"$\beta_1$",
    "b_SHDI": r"$\beta_2$",
    "b_GNIc": r"$\beta_3$",
    "b_Vs30": r"$\beta_4$",
    "b_EQFreq": r"$\beta_5$",
    "b_night": r"$\beta_6$",
    "b_firsthaz": r"$\beta_7$",
    "b_night_x_firsthaz": r"$\beta_8$",
    "sigma_disp": r"$\sigma_{\mathrm{disp}}$",
    "sigma_bd": r"$\sigma_{\mathrm{bd}}$",
    "rho": r"$\rho$",
    "mu_disp": r"$\mu_{\mathrm{disp}}$",
    "kappa_disp": r"$\kappa_{\mathrm{disp}}$",
    "mu_bd": r"$\mu_{\mathrm{bd}}$",
    "kappa_bd": r"$\kappa_{\mathrm{bd}}$",
}

@dataclass(frozen=True)
class EvaluationData:
    """Common held-out mortality observations and predictive ensembles."""

    y_event: np.ndarray
    y_polygon: np.ndarray
    event_positions: np.ndarray
    event_ids: np.ndarray
    event_names: tuple[str, ...]
    polygon_event_position: np.ndarray
    predictions: dict[str, tuple[np.ndarray, np.ndarray]]

def _load_torch_mapping(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError(f"{path}: expected a dictionary payload")
    return payload

def load_evaluation_data(
    npe_predictive: Path = DEFAULT_NPE_PREDICTIVE,
    abc_predictive: Path = DEFAULT_ABC_PREDICTIVE,
) -> EvaluationData:
    """Load exactly the observations used by the paired CRPS benchmark."""

    events = load_events_cached()
    multi = load_multi_impacts_cached(events)
    observation = multi_observed_vectors(multi)
    total_observed, available = multi_event_totals(events, multi)

    test_event = np.asarray([event.flag == "Test" for event in events], dtype=bool)
    test_event &= available[:, 0].numpy().astype(bool)
    event_positions = np.flatnonzero(test_event)
    event_ids = np.asarray([events[index].event_id for index in event_positions], dtype=int)
    event_names = tuple(events[index].name for index in event_positions)

    impact = observation["impact_index"].numpy()
    train = observation["train"].numpy().astype(bool)
    usable = observation["usable"].numpy().astype(bool)
    polygon_mask = (~train) & usable & (impact == 0)
    polygon_global_event = observation["event_index"].numpy()[polygon_mask]
    event_lookup = {event: position for position, event in enumerate(event_positions)}
    try:
        polygon_event_position = np.asarray(
            [event_lookup[int(event)] for event in polygon_global_event], dtype=int
        )
    except KeyError as error:
        raise ValueError("a scored polygon belongs to a non-scored event") from error

    y_event = total_observed.numpy()[test_event, 0].astype(float)
    y_polygon = observation["log_obs"].numpy()[polygon_mask].astype(float)
    npe = _load_torch_mapping(Path(npe_predictive))
    abc = _load_torch_mapping(Path(abc_predictive))

    def select(payload: dict, source: Path) -> tuple[np.ndarray, np.ndarray]:
        missing = {"total_log", "polygon_log"}.difference(payload)
        if missing:
            raise ValueError(f"{source}: missing keys {sorted(missing)}")
        total = payload["total_log"].numpy()[:, test_event, 0].astype(float)
        polygon = payload["polygon_log"].numpy()[:, polygon_mask].astype(float)
        if total.ndim != 2 or total.shape[1] != len(y_event):
            raise ValueError(f"{source}: event prediction shape mismatch {total.shape}")
        if polygon.ndim != 2 or polygon.shape[1] != len(y_polygon):
            raise ValueError(f"{source}: polygon prediction shape mismatch {polygon.shape}")
        if not np.isfinite(total).all() or not np.isfinite(polygon).all():
            raise ValueError(f"{source}: predictions contain non-finite values")
        return total, polygon

    data = EvaluationData(
        y_event=y_event,
        y_polygon=y_polygon,
        event_positions=event_positions,
        event_ids=event_ids,
        event_names=event_names,
        polygon_event_position=polygon_event_position,
        predictions={
            NPE_LABEL: select(npe, Path(npe_predictive)),
            ABC_LABEL: select(abc, Path(abc_predictive)),
        },
    )
    if len(data.y_event) != 57 or len(data.y_polygon) != 579:
        raise ValueError(
            "controlled benchmark cohort changed: expected 57 events and 579 "
            f"polygons, found {len(data.y_event)} and {len(data.y_polygon)}"
        )
    counts = np.bincount(data.polygon_event_position, minlength=len(data.y_event))
    if np.any(counts == 0):
        raise ValueError("every held-out event must have a scored mortality polygon")
    return data

def bootstrap_indices(n_units: int, n_bootstrap: int, seed: int) -> np.ndarray:
    if n_units <= 0 or n_bootstrap <= 0:
        raise ValueError("n_units and n_bootstrap must be positive")
    # Keep NumPy's default integer dtype: the controlled benchmark used this
    # exact generator call, and requesting int16 changes the random bit stream.
    return np.random.default_rng(seed).integers(
        0, n_units, size=(n_bootstrap, n_units)
    )

def bootstrap_multiplicities(indices: np.ndarray, n_units: int) -> np.ndarray:
    indices = np.asarray(indices, dtype=int)
    if indices.ndim != 2 or indices.shape[1] != n_units:
        raise ValueError("bootstrap index matrix has the wrong shape")
    weights = np.zeros((len(indices), n_units), dtype=np.int16)
    rows = np.repeat(np.arange(len(indices)), n_units)
    np.add.at(weights, (rows, indices.ravel()), 1)
    return weights

def randomized_pit(
    observed_log: np.ndarray,
    predictive_log: np.ndarray,
    uniforms: np.ndarray,
) -> np.ndarray:
    """Discrete randomized PIT with caller-supplied common tie uniforms."""

    observed_count = np.rint(np.exp(np.asarray(observed_log)) - LOG_OFFSET)
    predictive_count = np.rint(np.exp(np.asarray(predictive_log)) - LOG_OFFSET)
    uniforms = np.asarray(uniforms, dtype=float)
    if predictive_count.ndim != 2 or predictive_count.shape[1] != len(observed_count):
        raise ValueError("predictive PIT array has the wrong shape")
    if uniforms.shape != observed_count.shape or np.any((uniforms < 0) | (uniforms > 1)):
        raise ValueError("PIT uniforms must have one value in [0,1] per observation")
    below = (predictive_count < observed_count[None, :]).mean(axis=0)
    tied = (predictive_count == observed_count[None, :]).mean(axis=0)
    return below + uniforms * tied

def cluster_ecdf_band(
    values: np.ndarray,
    cluster: np.ndarray,
    weights: np.ndarray,
    grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Point ECDF and pointwise cluster-bootstrap percentile band."""

    values = np.asarray(values, dtype=float)
    cluster = np.asarray(cluster, dtype=int)
    grid = np.asarray(grid, dtype=float)
    n_clusters = weights.shape[1]
    if values.ndim != 1 or cluster.shape != values.shape:
        raise ValueError("values and cluster must be equal-length vectors")
    if len(values) == 0 or np.any(cluster < 0) or np.any(cluster >= n_clusters):
        raise ValueError("invalid cluster labels")

    counts = np.stack([
        (values[cluster == unit, None] <= grid[None, :]).sum(axis=0)
        for unit in range(n_clusters)
    ]).astype(float)
    sizes = np.bincount(cluster, minlength=n_clusters).astype(float)
    denominators = weights @ sizes
    if np.any(denominators <= 0):
        raise ValueError("bootstrap replicate contains no observations")
    bootstrap = (weights @ counts) / denominators[:, None]
    lower, upper = np.quantile(bootstrap, (0.025, 0.975), axis=0)
    point = (values[:, None] <= grid[None, :]).mean(axis=0)
    return point, lower, upper

def _cluster_bootstrap_median(
    values: np.ndarray,
    cluster: np.ndarray,
    weights: np.ndarray,
    *,
    chunk_size: int = 500,
) -> np.ndarray:
    """Exact medians after duplicating every observation in sampled clusters."""

    values = np.asarray(values, dtype=float)
    cluster = np.asarray(cluster, dtype=int)
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    sorted_clusters = cluster[order]
    cluster_sizes = np.bincount(cluster, minlength=weights.shape[1])
    totals = weights @ cluster_sizes
    result = np.empty(len(weights), dtype=float)
    for start in range(0, len(weights), chunk_size):
        stop = min(start + chunk_size, len(weights))
        expanded_weights = weights[start:stop, sorted_clusters]
        cumulative = np.cumsum(expanded_weights, axis=1)
        total = totals[start:stop]
        lower_rank = (total - 1) // 2
        upper_rank = total // 2
        lower_index = (cumulative > lower_rank[:, None]).argmax(axis=1)
        upper_index = (cumulative > upper_rank[:, None]).argmax(axis=1)
        result[start:stop] = (
            sorted_values[lower_index] + sorted_values[upper_index]
        ) / 2.0
    return result

def _bootstrap_linear_trend(
    x: np.ndarray,
    y: np.ndarray,
    indices: np.ndarray,
    x_grid: np.ndarray,
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """OLS trend and paired event-bootstrap coefficient/prediction intervals."""

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("x and y must be equal-length vectors")
    x_mean = x.mean()
    slope = float(np.sum((x - x_mean) * (y - y.mean())) / np.sum((x - x_mean) ** 2))
    intercept = float(y.mean() - slope * x_mean)
    xb = x[indices]
    yb = y[indices]
    xb_mean = xb.mean(axis=1)
    yb_mean = yb.mean(axis=1)
    denominator = np.sum((xb - xb_mean[:, None]) ** 2, axis=1)
    slope_boot = np.divide(
        np.sum((xb - xb_mean[:, None]) * (yb - yb_mean[:, None]), axis=1),
        denominator,
        out=np.full_like(denominator, np.nan, dtype=float),
        where=denominator > 0,
    )
    intercept_boot = yb_mean - slope_boot * xb_mean
    valid = np.isfinite(slope_boot) & np.isfinite(intercept_boot)
    predictions = (
        intercept_boot[valid, None] + slope_boot[valid, None] * x_grid[None, :]
    )
    lower, upper = np.quantile(predictions, (0.025, 0.975), axis=0)
    slope_interval = np.quantile(slope_boot[valid], (0.025, 0.975))
    return slope, intercept, slope_interval, intercept + slope * x_grid, lower, upper

def compute_predictive_diagnostics(
    data: EvaluationData,
    indices: np.ndarray,
    *,
    pit_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute PIT ECDFs, sharpness, and event-size residual trends."""

    n_events = len(data.y_event)
    weights = bootstrap_multiplicities(indices, n_events)
    grid = np.linspace(0.0, 1.0, 101)
    rng = np.random.default_rng(pit_seed)
    event_uniform = rng.uniform(size=len(data.y_event))
    polygon_uniform = rng.uniform(size=len(data.y_polygon))
    calibration_rows = []
    sharpness_rows = []
    residual_rows = []
    trend_rows = []

    event_cluster = np.arange(n_events, dtype=int)
    level_definitions = (
        ("Event totals", data.y_event, event_cluster, event_uniform, 0),
        (
            "Polygons",
            data.y_polygon,
            data.polygon_event_position,
            polygon_uniform,
            1,
        ),
    )
    for method in METHOD_ORDER:
        event_prediction, polygon_prediction = data.predictions[method]
        for level, observed, cluster, uniforms, prediction_index in level_definitions:
            prediction = (event_prediction, polygon_prediction)[prediction_index]
            pit = randomized_pit(observed, prediction, uniforms)
            point, lower, upper = cluster_ecdf_band(
                pit, cluster, weights, grid
            )
            for x, estimate, lo, hi in zip(grid, point, lower, upper):
                calibration_rows.append({
                    "schema": SCHEMA,
                    "level": level,
                    "method": method,
                    "predictive_quantile": float(x),
                    "empirical_cdf": float(estimate),
                    "ci95_low": float(lo),
                    "ci95_high": float(hi),
                    "pit_seed": int(pit_seed),
                    "bootstrap_resamples": len(indices),
                    "cluster_unit": "held-out event",
                })

            width = np.quantile(prediction, 0.95, axis=0) - np.quantile(
                prediction, 0.05, axis=0
            )
            width_boot = _cluster_bootstrap_median(width, cluster, weights)
            width_lower, width_upper = np.quantile(width_boot, (0.025, 0.975))
            sharpness_rows.append({
                "schema": SCHEMA,
                "level": level,
                "method": method,
                "median_width90": float(np.median(width)),
                "ci95_low": float(width_lower),
                "ci95_high": float(width_upper),
                "n_observations": len(observed),
                "scale": "log(count + 10)",
                "bootstrap_resamples": len(indices),
                "cluster_unit": "held-out event",
            })

        median = np.median(event_prediction, axis=0)
        residual = data.y_event - median
        observed_count = np.rint(np.exp(data.y_event) - LOG_OFFSET).astype(int)
        for position in range(n_events):
            residual_rows.append({
                "schema": SCHEMA,
                "method": method,
                "event_position": int(data.event_positions[position]),
                "event_id": int(data.event_ids[position]),
                "event_name": data.event_names[position],
                "observed_count": int(observed_count[position]),
                "observed_log_count_plus_10": float(data.y_event[position]),
                "predictive_median_log_count_plus_10": float(median[position]),
                "signed_residual": float(residual[position]),
                "residual_definition": "observed minus predictive median",
            })
        x_grid = np.linspace(data.y_event.min(), data.y_event.max(), 100)
        slope, intercept, slope_ci, trend, lower, upper = _bootstrap_linear_trend(
            data.y_event, residual, indices, x_grid
        )
        for x, estimate, lo, hi in zip(x_grid, trend, lower, upper):
            trend_rows.append({
                "schema": SCHEMA,
                "method": method,
                "observed_log_count_plus_10": float(x),
                "trend_residual": float(estimate),
                "ci95_low": float(lo),
                "ci95_high": float(hi),
                "slope": slope,
                "intercept": intercept,
                "slope_ci95_low": float(slope_ci[0]),
                "slope_ci95_high": float(slope_ci[1]),
                "bootstrap_resamples": len(indices),
            })

    return (
        pd.DataFrame(calibration_rows),
        pd.DataFrame(sharpness_rows),
        pd.DataFrame(residual_rows),
        pd.DataFrame(trend_rows),
    )

def _method_colour(method: str) -> str:
    return NPE_COLOUR if method == NPE_LABEL else ABC_COLOUR

def _count_tick_positions() -> tuple[np.ndarray, list[str]]:
    counts = np.asarray([0, 10, 100, 1_000, 10_000, 100_000], dtype=float)
    labels = ["0", "10", "100", "1k", "10k", "100k"]
    return np.log(counts + LOG_OFFSET), labels

def make_predictive_diagnostic_figure(
    calibration: pd.DataFrame,
    sharpness: pd.DataFrame,
    residuals: pd.DataFrame,
    trends: pd.DataFrame,
) -> mpl.figure.Figure:
    """Five-axis figure: two calibration facets, two width facets, one bias panel."""

    with mpl.rc_context(PUBLICATION_RCPARAMS):
        fig = plt.figure(figsize=(7.2, 4.65))
        layout = fig.add_gridspec(
            2, 3, width_ratios=(1.18, 0.86, 1.18), hspace=0.43, wspace=0.48
        )
        pit_axes = [fig.add_subplot(layout[row, 0]) for row in range(2)]
        width_axes = [fig.add_subplot(layout[row, 1]) for row in range(2)]
        residual_axis = fig.add_subplot(layout[:, 2])

        for row, level in enumerate(("Event totals", "Polygons")):
            pit_axis = pit_axes[row]
            pit_axis.plot([0, 1], [0, 1], color=ZERO_COLOUR, ls=DOTS, lw=0.9, zorder=1)
            for method in METHOD_ORDER:
                block = calibration.loc[
                    calibration["level"].eq(level) & calibration["method"].eq(method)
                ].sort_values("predictive_quantile")
                colour = _method_colour(method)
                pit_axis.fill_between(
                    block["predictive_quantile"], block["ci95_low"], block["ci95_high"],
                    color=colour, alpha=0.12, linewidth=0, zorder=2,
                )
                pit_axis.plot(
                    block["predictive_quantile"], block["empirical_cdf"],
                    color=colour, lw=1.2, zorder=3,
                )
            pit_axis.set_xlim(0, 1)
            pit_axis.set_ylim(0, 1)
            pit_axis.set_aspect("equal", adjustable="box")
            pit_axis.grid(color=GRID_COLOUR, lw=0.45)
            pit_axis.set_ylabel("Empirical CDF")
            pit_axis.set_xlabel("Randomized PIT")
            prefix = "(a) " if row == 0 else ""
            pit_axis.set_title(prefix + level, loc="left", pad=3)
            pit_axis.text(
                0.97, 0.05,
                "n = 57" if level == "Event totals" else "n = 579",
                transform=pit_axis.transAxes, ha="right", va="bottom", color="0.35",
                fontsize=5.8,
            )

            width_axis = width_axes[row]
            block = sharpness.loc[sharpness["level"].eq(level)].set_index("method")
            y_positions = {NPE_LABEL: 1.0, ABC_LABEL: 0.0}
            for method in METHOD_ORDER:
                item = block.loc[method]
                estimate = float(item["median_width90"])
                lower = float(item["ci95_low"])
                upper = float(item["ci95_high"])
                width_axis.errorbar(
                    estimate, y_positions[method],
                    xerr=np.asarray([[estimate - lower], [upper - estimate]]),
                    fmt="o" if method == NPE_LABEL else "s",
                    color=_method_colour(method), markeredgecolor="white",
                    markeredgewidth=0.45, markersize=4.8, elinewidth=1.1,
                    capsize=2.4, zorder=3,
                )
                width_axis.text(
                    upper, y_positions[method] + 0.18, f"{estimate:.2f}",
                    ha="right", va="bottom", color=_method_colour(method), fontsize=5.8,
                )
            width_axis.set_yticks([1, 0], ["NPE", "ABC-SMC"])
            width_axis.set_ylim(-0.55, 1.55)
            width_axis.set_xlim(left=0)
            width_axis.xaxis.set_major_locator(MaxNLocator(4))
            width_axis.grid(axis="x", color=GRID_COLOUR, lw=0.45)
            width_axis.tick_params(axis="y", length=0)
            width_axis.spines["top"].set_visible(False)
            width_axis.spines["right"].set_visible(False)
            width_axis.set_xlabel(r"90% width on $\log(y+10)$")
            prefix = "(b) " if row == 0 else ""
            width_axis.set_title(prefix + level, loc="left", pad=3)

        for method in METHOD_ORDER:
            points = residuals.loc[residuals["method"].eq(method)].sort_values(
                "observed_log_count_plus_10"
            )
            trend = trends.loc[trends["method"].eq(method)].sort_values(
                "observed_log_count_plus_10"
            )
            colour = _method_colour(method)
            x_offset = -0.018 if method == NPE_LABEL else 0.018
            residual_axis.scatter(
                points["observed_log_count_plus_10"] + x_offset,
                points["signed_residual"],
                s=11, marker="o" if method == NPE_LABEL else "s",
                facecolor=colour if method == NPE_LABEL else "white",
                edgecolor=colour, linewidth=0.55, alpha=0.58, zorder=2,
            )
            residual_axis.fill_between(
                trend["observed_log_count_plus_10"], trend["ci95_low"],
                trend["ci95_high"], color=colour, alpha=0.10, linewidth=0,
                zorder=1,
            )
            residual_axis.plot(
                trend["observed_log_count_plus_10"], trend["trend_residual"],
                color=colour, lw=1.25, zorder=3,
            )
        residual_axis.axhline(0, color=ZERO_COLOUR, ls=DOTS, lw=0.9, zorder=1)
        tick_positions, tick_labels = _count_tick_positions()
        residual_axis.set_xticks(tick_positions, tick_labels)
        residual_axis.set_xlim(
            residuals["observed_log_count_plus_10"].min() - 0.12,
            residuals["observed_log_count_plus_10"].max() + 0.18,
        )
        residual_axis.grid(color=GRID_COLOUR, lw=0.45)
        residual_axis.set_xlabel("Observed event deaths")
        residual_axis.set_ylabel(r"Observed $-$ predictive median on $\log(y+10)$")
        residual_axis.set_title("(c) Event-size residual", loc="left", pad=3)
        largest = residuals.loc[
            residuals["method"].eq(NPE_LABEL)
        ].nlargest(1, "observed_count").iloc[0]
        residual_axis.annotate(
            f"Event {int(largest.event_id)}",
            (largest.observed_log_count_plus_10, largest.signed_residual),
            xytext=(-5, 7), textcoords="offset points", ha="right", va="bottom",
            fontsize=5.8, color=NPE_COLOUR,
            arrowprops={"arrowstyle": "-", "lw": 0.45, "color": NPE_COLOUR},
        )

        handles = [
            Line2D([0], [0], color=NPE_COLOUR, marker="o", lw=1.2,
                   markersize=4, label=NPE_LABEL),
            Line2D([0], [0], color=ABC_COLOUR, marker="s", markerfacecolor="white",
                   lw=1.2, markersize=4, label=ABC_LABEL),
            Line2D([0], [0], color=ZERO_COLOUR, ls=DOTS, lw=0.9,
                   label="Calibration / zero reference"),
        ]
        fig.legend(
            handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.005),
            ncol=3, frameon=False, columnspacing=1.4, handlelength=2.0,
        )
        fig.subplots_adjust(left=0.075, right=0.99, bottom=0.10, top=0.90)
        return fig

def sample_joint_prior(n_draws: int, seed: int) -> np.ndarray:
    if n_draws <= 0:
        raise ValueError("prior draws must be positive")
    rng = np.random.default_rng(seed)
    columns = []
    for index in range(len(MULTI_PARAM_NAMES)):
        if index in MULTI_UNIFORM_BOUNDS:
            lower, upper = MULTI_UNIFORM_BOUNDS[index]
            columns.append(rng.uniform(lower, upper, size=n_draws))
        else:
            columns.append(rng.laplace(0.0, LAPLACE_SCALE, size=n_draws))
    return np.column_stack(columns)

def load_posterior_draws(
    npe_paths: tuple[Path, ...] = DEFAULT_NPE_POSTERIORS,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    npe_seeds = []
    for expected_seed, path in enumerate(npe_paths):
        payload = _load_torch_mapping(Path(path))
        theta = payload.get("theta")
        if theta is None or tuple(theta.shape)[1:] != (len(MULTI_PARAM_NAMES),):
            raise ValueError(f"{path}: expected theta (*,{len(MULTI_PARAM_NAMES)})")
        metadata = payload.get("metadata", {})
        spec = metadata.get("spec", {})
        if spec.get("encoder") != "pooled_across_impacts" or int(
            spec.get("bank_size", -1)
        ) != 245_760:
            raise ValueError(f"{path}: not the requested pooled 245,760-simulation fit")
        trial_seed = metadata.get("seeds", {}).get("trial_seed")
        if trial_seed is not None and int(trial_seed) != expected_seed:
            raise ValueError(f"{path}: unexpected trial seed {trial_seed}")
        npe_seeds.append(theta.numpy().astype(float))
    if not ABCSMC_FILE.is_file():
        raise FileNotFoundError(ABCSMC_FILE)
    import rdata

    archive = rdata.conversion.convert(rdata.parser.parse_file(str(ABCSMC_FILE)))
    ess = np.asarray(archive["essstore"], dtype=float).reshape(-1)
    completed = np.flatnonzero(np.isfinite(ess))
    if not len(completed):
        raise ValueError("ABC-SMC archive has no completed population")
    last = int(completed[-1])
    population = np.asarray(archive["Omega_sample_phys"], dtype=float)[:, :, last]
    weights = np.asarray(archive["W"], dtype=float)[:, last]
    valid = np.isfinite(population).all(axis=1)
    valid &= np.isfinite(weights) & (weights > 0)
    population = population[valid][:, ABC_JOINT_PARAMETER_INDEX]
    weights = weights[valid]
    if population.shape[1] != len(MULTI_PARAM_NAMES) or not len(population):
        raise ValueError("ABC-SMC final population has an unexpected layout")
    weights = weights / weights.sum()
    return npe_seeds, population, weights

def weighted_quantile(
    values: np.ndarray,
    quantiles: tuple[float, ...] | np.ndarray,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Deterministic empirical quantiles, optionally for importance weights."""

    values = np.asarray(values, dtype=float)
    quantiles = np.asarray(quantiles, dtype=float)
    if values.ndim != 1 or not len(values):
        raise ValueError("values must be a non-empty vector")
    if np.any((quantiles < 0) | (quantiles > 1)):
        raise ValueError("quantiles must lie in [0,1]")
    if weights is None:
        return np.quantile(values, quantiles)
    weights = np.asarray(weights, dtype=float)
    if weights.shape != values.shape or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("weights must be non-negative and match values")
    order = np.argsort(values, kind="stable")
    ordered = values[order]
    ordered_weights = weights[order]
    cumulative = np.cumsum(ordered_weights) / ordered_weights.sum()
    positions = np.searchsorted(cumulative, quantiles, side="left")
    return ordered[np.clip(positions, 0, len(ordered) - 1)]

def weighted_mean_sd(
    values: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    if weights is None:
        return float(values.mean()), float(values.std(ddof=1))
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    mean = float(np.sum(weights * values))
    sd = float(np.sqrt(np.sum(weights * (values - mean) ** 2)))
    return mean, sd

def posterior_summary(
    prior: np.ndarray,
    npe_seeds: list[np.ndarray],
    abc: np.ndarray,
    abc_weights: np.ndarray,
) -> pd.DataFrame:
    sources = [("Prior", prior, None), (ABC_LABEL, abc, abc_weights)]
    sources.extend(
        (f"NPE seed {seed}", values, None) for seed, values in enumerate(npe_seeds)
    )
    sources.append(
        (NPE_LABEL + " seed ensemble", np.concatenate(npe_seeds, axis=0), None)
    )
    rows = []
    for source, draws, weights in sources:
        for index, parameter in enumerate(MULTI_PARAM_NAMES):
            values = draws[:, index]
            q05, median, q95 = weighted_quantile(
                values, (0.05, 0.5, 0.95), weights
            )
            mean, sd = weighted_mean_sd(values, weights)
            row = {
                "schema": SCHEMA,
                "source": source,
                "parameter": parameter,
                "display_label": DISPLAY_LABELS[parameter],
                "draws": len(values),
                "mean": mean,
                "sd": sd,
                "q05": float(q05),
                "median": float(median),
                "q95": float(q95),
            }
            if index in MULTI_UNIFORM_BOUNDS:
                lower, upper = MULTI_UNIFORM_BOUNDS[index]
                width = upper - lower
                row.update({
                    "prior_lower": lower,
                    "prior_upper": upper,
                    "mass_in_lower_5pct_of_prior_range": float(
                        np.average(
                            values <= lower + 0.05 * width, weights=weights
                        ) if weights is not None else (
                            values <= lower + 0.05 * width
                        ).mean()
                    ),
                    "mass_in_upper_5pct_of_prior_range": float(
                        np.average(
                            values >= upper - 0.05 * width, weights=weights
                        ) if weights is not None else (
                            values >= upper - 0.05 * width
                        ).mean()
                    ),
                })
            rows.append(row)
    return pd.DataFrame(rows)

def _parameter_limits(
    index: int,
    prior: np.ndarray,
    npe: np.ndarray,
    abc: np.ndarray,
) -> tuple[float, float]:
    if index in MULTI_UNIFORM_BOUNDS:
        return tuple(map(float, MULTI_UNIFORM_BOUNDS[index]))
    combined = np.concatenate((prior[:, index], npe[:, index], abc[:, index]))
    limit = float(np.quantile(np.abs(combined), 0.995))
    return -max(limit, 0.35), max(limit, 0.35)

def make_posterior_figure(
    prior: np.ndarray,
    npe_seeds: list[np.ndarray],
    abc: np.ndarray,
    abc_weights: np.ndarray,
    *,
    parameter_indices: tuple[int, ...],
    nrows: int,
    ncols: int,
    title: str,
) -> mpl.figure.Figure:
    """Shared-bin posterior histograms with prior and training-seed repetitions."""

    npe = np.concatenate(npe_seeds, axis=0)
    with mpl.rc_context(PUBLICATION_RCPARAMS):
        if len(parameter_indices) == 12:
            figure_height = 5.15
        elif len(parameter_indices) <= 8:
            figure_height = 3.55
        else:
            figure_height = 6.2
        fig, axes = plt.subplots(
            nrows, ncols,
            figsize=(7.2, figure_height),
            squeeze=False,
        )
        for axis, index in zip(axes.ravel(), parameter_indices):
            parameter = MULTI_PARAM_NAMES[index]
            lower, upper = _parameter_limits(index, prior, npe, abc)
            bins = np.linspace(lower, upper, 29)
            axis.hist(
                prior[:, index], bins=bins, density=True, color=PRIOR_COLOUR,
                alpha=0.38, edgecolor="none", zorder=1,
            )
            axis.hist(
                npe[:, index], bins=bins, density=True, histtype="stepfilled",
                color=NPE_COLOUR, alpha=0.28, edgecolor=NPE_COLOUR,
                linewidth=0.85, zorder=2,
            )
            axis.hist(
                abc[:, index], bins=bins, density=True, histtype="step",
                weights=abc_weights, color=ABC_COLOUR, linewidth=1.05, zorder=3,
            )
            for seed, seed_draws in enumerate(npe_seeds):
                axis.plot(
                    [np.median(seed_draws[:, index])], [0.975 - seed * 0.045],
                    marker="|", markersize=5.0, markeredgewidth=0.9,
                    color=NPE_COLOUR, transform=axis.get_xaxis_transform(),
                    clip_on=False, zorder=5,
                )
            _, abc_sd = weighted_mean_sd(abc[:, index], abc_weights)
            ratio = npe[:, index].std(ddof=1) / abc_sd
            axis.text(
                0.97, 0.055, rf"sd ratio={ratio:.2f}", transform=axis.transAxes,
                ha="right", va="bottom", fontsize=5.4, color="0.35",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72,
                      "pad": 0.5},
            )
            axis.set_title(DISPLAY_LABELS[parameter], pad=2.5)
            axis.set_xlim(lower, upper)
            axis.xaxis.set_major_locator(MaxNLocator(3))
            axis.yaxis.set_major_locator(MaxNLocator(3))
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
            axis.tick_params(pad=1.4)
        for axis in axes.ravel()[len(parameter_indices):]:
            axis.axis("off")

        handles = [
            Patch(facecolor=PRIOR_COLOUR, alpha=0.38, label="Prior"),
            Patch(facecolor=NPE_COLOUR, alpha=0.28, edgecolor=NPE_COLOUR,
                  label="NPE posterior (3-seed ensemble)"),
            Line2D(
                [0], [0], color=ABC_COLOUR, lw=1.05,
                label="ABC-SMC posterior (weighted particles)",
            ),
            Line2D([0], [0], color=NPE_COLOUR, marker="|", linestyle="",
                   markersize=6, label="Individual NPE seed medians"),
        ]
        fig.suptitle(title, y=0.995, fontsize=8.5)
        fig.legend(
            handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.974),
            ncol=4, frameon=False, borderaxespad=0, columnspacing=1.2,
            handlelength=1.8,
        )
        fig.text(0.006, 0.5, "Density", va="center", rotation="vertical")
        fig.tight_layout(rect=(0.014, 0.01, 1, 0.935), h_pad=0.9, w_pad=0.75)
        return fig

def _noise_derived(draws: np.ndarray) -> dict[str, np.ndarray]:
    sigma = np.asarray(draws[:, 0], dtype=float)
    tau = np.asarray(draws[:, 1], dtype=float)
    return {
        "local_variance_share": tau**2 / (1.0 + tau**2),
        "total_latent_sd": sigma * np.sqrt(1.0 + tau**2),
    }

def noise_decomposition_summary(
    prior: np.ndarray,
    npe_seeds: list[np.ndarray],
    abc: np.ndarray,
    abc_weights: np.ndarray,
) -> pd.DataFrame:
    sources = [("Prior", prior, None), (ABC_LABEL, abc, abc_weights)]
    sources.extend(
        (f"NPE seed {seed}", values, None) for seed, values in enumerate(npe_seeds)
    )
    sources.append(
        (NPE_LABEL + " seed ensemble", np.concatenate(npe_seeds, axis=0), None)
    )
    rows = []
    for source, draws, weights in sources:
        for quantity, values in _noise_derived(draws).items():
            mean, sd = weighted_mean_sd(values, weights)
            q05, median, q95 = weighted_quantile(
                values, (0.05, 0.5, 0.95), weights
            )
            rows.append({
                "schema": SCHEMA,
                "source": source,
                "quantity": quantity,
                "draws": len(values),
                "mean": mean,
                "sd": sd,
                "q05": float(q05),
                "median": float(median),
                "q95": float(q95),
            })
    return pd.DataFrame(rows)

def make_noise_decomposition_figure(
    prior: np.ndarray,
    npe_seeds: list[np.ndarray],
    abc: np.ndarray,
    abc_weights: np.ndarray,
) -> mpl.figure.Figure:
    """Derived posterior view separating noise magnitude from spatial allocation."""

    npe = np.concatenate(npe_seeds, axis=0)
    prior_values = _noise_derived(prior)
    npe_values = _noise_derived(npe)
    abc_values = _noise_derived(abc)
    definitions = (
        (
            "local_variance_share",
            r"(a) Local-field variance share",
            r"$\tau^2/(1+\tau^2)$",
            (0.0, 0.8),
        ),
        (
            "total_latent_sd",
            r"(b) Total latent standard deviation",
            r"$\sigma\sqrt{1+\tau^2}$",
            None,
        ),
    )
    with mpl.rc_context(PUBLICATION_RCPARAMS):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.75))
        for axis, (quantity, title, x_label, fixed_limits) in zip(axes, definitions):
            if fixed_limits is None:
                combined = np.concatenate(
                    (prior_values[quantity], npe_values[quantity], abc_values[quantity])
                )
                lower = max(0.0, float(np.quantile(combined, 0.0025)))
                upper = float(np.quantile(combined, 0.9975))
            else:
                lower, upper = fixed_limits
            bins = np.linspace(lower, upper, 32)
            axis.hist(
                prior_values[quantity], bins=bins, density=True,
                color=PRIOR_COLOUR, alpha=0.38, edgecolor="none",
            )
            axis.hist(
                npe_values[quantity], bins=bins, density=True,
                histtype="stepfilled", color=NPE_COLOUR, alpha=0.28,
                edgecolor=NPE_COLOUR, linewidth=0.9,
            )
            axis.hist(
                abc_values[quantity], bins=bins, density=True, histtype="step",
                weights=abc_weights, color=ABC_COLOUR, linewidth=1.1,
            )
            for seed, draws in enumerate(npe_seeds):
                value = np.median(_noise_derived(draws)[quantity])
                axis.plot(
                    [value], [0.975 - seed * 0.045], marker="|", markersize=5,
                    markeredgewidth=0.9, color=NPE_COLOUR,
                    transform=axis.get_xaxis_transform(), clip_on=False,
                )
            npe_interval = np.quantile(npe_values[quantity], (0.05, 0.5, 0.95))
            abc_interval = weighted_quantile(
                abc_values[quantity], (0.05, 0.5, 0.95), abc_weights
            )
            axis.text(
                0.97, 0.94,
                "NPE  " + f"{npe_interval[1]:.2f} "
                + f"[{npe_interval[0]:.2f}, {npe_interval[2]:.2f}]\n"
                + "ABC  " + f"{abc_interval[1]:.2f} "
                + f"[{abc_interval[0]:.2f}, {abc_interval[2]:.2f}]",
                transform=axis.transAxes, ha="right", va="top", fontsize=6.0,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.80,
                      "pad": 1.2},
            )
            axis.set_xlim(lower, upper)
            axis.set_xlabel(x_label)
            axis.set_ylabel("Density")
            axis.set_title(title, loc="left", pad=3)
            axis.xaxis.set_major_locator(MaxNLocator(5))
            axis.yaxis.set_major_locator(MaxNLocator(4))
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
        fig.legend(
            handles=[
                Patch(facecolor=PRIOR_COLOUR, alpha=0.38, label="Prior"),
                Patch(facecolor=NPE_COLOUR, alpha=0.28, edgecolor=NPE_COLOUR,
                      label="NPE posterior (3-seed ensemble)"),
                Line2D([0], [0], color=ABC_COLOUR, lw=1.1,
                       label="ABC-SMC posterior (weighted particles)"),
            ],
            loc="upper center", bbox_to_anchor=(0.5, 1.015), ncol=3,
            frameon=False, columnspacing=1.4,
        )
        fig.subplots_adjust(left=0.075, right=0.99, bottom=0.18, top=0.79, wspace=0.28)
        return fig

def main(output_dir=None):
    """Render Figures 4.3–4.5; these use the reported three-fit ensemble."""
    output = Path(output_dir or FIGURES)
    output.mkdir(parents=True, exist_ok=True)
    tables = TABLES / "performance"
    tables.mkdir(parents=True, exist_ok=True)
    data = load_evaluation_data()
    indices = bootstrap_indices(len(data.y_event), 20_000, 20_260_827)
    calibration, sharpness, residuals, trends = compute_predictive_diagnostics(data, indices, pit_seed=20_260_831)
    for label, frame in (("predictive_calibration", calibration), ("sharpness", sharpness), ("residuals", residuals), ("residual_trends", trends)):
        frame.to_csv(tables / f"{label}.csv", index=False)
    paths = list(save_publication_figure(make_predictive_diagnostic_figure(calibration, sharpness, residuals, trends), output, "real_data_predictive_calibration_multivariate_gaussian_245k"))
    prior = sample_joint_prior(100_000, 20_260_832)
    npe, abc, weights = load_posterior_draws()
    posterior_summary(prior, npe, abc, weights).to_csv(tables / "posterior_summary.csv", index=False)
    noise_decomposition_summary(prior, npe, abc, weights).to_csv(tables / "posterior_noise_summary.csv", index=False)
    paths += list(save_publication_figure(make_noise_decomposition_figure(prior, npe, abc, weights), output, "posterior_noise_decomposition_real_data_gaussian_245k"))
    fig = make_posterior_figure(prior, npe, abc, weights, parameter_indices=tuple(range(19)), nrows=4, ncols=5, title="Real-data joint posterior: pooled multivariate Gaussian NPE versus ABC-SMC")
    paths += list(save_publication_figure(fig, output, "posterior_marginals_real_data_multivariate_gaussian_245k"))
    return paths
