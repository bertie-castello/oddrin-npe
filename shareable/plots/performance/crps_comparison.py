from __future__ import annotations
from plots._paths import ROOT, RESULTS, FIGURES, TABLES

from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from oddrin_npe.core.plotting import PUBLICATION_RCPARAMS

METRICS = (
    ("event_crps", "(a) Event-total CRPS"),
    ("polygon_crps", "(b) Polygon CRPS - polygons weighted equally"),
    (
        "polygon_crps_equal_event",
        "(c) Polygon CRPS - events weighted equally",
    ),
)

MODELS = (
    (
        "univariate_gaussian",
        "Univariate Gaussian (61,440)",
        "#0072B2",
        "o",
    ),
    (
        "multivariate_gaussian",
        "Multivariate Gaussian (245,760)",
        "#009E73",
        "D",
    ),
)

REQUIRED_COLUMNS = {
    "model_id",
    "metric_id",
    "delta_vs_abc",
    "delta_lower95",
    "delta_upper95",
    "bootstrap_resamples",
    "n_events",
    "n_polygons",
}

def _validated_plot_data(frame: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(REQUIRED_COLUMNS.difference(frame.columns))
    if missing:
        raise ValueError(f"paired-score table is missing columns: {', '.join(missing)}")
    requested_models = [item[0] for item in MODELS]
    requested_metrics = [item[0] for item in METRICS]
    selected = frame.loc[
        frame["model_id"].isin(requested_models)
        & frame["metric_id"].isin(requested_metrics)
    ].copy()
    counts = selected.groupby(["metric_id", "model_id"]).size()
    expected = pd.MultiIndex.from_product(
        [requested_metrics, requested_models], names=["metric_id", "model_id"]
    )
    missing_pairs = expected.difference(counts.index)
    duplicate_pairs = counts[counts.ne(1)]
    if len(missing_pairs) or len(duplicate_pairs):
        details = []
        if len(missing_pairs):
            details.append(f"missing={list(missing_pairs)}")
        if len(duplicate_pairs):
            details.append(f"non-unique={duplicate_pairs.to_dict()}")
        raise ValueError("forest plot requires one row per model/metric: " + "; ".join(details))
    numeric = ["delta_vs_abc", "delta_lower95", "delta_upper95"]
    if not np.isfinite(selected[numeric].to_numpy(dtype=float)).all():
        raise ValueError("forest-plot estimates and intervals must be finite")
    return selected

def make_forest_figure(frame: pd.DataFrame) -> mpl.figure.Figure:
    """Return the fixed-width, three-panel publication forest figure."""

    data = _validated_plot_data(frame)
    all_limits = data[["delta_lower95", "delta_upper95"]].to_numpy(dtype=float)
    limit = float(np.max(np.abs(all_limits)))
    limit = max(limit * 1.10, 0.01)
    model_ids = [item[0] for item in MODELS]
    labels = [item[1] for item in MODELS]
    y = np.arange(len(MODELS), dtype=float)

    with mpl.rc_context(PUBLICATION_RCPARAMS):
        fig = plt.figure(figsize=(6.3, 3.65))
        grid = fig.add_gridspec(
            nrows=3,
            ncols=2,
            width_ratios=(3.55, 1.55),
            hspace=0.43,
            wspace=0.04,
        )
        plot_axes = []
        for panel, (metric_id, title) in enumerate(METRICS):
            axis = fig.add_subplot(grid[panel, 0], sharex=plot_axes[0] if plot_axes else None)
            value_axis = fig.add_subplot(grid[panel, 1], sharey=axis)
            plot_axes.append(axis)

            subset = data.loc[data["metric_id"].eq(metric_id)].set_index("model_id")
            subset = subset.loc[model_ids]
            for position, (_, _, colour, marker), row in zip(
                y, MODELS, subset.itertuples()
            ):
                estimate = float(row.delta_vs_abc)
                lower = float(row.delta_lower95)
                upper = float(row.delta_upper95)
                axis.errorbar(
                    estimate,
                    position,
                    xerr=np.array([[estimate - lower], [upper - estimate]]),
                    fmt=marker,
                    color=colour,
                    markerfacecolor=colour,
                    markeredgecolor="white",
                    markeredgewidth=0.45,
                    markersize=5.1,
                    elinewidth=1.05,
                    capsize=2.6,
                    capthick=0.9,
                    zorder=3,
                )
                value_axis.text(
                    0.02,
                    position,
                    f"{estimate:+.3f}  [{lower:+.3f}, {upper:+.3f}]",
                    ha="left",
                    va="center",
                    fontsize=6.15,
                    color="0.12",
                )

            axis.axvline(0.0, color="0.15", linewidth=0.8, zorder=1)
            axis.set_xlim(-limit, limit)
            axis.set_ylim(-0.65, len(MODELS) - 0.35)
            axis.invert_yaxis()
            axis.set_yticks(y, labels)
            axis.set_title(title, loc="left", fontweight="normal", pad=4.5)
            axis.xaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True))
            axis.grid(axis="x", color="0.88", linewidth=0.55, zorder=0)
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
            axis.spines["left"].set_color("0.55")
            axis.spines["bottom"].set_color("0.55")
            axis.tick_params(axis="y", length=0, pad=4)
            if panel < len(METRICS) - 1:
                axis.tick_params(axis="x", labelbottom=False)
            else:
                axis.set_xlabel(r"Difference in CRPS, NPE $-$ ABC-SMC")

            value_axis.set_xlim(0, 1)
            value_axis.set_ylim(axis.get_ylim())
            value_axis.axis("off")
            if panel == 0:
                value_axis.set_title(
                    "Difference [95% interval]",
                    loc="left",
                    fontweight="normal",
                    pad=4.5,
                )

        plot_axes[0].text(
            0.0,
            1.30,
            "← favours NPE",
            transform=plot_axes[0].transAxes,
            ha="left",
            va="bottom",
            fontsize=6.2,
            color="0.30",
        )
        plot_axes[0].text(
            1.0,
            1.30,
            "favours ABC-SMC →",
            transform=plot_axes[0].transAxes,
            ha="right",
            va="bottom",
            fontsize=6.2,
            color="0.30",
        )

        fig.subplots_adjust(left=0.31, right=0.995, top=0.90, bottom=0.14)
    return fig

def save_forest_figure(
    frame: pd.DataFrame,
    output_directory: str | Path,
    stem: str = "paired_crps_differences_forest",
    *,
    dpi: int = 400,
) -> tuple[Path, Path]:
    """Write vector PDF and high-resolution PNG versions of the forest plot."""

    if not stem or Path(stem).name != stem or Path(stem).suffix:
        raise ValueError("stem must be a filename stem without a suffix")
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    figure = make_forest_figure(frame)
    pdf = output / f"{stem}.pdf"
    png = output / f"{stem}.png"
    with mpl.rc_context(PUBLICATION_RCPARAMS):
        figure.savefig(pdf, bbox_inches="tight", facecolor="white")
        figure.savefig(png, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return pdf, png

def main(output_dir=None):
    frame = pd.read_csv(RESULTS / "comparison/core_model_benchmark_paired_bootstrap_seed0.csv")
    return list(save_forest_figure(frame, output_dir or FIGURES, stem="paired_crps_differences_forest_seed0"))
