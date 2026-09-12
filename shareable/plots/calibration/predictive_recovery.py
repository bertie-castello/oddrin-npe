from __future__ import annotations
from plots._paths import ROOT, RESULTS, FIGURES, TABLES
from pathlib import Path

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter
from oddrin_npe.core.data import IMPACT_TYPES

IMPACT_LABELS = {
    "mortality": "Mortality",
    "displacement": "Displacement",
    "buildDam": "Building damage",
}

WHISKER_CAPSIZE = 4.0

TRUE_CAPTHICK = 1.15

POSTERIOR_CAPTHICK = 1.35

def _pseudo_log(values, sigma: float = 2.0, base: float = 10.0):
    values = np.asarray(values)
    return np.arcsinh(values / (2.0 * sigma)) / np.log(base)

def _inverse_pseudo_log(values, sigma: float = 2.0, base: float = 10.0):
    values = np.asarray(values)
    return 2.0 * sigma * np.sinh(values * np.log(base))

def _axis_upper(*arrays: np.ndarray) -> float:
    maximum = max(float(np.nanmax(array)) for array in arrays if np.size(array))
    return max(10.0, maximum * 1.08)

def _count_ticks(upper: float) -> list[float]:
    ticks = [0.0]
    exponent = 1
    while 10.0 ** exponent <= upper * 1.001:
        ticks.append(10.0 ** exponent)
        exponent += 1
    return ticks

def _format_count(value: float, _position=None) -> str:
    """Compact decade labels that remain legible on count axes."""
    if value >= 1_000_000:
        return f"{value / 1_000_000:g}M"
    if value >= 1_000:
        return f"{value / 1_000:g}k"
    return f"{value:,.0f}"

def _configure_plot_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Liberation Serif", "DejaVu Serif"],
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "legend.fontsize": 10,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

def _display_block(frame: pd.DataFrame, impact: str) -> pd.DataFrame:
    block = frame.loc[
        (frame["impact"] == impact) & frame["display_selected"]
    ].sort_values("display_rank", kind="stable")
    if block.empty:
        raise ValueError(f"no displayed observations for {impact}")
    return block

def _legend_handles() -> list[Line2D]:
    return [
        Line2D([0], [0], color="black", marker="o", linewidth=1.25,
               markersize=4, label="NPE posterior predictive"),
        Line2D([0], [0], color="#e41a1c", marker="o", linewidth=0.9,
               markersize=4, label="True predictive"),
    ]

def _draw_impact(axis, block: pd.DataFrame, impact: str):
    observed = block["observed"].to_numpy(float)
    # The thesis shifts the posterior predictive x coordinate left by x/30 so
    # overlapping red and black intervals remain visible.
    posterior_x = observed - observed / 30.0

    true_lo = block["true_lower95"].to_numpy(float)
    true_median = block["true_median"].to_numpy(float)
    true_hi = block["true_upper95"].to_numpy(float)
    post_lo = block["posterior_lower95"].to_numpy(float)
    post_median = block["posterior_median"].to_numpy(float)
    post_hi = block["posterior_upper95"].to_numpy(float)

    true_interval = axis.errorbar(
        observed, true_median,
        yerr=np.vstack((true_median - true_lo, true_hi - true_median)),
        fmt="o", color="#e41a1c", markersize=4.0, markeredgewidth=0,
        elinewidth=0.9, capsize=WHISKER_CAPSIZE,
        capthick=TRUE_CAPTHICK, alpha=1.0,
        zorder=2,
    )
    posterior_interval = axis.errorbar(
        posterior_x, post_median,
        yerr=np.vstack((post_median - post_lo, post_hi - post_median)),
        fmt="o", color="black", markersize=4.0, markeredgewidth=0,
        elinewidth=1.25, capsize=WHISKER_CAPSIZE,
        capthick=POSTERIOR_CAPTHICK, alpha=1.0,
        zorder=3,
    )

    upper = _axis_upper(observed, true_hi, post_hi)
    axis.plot([0.0, upper], [0.0, upper], color="0.2", linewidth=1.0,
              zorder=1)
    axis.set_xscale(
        "function", functions=(_pseudo_log, _inverse_pseudo_log),
    )
    axis.set_yscale(
        "function", functions=(_pseudo_log, _inverse_pseudo_log),
    )
    ticks = _count_ticks(upper)
    axis.xaxis.set_major_locator(FixedLocator(ticks))
    axis.yaxis.set_major_locator(FixedLocator(ticks))
    formatter = FuncFormatter(_format_count)
    axis.xaxis.set_major_formatter(formatter)
    axis.yaxis.set_major_formatter(formatter)
    axis.set_xlim(0.0, upper)
    axis.set_ylim(0.0, upper)
    axis.grid(True, color="0.88", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.set_box_aspect(1)
    label = IMPACT_LABELS[impact]
    axis.set_title(label, loc="left", pad=8)
    axis.set_xlabel(f"Observed {label.lower()}")
    axis.set_ylabel(f"Predicted {label.lower()}")
    axis.text(
        0.03, 0.97, f"n = {len(block)} test events",
        transform=axis.transAxes, va="top", ha="left", fontsize=9,
    )
    return true_interval, posterior_interval

def _plot_combined(
    frame: pd.DataFrame,
    destination_pdf: Path,
    destination_png: Path,
) -> None:
    """Write a caption-free three-panel version of the comparison."""
    _configure_plot_style()
    fig, axes = plt.subplots(1, len(IMPACT_TYPES), figsize=(15.6, 5.35))
    for axis, impact in zip(axes, IMPACT_TYPES):
        _draw_impact(axis, _display_block(frame, impact), impact)
    fig.legend(
        handles=_legend_handles(), loc="upper center",
        bbox_to_anchor=(0.5, 0.995), ncol=2, frameon=False,
        columnspacing=2.2, handlelength=2.0,
    )
    fig.subplots_adjust(
        left=0.055, right=0.99, top=0.84, bottom=0.15, wspace=0.30,
    )
    destination_pdf.parent.mkdir(parents=True, exist_ok=True)
    destination_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination_pdf, bbox_inches="tight")
    fig.savefig(destination_png, dpi=300, bbox_inches="tight")
    plt.close(fig)

def main(output_dir=None, *, summary_path=None):
    """Render Figure 3.4 from per-event synthetic predictive summaries."""
    output = Path(output_dir or FIGURES)
    output.mkdir(parents=True, exist_ok=True)
    stem = "npe_245k_pooled_simulated_predictive_vs_true"
    frame = pd.read_csv(Path(summary_path) if summary_path else RESULTS / "comparison" / f"{stem}.csv")
    pdf, png = output / f"{stem}.pdf", output / f"{stem}.png"
    _plot_combined(frame, pdf, png)
    return [pdf, png]
