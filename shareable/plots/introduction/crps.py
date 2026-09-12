#!/usr/bin/env python3
"""Publication figure explaining how predictive dispersion affects CRPS.

The example fixes the realised outcome at x=0 and compares Gaussian
predictive distributions with either an accurate centre (mu=0) or a
one-unit location error (mu=1).  It writes vector PDF/SVG files for LaTeX and
a high-resolution PNG preview alongside this script.

Run with:

    python3 figures/plot_crps_width.py
"""

from __future__ import annotations

from math import log, pi, sqrt
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.special import ndtr


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
STEM = "crps_width_illustration"

OBSERVATION = 0.0
CENTRED_MEAN = 0.0
BIASED_MEAN = 1.0
SCALES = np.array([0.25, 1.20, 2.50])

# Okabe--Ito colours, paired with different line styles for accessibility.
COLORS = ("#0072B2", "#009E73", "#D55E00")
LINESTYLES = ("-", "--", "-.")
NEUTRAL = "#202020"
MUTED = "#686868"


def configure_matplotlib() -> None:
    """Use compact, LaTeX-compatible typography and embedded vector fonts."""
    mpl.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "serif",
            "font.serif": [
                "Computer Modern Roman",
                "CMU Serif",
                "STIXGeneral",
                "DejaVu Serif",
            ],
            "mathtext.fontset": "cm",
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9.0,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "axes.linewidth": 0.65,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def normal_cdf(y: np.ndarray, mean: float, scale: float) -> np.ndarray:
    return ndtr((np.asarray(y) - mean) / scale)


def normal_crps(mean: float, scale: np.ndarray | float, x: float) -> np.ndarray:
    """Closed-form CRPS for N(mean, scale**2), evaluated at x."""
    scale = np.asarray(scale, dtype=float)
    z = (x - mean) / scale
    phi = np.exp(-0.5 * z**2) / sqrt(2.0 * pi)
    return scale * (z * (2.0 * ndtr(z) - 1.0) + 2.0 * phi - 1.0 / sqrt(pi))


def draw_case(
    cdf_ax: mpl.axes.Axes,
    loss_ax: mpl.axes.Axes,
    *,
    mean: float,
    title: str,
    y_limits: tuple[float, float],
) -> None:
    """Draw Gaussian CDFs and their pointwise CRPS integrands."""
    lo, hi = -7.0, 8.0
    y = np.linspace(lo, hi, 4001)
    y_left = np.linspace(lo, OBSERVATION, 1801)
    y_right = np.linspace(OBSERVATION, hi, 1801)

    # Draw wider distributions first so the sharper traces remain visible.
    for scale, color, linestyle in reversed(list(zip(SCALES, COLORS, LINESTYLES))):
        cdf_ax.plot(
            y,
            normal_cdf(y, mean, scale),
            color=color,
            linestyle=linestyle,
            linewidth=1.55,
            zorder=3,
        )

        left_loss = normal_cdf(y_left, mean, scale) ** 2
        right_loss = (1.0 - normal_cdf(y_right, mean, scale)) ** 2
        loss_ax.fill_between(y_left, 0.0, left_loss, color=color, alpha=0.10, linewidth=0)
        loss_ax.fill_between(y_right, 0.0, right_loss, color=color, alpha=0.10, linewidth=0)
        loss_ax.plot(
            y_left,
            left_loss,
            color=color,
            linestyle=linestyle,
            linewidth=1.05,
        )
        loss_ax.plot(
            y_right,
            right_loss,
            color=color,
            linestyle=linestyle,
            linewidth=1.05,
        )

    # The empirical CDF for the single realised outcome x.
    cdf_ax.plot(
        [lo, OBSERVATION, OBSERVATION, hi],
        [0.0, 0.0, 1.0, 1.0],
        color=NEUTRAL,
        linestyle=(0, (1.5, 1.5)),
        linewidth=1.15,
        zorder=4,
    )

    cdf_ax.set_title(title, loc="left", pad=5.0)
    cdf_ax.set_xlim(lo, hi)
    cdf_ax.set_ylim(-0.025, 1.025)
    cdf_ax.set_yticks([0.0, 0.5, 1.0])
    cdf_ax.set_xticks([-6, -3, 0, 3, 6])
    cdf_ax.tick_params(axis="x", labelbottom=False, length=0)

    loss_ax.set_xlim(lo, hi)
    loss_ax.set_ylim(*y_limits)
    loss_ax.set_xticks([-6, -3, 0, 3, 6])
    loss_ax.set_xlabel(r"Potential outcome, $y$")
    loss_ax.spines["top"].set_visible(True)
    loss_ax.spines["top"].set_color("0.82")
    loss_ax.spines["top"].set_linewidth(0.55)
    loss_ax.text(
        0.985,
        0.88,
        r"area $=\mathrm{CRPS}$",
        transform=loss_ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.2,
        color=MUTED,
    )


def annotate_score(
    ax: mpl.axes.Axes,
    scale: float,
    score: float,
    color: str,
    offset: tuple[float, float],
) -> None:
    ax.annotate(
        f"{score:.3f}",
        xy=(scale, score),
        xytext=offset,
        textcoords="offset points",
        color=color,
        fontsize=7.2,
        ha="left",
        va="center",
    )


def make_figure() -> plt.Figure:
    configure_matplotlib()

    fig = plt.figure(figsize=(7.15, 5.35))
    outer = fig.add_gridspec(
        2,
        2,
        height_ratios=(1.55, 1.0),
        left=0.085,
        right=0.985,
        bottom=0.095,
        top=0.895,
        wspace=0.23,
        hspace=0.39,
    )
    left = outer[0, 0].subgridspec(2, 1, height_ratios=(3.1, 1.0), hspace=0.06)
    right = outer[0, 1].subgridspec(2, 1, height_ratios=(3.1, 1.0), hspace=0.06)

    ax_cdf_centred = fig.add_subplot(left[0])
    ax_loss_centred = fig.add_subplot(left[1], sharex=ax_cdf_centred)
    ax_cdf_biased = fig.add_subplot(right[0], sharey=ax_cdf_centred)
    ax_loss_biased = fig.add_subplot(right[1], sharex=ax_cdf_biased)
    ax_score = fig.add_subplot(outer[1, :])

    draw_case(
        ax_cdf_centred,
        ax_loss_centred,
        mean=CENTRED_MEAN,
        title=r"(a) Accurate centre: $\mu=x=0$",
        y_limits=(0.0, 0.285),
    )
    draw_case(
        ax_cdf_biased,
        ax_loss_biased,
        mean=BIASED_MEAN,
        title=r"(b) Displaced centre: $\mu=1$, $x=0$",
        y_limits=(0.0, 1.04),
    )

    ax_cdf_centred.set_ylabel(r"Predictive CDF, $F(y)$")
    ax_loss_centred.set_ylabel(r"$[F(y)-H_x(y)]^2$")
    ax_cdf_biased.tick_params(axis="y", labelleft=False)
    ax_loss_biased.set_yticks([0.0, 0.5, 1.0])

    handles = [
        Line2D(
            [0],
            [0],
            color=NEUTRAL,
            linestyle=(0, (1.5, 1.5)),
            linewidth=1.15,
            label=r"Observed step, $H_x(y)$",
        )
    ]
    handles.extend(
        Line2D(
            [0],
            [0],
            color=color,
            linestyle=linestyle,
            linewidth=1.55,
            label=rf"$s={scale:.2f}$",
        )
        for scale, color, linestyle in zip(SCALES, COLORS, LINESTYLES)
    )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.535, 0.985),
        ncol=4,
        frameon=False,
        handlelength=2.45,
        columnspacing=1.55,
    )

    scale_grid = np.linspace(0.05, 3.10, 800)
    centred_scores = normal_crps(CENTRED_MEAN, scale_grid, OBSERVATION)
    biased_scores = normal_crps(BIASED_MEAN, scale_grid, OBSERVATION)
    centred_examples = normal_crps(CENTRED_MEAN, SCALES, OBSERVATION)
    biased_examples = normal_crps(BIASED_MEAN, SCALES, OBSERVATION)

    ax_score.plot(scale_grid, centred_scores, color=MUTED, linewidth=1.4, linestyle="--")
    ax_score.plot(scale_grid, biased_scores, color=NEUTRAL, linewidth=1.55)
    for scale, color, centred, biased in zip(
        SCALES, COLORS, centred_examples, biased_examples
    ):
        ax_score.scatter(
            [scale, scale],
            [centred, biased],
            s=31,
            facecolor=color,
            edgecolor="white",
            linewidth=0.55,
            zorder=4,
        )

    centred_offsets = ((5, 7), (5, -8), (5, -8))
    biased_offsets = ((5, -8), (5, -9), (5, 8))
    for scale, color, score, offset in zip(
        SCALES, COLORS, centred_examples, centred_offsets
    ):
        annotate_score(ax_score, scale, float(score), color, offset)
    for scale, color, score, offset in zip(SCALES, COLORS, biased_examples, biased_offsets):
        annotate_score(ax_score, scale, float(score), color, offset)

    optimum = abs(BIASED_MEAN - OBSERVATION) / sqrt(log(2.0))
    optimum_score = float(normal_crps(BIASED_MEAN, optimum, OBSERVATION))
    ax_score.vlines(
        optimum,
        0.0,
        optimum_score,
        color="0.72",
        linestyle=(0, (2.0, 2.0)),
        linewidth=0.8,
        zorder=0,
    )
    ax_score.annotate(
        r"minimum at $s^*=1/\sqrt{\log 2}\approx1.20$",
        xy=(optimum, optimum_score),
        xytext=(1.58, 0.91),
        arrowprops={"arrowstyle": "-", "color": "0.45", "linewidth": 0.65},
        fontsize=7.4,
        color="0.35",
        ha="left",
        va="center",
    )

    label_x = 3.15
    ax_score.text(
        label_x,
        float(normal_crps(BIASED_MEAN, label_x, OBSERVATION)),
        r"$|\mu-x|=1$",
        color=NEUTRAL,
        fontsize=7.8,
        ha="left",
        va="center",
    )
    ax_score.text(
        label_x,
        float(normal_crps(CENTRED_MEAN, label_x, OBSERVATION)),
        r"$\mu=x$",
        color=MUTED,
        fontsize=7.8,
        ha="left",
        va="center",
    )

    ax_score.set_title("(c) Effect of predictive dispersion", loc="left", pad=5.0)
    ax_score.set_xlabel(r"Predictive standard deviation, $s$")
    ax_score.set_ylabel("CRPS")
    ax_score.set_xlim(0.0, 3.48)
    ax_score.set_ylim(0.0, 1.035)
    ax_score.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    ax_score.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])

    # Closed-form checks guard against accidental changes to the illustration.
    expected_centred = SCALES * (sqrt(2.0) - 1.0) / sqrt(pi)
    if not np.allclose(centred_examples, expected_centred, atol=1e-12):
        raise RuntimeError("Centred Gaussian CRPS identity failed")
    local_grid = np.linspace(max(0.05, optimum - 0.01), optimum + 0.01, 101)
    if abs(local_grid[np.argmin(normal_crps(BIASED_MEAN, local_grid, OBSERVATION))] - optimum) > 3e-4:
        raise RuntimeError("Biased Gaussian CRPS minimum check failed")

    return fig


def main() -> None:
    fig = make_figure()
    metadata = {
        "Title": "CRPS, predictive dispersion, and location error",
        "Subject": "Gaussian illustration of CRPS calibration and sharpness",
    }
    fig.savefig(OUT / f"{STEM}.pdf", dpi=400, bbox_inches="tight", pad_inches=0.025, metadata=metadata)
    fig.savefig(OUT / f"{STEM}.svg", dpi=400, bbox_inches="tight", pad_inches=0.025)
    fig.savefig(OUT / f"{STEM}.png", dpi=400, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)

    centred = normal_crps(CENTRED_MEAN, SCALES, OBSERVATION)
    biased = normal_crps(BIASED_MEAN, SCALES, OBSERVATION)
    print("scales:  ", ", ".join(f"{value:.2f}" for value in SCALES))
    print("centred:", ", ".join(f"{value:.3f}" for value in centred))
    print("biased:  ", ", ".join(f"{value:.3f}" for value in biased))
    print("saved:   ", ", ".join(f"{STEM}.{ext}" for ext in ("pdf", "svg", "png")))


if __name__ == "__main__":
    main()
