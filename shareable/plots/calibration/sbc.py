from __future__ import annotations
from plots._paths import ROOT, RESULTS, FIGURES, TABLES
from pathlib import Path
import torch

import math
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from scipy.stats import binomtest
from oddrin_npe.core.config import LAPLACE_SCALE, MULTI_PARAM_NAMES, MULTI_UNIFORM_BOUNDS, PARAM_NAMES, UNIFORM_BOUNDS

SMALL_BANK = 61_440

LARGE_BANK = 245_760

BLUE = "#1f4ea1"

RED = "#c62828"

LIGHT_GREY = "#e2e2e2"

DOTS = (0, (1.4, 1.6))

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

def configure_matplotlib() -> None:
    """Match the dissertation's existing vector-figure conventions."""

    mpl.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "mathtext.fontset": "dejavuserif",
            "font.size": 7,
            "axes.labelsize": 7,
            "axes.titlesize": 7.5,
            "legend.fontsize": 6.5,
            "axes.linewidth": 0.7,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.labelsize": 6.25,
            "ytick.labelsize": 6.25,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "legend.framealpha": 1.0,
            "legend.edgecolor": "0.75",
            "legend.fancybox": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

def save_figure(fig: mpl.figure.Figure, directory: Path, stem: str) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for suffix in ("pdf", "png"):
        path = directory / f"{stem}.{suffix}"
        fig.savefig(path, dpi=400, bbox_inches="tight")
        paths.append(path)
    plt.close(fig)
    return paths

def analytic_prior_sd(n_params: int, bounds: dict[int, tuple[float, float]]) -> torch.Tensor:
    """Exact marginal prior SDs for uniform and Laplace coordinates."""

    values = []
    for index in range(n_params):
        if index in bounds:
            lo, hi = bounds[index]
            values.append((float(hi) - float(lo)) / math.sqrt(12.0))
        else:
            values.append(math.sqrt(2.0) * float(LAPLACE_SCALE))
    return torch.tensor(values, dtype=torch.float64)

def _exact_binomial_interval(count: int, n: int) -> tuple[float, float]:
    interval = binomtest(int(count), int(n)).proportion_ci(
        confidence_level=0.95, method="exact"
    )
    return float(interval.low), float(interval.high)

def coverage_table(artifact: dict) -> pd.DataFrame:
    levels = artifact["levels"].numpy()
    coverage = artifact["multivariate"]["large"]["coverage"]
    n = coverage.shape[1]
    rows = []
    for level_index, level in enumerate(levels):
        counts = coverage[level_index].sum(0).numpy()
        for parameter, count in zip(MULTI_PARAM_NAMES, counts):
            lo, hi = _exact_binomial_interval(int(count), n)
            rows.append(
                {
                    "parameter": parameter,
                    "nominal_coverage": float(level),
                    "covered": int(count),
                    "n_sbc": int(n),
                    "empirical_coverage": float(count / n),
                    "ci95_low": lo,
                    "ci95_high": hi,
                    "ci_method": "Clopper-Pearson exact",
                }
            )
    return pd.DataFrame(rows)

def rank_table(artifact: dict) -> pd.DataFrame:
    rows = []
    for key, label, bank in (
        ("small", "61,440", SMALL_BANK),
        ("large", "245,760", LARGE_BANK),
    ):
        ranks = artifact["multivariate"][key]["randomized_normalized_ranks"].numpy()
        for parameter_index, parameter in enumerate(MULTI_PARAM_NAMES):
            for replicate, rank in enumerate(ranks[:, parameter_index]):
                rows.append(
                    {
                        "bank_size": bank,
                        "bank_label": label,
                        "sbc_replicate": replicate,
                        "parameter": parameter,
                        "randomised_normalised_rank": float(rank),
                    }
                )
    return pd.DataFrame(rows)

def _bootstrap_metric_rows(
    *,
    model_label: str,
    parameter_names: list[str],
    truth: torch.Tensor,
    posterior_mean: torch.Tensor,
    posterior_sd: torch.Tensor,
    prior_sd: torch.Tensor,
    seed: int,
    n_bootstrap: int = 2000,
) -> list[dict]:
    """Parameter-wise metric estimates and percentile bootstrap intervals."""

    truth_np = truth.double().numpy()
    mean_np = posterior_mean.double().numpy()
    sd_np = posterior_sd.double().numpy()
    prior_np = prior_sd.double().numpy()
    n = len(truth_np)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n, size=(n_bootstrap, n), dtype=np.int32)
    rows = []
    for index, parameter in enumerate(parameter_names):
        error = mean_np[:, index] - truth_np[:, index]
        post_sd = sd_np[:, index]
        scale = prior_np[index]
        contributions = {
            "standardised_bias": error / scale,
            "standardised_rmse": (error / scale) ** 2,
            "posterior_sd_ratio": post_sd / scale,
            "variance_contraction": 1.0 - (post_sd / scale) ** 2,
        }
        estimates = {
            "standardised_bias": float(contributions["standardised_bias"].mean()),
            "standardised_rmse": float(
                np.sqrt(contributions["standardised_rmse"].mean())
            ),
            "posterior_sd_ratio": float(contributions["posterior_sd_ratio"].mean()),
            "variance_contraction": float(contributions["variance_contraction"].mean()),
        }
        for metric, values in contributions.items():
            boot = values[indices].mean(1)
            if metric == "standardised_rmse":
                boot = np.sqrt(boot)
            lo, hi = np.quantile(boot, [0.025, 0.975])
            rows.append(
                {
                    "model": model_label,
                    "parameter": parameter,
                    "metric": metric,
                    "estimate": estimates[metric],
                    "ci95_low": float(lo),
                    "ci95_high": float(hi),
                    "n_sbc": n,
                    "prior_sd": float(scale),
                    "mean_posterior_sd_raw": float(post_sd.mean()),
                }
            )
    return rows

def metric_table(artifact: dict) -> pd.DataFrame:
    mortality = artifact["mortality_245k"]
    multi = artifact["multivariate"]["large"]
    rows = _bootstrap_metric_rows(
        model_label="Mortality-only, 245,760",
        parameter_names=list(PARAM_NAMES),
        truth=mortality["theta_true"],
        posterior_mean=mortality["posterior_mean"],
        posterior_sd=mortality["posterior_sd"],
        prior_sd=analytic_prior_sd(len(PARAM_NAMES), UNIFORM_BOUNDS),
        seed=9_101,
    )
    rows.extend(
        _bootstrap_metric_rows(
            model_label="Multivariate, 245,760",
            parameter_names=list(MULTI_PARAM_NAMES),
            truth=artifact["multivariate"]["theta_true"],
            posterior_mean=multi["posterior_mean"],
            posterior_sd=multi["posterior_sd"],
            prior_sd=analytic_prior_sd(len(MULTI_PARAM_NAMES), MULTI_UNIFORM_BOUNDS),
            seed=9_103,
        )
    )
    return pd.DataFrame(rows)

def _ecdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ordered = np.sort(np.asarray(values, dtype=np.float64))
    n = len(ordered)
    return (
        np.concatenate(([0.0], ordered, [1.0])),
        np.concatenate(([0.0], np.arange(1, n + 1) / n, [1.0])),
    )

def plot_rank_ecdfs(artifact: dict, figure_dir: Path) -> list[Path]:
    small = artifact["multivariate"]["small"]["randomized_normalized_ranks"].numpy()
    large = artifact["multivariate"]["large"]["randomized_normalized_ranks"].numpy()
    n = len(small)
    radius = familywise_dkw_radius(n, len(MULTI_PARAM_NAMES), alpha=0.05)
    grid = np.linspace(0.0, 1.0, 401)
    fig, axes = plt.subplots(4, 5, figsize=(7.2, 6.35), sharex=True, sharey=True)
    for index, (axis, parameter) in enumerate(zip(axes.ravel(), MULTI_PARAM_NAMES)):
        axis.fill_between(
            grid,
            np.clip(grid - radius, 0.0, 1.0),
            np.clip(grid + radius, 0.0, 1.0),
            color=LIGHT_GREY,
            alpha=0.8,
            lw=0,
        )
        axis.plot(grid, grid, color="black", lw=0.75, ls=DOTS)
        x, y = _ecdf(small[:, index])
        axis.step(x, y, where="post", color=BLUE, lw=1.0)
        x, y = _ecdf(large[:, index])
        axis.step(x, y, where="post", color=RED, lw=1.0, ls="--")
        axis.set_title(DISPLAY_LABELS[parameter], pad=2.5)
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.set_xticks((0.0, 0.5, 1.0))
        axis.set_yticks((0.0, 0.5, 1.0))
        axis.set_box_aspect(1)
        axis.tick_params(pad=1.5)
    axes.ravel()[-1].axis("off")
    fig.suptitle(
        f"Multivariate Gaussian NPE: randomised-rank SBC ECDFs (M={n:,}, L={artifact['procedure']['n_posterior']:,})",
        y=0.997,
        fontsize=8.5,
    )
    fig.legend(
        handles=[
            Patch(facecolor=LIGHT_GREY, label="95% familywise DKW band"),
            Line2D([0], [0], color="black", ls=DOTS, lw=0.75, label="Uniform target"),
            Line2D([0], [0], color=BLUE, lw=1.1, label="61,440 simulations"),
            Line2D([0], [0], color=RED, ls="--", lw=1.1, label="245,760 simulations"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.966),
        ncol=4,
        frameon=False,
        columnspacing=1.1,
        handlelength=2.0,
    )
    fig.supxlabel("Randomised normalised rank", y=0.008)
    fig.supylabel("Empirical CDF", x=0.006)
    fig.tight_layout(rect=(0.012, 0.025, 1, 0.925), h_pad=0.75, w_pad=0.55)
    return save_figure(
        fig, figure_dir, "sbc_rank_ecdf_multivariate_gaussian_bank_size"
    )

def plot_coverage(coverage: pd.DataFrame, figure_dir: Path) -> list[Path]:
    fig, axes = plt.subplots(4, 5, figsize=(7.2, 6.35), sharex=True, sharey=True)
    for axis, parameter in zip(axes.ravel(), MULTI_PARAM_NAMES):
        data = coverage.loc[coverage["parameter"] == parameter]
        x = data["nominal_coverage"].to_numpy()
        y = data["empirical_coverage"].to_numpy()
        lo = data["ci95_low"].to_numpy()
        hi = data["ci95_high"].to_numpy()
        axis.plot((0, 1), (0, 1), color="black", lw=0.75, ls=DOTS)
        axis.errorbar(
            x,
            y,
            yerr=np.vstack([y - lo, hi - y]),
            fmt="o-",
            color=BLUE,
            ecolor=BLUE,
            elinewidth=0.55,
            capsize=1.1,
            capthick=0.55,
            markersize=2.0,
            lw=0.8,
        )
        axis.set_title(DISPLAY_LABELS[parameter], pad=2.5)
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.set_xticks((0.05, 0.5, 0.95), labels=(".05", ".50", ".95"))
        axis.set_yticks((0.0, 0.5, 1.0))
        axis.set_box_aspect(1)
        axis.tick_params(pad=1.5)
    axes.ravel()[-1].axis("off")
    n = int(coverage["n_sbc"].iloc[0])
    fig.suptitle(
        f"Multivariate Gaussian NPE: central credible-set coverage (245,760 simulations; M={n:,})",
        y=0.997,
        fontsize=8.5,
    )
    fig.legend(
        handles=[
            Line2D([0], [0], color="black", ls=DOTS, lw=0.75, label="Nominal coverage"),
            Line2D(
                [0],
                [0],
                color=BLUE,
                marker="o",
                markersize=2.5,
                lw=0.8,
                label="Empirical coverage with 95% exact binomial CI",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.966),
        ncol=2,
        frameon=False,
    )
    fig.supxlabel("Nominal coverage", y=0.008)
    fig.supylabel("Empirical coverage", x=0.006)
    fig.tight_layout(rect=(0.012, 0.025, 1, 0.925), h_pad=0.75, w_pad=0.55)
    return save_figure(fig, figure_dir, "sbc_coverage_multivariate_gaussian_245k")

def plot_metrics(metrics: pd.DataFrame, figure_dir: Path) -> list[Path]:
    metric_specs = (
        ("standardised_bias", "Standardised bias", 0.0),
        ("standardised_rmse", "Standardised RMSE", 1.0),
        ("posterior_sd_ratio", "Posterior SD / prior SD", 1.0),
        ("variance_contraction", r"Variance contraction $1-E[V_q]/V_\pi$", 0.0),
    )
    model_specs = (
        ("Mortality-only, 245,760", BLUE, "o", -0.11),
        ("Multivariate, 245,760", RED, "s", 0.11),
    )
    y = np.arange(len(MULTI_PARAM_NAMES), dtype=float)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 7.1), sharey=True)
    for axis, (metric, title, reference) in zip(axes.ravel(), metric_specs):
        axis.axvline(reference, color="black", lw=0.7, ls=DOTS, zorder=0)
        for model, color, marker, offset in model_specs:
            data = metrics.loc[(metrics["metric"] == metric) & (metrics["model"] == model)]
            positions = np.array(
                [MULTI_PARAM_NAMES.index(parameter) for parameter in data["parameter"]],
                dtype=float,
            )
            estimate = data["estimate"].to_numpy()
            lo = data["ci95_low"].to_numpy()
            hi = data["ci95_high"].to_numpy()
            axis.errorbar(
                estimate,
                positions + offset,
                xerr=np.vstack([estimate - lo, hi - estimate]),
                fmt=marker,
                color=color,
                ecolor=color,
                markersize=3.1,
                markeredgewidth=0.0,
                elinewidth=0.7,
                capsize=1.5,
                capthick=0.7,
                lw=0,
            )
        axis.set_title(title, pad=3.0)
        axis.grid(axis="x", color="0.9", lw=0.5)
        axis.xaxis.set_major_locator(MaxNLocator(5))
        axis.tick_params(axis="y", length=0, pad=2)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    for axis in axes[:, 0]:
        axis.set_yticks(y, [DISPLAY_LABELS[name] for name in MULTI_PARAM_NAMES])
    for axis in axes[:, 1]:
        axis.tick_params(labelleft=False)
    for axis in axes.ravel():
        axis.set_ylim(len(MULTI_PARAM_NAMES) - 0.5, -0.5)
    fig.suptitle(
        "Gaussian NPE posterior location and contraction under the simulator",
        y=0.997,
        fontsize=8.5,
    )
    fig.legend(
        handles=[
            Line2D(
                [0], [0], marker="o", color=BLUE, lw=0, markersize=3.5,
                label="Mortality-only, 245,760 simulations",
            ),
            Line2D(
                [0], [0], marker="s", color=RED, lw=0, markersize=3.5,
                label="Multivariate, 245,760 simulations",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.973),
        ncol=2,
        frameon=False,
    )
    fig.text(
        0.5,
        0.008,
        "Points are SBC estimates; bars are 95% nonparametric bootstrap intervals",
        ha="center",
        fontsize=6.5,
    )
    fig.tight_layout(rect=(0.015, 0.025, 1, 0.935), h_pad=1.1, w_pad=0.85)
    return save_figure(fig, figure_dir, "sbc_location_contraction_gaussian_245k")

def familywise_dkw_radius(n_observations: int, n_parameters: int,
                          alpha: float = 0.05) -> float:
    """Bonferroni-familywise DKW radius for parameter ECDF panels."""

    if n_observations <= 0 or n_parameters <= 0:
        raise ValueError("positive observation and parameter counts are required")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0,1)")
    return math.sqrt(math.log(2.0 * n_parameters / alpha)
                     / (2.0 * n_observations))

def main(output_dir=None, *, artifact_path=None):
    """Render report Figures 3.1–3.3 from retained simulated calibration draws."""
    figure_dir = Path(output_dir or FIGURES)
    figure_dir.mkdir(parents=True, exist_ok=True)
    artifact = torch.load(Path(artifact_path) if artifact_path else RESULTS / "comparison/sbc_multivariate_gaussian/multivariate_gaussian_sbc_compact.pt", map_location="cpu", weights_only=True)
    configure_matplotlib()
    coverage = coverage_table(artifact)
    metrics = metric_table(artifact)
    paths = plot_rank_ecdfs(artifact, figure_dir)
    paths += plot_coverage(coverage, figure_dir)
    paths += plot_metrics(metrics, figure_dir)
    table_dir = figure_dir / "data" if output_dir is not None else TABLES / "calibration"
    table_dir.mkdir(parents=True, exist_ok=True)
    coverage.to_csv(table_dir / "coverage.csv", index=False)
    metrics.to_csv(table_dir / "posterior_recovery.csv", index=False)
    rank_table(artifact).to_csv(table_dir / "randomized_ranks.csv", index=False)
    return paths
