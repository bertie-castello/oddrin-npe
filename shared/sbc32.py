"""Reusable simulation-based-calibration diagnostics for the Gaussian NPE.

The functions in this module contain no data loading or model code.  They
operate on a truth matrix and posterior ensembles, use the finite-ensemble
randomized-rank convention, and create parameter-level ECDF diagnostics.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import cramervonmises, kstest


SCHEMA = "phase32-gaussian-sbc-v1"
LEVELS = (0.50, 0.80, 0.90, 0.95)


def randomized_normalized_ranks(
        posterior: torch.Tensor, truth: torch.Tensor, *,
        tie_generator: torch.Generator) -> torch.Tensor:
    """Return randomized finite-ensemble SBC ranks in ``[0,1]``.

    ``posterior`` is ``(M,L,D)`` and ``truth`` is ``(M,D)``.  Treating the
    truth as the extra exchangeable draw gives

    ``(n_less + U * (n_equal + 1)) / (L + 1)``.

    For continuous exact arithmetic ``n_equal`` is zero.  The explicit tie
    randomization remains necessary for finite precision and bounded flow
    transforms, and the private generator prevents accidental coupling to
    prior, simulator, or posterior streams.
    """

    posterior = torch.as_tensor(posterior).detach().cpu()
    truth = torch.as_tensor(truth).detach().cpu()
    if posterior.ndim != 3:
        raise ValueError("posterior must have shape (observations, draws, parameters)")
    if truth.shape != (posterior.shape[0], posterior.shape[2]):
        raise ValueError("truth shape is incompatible with posterior")
    if posterior.shape[1] < 2:
        raise ValueError("at least two posterior draws are required")
    if not bool(torch.isfinite(posterior).all()) \
            or not bool(torch.isfinite(truth).all()):
        raise ValueError("SBC inputs must be finite")
    less = (posterior < truth[:, None, :]).sum(1).to(torch.float64)
    equal = (posterior == truth[:, None, :]).sum(1).to(torch.float64)
    uniform = torch.rand(less.shape, generator=tie_generator,
                         dtype=torch.float64)
    return (less + uniform * (equal + 1.0)) / (posterior.shape[1] + 1.0)


def familywise_dkw_radius(n_observations: int, n_parameters: int,
                          alpha: float = 0.05) -> float:
    """Bonferroni-familywise DKW radius for parameter ECDF panels."""

    if n_observations <= 0 or n_parameters <= 0:
        raise ValueError("positive observation and parameter counts are required")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0,1)")
    return math.sqrt(math.log(2.0 * n_parameters / alpha)
                     / (2.0 * n_observations))


def ecdf_max_deviation(values: np.ndarray) -> float:
    """Exact two-sided empirical-CDF deviation from Uniform(0,1)."""

    value = np.sort(np.asarray(values, dtype=np.float64))
    if value.ndim != 1 or len(value) == 0 or not np.isfinite(value).all():
        raise ValueError("ECDF values must be a nonempty finite vector")
    if value.min() < 0.0 or value.max() > 1.0:
        raise ValueError("normalized ranks must lie in [0,1]")
    n = len(value)
    upper = np.arange(1, n + 1, dtype=np.float64) / n - value
    lower = value - np.arange(0, n, dtype=np.float64) / n
    return float(max(upper.max(), lower.max()))


def central_coverage(posterior: torch.Tensor, truth: torch.Tensor,
                     levels=LEVELS) -> dict[float, np.ndarray]:
    """Empirical central credible-interval coverage by parameter."""

    posterior = torch.as_tensor(posterior).detach().cpu()
    truth = torch.as_tensor(truth).detach().cpu()
    result = {}
    for level in levels:
        tail = (1.0 - float(level)) / 2.0
        lo = torch.quantile(posterior, tail, dim=1)
        hi = torch.quantile(posterior, 1.0 - tail, dim=1)
        result[float(level)] = ((truth >= lo) & (truth <= hi)).numpy().mean(0)
    return result


def diagnostics(
        ranks: torch.Tensor, posterior: torch.Tensor, truth: torch.Tensor,
        prior_reference: torch.Tensor, parameter_names: list[str] | tuple[str, ...],
        *, alpha: float = 0.05) -> dict:
    """Compute rank, coverage, contraction, and point-estimation diagnostics."""

    rank = torch.as_tensor(ranks, dtype=torch.float64).cpu().numpy()
    posterior = torch.as_tensor(posterior).detach().cpu()
    truth = torch.as_tensor(truth).detach().cpu()
    prior_reference = torch.as_tensor(prior_reference).detach().cpu()
    m, l, d = posterior.shape
    if rank.shape != (m, d) or truth.shape != (m, d):
        raise ValueError("rank/truth dimensions do not match posterior")
    if prior_reference.ndim != 2 or prior_reference.shape[1] != d:
        raise ValueError("prior reference dimension does not match posterior")
    if len(parameter_names) != d:
        raise ValueError("parameter name count does not match posterior")

    coverage = central_coverage(posterior, truth)
    posterior_sd = posterior.std(1, unbiased=True).mean(0).numpy()
    prior_sd = prior_reference.std(0, unbiased=True).numpy()
    contraction = posterior_sd / prior_sd
    rmse = torch.sqrt(((posterior.mean(1) - truth) ** 2).mean(0)).numpy()
    radius = familywise_dkw_radius(m, d, alpha)
    rows = []
    for index, name in enumerate(parameter_names):
        values = rank[:, index]
        ks = kstest(values, "uniform")
        cvm = cramervonmises(values, "uniform")
        maximum = ecdf_max_deviation(values)
        row = {
            "parameter": str(name),
            "mean_rank": float(values.mean()),
            "rank_sd": float(values.std(ddof=1)),
            "ecdf_max_deviation": maximum,
            "inside_familywise_dkw_band": bool(maximum <= radius),
            "ks_statistic": float(ks.statistic),
            "ks_p": float(ks.pvalue),
            "cvm_statistic": float(cvm.statistic),
            "cvm_p": float(cvm.pvalue),
            "posterior_to_prior_sd": float(contraction[index]),
            "posterior_mean_rmse": float(rmse[index]),
        }
        for level in LEVELS:
            row[f"coverage{int(level * 100)}"] = float(coverage[level][index])
        rows.append(row)

    min_ks = min(row["ks_p"] for row in rows)
    min_cvm = min(row["cvm_p"] for row in rows)
    return {
        "rank_definition": (
            "(number posterior draws below truth + U*(ties+1))/(L+1); "
            "private tie RNG"),
        "n_sbc": int(m),
        "n_posterior": int(l),
        "n_parameters": int(d),
        "familywise_alpha": float(alpha),
        "familywise_dkw_radius": float(radius),
        "all_parameters_inside_familywise_dkw_band": bool(
            all(row["inside_familywise_dkw_band"] for row in rows)),
        "aggregate_coverage": {
            f"coverage{int(level * 100)}": float(coverage[level].mean())
            for level in LEVELS
        },
        "minimum_ks_p": float(min_ks),
        "bonferroni_minimum_ks_p": float(min(1.0, d * min_ks)),
        "minimum_cvm_p": float(min_cvm),
        "bonferroni_minimum_cvm_p": float(min(1.0, d * min_cvm)),
        "per_parameter": rows,
        "interpretation": (
            "Finite simulation check of amortized posterior calibration under "
            "the fitted simulator; passing is not proof of real-data model fit."),
    }


def _slug(value: str) -> str:
    result = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return result or "parameter"


def _draw_panel(ax, values: np.ndarray, name: str, row: dict,
                radius: float, *, title_prefix: str = "") -> None:
    values = np.sort(np.asarray(values, dtype=np.float64))
    n = len(values)
    x = np.concatenate(([0.0], values, [1.0]))
    y = np.concatenate(([0.0], np.arange(1, n + 1) / n, [1.0]))
    grid = np.linspace(0.0, 1.0, 401)
    ax.fill_between(grid, np.clip(grid - radius, 0.0, 1.0),
                    np.clip(grid + radius, 0.0, 1.0), color="#d8dde5",
                    alpha=0.85, label="95% familywise DKW band")
    ax.plot(grid, grid, color="#222222", ls="--", lw=1.2,
            label="ideal Uniform(0,1)")
    ax.step(x, y, where="post", color="#1769aa", lw=1.8,
            label="SBC rank ECDF")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Randomized normalized rank")
    ax.set_ylabel("Empirical CDF")
    prefix = f"{title_prefix}: " if title_prefix else ""
    ax.set_title(
        f"{prefix}{name}\n"
        f"D={row['ecdf_max_deviation']:.3f}, CvM p={row['cvm_p']:.3f}, "
        f"90% cov={row['coverage90']:.3f}", fontsize=9)
    ax.grid(alpha=0.18, lw=0.6)


def plot_rank_ecdfs(ranks: torch.Tensor, report: dict, output_dir: Path,
                    *, stem: str = "phase32_gaussian_sbc") -> list[Path]:
    """Save one ECDF plot per parameter plus a combined panel."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    values = torch.as_tensor(ranks, dtype=torch.float64).cpu().numpy()
    rows = report["per_parameter"]
    if values.shape[1] != len(rows):
        raise ValueError("rank array and diagnostic rows disagree")
    radius = float(report["familywise_dkw_radius"])
    paths = []
    for index, row in enumerate(rows):
        fig, ax = plt.subplots(figsize=(5.4, 5.0))
        _draw_panel(ax, values[:, index], row["parameter"], row, radius,
                    title_prefix="Gaussian NPE SBC")
        ax.legend(loc="lower right", fontsize=7, frameon=False)
        fig.tight_layout()
        path = output_dir / f"{stem}_{index + 1:02d}_{_slug(row['parameter'])}.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        paths.append(path)

    ncol = 4
    nrow = int(math.ceil(len(rows) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(14.5, 3.6 * nrow),
                             squeeze=False)
    for index, row in enumerate(rows):
        _draw_panel(axes.ravel()[index], values[:, index], row["parameter"],
                    row, radius)
    for ax in axes.ravel()[len(rows):]:
        ax.axis("off")
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               fontsize=9)
    fig.suptitle(
        f"Gaussian mortality NPE: randomized-rank SBC ECDFs "
        f"(M={report['n_sbc']}, L={report['n_posterior']})", fontsize=13)
    fig.tight_layout(rect=(0, 0.035, 1, 0.97))
    grid_path = output_dir / f"{stem}_all_parameters.png"
    fig.savefig(grid_path, dpi=180)
    plt.close(fig)
    paths.append(grid_path)
    return paths


__all__ = [
    "LEVELS", "SCHEMA", "central_coverage", "diagnostics",
    "ecdf_max_deviation", "familywise_dkw_radius", "plot_rank_ecdfs",
    "randomized_normalized_ranks",
]
