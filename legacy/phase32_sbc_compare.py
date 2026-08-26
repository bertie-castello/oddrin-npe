#!/usr/bin/env python3
"""Compare Gaussian-NPE SBC ranks from two simulation-bank sizes."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def _ecdf(rank: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.sort(np.asarray(rank, dtype=np.float64))
    n = len(values)
    return (np.concatenate(([0.0], values, [1.0])),
            np.concatenate(([0.0], np.arange(1, n + 1) / n, [1.0])))


def _draw(ax, small: np.ndarray, large: np.ndarray, name: str,
          small_row: dict, large_row: dict, radius: float) -> None:
    grid = np.linspace(0.0, 1.0, 401)
    ax.fill_between(grid, np.clip(grid - radius, 0.0, 1.0),
                    np.clip(grid + radius, 0.0, 1.0), color="#d8dde5",
                    alpha=0.75, label="95% familywise DKW band")
    ax.plot(grid, grid, color="#222222", ls="--", lw=1.1,
            label="ideal Uniform(0,1)")
    x, y = _ecdf(small)
    ax.step(x, y, where="post", color="#1769aa", lw=1.45,
            label="61,440 simulations")
    x, y = _ecdf(large)
    ax.step(x, y, where="post", color="#d45f0b", lw=1.65,
            label="245,760 simulations")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Randomized normalized rank")
    ax.set_ylabel("Empirical CDF")
    ax.set_title(
        f"{name}\n"
        f"D: {small_row['ecdf_max_deviation']:.3f} → "
        f"{large_row['ecdf_max_deviation']:.3f}; "
        f"90% cov: {small_row['coverage90']:.3f} → "
        f"{large_row['coverage90']:.3f}", fontsize=9)
    ax.grid(alpha=0.18, lw=0.6)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--small-ranks", type=Path, required=True)
    parser.add_argument("--small-report", type=Path, required=True)
    parser.add_argument("--large-ranks", type=Path, required=True)
    parser.add_argument("--large-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    small = torch.load(args.small_ranks, weights_only=True)
    large = torch.load(args.large_ranks, weights_only=True)
    small_rank = small["randomized_normalized_ranks"].to(torch.float64)
    large_rank = large["randomized_normalized_ranks"].to(torch.float64)
    if small_rank.shape != large_rank.shape:
        raise RuntimeError("rank arrays have different shapes")
    if not torch.equal(small["theta_true"], large["theta_true"]):
        raise RuntimeError("SBC truth draws differ; comparison is not paired")
    small_report = json.loads(args.small_report.read_text())
    large_report = json.loads(args.large_report.read_text())
    sd = small_report["diagnostics"]
    ld = large_report["diagnostics"]
    if sd["n_sbc"] != ld["n_sbc"] or sd["n_posterior"] != ld["n_posterior"]:
        raise RuntimeError("SBC sample sizes differ")
    small_rows = sd["per_parameter"]
    large_rows = ld["per_parameter"]
    names = [row["parameter"] for row in small_rows]
    if names != [row["parameter"] for row in large_rows]:
        raise RuntimeError("parameter ordering differs")
    if small_rank.shape != (sd["n_sbc"], len(names)):
        raise RuntimeError("rank/report shape mismatch")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rank_small = small_rank.numpy()
    rank_large = large_rank.numpy()
    radius = float(sd["familywise_dkw_radius"])
    if not math.isclose(radius, float(ld["familywise_dkw_radius"]),
                        rel_tol=0.0, abs_tol=1e-15):
        raise RuntimeError("familywise bands differ")
    paths = []
    for index, name in enumerate(names):
        fig, ax = plt.subplots(figsize=(5.6, 5.1))
        _draw(ax, rank_small[:, index], rank_large[:, index], name,
              small_rows[index], large_rows[index], radius)
        ax.legend(loc="lower right", fontsize=7, frameon=False)
        fig.tight_layout()
        path = args.output_dir / (
            f"phase32_sbc_61k_vs_245k_{index + 1:02d}_{_slug(name)}.png")
        fig.savefig(path, dpi=180)
        plt.close(fig)
        paths.append(path)

    ncol = 4
    nrow = math.ceil(len(names) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(14.5, 3.65 * nrow),
                             squeeze=False)
    for index, name in enumerate(names):
        _draw(axes.ravel()[index], rank_small[:, index],
              rank_large[:, index], name, small_rows[index],
              large_rows[index], radius)
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
               fontsize=9)
    fig.suptitle(
        "Gaussian mortality NPE SBC: effect of simulation-bank size "
        f"(paired M={sd['n_sbc']}, L={sd['n_posterior']})", fontsize=13)
    fig.tight_layout(rect=(0, 0.035, 1, 0.97))
    combined = args.output_dir / "phase32_sbc_61k_vs_245k_all_parameters.png"
    fig.savefig(combined, dpi=180)
    plt.close(fig)
    paths.append(combined)

    rows = []
    for before, after in zip(small_rows, large_rows):
        rows.append({
            "parameter": before["parameter"],
            "mean_rank_61k": before["mean_rank"],
            "mean_rank_245k": after["mean_rank"],
            "absolute_mean_rank_error_61k": abs(before["mean_rank"] - 0.5),
            "absolute_mean_rank_error_245k": abs(after["mean_rank"] - 0.5),
            "ecdf_max_deviation_61k": before["ecdf_max_deviation"],
            "ecdf_max_deviation_245k": after["ecdf_max_deviation"],
            "ecdf_max_deviation_change": (
                after["ecdf_max_deviation"] - before["ecdf_max_deviation"]),
            "coverage90_61k": before["coverage90"],
            "coverage90_245k": after["coverage90"],
        })
    report = {
        "schema": "phase32-gaussian-sbc-bank-size-comparison-v1",
        "paired_truth_draws_bit_exact": True,
        "n_sbc": int(sd["n_sbc"]),
        "n_posterior": int(sd["n_posterior"]),
        "small_bank_rows": 61_440,
        "large_bank_rows": 245_760,
        "checkpoint_sha256": {
            "61k": small["checkpoint_sha256"],
            "245k": large["checkpoint_sha256"],
        },
        "aggregate_coverage": {
            "61k": sd["aggregate_coverage"],
            "245k": ld["aggregate_coverage"],
        },
        "familywise_calibration_passed": {
            "61k": bool(sd["all_parameters_inside_familywise_dkw_band"]),
            "245k": bool(ld["all_parameters_inside_familywise_dkw_band"]),
        },
        "bonferroni_minimum_cvm_p": {
            "61k": sd["bonferroni_minimum_cvm_p"],
            "245k": ld["bonferroni_minimum_cvm_p"],
        },
        "parameters": rows,
        "inputs": {
            "small_ranks": {"path": str(args.small_ranks.resolve()),
                            "sha256": _sha(args.small_ranks)},
            "small_report": {"path": str(args.small_report.resolve()),
                             "sha256": _sha(args.small_report)},
            "large_ranks": {"path": str(args.large_ranks.resolve()),
                            "sha256": _sha(args.large_ranks)},
            "large_report": {"path": str(args.large_report.resolve()),
                             "sha256": _sha(args.large_report)},
        },
        "plots": [{"path": str(path.resolve()), "sha256": _sha(path)}
                  for path in paths],
        "script_sha256": _sha(Path(__file__)),
    }
    output = args.output_dir / "phase32_sbc_61k_vs_245k_report.json"
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps({
        "report": str(output),
        "combined_plot": str(combined),
        "familywise_passed": report["familywise_calibration_passed"],
        "aggregate_coverage": report["aggregate_coverage"],
    }, indent=2))


if __name__ == "__main__":
    main()
