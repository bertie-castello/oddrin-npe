#!/usr/bin/env python3
"""Single plotting pipeline for standardized model and comparison figures."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.evaluate_models import load_predictions  # noqa: E402
from oddrin_npe.core.config import COMPARISON_DIR, LOG_OFFSET  # noqa: E402
from oddrin_npe.core.data import load_events_cached, observed_vectors  # noqa: E402
from oddrin_npe.core.evaluation import randomized_pit  # noqa: E402
from oddrin_npe.core.model_registry import load_registry, model_output_dir  # noqa: E402


COLORS = {
    "selected": "#007C91", "reference": "#30343F", "baseline": "#6C8EBF",
    "exploratory": "#E38B29", "diagnostic": "#8E6C88", "control": "#829460",
    "rejected": "#A9A9A9", "invalid": "#C84B31",
}


def _legend_handles(statuses, *, include_scope: bool = False):
    handles = [
        Line2D([0], [0], marker="o", linestyle="", markersize=7,
               color=COLORS[status], label=status.replace("_", " ").title())
        for status in COLORS if status in set(statuses)
    ]
    if include_scope:
        handles.extend([
            Line2D([0], [0], marker="o", linestyle="", color="#555555",
                   label="Mortality-only conditioning"),
            Line2D([0], [0], marker="s", linestyle="", color="#555555",
                   label="Joint three-impact conditioning"),
        ])
    return handles


def _comparison_eligible(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep only rows produced by the current common predictive protocol."""
    if "comparison_eligible" not in frame:
        return frame.iloc[0:0].copy()
    eligible = frame["comparison_eligible"].astype(str).str.lower().eq("true")
    return frame.loc[eligible].copy()


def _conditioning_marker(row: pd.Series) -> str:
    outcomes = str(row.get("conditioning_outcomes", "mortality"))
    return "s" if "+" in outcomes else "o"


def _counts(log_values: np.ndarray) -> np.ndarray:
    return np.maximum(np.exp(log_values) - LOG_OFFSET, 0.0)


def _pseudo_log(counts: np.ndarray) -> np.ndarray:
    return np.where(counts < 1.0, 0.0, np.log10(np.maximum(counts, 1.0)))


def _comparison_plots(frame: pd.DataFrame) -> None:
    plot_dir = COMPARISON_DIR / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    scored = _comparison_eligible(frame).dropna(
        subset=["event_crps", "polygon_crps"]
    )
    scored = scored.sort_values(["event_crps", "polygon_crps"]).head(32)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    for ax in axes:
        for _, row in scored.iterrows():
            marker = _conditioning_marker(row)
            ax.scatter(
                row["event_crps"], row["polygon_crps"], marker=marker, s=55,
                color=COLORS.get(row["status"], "#777777"), alpha=0.9,
            )
        ax.set_xlabel("Event-total CRPS")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Polygon CRPS")
    axes[0].set_title("Standardized comparable models")
    axes[1].set_title("Competitive region")
    axes[1].set_xlim(0.305, 0.405)
    axes[1].set_ylim(0.052, 0.085)
    label_offsets = {
        "abc_smc": (5, -13), "gaussian_npe": (5, 8), "student_t_npe": (5, -14),
    }
    for _, row in scored.iterrows():
        if row["status"] in {"selected", "reference", "baseline"}:
            axes[1].annotate(
                row["label"], (row["event_crps"], row["polygon_crps"]),
                xytext=label_offsets.get(row["model_id"], (5, 5)),
                textcoords="offset points", fontsize=8,
            )
    fig.suptitle(
        "Mortality predictive accuracy on log(y+10)\n"
        "Common held-out events and structurally non-empty polygon mask",
        y=0.99,
    )
    fig.legend(
        handles=_legend_handles(scored["status"], include_scope=True),
        loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 0.91))
    fig.savefig(plot_dir / "crps_frontier.png", dpi=180)
    plt.close(fig)

    coverage = _comparison_eligible(frame).dropna(
        subset=["event_coverage90", "polygon_coverage90"]
    )
    coverage = coverage.sort_values("event_crps").head(28)
    y = np.arange(len(coverage))
    fig, ax = plt.subplots(figsize=(10, max(6, 0.3 * len(coverage))))
    ax.scatter(coverage["event_coverage90"], y, label="Event totals", s=35)
    ax.scatter(coverage["polygon_coverage90"], y, label="Polygons", s=35)
    ax.axvline(0.90, color="black", linestyle="--", linewidth=1, label="Nominal 90%")
    ax.set_yticks(y)
    ax.set_yticklabels(coverage["label"], fontsize=8)
    ax.set_xlim(0.55, 1.01)
    ax.set_xlabel("Empirical central 90% coverage")
    ax.set_title("Calibration by aggregation level")
    ax.legend(fontsize=8)
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(plot_dir / "coverage90.png", dpi=180)
    plt.close(fig)

    budget = _comparison_eligible(frame).dropna(
        subset=["budget_fraction_of_abc", "event_crps"]
    )
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for _, row in budget.iterrows():
        ax.scatter(
            row["budget_fraction_of_abc"], row["event_crps"],
            color=COLORS.get(row["status"], "#777777"), s=45, alpha=0.85,
        )
        if row["model_id"] in {"abc_smc", "gaussian_npe", "student_t_npe"}:
            offsets = {
                "abc_smc": (6, 6),
                "gaussian_npe": (6, 9),
                "student_t_npe": (6, -14),
            }
            ax.annotate(
                row["label"],
                (row["budget_fraction_of_abc"], row["event_crps"]),
                xytext=offsets[row["model_id"]],
                textcoords="offset points", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("Simulation budget / ABC-SMC budget (log scale)")
    ax.set_ylabel("Event-total CRPS")
    ax.set_title("Accuracy versus simulation cost")
    ax.grid(alpha=0.2)
    ax.legend(
        handles=_legend_handles(budget["status"]), loc="upper right",
        ncol=2, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(plot_dir / "budget_vs_event_crps.png", dpi=180)
    plt.close(fig)


def _predictive_plot(model: dict, events, total: np.ndarray, polygon: np.ndarray) -> None:
    y_total, y_polygon, _, empty, train_event, train_polygon = observed_vectors(events)
    y_total = y_total.numpy()
    y_polygon = y_polygon.numpy()
    empty = empty.numpy().astype(bool)
    train_event = train_event.numpy().astype(bool)
    train_polygon = train_polygon.numpy().astype(bool)
    output = model_output_dir(model["id"]) / "plots" / "standardized"
    output.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.5))
    for ax, y, pred, train, title in (
        (axes[0], y_total, total, train_event, "Event totals"),
        (axes[1], y_polygon[~empty], polygon[:, ~empty], train_polygon[~empty],
         "Structurally non-empty polygons"),
    ):
        observed = _counts(y)
        predicted = _counts(pred)
        median = np.median(predicted, axis=0)
        lower, upper = np.quantile(predicted, [0.05, 0.95], axis=0)
        for mask, color, label in (
            (train, "#377EB8", "Train"), (~train, "#E41A1C", "Test"),
        ):
            ax.errorbar(
                _pseudo_log(observed[mask]), _pseudo_log(median[mask]),
                yerr=[
                    np.abs(_pseudo_log(median[mask]) - _pseudo_log(lower[mask])),
                    np.abs(_pseudo_log(upper[mask]) - _pseudo_log(median[mask])),
                ],
                fmt="o", markersize=3, linewidth=0.7, alpha=0.35,
                color=color, ecolor=color, label=label,
            )
        ax.plot([0, 5.3], [0, 5.3], "k--", linewidth=1)
        ticks = np.asarray([0, 10, 100, 1000, 10000, 100000])
        ax.set_xticks(_pseudo_log(ticks), [f"{value:,}" for value in ticks], fontsize=8)
        ax.set_yticks(_pseudo_log(ticks), [f"{value:,}" for value in ticks], fontsize=8)
        ax.set_xlabel("Observed deaths")
        ax.set_ylabel("Predictive median deaths")
        ax.set_title(title)
    axes[0].legend(fontsize=8)
    fig.suptitle(model["label"])
    fig.tight_layout()
    fig.savefig(output / "predictive_check.png", dpi=180)
    plt.close(fig)

    test_event = ~train_event
    test_polygon = ~train_polygon & ~empty
    event_pit = randomized_pit(y_total[test_event], total[:, test_event], seed=917)
    polygon_pit = randomized_pit(
        y_polygon[test_polygon], polygon[:, test_polygon], seed=918)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, pit, title in (
        (axes[0], event_pit, "Event totals"),
        (axes[1], polygon_pit, "Non-empty polygons"),
    ):
        ax.hist(pit, bins=np.linspace(0, 1, 11), density=True,
                color="#007C91", alpha=0.8, edgecolor="white")
        ax.axhline(1.0, color="black", linestyle="--", linewidth=1)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Randomized PIT")
        ax.set_title(title)
    axes[0].set_ylabel("Density")
    fig.suptitle(f"{model['label']} — held-out calibration")
    fig.tight_layout()
    fig.savefig(output / "pit_histograms.png", dpi=180)
    plt.close(fig)


def _number(row: pd.Series, key: str) -> float | None:
    value = pd.to_numeric(row.get(key), errors="coerce")
    return float(value) if pd.notna(value) else None


def _scorecard(model: dict, row: pd.Series) -> None:
    """Write one consistently structured headline plot for every model."""
    output = model_output_dir(model["id"]) / "plots" / "standardized"
    output.mkdir(parents=True, exist_ok=True)
    fig, (score_ax, coverage_ax) = plt.subplots(
        1, 2, figsize=(11.5, 5.2), gridspec_kw={"width_ratios": [1.0, 1.25]})
    fig.patch.set_facecolor("white")

    score_ax.axis("off")
    score_ax.text(0.0, 1.0, "Headline proper scores", fontsize=13,
                  fontweight="bold", va="top")
    score_rows = (
        ("Event-total CRPS", "event_crps"),
        ("Polygon CRPS", "polygon_crps"),
        ("Event twCRPS@100", "event_twcrps100"),
        ("Polygon twCRPS@100", "polygon_twcrps100"),
        ("Compound C", "C"),
        ("Tail T", "T"),
        ("Occurrence Z", "Z"),
        ("Compound S", "S"),
    )
    y = 0.86
    for label, key in score_rows:
        value = _number(row, key)
        score_ax.text(0.02, y, label, fontsize=10, color="#30343F", va="center")
        score_ax.text(
            0.97, y, "—" if value is None else f"{value:.4f}",
            fontsize=10, fontweight="bold", ha="right", va="center")
        score_ax.plot([0.02, 0.97], [y - 0.045, y - 0.045],
                      color="#E6E8EB", linewidth=0.8)
        y -= 0.105
    score_ax.set_xlim(0, 1)
    score_ax.set_ylim(0, 1.03)

    coverage_ax.set_title("Central predictive-interval coverage", fontsize=13,
                          fontweight="bold", loc="left")
    levels = [0.50, 0.90, 0.95]
    positions = np.arange(len(levels))[::-1]
    any_coverage = False
    for level, position in zip(levels, positions):
        coverage_ax.hlines(position, 0, 1, color="#E6E8EB", linewidth=1)
        coverage_ax.scatter(level, position, marker="|", s=260,
                            color="#30343F", linewidth=2.0, zorder=3)
        for offset, prefix, color, marker in (
            (0.08, "event", "#377EB8", "o"),
            (-0.08, "polygon", "#E38B29", "s"),
        ):
            value = _number(row, f"{prefix}_coverage{int(level * 100)}")
            if value is not None:
                any_coverage = True
                coverage_ax.scatter(value, position + offset, s=55,
                                    color=color, marker=marker, zorder=4)
    if not any_coverage:
        coverage_ax.text(
            0.5, 0.5, "Coverage not available for this archived run",
            transform=coverage_ax.transAxes, ha="center", va="center",
            fontsize=10, color="#666666")
    coverage_ax.set_xlim(0, 1.01)
    coverage_ax.set_ylim(-0.5, 2.5)
    coverage_ax.set_yticks(positions, ["50% interval", "90% interval", "95% interval"])
    coverage_ax.set_xlabel("Empirical coverage (black tick = nominal)")
    coverage_ax.grid(axis="x", alpha=0.18)
    coverage_ax.spines[["top", "right", "left"]].set_visible(False)
    coverage_ax.tick_params(axis="y", length=0)
    coverage_ax.legend(
        handles=[
            Line2D([0], [0], marker="o", linestyle="", color="#377EB8",
                   label="Event totals"),
            Line2D([0], [0], marker="s", linestyle="", color="#E38B29",
                   label="Polygons"),
        ], loc="lower right", fontsize=8, frameon=False)

    budget = _number(row, "budget_fraction_of_abc")
    metadata = (
        f"Scope: {model['scope']}   •   Status: {model['status']}   •   "
        f"Parameters: {model.get('n_parameters', 'not recorded')}   •   "
        f"Budget/ABC: {'—' if budget is None else f'{budget:.2%}'}\n"
        f"Metric source: {row.get('metric_source', 'not recorded')}\n"
        f"Protocol: {row.get('evaluation_protocol', 'not recorded')}"
    )
    fig.suptitle(model["label"], fontsize=16, fontweight="bold", y=0.98)
    fig.text(0.5, 0.02, metadata, ha="center", va="bottom", fontsize=9,
             color="#4A4A4A")
    fig.tight_layout(rect=(0.02, 0.10, 0.98, 0.92))
    fig.savefig(output / "scorecard.png", dpi=180)
    plt.close(fig)

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="*", default=[], help="model ids; default: all")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()

    metrics = COMPARISON_DIR / "all_models.csv"
    if not metrics.is_file():
        subprocess.run([sys.executable, "scripts/evaluate_models.py"], cwd=ROOT, check=True)
    frame = pd.read_csv(metrics)
    _comparison_plots(frame)

    if args.summary_only:
        print(f"comparison plots written to {COMPARISON_DIR / 'plots'}")
        return

    registry = load_registry()
    models = registry["models"]
    if args.models:
        requested = set(args.models)
        unknown = requested - set(registry["by_id"])
        if unknown:
            raise SystemExit(f"unknown models: {', '.join(sorted(unknown))}")
        models = [model for model in models if model["id"] in requested]
    events = load_events_cached()
    completed = []
    for model in models:
        row_match = frame.loc[frame["model_id"] == model["id"]]
        if not row_match.empty:
            _scorecard(model, row_match.iloc[0])
        loaded = load_predictions(model, events)
        if loaded is None:
            continue
        total, polygon, _ = loaded
        _predictive_plot(model, events, total, polygon)
        completed.append(model["id"])
    print(
        f"comparison plots and {len(models)} model scorecards; standardized "
        f"predictive/PIT figures for {len(completed)} models: {', '.join(completed)}"
    )


if __name__ == "__main__":
    main()
