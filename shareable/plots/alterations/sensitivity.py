from __future__ import annotations
from plots._paths import ROOT, RESULTS, FIGURES, TABLES

from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from oddrin_npe.core.repeated_splits import aggregate_archived

FIG = FIGURES

SPATIAL_SOURCE = RESULTS / "model_alterations/spatial_kernel_comparison.json"

NONLINEAR_SOURCE = RESULTS / "model_alterations/nonlinear_repeated_splits"

ZERO_SOURCES = {17: RESULTS / "model_alterations/zero_deflation_seed17.csv",18: RESULTS / "model_alterations/zero_deflation_seed18.csv",19: RESULTS / "model_alterations/zero_deflation_seed19.csv"}

BLUE = "#0072B2"

ORANGE = "#D55E00"

GREEN = "#009E73"

PURPLE = "#CC79A7"

def set_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.5,
        "axes.titlesize": 9.2,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.6,
        "figure.dpi": 180,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "grid.color": "#D9D9D9",
        "grid.linewidth": 0.55,
        "grid.alpha": 0.75,
    })

def spatial_rows() -> pd.DataFrame:
    audit = json.loads(SPATIAL_SOURCE.read_text())
    labels = {
        "km_exp": "Physical-km exponential",
        "km_matern32": "Physical-km Matérn 3/2",
        "km_matern32_nugget": "Matérn 3/2 + nugget",
    }
    records: list[dict] = []
    for variant, label in labels.items():
        block = audit["variants"][variant]
        for metric in ("C", "S", "T"):
            result = block["pooled_seed_averaged_event_bootstrap"][metric]
            records.append({
                "comparison_block": "spatial_original_split",
                "model_id": variant,
                "display": label,
                "metric": metric,
                "estimate": result["mean_difference"],
                "lower95": result["percentile_95_interval"][0],
                "upper95": result["percentile_95_interval"][1],
                "n_events": result["n_events"],
                "seeds": "31,32,33",
                "simulations_per_fit": 61440,
                "reference": "seed-matched mortality Student-t NPE",
                "protocol": "57-event repeatedly reused test split; seed-averaged event bootstrap",
            })
    return pd.DataFrame.from_records(records)

def nonlinear_rows() -> pd.DataFrame:
    audit = aggregate_archived(NONLINEAR_SOURCE)
    records: list[dict] = []
    for metric in ("C", "S", "T"):
        result = audit["paired_event_bootstrap"]["metrics"][metric]
        records.append({
            "comparison_block": "nonlinear_crosssplit",
            "model_id": "nonlinear_mmi",
            "display": "Nonlinear MMI bend",
            "metric": metric,
            "estimate": result["mean_difference"],
            "lower95": result["percentile_95_interval"][0],
            "upper95": result["percentile_95_interval"][1],
            "n_events": result["n_events"],
            "seeds": "31,32,33; two repeat plans; three folds",
            "simulations_per_fit": 61440,
            "reference": "fold- and seed-matched mortality Student-t NPE",
            "protocol": "all-170-event repeated cross-split aggregate",
        })
    return pd.DataFrame.from_records(records)

def zero_rows() -> pd.DataFrame:
    metric_labels = {
        "total_crps_overall": "Event-total CRPS",
        "poly_crps_nonempty_equal_event": "Event-equal polygon CRPS",
    }
    records: list[dict] = []
    for seed, path in ZERO_SOURCES.items():
        raw = pd.read_csv(path)
        candidate = raw.loc[
            (raw["model"] != raw["reference"])
            & raw["metric"].isin(metric_labels)
        ].copy()
        if len(candidate) != 2:
            raise RuntimeError(f"Unexpected zero-hurdle audit rows for seed {seed}")
        for _, row in candidate.iterrows():
            records.append({
                "comparison_block": "zero_hurdle_seed",
                "model_id": "zero_hurdle",
                "display": f"Zero-deflation, seed {seed}",
                "metric": metric_labels[row["metric"]],
                "estimate": row["difference"],
                "lower95": row["diff_ci_low"],
                "upper95": row["diff_ci_high"],
                "n_events": int(row["n_events"]),
                "seeds": str(seed),
                "simulations_per_fit": 61440,
                "reference": "seed-matched mortality Student-t NPE",
                "protocol": "57-event paired event-cluster bootstrap",
            })
    return pd.DataFrame.from_records(records)

def plot_sensitivity(spatial: pd.DataFrame, nonlinear: pd.DataFrame,
                     zero: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 4.25),
                             gridspec_kw={"width_ratios": [1.03, 1.15]})

    left_rows = []
    for variant in ("km_exp", "km_matern32", "km_matern32_nugget"):
        left_rows.append(spatial.loc[(spatial["model_id"] == variant)
                                     & (spatial["metric"] == "C")].iloc[0])
    left_rows.append(nonlinear.loc[nonlinear["metric"] == "C"].iloc[0])
    left = pd.DataFrame(left_rows).reset_index(drop=True)
    left_labels = [
        "Physical-km exponential",
        "Physical-km Matérn 3/2",
        "Matérn 3/2 + nugget",
        "Nonlinear MMI bend*",
    ]
    y = np.arange(len(left))[::-1]
    for idx, row in left.iterrows():
        color = GREEN if idx == 0 else (PURPLE if idx == 3 else BLUE)
        axes[0].errorbar(
            row["estimate"], y[idx],
            xerr=[[row["estimate"] - row["lower95"]],
                  [row["upper95"] - row["estimate"]]],
            fmt="o", color=color, ecolor=color, elinewidth=1.2,
            capsize=2.2, markersize=5.0, zorder=3,
        )
    axes[0].axvline(0, color="#333333", lw=0.8, ls="--")
    axes[0].set_yticks(y, left_labels)
    axes[0].set_xlabel("Difference in paired score, C")
    axes[0].set_title("Covariance and response alterations", pad=7)
    axes[0].grid(axis="x")
    axes[0].text(0.01, -0.20, "*All-170-event repeated cross-split result; others use the 57-event split.",
                 transform=axes[0].transAxes, ha="left", va="top", fontsize=6.7)

    metric_style = {
        "Event-total CRPS": (BLUE, "o", -0.10),
        "Event-equal polygon CRPS": (ORANGE, "s", 0.10),
    }
    seed_y = {17: 2, 18: 1, 19: 0}
    for seed in (17, 18, 19):
        block = zero.loc[zero["seeds"] == str(seed)]
        for metric, (color, marker, offset) in metric_style.items():
            row = block.loc[block["metric"] == metric].iloc[0]
            yy = seed_y[seed] + offset
            axes[1].errorbar(
                row["estimate"], yy,
                xerr=[[row["estimate"] - row["lower95"]],
                      [row["upper95"] - row["estimate"]]],
                fmt=marker, color=color, ecolor=color, elinewidth=1.15,
                capsize=2.1, markersize=4.8, zorder=3,
            )
    axes[1].axvline(0, color="#333333", lw=0.8, ls="--")
    axes[1].set_yticks([2, 1, 0], ["Seed 17", "Seed 18", "Seed 19"])
    axes[1].set_xlabel("Zero-deflation minus Student-t CRPS")
    axes[1].set_title("Zero-deflation replication", pad=7)
    axes[1].grid(axis="x")
    axes[1].legend(
        handles=[
            plt.Line2D([], [], marker="o", color=BLUE, lw=0,
                       label="Event total"),
            plt.Line2D([], [], marker="s", color=ORANGE, lw=0,
                       label="Event-equal polygon"),
        ],
        frameon=False, loc="upper center", ncol=1,
        bbox_to_anchor=(0.5, -0.15),
    )

    for ax in axes:
        ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    fig.supxlabel("Negative differences favour the alteration; bars are paired 95% intervals",
                  fontsize=8.2, y=0.01)
    fig.subplots_adjust(left=0.25, right=0.99, top=0.86, bottom=0.26, wspace=0.45)
    for suffix in ("pdf", "png"):
        fig.savefig(FIG / f"model_alterations_sensitivity.{suffix}", bbox_inches="tight")
    plt.close(fig)

def main(output_dir=None):
    """Render Appendix Figure A.1 from paired spatial and response experiments."""
    global FIG
    FIG = Path(output_dir or FIGURES)
    FIG.mkdir(parents=True, exist_ok=True)
    set_style()
    plot_sensitivity(spatial_rows(), nonlinear_rows(), zero_rows())
    return [FIG / "model_alterations_sensitivity.pdf", FIG / "model_alterations_sensitivity.png"]
