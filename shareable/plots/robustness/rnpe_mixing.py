from __future__ import annotations
from plots._paths import ROOT, RESULTS, FIGURES, TABLES, portable_path

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.lines import Line2D
from oddrin_npe.core.plotting import PUBLICATION_RCPARAMS
from oddrin_npe.strategies.rnpe import ess, split_rhat

DEFAULT_TRACE = RESULTS / "robustness/rnpe_latent_traces.pt"
DEFAULT_DIAGNOSTICS = RESULTS / "robustness/rnpe_diagnostics.json"
DEFAULT_FIGURE_DIR = FIGURES
DEFAULT_DATA_DIR = TABLES / "rnpe"
DEFAULT_FIGURE_STEM = "rnpe_mcmc_convergence"
RUN_STEM = "phase6_rnpe_direct_v7_l48_evidence_event_micro"

RHAT_GATE = 1.01

ESS_GATE = 400.0

RESPONSIBILITY_LOWER = 0.01

RESPONSIBILITY_UPPER = 0.99

BLUE = "#0072B2"

VERMILLION = "#D55E00"

DARK = "#262626"

MID_GREY = "#777777"

GRID_GREY = "#E7E7E7"

COUNTRY_NAMES = {
    "ITA": "Italy",
    "IDN": "Indonesia",
    "CHN": "China",
    "PNG": "Papua New Guinea",
    "TWN": "Taiwan",
    "JPN": "Japan",
    "IRN": "Iran",
    "PHL": "Philippines",
    "MEX": "Mexico",
}

STYLE = dict(PUBLICATION_RCPARAMS)

@dataclass(frozen=True)
class Inputs:
    """Validated source artefacts for the failed RNPE run."""

    traces: dict[str, Any]
    main: dict[str, Any]
    coordinate_table: pd.DataFrame
    trace_path: Path
    diagnostic_path: Path

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()

def _require_keys(mapping: dict[str, Any], keys: set[str], name: str) -> None:
    missing = sorted(keys.difference(mapping))
    if missing:
        raise ValueError(f"{name} is missing required keys: {', '.join(missing)}")

def load_inputs(trace_path: Path, diagnostic_path: Path) -> Inputs:
    """Load and cross-check the saved traces and full diagnostic record."""

    if not trace_path.is_file():
        raise FileNotFoundError(trace_path)
    if not diagnostic_path.is_file():
        raise FileNotFoundError(diagnostic_path)

    traces = torch.load(trace_path, map_location="cpu", weights_only=True)
    if not isinstance(traces, dict):
        raise TypeError(f"{trace_path}: expected a dictionary")
    _require_keys(
        traces,
        {
            "coordinate_labels",
            "indices",
            "s_chains",
            "z_resp_chains",
            "log_prob",
            "accept",
            "divergences",
        },
        "trace archive",
    )

    diagnostics = json.loads(diagnostic_path.read_text())
    if not isinstance(diagnostics, dict) or not isinstance(diagnostics.get("main"), dict):
        raise TypeError(f"{diagnostic_path}: expected a dictionary with a main record")
    main = diagnostics["main"]
    _require_keys(
        main,
        {
            "chains",
            "draws",
            "rhat_s_max",
            "ess_s_min",
            "rhat_z_max",
            "ess_z_min",
            "rhat_log_prob",
            "ess_log_prob",
            "hmc_accept_mean",
            "divergences",
            "z_active_dims",
            "converged",
            "all_coordinate_diagnostics",
            "worst_clean_coordinates",
        },
        "diagnostic main record",
    )
    if bool(main["converged"]):
        raise ValueError("the requested figure is only valid for a failed convergence run")

    s = torch.as_tensor(traces["s_chains"])
    z = torch.as_tensor(traces["z_resp_chains"])
    log_prob = torch.as_tensor(traces["log_prob"])
    if s.ndim != 3 or z.shape != s.shape:
        raise ValueError(f"incompatible clean/responsibility trace shapes: {s.shape}, {z.shape}")
    if log_prob.shape != s.shape[:2]:
        raise ValueError(f"log-probability trace shape {log_prob.shape} does not match {s.shape[:2]}")
    if (s.shape[0], s.shape[1]) != (int(main["chains"]), int(main["draws"])):
        raise ValueError("trace dimensions disagree with the diagnostic record")
    if len(traces["coordinate_labels"]) != s.shape[2] or len(traces["indices"]) != s.shape[2]:
        raise ValueError("saved coordinate metadata does not match the trace tensor")
    if not torch.isfinite(s).all() or not torch.isfinite(z).all() or not torch.isfinite(log_prob).all():
        raise ValueError("trace archive contains non-finite values")
    if int(torch.as_tensor(traces["divergences"]).sum()) != int(main["divergences"]):
        raise ValueError("divergence totals disagree between trace and diagnostic artefacts")

    table = pd.DataFrame(main["all_coordinate_diagnostics"])
    required_columns = {
        "index",
        "label",
        "rhat_clean",
        "ess_clean",
        "slab_probability",
        "rhat_slab_probability",
        "ess_slab_probability",
    }
    missing_columns = sorted(required_columns.difference(table.columns))
    if missing_columns:
        raise ValueError(
            "all_coordinate_diagnostics is missing columns: " + ", ".join(missing_columns)
        )
    numeric = table[list(required_columns.difference({"label"}))].apply(
        pd.to_numeric, errors="raise"
    )
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("all-coordinate convergence metrics contain non-finite values")
    table = table.sort_values("index", kind="stable").reset_index(drop=True)
    if table["index"].duplicated().any() or table["label"].duplicated().any():
        raise ValueError("all-coordinate diagnostics contain duplicate indices or labels")
    return Inputs(traces, main, table, trace_path, diagnostic_path)

def active_responsibilities(table: pd.DataFrame) -> pd.DataFrame:
    """Apply the same non-degenerate-responsibility gate as the sampler."""

    mask = table["slab_probability"].between(
        RESPONSIBILITY_LOWER, RESPONSIBILITY_UPPER, inclusive="neither"
    )
    return table.loc[mask].copy()

def choose_trace_label(inputs: Inputs, requested: str | None) -> str:
    """Select the maximum-split-Rhat coordinate unless explicitly overridden."""

    labels = list(inputs.traces["coordinate_labels"])
    if requested is None:
        requested = str(inputs.main["worst_clean_coordinates"][0]["label"])
    if requested not in labels:
        raise ValueError(f"requested coordinate has no saved raw trace: {requested}")
    return requested

def _coordinate_row(inputs: Inputs, label: str) -> pd.Series:
    rows = inputs.coordinate_table.loc[inputs.coordinate_table["label"] == label]
    if len(rows) != 1:
        raise ValueError(f"expected one full diagnostic row for {label!r}, found {len(rows)}")
    return rows.iloc[0]

def _trace_position(inputs: Inputs, label: str) -> int:
    labels = list(inputs.traces["coordinate_labels"])
    position = labels.index(label)
    global_index = int(inputs.traces["indices"][position])
    diagnostic_index = int(_coordinate_row(inputs, label)["index"])
    if global_index != diagnostic_index:
        raise ValueError(
            f"saved local/global coordinate mapping is inconsistent for {label}: "
            f"{global_index} != {diagnostic_index}"
        )
    return position

def _format_coordinate(label: str) -> str:
    kind, value = label.split(":", 1) if ":" in label else ("coordinate", label)
    polygon = None
    if "[" in value:
        value, raw_polygon = value.rstrip("]").split("[", 1)
        polygon = int(raw_polygon) + 1
    event_code = value.split("_", 1)[0]
    event_text = event_code
    if event_code.startswith("EQ") and len(event_code) >= 13:
        raw_date = event_code[2:10]
        country = COUNTRY_NAMES.get(event_code[10:13], event_code[10:13])
        event_text = (
            f"{country}, {int(raw_date[6:8])} "
            f"{date(2000, int(raw_date[4:6]), 1).strftime('%b')} {raw_date[:4]}"
        )
    if kind == "polygon" and polygon is not None:
        return f"{event_text}, polygon {polygon}"
    if kind == "total":
        return f"{event_text}, event total"
    return label

def _cross_check_trace_metrics(inputs: Inputs, label: str) -> None:
    """Guard against accidentally plotting a local index as a global index."""

    position = _trace_position(inputs, label)
    row = _coordinate_row(inputs, label)
    clean = torch.as_tensor(inputs.traces["s_chains"])[:, :, position]
    responsibility = torch.as_tensor(inputs.traces["z_resp_chains"])[:, :, position]
    checks = {
        "clean split-Rhat": (float(split_rhat(clean)), float(row["rhat_clean"])),
        "clean ESS": (float(ess(clean)), float(row["ess_clean"])),
        "responsibility split-Rhat": (
            float(split_rhat(responsibility)),
            float(row["rhat_slab_probability"]),
        ),
        "responsibility ESS": (
            float(ess(responsibility)),
            float(row["ess_slab_probability"]),
        ),
    }
    for name, (actual, expected) in checks.items():
        if not math.isclose(actual, expected, rel_tol=2e-6, abs_tol=2e-6):
            raise ValueError(f"{name} mismatch for {label}: {actual} != {expected}")

def tidy_diagnostics(inputs: Inputs) -> pd.DataFrame:
    """Return the exact all-coordinate metrics underlying panels c and d."""

    clean = inputs.coordinate_table[
        ["index", "label", "rhat_clean", "ess_clean"]
    ].rename(columns={"rhat_clean": "split_rhat", "ess_clean": "ess"})
    clean = clean.assign(functional="clean_state", active=True)

    responsibility = active_responsibilities(inputs.coordinate_table)[
        ["index", "label", "rhat_slab_probability", "ess_slab_probability"]
    ].rename(
        columns={
            "rhat_slab_probability": "split_rhat",
            "ess_slab_probability": "ess",
        }
    )
    responsibility = responsibility.assign(functional="slab_responsibility", active=True)
    tidy = pd.concat([clean, responsibility], ignore_index=True)
    tidy["fails_rhat_gate"] = tidy["split_rhat"] >= RHAT_GATE
    tidy["fails_ess_gate"] = tidy["ess"] <= ESS_GATE
    tidy["fails_release_gate"] = tidy["fails_rhat_gate"] | tidy["fails_ess_gate"]
    return tidy[
        [
            "functional",
            "index",
            "label",
            "active",
            "split_rhat",
            "ess",
            "fails_rhat_gate",
            "fails_ess_gate",
            "fails_release_gate",
        ]
    ]

def _finish_axis(axis: mpl.axes.Axes) -> None:
    axis.grid(axis="y", color=GRID_GREY, linewidth=0.45, zorder=0)
    axis.tick_params(direction="out", pad=2)
    axis.spines["left"].set_color(DARK)
    axis.spines["bottom"].set_color(DARK)

def _draw_traces(
    axis: mpl.axes.Axes,
    values: np.ndarray,
    *,
    low_chain: int,
    high_chain: int,
) -> None:
    draws = np.arange(1, values.shape[1] + 1)
    for chain in range(values.shape[0]):
        if chain in (low_chain, high_chain):
            continue
        axis.plot(
            draws,
            values[chain],
            color=MID_GREY,
            alpha=0.22,
            linewidth=0.45,
            zorder=1,
        )
    axis.plot(draws, values[low_chain], color=BLUE, linewidth=0.85, alpha=0.95, zorder=3)
    axis.plot(
        draws,
        values[high_chain],
        color=VERMILLION,
        linewidth=0.85,
        alpha=0.95,
        zorder=3,
    )
    axis.set_xlim(1, values.shape[1])
    axis.margins(x=0)
    _finish_axis(axis)

def build_figure(inputs: Inputs, trace_label: str) -> tuple[mpl.figure.Figure, dict[str, Any]]:
    """Create the 6-inch, two-panel convergence-failure trace figure."""

    _cross_check_trace_metrics(inputs, trace_label)
    position = _trace_position(inputs, trace_label)
    row = _coordinate_row(inputs, trace_label)
    clean = torch.as_tensor(inputs.traces["s_chains"])[:, :, position].numpy()
    responsibility = torch.as_tensor(inputs.traces["z_resp_chains"])[:, :, position].numpy()

    # Use one shared pair of highlighted chains in the paired panels.  Choosing
    # them by the minimum/maximum mean responsibility makes the two persistent
    # RNPE modes visible without assigning 32 arbitrary colours.
    responsibility_means = responsibility.mean(axis=1)
    low_chain = int(np.argmin(responsibility_means))
    high_chain = int(np.argmax(responsibility_means))

    hard = responsibility > 0.5
    switches = np.count_nonzero(hard[:, 1:] != hard[:, :-1], axis=1)
    median_switches = int(np.median(switches))

    tidy = tidy_diagnostics(inputs)
    clean_rows = tidy.loc[tidy["functional"] == "clean_state"]
    responsibility_rows = tidy.loc[tidy["functional"] == "slab_responsibility"]
    summary = {
        "clean_coordinates": len(clean_rows),
        "active_responsibility_coordinates": len(responsibility_rows),
        "clean_rhat_failures": int(clean_rows["fails_rhat_gate"].sum()),
        "responsibility_rhat_failures": int(
            responsibility_rows["fails_rhat_gate"].sum()
        ),
        "clean_ess_failures": int(clean_rows["fails_ess_gate"].sum()),
        "responsibility_ess_failures": int(
            responsibility_rows["fails_ess_gate"].sum()
        ),
        "trace_coordinate": trace_label,
        "trace_coordinate_display": _format_coordinate(trace_label),
        "trace_coordinate_global_index": int(row["index"]),
        "low_responsibility_chain_one_based": low_chain + 1,
        "high_responsibility_chain_one_based": high_chain + 1,
        "low_responsibility_chain_mean": float(responsibility_means[low_chain]),
        "high_responsibility_chain_mean": float(responsibility_means[high_chain]),
        "median_hard_responsibility_switches": median_switches,
    }
    if len(responsibility_rows) != int(inputs.main["z_active_dims"]):
        raise ValueError(
            "active responsibility count reconstructed from the diagnostics "
            f"({len(responsibility_rows)}) disagrees with the run ({inputs.main['z_active_dims']})"
        )

    with mpl.rc_context(STYLE):
        figure, axes = plt.subplots(1, 2, figsize=(6.0, 2.6))
        figure.subplots_adjust(
            left=0.105,
            right=0.985,
            bottom=0.26,
            top=0.90,
            wspace=0.34,
        )
        ax_clean, ax_resp = axes

        _draw_traces(
            ax_clean,
            clean,
            low_chain=low_chain,
            high_chain=high_chain,
        )
        ax_clean.set_title("(a) Clean-state trace", loc="left", fontweight="bold", pad=4)
        ax_clean.set_xlabel("Retained draw")
        ax_clean.set_ylabel("Standardised clean state")
        ax_clean.text(
            0.02,
            0.98,
            _format_coordinate(trace_label),
            transform=ax_clean.transAxes,
            ha="left",
            va="top",
            fontsize=6.0,
            color=DARK,
        )
        ax_clean.text(
            0.98,
            0.05,
            rf"split-$\widehat R="
            rf"{float(row['rhat_clean']):.3f}$; ESS $={float(row['ess_clean']):.0f}$",
            transform=ax_clean.transAxes,
            ha="right",
            va="bottom",
            fontsize=6.0,
            color=DARK,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 0.7},
        )

        _draw_traces(
            ax_resp,
            responsibility,
            low_chain=low_chain,
            high_chain=high_chain,
        )
        ax_resp.axhline(0.5, color=DARK, linestyle=(0, (1.4, 1.8)), linewidth=0.65, zorder=0)
        ax_resp.set_ylim(-0.025, 1.025)
        ax_resp.set_yticks([0.0, 0.5, 1.0])
        ax_resp.set_title(
            "(b) Slab-responsibility trace", loc="left", fontweight="bold", pad=4
        )
        ax_resp.set_xlabel("Retained draw")
        ax_resp.set_ylabel(r"$P(z_i=1\mid s_i,y_i)$")
        ax_resp.text(
            0.98,
            0.96,
            rf"split-$\widehat R="
            rf"{float(row['rhat_slab_probability']):.3f}$; "
            rf"ESS $={float(row['ess_slab_probability']):.0f}$",
            transform=ax_resp.transAxes,
            ha="right",
            va="top",
            fontsize=6.0,
            color=DARK,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 0.7},
        )
        ax_resp.text(
            0.98,
            0.05,
            f"median hard switches: {median_switches} per chain",
            transform=ax_resp.transAxes,
            ha="right",
            va="bottom",
            fontsize=5.8,
            color=DARK,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 0.7},
        )
        trace_legend = [
            Line2D(
                [0], [0], color=MID_GREY, alpha=0.55, lw=0.8, label="other 30 chains"
            ),
            Line2D(
                [0],
                [0],
                color=BLUE,
                lw=1.1,
                label=(
                    f"lowest: chain {low_chain + 1} "
                    f"({responsibility_means[low_chain]:.3f})"
                ),
            ),
            Line2D(
                [0],
                [0],
                color=VERMILLION,
                lw=1.1,
                label=(
                    f"highest: chain {high_chain + 1} "
                    f"({responsibility_means[high_chain]:.3f})"
                ),
            ),
        ]
        figure.legend(
            handles=trace_legend,
            loc="lower center",
            bbox_to_anchor=(0.515, 0.015),
            ncol=3,
            frameon=False,
            handlelength=1.6,
            handletextpad=0.4,
            columnspacing=1.0,
        )

    return figure, summary

def caption_text(inputs: Inputs, summary: dict[str, Any]) -> str:
    return (
        "Failure of the final v7 RNPE denoising MCMC proposal test "
        f"({inputs.main['chains']} chains; {inputs.main['draws']} retained draws per chain). "
        "Panels (a)--(b) show the standardised clean-state trajectory and the "
        "corresponding Rao--Blackwellised slab responsibility for the coordinate "
        "with the largest split-$\\widehat R$ among all 546 coordinates "
        f"({summary['trace_coordinate_display']}). Grey lines are the remaining chains; "
        "blue and vermillion identify the chains with the smallest and largest mean "
        "slab responsibility over the displayed draws; the same chains are highlighted "
        "in both panels. The annotated split-$\\widehat R$ and effective sample size "
        "(ESS) are calculated jointly from all 32 chains, not separately for either "
        "highlighted chain. Persistent between-chain separation is visible in both "
        "functionals, violating the prespecified release gates "
        f"($\\widehat R < {RHAT_GATE:.2f}$ and ESS $> {ESS_GATE:.0f}$). "
        "The sampler therefore did not establish a common stationary distribution, and "
        "no RNPE posterior or posterior-predictive artefact was released."
    )

def write_outputs(
    inputs: Inputs,
    figure: mpl.figure.Figure,
    summary: dict[str, Any],
    *,
    output_dir: Path,
    data_dir: Path,
    stem: str,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    pdf = output_dir / f"{stem}.pdf"
    png = output_dir / f"{stem}.png"
    with mpl.rc_context(STYLE):
        figure.savefig(pdf, bbox_inches="tight")
        figure.savefig(png, dpi=400, bbox_inches="tight")
    plt.close(figure)

    table_path = data_dir / "coordinate_diagnostics.csv"
    tidy_diagnostics(inputs).to_csv(table_path, index=False)
    caption_path = data_dir / "caption.txt"
    caption_path.write_text(caption_text(inputs, summary) + "\n")

    manifest_path = data_dir / "manifest.json"
    manifest = {
        "schema": "rnpe-mcmc-convergence-figure-v2",
        "status": "invalid_for_scientific_inference_nonconverged",
        "source_run": RUN_STEM,
        "source_trace": portable_path(inputs.trace_path),
        "source_trace_sha256": sha256(inputs.trace_path),
        "source_diagnostics": portable_path(inputs.diagnostic_path),
        "source_diagnostics_sha256": sha256(inputs.diagnostic_path),
        "figure_pdf": portable_path(pdf),
        "figure_png": portable_path(png),
        "coordinate_table": portable_path(table_path),
        "caption": portable_path(caption_path),
        "release_gates": {
            "split_rhat_strictly_below": RHAT_GATE,
            "ess_strictly_above": ESS_GATE,
            "divergences_equal": 0,
        },
        "run_diagnostics": {
            "chains": int(inputs.main["chains"]),
            "retained_draws_per_chain": int(inputs.main["draws"]),
            "clean_rhat_max": float(inputs.main["rhat_s_max"]),
            "clean_ess_min": float(inputs.main["ess_s_min"]),
            "responsibility_rhat_max": float(inputs.main["rhat_z_max"]),
            "responsibility_ess_min": float(inputs.main["ess_z_min"]),
            "log_target_rhat": float(inputs.main["rhat_log_prob"]),
            "log_target_ess": float(inputs.main["ess_log_prob"]),
            "mean_hmc_acceptance": float(inputs.main["hmc_accept_mean"]),
            "divergences": int(inputs.main["divergences"]),
            "converged": bool(inputs.main["converged"]),
        },
        "figure_summary": summary,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return {
        "pdf": pdf,
        "png": png,
        "table": table_path,
        "caption": caption_path,
        "manifest": manifest_path,
    }

STYLE.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 7.0, "axes.labelsize": 7.0, "axes.titlesize": 7.5, "legend.fontsize": 6.0, "xtick.labelsize": 6.0, "ytick.labelsize": 6.0, "axes.spines.top": False, "axes.spines.right": False, "savefig.pad_inches": 0.03})

def main(output_dir=None):
    """Reproduce Figure 5.1, the deliberately non-converged RNPE diagnostic."""
    inputs = load_inputs(RESULTS / "robustness/rnpe_latent_traces.pt", RESULTS / "robustness/rnpe_diagnostics.json")
    label = choose_trace_label(inputs, None)
    figure, summary = build_figure(inputs, label)
    paths = write_outputs(inputs, figure, summary, output_dir=Path(output_dir or FIGURES), data_dir=TABLES / "rnpe", stem="rnpe_mcmc_convergence")
    return list(paths.values())
