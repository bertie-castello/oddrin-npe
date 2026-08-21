#!/usr/bin/env python3
"""Create Phase-30 posterior marginal and heldout predictive-check figures.

The figures are descriptive diagnostics for the repeatedly used 57-event split.
They do not refit models, select candidates, or alter any saved forecast.  Every
predictive panel uses the raw paired integer count artifacts, and each candidate
is compared with the Student-t reference from the same training seed(s).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from npe_oddrin.data import load_events_cached

import scripts.phase30_eta_models as eta_models
import scripts.phase30_more_mortality as mortality_models
import scripts.phase30_joint_models as joint_models


MODEL_ORDER = [
    "nugget", "nonstation", "hazardshare", "nonlinear", "shakemap",
    "separate_nu", "polyreport", "joint_nugget",
    "joint_hazardshare", "joint_range",
]

MODEL_TITLES = {
    "nugget": "Mortality: structured GRF + iid nugget",
    "nonstation": "Mortality: MMI-linked local variance",
    "hazardshare": "Mortality: partial hazard-field sharing",
    "nonlinear": "Mortality: nonlinear MMI response",
    "shakemap": "Mortality: ShakeMap MMI uncertainty",
    "separate_nu": "Mortality: separate event/local tail indices",
    "polyreport": "Mortality: positive polygon reporting dispersion",
    "joint_nugget": "Joint impacts: structured GRF + iid nugget",
    "joint_hazardshare": "Joint impacts: partial hazard-field sharing",
    "joint_range": "Joint impacts: short/long spatial-range mixture",
}

EXTENSION_PARAMETERS = {
    "nugget": ["eta_nugget"],
    "nonstation": ["eta_mmi"],
    "hazardshare": ["phi_hazard_share"],
    "nonlinear": ["gamma_mmi"],
    "shakemap": ["c_hazsd"],
    "separate_nu": ["nu_event", "nu_local"],
    "polyreport": ["s_polyreport"],
    "joint_nugget": ["eta_nugget"],
    "joint_hazardshare": ["phi_hazard_share"],
    "joint_range": ["w_short_range"],
}

COLORS = {
    31: "#0072B2", 32: "#D55E00", 33: "#009E73",
    "candidate": "#0072B2", "reference": "#777777",
    "observed": "#111111", "tail": "#CC79A7",
}


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _specs() -> dict:
    return {
        **eta_models.VARIANTS,
        **mortality_models.MORE,
        **joint_models.JOINT,
    }


def _seeds(output_dir: Path, variant: str) -> list[int]:
    values = []
    for seed in (31, 32, 33):
        required = [
            output_dir / f"phase30_{variant}_s{seed}_posterior.pt",
            output_dir / f"phase30_{variant}_s{seed}_predictive_counts.pt",
            output_dir / f"phase30_{variant}_s{seed}_current_split_gate.json",
            output_dir / f"phase17_student_reference_s{seed}_predictive_counts.pt",
        ]
        if all(path.exists() for path in required):
            values.append(seed)
    if not values:
        raise FileNotFoundError(f"no complete Phase30 artifacts for {variant}")
    return values


def _observations(events):
    event_test = np.asarray([event.flag == "Test" for event in events])
    test_events = np.flatnonzero(event_test)
    observed_total = np.asarray(
        [int(round(float(event.total_mort))) for event in events], dtype=np.int64)

    observed_poly = []
    poly_empty = []
    poly_event = []
    for event_index, event in enumerate(events):
        observed_poly.extend(
            int(round(float(value))) for value in event.poly_obs.tolist())
        poly_empty.extend(bool(value) for value in event.poly_empty.tolist())
        poly_event.extend([event_index] * event.n_poly)
    observed_poly = np.asarray(observed_poly, dtype=np.int64)
    poly_empty = np.asarray(poly_empty, dtype=bool)
    poly_event = np.asarray(poly_event, dtype=np.int64)
    test_poly = event_test[poly_event]
    test_nonempty_poly = np.flatnonzero(test_poly & ~poly_empty)
    return {
        "event_indices": test_events,
        "poly_indices": test_nonempty_poly,
        "total": observed_total[test_events],
        "poly": observed_poly[test_nonempty_poly],
        "poly_event_global": poly_event[test_nonempty_poly],
        "event_ids": np.asarray([events[i].event_id for i in test_events]),
        "event_names": [events[i].name for i in test_events],
    }


def _load_counts(path: Path, obs: dict) -> tuple[np.ndarray, np.ndarray]:
    value = torch.load(path, map_location="cpu", weights_only=True)
    total = value["total_count"][:, obs["event_indices"]]
    polygon = value["poly_count"][:, obs["poly_indices"]]
    if total.dtype != torch.int64 or polygon.dtype != torch.int64:
        raise TypeError(f"{path} is not raw int64")
    if total.ndim != 2 or polygon.ndim != 2:
        raise ValueError(f"unexpected count shape in {path}")
    if torch.any(total < 0) or torch.any(polygon < 0):
        raise ValueError(f"negative count in {path}")
    return total.numpy(), polygon.numpy()


def _load_predictives(output_dir: Path, variant: str, seeds: list[int], obs: dict):
    candidate_total, candidate_poly = [], []
    reference_total, reference_poly = [], []
    artifacts = []
    for seed in seeds:
        candidate_path = output_dir / f"phase30_{variant}_s{seed}_predictive_counts.pt"
        reference_path = output_dir / f"phase17_student_reference_s{seed}_predictive_counts.pt"
        ct, cp = _load_counts(candidate_path, obs)
        rt, rp = _load_counts(reference_path, obs)
        if ct.shape != rt.shape or cp.shape != rp.shape:
            raise ValueError(f"candidate/reference row mismatch for {variant} s{seed}")
        candidate_total.append(ct)
        candidate_poly.append(cp)
        reference_total.append(rt)
        reference_poly.append(rp)
        artifacts.extend([
            {"path": str(candidate_path), "sha256": _sha(candidate_path)},
            {"path": str(reference_path), "sha256": _sha(reference_path)},
        ])
    return (
        np.concatenate(candidate_total), np.concatenate(candidate_poly),
        np.concatenate(reference_total), np.concatenate(reference_poly),
        artifacts,
    )


def _load_event_deltas(output_dir: Path, variant: str, seeds: list[int]):
    by_event: dict[int, list[dict]] = {}
    sources = []
    for seed in seeds:
        path = output_dir / f"phase30_{variant}_s{seed}_current_split_gate.json"
        report = json.loads(path.read_text())
        sources.append({"path": str(path), "sha256": _sha(path)})
        for row in report["event_score_rows"]:
            by_event.setdefault(int(row["global_event_index"]), []).append(row)
    result = []
    for event_index, rows in sorted(by_event.items()):
        result.append({
            "global_event_index": event_index,
            "event_id": int(rows[0]["event_id"]),
            **{f"delta_{metric}": float(np.mean(
                [row[f"delta_{metric}"] for row in rows]))
               for metric in ("C", "S", "T")},
        })
    return result, sources


def _density(ax, values: np.ndarray, bins: np.ndarray, *, color: str,
             label: str, fill: bool = False, linewidth: float = 1.4):
    density, edges = np.histogram(values, bins=bins, density=True)
    centres = (edges[:-1] + edges[1:]) / 2
    if fill:
        ax.fill_between(centres, density, step="mid", alpha=0.22,
                        color=color, label=label)
    else:
        ax.plot(centres, density, color=color, linewidth=linewidth, label=label)


def _posterior_plot(output_dir: Path, figure_dir: Path, variant: str,
                    seeds: list[int], spec: dict):
    loaded = []
    parameter_order = None
    sources = []
    for seed in seeds:
        path = output_dir / f"phase30_{variant}_s{seed}_posterior.pt"
        value = torch.load(path, map_location="cpu", weights_only=True)
        order = list(value["parameter_order"])
        if parameter_order is None:
            parameter_order = order
        elif parameter_order != order:
            raise ValueError(f"posterior parameter order changed for {variant}")
        loaded.append((seed, value["posterior"].numpy()))
        sources.append({"path": str(path), "sha256": _sha(path)})

    torch.manual_seed(30_000 + MODEL_ORDER.index(variant))
    prior = spec["prior"]().sample(30_000).detach().cpu().numpy()
    if prior.shape[1] != len(parameter_order):
        raise ValueError(f"prior/posterior dimension mismatch for {variant}")

    n_parameters = len(parameter_order)
    columns = 4
    rows = math.ceil(n_parameters / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(14.2, 2.65 * rows),
                             constrained_layout=True)
    axes = np.asarray(axes).reshape(-1)
    extensions = set(EXTENSION_PARAMETERS[variant])
    for index, name in enumerate(parameter_order):
        ax = axes[index]
        all_values = [prior[:, index]] + [value[:, index] for _, value in loaded]
        joined = np.concatenate(all_values)
        lo, hi = np.quantile(joined, [0.001, 0.999])
        if not np.isfinite(lo + hi) or hi <= lo:
            lo, hi = float(np.min(joined)), float(np.max(joined) + 1)
        pad = max((hi - lo) * 0.025, 1e-8)
        bins = np.linspace(lo - pad, hi + pad, 61)
        _density(ax, prior[:, index], bins, color="#999999", label="prior", fill=True)
        for seed, posterior in loaded:
            _density(ax, posterior[:, index], bins, color=COLORS[seed],
                     label=f"posterior s{seed}")
        ax.set_title(name, fontweight="bold" if name in extensions else "normal")
        ax.set_xlabel("parameter value")
        ax.set_ylabel("density")
        ax.grid(alpha=0.18)
        if name in extensions:
            ax.set_facecolor("#fff8dc")
            summaries = []
            for seed, posterior in loaded:
                q05, median, q95 = np.quantile(posterior[:, index], [.05, .5, .95])
                summaries.append(f"s{seed}: {median:.3g} [{q05:.3g}, {q95:.3g}]")
            ax.text(.02, .97, "\n".join(summaries), transform=ax.transAxes,
                    va="top", fontsize=7.5)
    for ax in axes[n_parameters:]:
        ax.remove()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper right", frameon=False)
    fig.suptitle(f"{MODEL_TITLES[variant]} — posterior marginals",
                 fontsize=15, fontweight="bold")
    path = figure_dir / f"phase30_{variant}_posterior.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path, sources


def _interval(ax, x, forecast, observed, title):
    log_forecast = np.log1p(forecast)
    q05, q50, q95 = np.quantile(log_forecast, [.05, .5, .95], axis=0)
    order = np.argsort(q50)
    positions = np.arange(len(order))
    ax.fill_between(positions, q05[order], q95[order], color=COLORS["candidate"],
                    alpha=.20, label="candidate 90% interval")
    ax.plot(positions, q50[order], color=COLORS["candidate"], linewidth=1.3,
            label="candidate median")
    ax.scatter(positions, np.log1p(observed[order]), color=COLORS["observed"],
               s=12, marker="x", linewidth=.8, label="observed")
    ax.set_title(title)
    ax.set_xlabel("heldout unit, sorted by candidate median")
    ax.set_ylabel("log(1 + count)")
    ax.grid(alpha=.18)


def _box_panel(ax, candidate_values, reference_values, observed_values,
               labels, title, ylabel):
    positions = []
    values = []
    colors = []
    tick_positions = []
    tick_labels = []
    for group, label in enumerate(labels):
        left, right = group * 3 + 1, group * 3 + 2
        positions.extend([left, right])
        values.extend([candidate_values[group], reference_values[group]])
        colors.extend([COLORS["candidate"], COLORS["reference"]])
        tick_positions.append((left + right) / 2)
        tick_labels.append(label)
        ax.axhline(observed_values[group], xmin=(left - .65) / (3 * len(labels)),
                   xmax=(right + .65) / (3 * len(labels)),
                   color=COLORS["observed"], linewidth=1.5)
    boxes = ax.boxplot(values, positions=positions, widths=.62, showfliers=False,
                       patch_artist=True, whis=(5, 95), manage_ticks=False)
    for patch, color in zip(boxes["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(.48)
    ax.set_xticks(tick_positions, tick_labels)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=.18)


def _predictive_plot(output_dir: Path, figure_dir: Path, variant: str,
                     seeds: list[int], obs: dict):
    ct, cp, rt, rp, count_sources = _load_predictives(
        output_dir, variant, seeds, obs)
    deltas, gate_sources = _load_event_deltas(output_dir, variant, seeds)

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.4), constrained_layout=True)
    ax = axes.reshape(-1)

    total_candidate_median = np.median(np.log1p(ct), axis=0)
    total_reference_median = np.median(np.log1p(rt), axis=0)
    observed_total_log = np.log1p(obs["total"])
    upper = max(observed_total_log.max(), total_candidate_median.max(),
                total_reference_median.max()) * 1.04 + .05
    ax[0].plot([0, upper], [0, upper], color="#BBBBBB", linewidth=1)
    ax[0].scatter(observed_total_log, total_reference_median, s=22,
                  color=COLORS["reference"], alpha=.62, label="Student reference")
    ax[0].scatter(observed_total_log, total_candidate_median, s=24,
                  color=COLORS["candidate"], alpha=.78, label="candidate")
    ax[0].set(xlabel="observed log(1 + total)",
              ylabel="predictive median log(1 + total)",
              title="Event-total calibration")
    ax[0].legend(frameon=False, fontsize=8)
    ax[0].grid(alpha=.18)

    poly_candidate_median = np.median(np.log1p(cp), axis=0)
    poly_reference_median = np.median(np.log1p(rp), axis=0)
    observed_poly_log = np.log1p(obs["poly"])
    upper = max(observed_poly_log.max(), poly_candidate_median.max(),
                poly_reference_median.max()) * 1.04 + .05
    ax[1].plot([0, upper], [0, upper], color="#BBBBBB", linewidth=1)
    ax[1].scatter(observed_poly_log, poly_reference_median, s=10,
                  color=COLORS["reference"], alpha=.38, label="Student reference")
    ax[1].scatter(observed_poly_log, poly_candidate_median, s=11,
                  color=COLORS["candidate"], alpha=.50, label="candidate")
    ax[1].set(xlabel="observed log(1 + polygon count)",
              ylabel="predictive median log(1 + polygon count)",
              title="Nonempty-polygon calibration")
    ax[1].grid(alpha=.18)

    _interval(ax[2], np.arange(ct.shape[1]), ct, obs["total"],
              "Candidate event-total predictive intervals")

    zero_candidate = [(ct == 0).mean(axis=1), (cp == 0).mean(axis=1)]
    zero_reference = [(rt == 0).mean(axis=1), (rp == 0).mean(axis=1)]
    zero_observed = [(obs["total"] == 0).mean(), (obs["poly"] == 0).mean()]
    _box_panel(ax[3], zero_candidate, zero_reference, zero_observed,
               ["events", "polygons"], "Predictive zero fractions",
               "fraction equal to zero")

    tail_candidate = [(ct >= 100).sum(axis=1), (cp >= 100).sum(axis=1)]
    tail_reference = [(rt >= 100).sum(axis=1), (rp >= 100).sum(axis=1)]
    tail_observed = [(obs["total"] >= 100).sum(), (obs["poly"] >= 100).sum()]
    _box_panel(ax[4], tail_candidate, tail_reference, tail_observed,
               ["events", "polygons"], "Predictive number of counts ≥100",
               "number of heldout units")

    order = np.argsort([row["delta_C"] for row in deltas])
    positions = np.arange(len(deltas))
    for metric, color, marker in (
            ("C", COLORS["candidate"], "o"),
            ("S", COLORS["tail"], "s"),
            ("T", COLORS["reference"], "^")):
        values = np.asarray([deltas[index][f"delta_{metric}"] for index in order])
        ax[5].scatter(positions, values, s=13, marker=marker, color=color,
                      alpha=.75, label=f"Δ{metric}")
        ax[5].axhline(values.mean(), color=color, linewidth=1.1, alpha=.75)
    ax[5].axhline(0, color="#222222", linewidth=.9)
    ax[5].set(title="Per-event score differences (candidate − Student)",
              xlabel="heldout events, sorted by ΔC", ylabel="score difference")
    ax[5].legend(frameon=False, fontsize=8, ncol=3)
    ax[5].grid(alpha=.18)

    mean_c = float(np.mean([row["delta_C"] for row in deltas]))
    mean_s = float(np.mean([row["delta_S"] for row in deltas]))
    mean_t = float(np.mean([row["delta_T"] for row in deltas]))
    fig.suptitle(
        f"{MODEL_TITLES[variant]} — heldout predictive checks\n"
        f"seeds {', '.join(map(str, seeds))}; mean candidate − Student: "
        f"C {mean_c:+.4f}, S {mean_s:+.4f}, T {mean_t:+.4f}",
        fontsize=15, fontweight="bold")
    fig.text(.01, .003,
             "Current 57-event split is exploratory and repeatedly reused. "
             "Polygon panels exclude structurally empty polygons. Lower ΔC/ΔS/ΔT is better. "
             "Horizontal black marks in boxplots are observed values.", fontsize=8.8)
    path = figure_dir / f"phase30_{variant}_predcheck.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path, count_sources + gate_sources


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--figure-dir", type=Path,
                        default=Path("outputs/phase30_figures"))
    parser.add_argument("--variant", choices=MODEL_ORDER, action="append")
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    figure_dir = args.figure_dir.resolve()
    figure_dir.mkdir(parents=True, exist_ok=True)
    variants = args.variant or MODEL_ORDER
    specs = _specs()
    events = load_events_cached()
    obs = _observations(events)
    manifest = {
        "schema": "phase30_plot_checks_v1",
        "scope": "descriptive figures on repeatedly reused current split",
        "n_test_events": int(len(obs["event_indices"])),
        "n_test_nonempty_polygons": int(len(obs["poly_indices"])),
        "models": {},
    }
    for variant in variants:
        seeds = _seeds(output_dir, variant)
        posterior_path, posterior_sources = _posterior_plot(
            output_dir, figure_dir, variant, seeds, specs[variant])
        predictive_path, predictive_sources = _predictive_plot(
            output_dir, figure_dir, variant, seeds, obs)
        manifest["models"][variant] = {
            "title": MODEL_TITLES[variant], "seeds": seeds,
            "extension_parameters": EXTENSION_PARAMETERS[variant],
            "posterior_figure": {
                "path": str(posterior_path), "sha256": _sha(posterior_path)},
            "predictive_check_figure": {
                "path": str(predictive_path), "sha256": _sha(predictive_path)},
            "posterior_sources": posterior_sources,
            "predictive_sources": predictive_sources,
        }
        print(f"{variant}: {posterior_path.name}, {predictive_path.name}", flush=True)

    manifest_path = figure_dir / "phase30_figure_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"manifest: {manifest_path}")


if __name__ == "__main__":
    main()
