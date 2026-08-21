#!/usr/bin/env python3
"""Create posterior and heldout predictive-check figures for Phase 31.

The figures are descriptive diagnostics for the repeatedly reused current
57-event split.  They use the hash-audited raw integer forecast ensembles and
compare each candidate with the Student-t reference trained at the same seed.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from npe_oddrin.data import load_events_cached  # noqa: E402
from npe_oddrin.smoothmmi31v2 import SmoothThresholdPrior  # noqa: E402
from scripts import phase30_plot_checks as base  # noqa: E402
from scripts.phase31_multivariate_candidates import VARIANTS as MULTI  # noqa: E402
from scripts.phase31_spatial_models import VARIANTS as SPATIAL  # noqa: E402


MODEL_ORDER = [
    "km_exp", "km_matern32", "km_matern32_nugget", "smooth_mmi_v2",
    "separate_corr", "impact_tau", "vulnerability_scale", "twofactor_lmc",
]
MODEL_TITLES = {
    "km_exp": "Mortality: exponential GRF in physical kilometres",
    "km_matern32": "Mortality: Matérn 3/2 GRF in physical kilometres",
    "km_matern32_nugget": "Mortality: Matérn 3/2 plus iid nugget",
    "smooth_mmi_v2": "Mortality: smooth whole-predictor MMI threshold",
    "separate_corr": "Joint impacts: separate event/local correlations",
    "impact_tau": "Joint impacts: impact-specific local-error scales",
    "vulnerability_scale": "Joint impacts: impact-specific vulnerability scales",
    "twofactor_lmc": "Joint impacts: two-factor long/short-range LMC",
}
EXTENSIONS = {
    "km_exp": [], "km_matern32": [],
    "km_matern32_nugget": ["eta_nugget"],
    "smooth_mmi_v2": ["mmi_transition_halfwidth"],
    "separate_corr": ["rho_event", "rho_local"],
    "impact_tau": ["tau_mort", "tau_disp", "tau_bd"],
    "vulnerability_scale": ["a_disp", "a_bd"],
    "twofactor_lmc": ["w_short_mort", "w_short_disp", "w_short_bd"],
}


def model_prior(variant: str):
    if variant == "smooth_mmi_v2":
        return SmoothThresholdPrior()
    if variant in SPATIAL:
        return SPATIAL[variant]["prior"]()
    return MULTI[variant]["prior"]()


def seeds(candidate_dir: Path, reference_dir: Path, variant: str) -> list[int]:
    result = []
    for seed in (31, 32, 33):
        required = [
            candidate_dir / f"phase31_{variant}_s{seed}_posterior.pt",
            candidate_dir / f"phase31_{variant}_s{seed}_predictive_counts.pt",
            candidate_dir / f"phase31_{variant}_s{seed}_current_split_gate.json",
            reference_dir / f"phase17_student_reference_s{seed}_predictive_counts.pt",
        ]
        if all(path.is_file() for path in required):
            result.append(seed)
    if result != [31, 32, 33]:
        raise RuntimeError(f"Phase31 {variant} is incomplete: seeds={result}")
    return result


def load_predictives(candidate_dir: Path, reference_dir: Path, variant: str,
                     seed_values: list[int], observation: dict):
    candidate_total, candidate_polygon = [], []
    reference_total, reference_polygon, sources = [], [], []
    for seed in seed_values:
        candidate_path = candidate_dir / f"phase31_{variant}_s{seed}_predictive_counts.pt"
        reference_path = reference_dir / f"phase17_student_reference_s{seed}_predictive_counts.pt"
        ct, cp = base._load_counts(candidate_path, observation)
        rt, rp = base._load_counts(reference_path, observation)
        if ct.shape != rt.shape or cp.shape != rp.shape:
            raise RuntimeError(f"forecast rows do not align for {variant} s{seed}")
        candidate_total.append(ct); candidate_polygon.append(cp)
        reference_total.append(rt); reference_polygon.append(rp)
        sources.extend([
            {"path": str(candidate_path), "sha256": base._sha(candidate_path)},
            {"path": str(reference_path), "sha256": base._sha(reference_path)},
        ])
    return (np.concatenate(candidate_total), np.concatenate(candidate_polygon),
            np.concatenate(reference_total), np.concatenate(reference_polygon),
            sources)


def load_event_deltas(candidate_dir: Path, variant: str,
                      seed_values: list[int]):
    by_event: dict[int, list[dict]] = {}
    sources = []
    for seed in seed_values:
        path = candidate_dir / f"phase31_{variant}_s{seed}_current_split_gate.json"
        report = json.loads(path.read_text())
        sources.append({"path": str(path), "sha256": base._sha(path)})
        for row in report["event_score_rows"]:
            by_event.setdefault(int(row["global_event_index"]), []).append(row)
    result = []
    for event_index, rows in sorted(by_event.items()):
        result.append({
            "global_event_index": event_index, "event_id": int(rows[0]["event_id"]),
            **{f"delta_{metric}": float(np.mean(
                [row[f"delta_{metric}"] for row in rows]))
               for metric in ("C", "S", "T")},
        })
    if len(result) != 57:
        raise RuntimeError(f"Phase31 {variant} event rows are incomplete")
    return result, sources


def posterior_plot(candidate_dir: Path, figure_dir: Path, variant: str,
                   seed_values: list[int]):
    loaded, sources, parameter_order = [], [], None
    for seed in seed_values:
        path = candidate_dir / f"phase31_{variant}_s{seed}_posterior.pt"
        value = torch.load(path, map_location="cpu", weights_only=True)
        order = list(value["parameter_order"])
        if parameter_order is None:
            parameter_order = order
        elif parameter_order != order:
            raise RuntimeError(f"parameter order changed for {variant}")
        loaded.append((seed, value["posterior"].numpy()))
        sources.append({"path": str(path), "sha256": base._sha(path)})

    torch.manual_seed(31_000 + MODEL_ORDER.index(variant))
    prior = model_prior(variant).sample(30_000).detach().cpu().numpy()
    if prior.shape[1] != len(parameter_order):
        raise RuntimeError(f"prior/posterior dimension changed for {variant}")
    columns, count = 4, len(parameter_order)
    rows = math.ceil(count / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(14.4, 2.72 * rows),
                             constrained_layout=True)
    axes = np.asarray(axes).reshape(-1)
    extension = set(EXTENSIONS[variant])
    for index, name in enumerate(parameter_order):
        ax = axes[index]
        values = [prior[:, index]] + [posterior[:, index] for _, posterior in loaded]
        joined = np.concatenate(values)
        lo, hi = np.quantile(joined, [.001, .999])
        if not np.isfinite(lo + hi) or hi <= lo:
            lo, hi = float(np.nanmin(joined)), float(np.nanmax(joined) + 1)
        pad = max((hi - lo) * .025, 1e-8)
        bins = np.linspace(lo - pad, hi + pad, 61)
        base._density(ax, prior[:, index], bins, color="#999999",
                      label="prior", fill=True)
        for seed, posterior in loaded:
            base._density(ax, posterior[:, index], bins,
                          color=base.COLORS[seed], label=f"posterior s{seed}")
        ax.set_title(name, fontweight="bold" if name in extension else "normal")
        ax.set_xlabel("parameter value"); ax.set_ylabel("density"); ax.grid(alpha=.18)
        if name in extension:
            ax.set_facecolor("#fff8dc")
            text = []
            for seed, posterior in loaded:
                q05, median, q95 = np.quantile(posterior[:, index], [.05, .5, .95])
                text.append(f"s{seed}: {median:.3g} [{q05:.3g}, {q95:.3g}]")
            ax.text(.02, .97, "\n".join(text), transform=ax.transAxes,
                    va="top", fontsize=7.5)
    for ax in axes[count:]:
        ax.remove()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper right", frameon=False)
    fig.suptitle(f"{MODEL_TITLES[variant]} — posterior marginals",
                 fontsize=15, fontweight="bold")
    path = figure_dir / f"phase31_{variant}_posterior.png"
    fig.savefig(path, dpi=180, bbox_inches="tight"); plt.close(fig)
    return path, sources


def predictive_plot(candidate_dir: Path, reference_dir: Path, figure_dir: Path,
                    variant: str, seed_values: list[int], observation: dict):
    ct, cp, rt, rp, count_sources = load_predictives(
        candidate_dir, reference_dir, variant, seed_values, observation)
    deltas, gate_sources = load_event_deltas(candidate_dir, variant, seed_values)
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.4), constrained_layout=True)
    ax = axes.reshape(-1)

    candidate_median = np.median(np.log1p(ct), axis=0)
    reference_median = np.median(np.log1p(rt), axis=0)
    observed = np.log1p(observation["total"])
    upper = max(observed.max(), candidate_median.max(), reference_median.max()) * 1.04 + .05
    ax[0].plot([0, upper], [0, upper], color="#BBBBBB", linewidth=1)
    ax[0].scatter(observed, reference_median, s=22, color=base.COLORS["reference"],
                  alpha=.62, label="Student reference")
    ax[0].scatter(observed, candidate_median, s=24, color=base.COLORS["candidate"],
                  alpha=.78, label="candidate")
    ax[0].set(xlabel="observed log(1 + total)",
              ylabel="predictive median log(1 + total)",
              title="Event-total calibration")
    ax[0].legend(frameon=False, fontsize=8); ax[0].grid(alpha=.18)

    candidate_median = np.median(np.log1p(cp), axis=0)
    reference_median = np.median(np.log1p(rp), axis=0)
    observed = np.log1p(observation["poly"])
    upper = max(observed.max(), candidate_median.max(), reference_median.max()) * 1.04 + .05
    ax[1].plot([0, upper], [0, upper], color="#BBBBBB", linewidth=1)
    ax[1].scatter(observed, reference_median, s=10, color=base.COLORS["reference"],
                  alpha=.38, label="Student reference")
    ax[1].scatter(observed, candidate_median, s=11, color=base.COLORS["candidate"],
                  alpha=.50, label="candidate")
    ax[1].set(xlabel="observed log(1 + polygon count)",
              ylabel="predictive median log(1 + polygon count)",
              title="Nonempty-polygon calibration")
    ax[1].grid(alpha=.18)

    base._interval(ax[2], np.arange(ct.shape[1]), ct, observation["total"],
                   "Candidate event-total predictive intervals")
    base._box_panel(
        ax[3], [(ct == 0).mean(1), (cp == 0).mean(1)],
        [(rt == 0).mean(1), (rp == 0).mean(1)],
        [(observation["total"] == 0).mean(), (observation["poly"] == 0).mean()],
        ["events", "polygons"], "Predictive zero fractions", "fraction equal to zero")
    base._box_panel(
        ax[4], [(ct >= 100).sum(1), (cp >= 100).sum(1)],
        [(rt >= 100).sum(1), (rp >= 100).sum(1)],
        [(observation["total"] >= 100).sum(), (observation["poly"] >= 100).sum()],
        ["events", "polygons"], "Predictive number of counts ≥100",
        "number of heldout units")

    order = np.argsort([row["delta_C"] for row in deltas])
    positions = np.arange(len(deltas))
    for metric, color, marker in (
            ("C", base.COLORS["candidate"], "o"),
            ("S", base.COLORS["tail"], "s"),
            ("T", base.COLORS["reference"], "^")):
        values = np.asarray([deltas[index][f"delta_{metric}"] for index in order])
        ax[5].scatter(positions, values, s=13, marker=marker, color=color,
                      alpha=.75, label=f"Δ{metric}")
        ax[5].axhline(values.mean(), color=color, linewidth=1.1, alpha=.75)
    ax[5].axhline(0, color="#222222", linewidth=.9)
    ax[5].set(title="Per-event score differences (candidate − Student)",
              xlabel="heldout events, sorted by ΔC", ylabel="score difference")
    ax[5].legend(frameon=False, fontsize=8, ncol=3); ax[5].grid(alpha=.18)

    means = {metric: np.mean([row[f"delta_{metric}"] for row in deltas])
             for metric in ("C", "S", "T")}
    fig.suptitle(
        f"{MODEL_TITLES[variant]} — heldout predictive checks\n"
        f"three-seed mean candidate − Student: C {means['C']:+.4f}, "
        f"S {means['S']:+.4f}, T {means['T']:+.4f}",
        fontsize=15, fontweight="bold")
    fig.text(.01, .003,
             "Exploratory repeatedly reused 57-event split; polygon panels exclude "
             "structurally empty polygons. Lower ΔC/ΔS/ΔT is better.", fontsize=8.8)
    path = figure_dir / f"phase31_{variant}_predcheck.png"
    fig.savefig(path, dpi=180, bbox_inches="tight"); plt.close(fig)
    return path, count_sources + gate_sources


def overview_plot(audit_path: Path, figure_dir: Path) -> Path:
    audit = json.loads(audit_path.read_text())
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 5.2), constrained_layout=True)
    labels = [MODEL_TITLES[value].replace("Mortality: ", "").replace(
        "Joint impacts: ", "") for value in MODEL_ORDER]
    positions = np.arange(len(MODEL_ORDER))
    for ax, metric in zip(axes, ("C", "S", "T")):
        centre, lower, upper = [], [], []
        for variant in MODEL_ORDER:
            item = audit["variants"][variant]["pooled_seed_averaged_event_bootstrap"][metric]
            centre.append(item["mean_difference"])
            lower.append(item["percentile_95_interval"][0])
            upper.append(item["percentile_95_interval"][1])
        centre, lower, upper = map(np.asarray, (centre, lower, upper))
        colors = [base.COLORS["candidate"] if value < 0 else base.COLORS["tail"]
                  for value in centre]
        ax.errorbar(centre, positions, xerr=[centre - lower, upper - centre],
                    fmt="none", ecolor="#777777", elinewidth=1.2, capsize=3)
        ax.scatter(centre, positions, c=colors, s=38, zorder=3)
        ax.axvline(0, color="#222222", linewidth=1)
        ax.set_yticks(positions, labels if metric == "C" else [])
        ax.set_xlabel(f"candidate − Student Δ{metric} (lower is better)")
        ax.set_title(f"Three-seed pooled Δ{metric}")
        ax.grid(axis="x", alpha=.18); ax.invert_yaxis()
    fig.suptitle("Phase 31 score comparison with event-bootstrap 95% intervals",
                 fontsize=15, fontweight="bold")
    path = figure_dir / "phase31_score_overview.png"
    fig.savefig(path, dpi=190, bbox_inches="tight"); plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-dir", type=Path,
                        default=Path("outputs/phase31_pod_backup"))
    parser.add_argument("--reference-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--figure-dir", type=Path,
                        default=Path("outputs/phase31_figures"))
    parser.add_argument("--audit", type=Path,
                        default=Path("outputs/phase31_results_audit.json"))
    args = parser.parse_args()
    candidate_dir, reference_dir = args.candidate_dir.resolve(), args.reference_dir.resolve()
    figure_dir = args.figure_dir.resolve(); figure_dir.mkdir(parents=True, exist_ok=True)
    observation = base._observations(load_events_cached())
    manifest = {
        "schema": "phase31_plot_checks_v1",
        "scope": "descriptive plots on repeatedly reused current split",
        "models": {}, "n_test_events": int(len(observation["event_indices"])),
        "n_test_nonempty_polygons": int(len(observation["poly_indices"])),
    }
    for variant in MODEL_ORDER:
        seed_values = seeds(candidate_dir, reference_dir, variant)
        posterior, posterior_sources = posterior_plot(
            candidate_dir, figure_dir, variant, seed_values)
        predictive, predictive_sources = predictive_plot(
            candidate_dir, reference_dir, figure_dir, variant, seed_values, observation)
        manifest["models"][variant] = {
            "title": MODEL_TITLES[variant], "seeds": seed_values,
            "extension_parameters": EXTENSIONS[variant],
            "posterior_figure": {"path": str(posterior), "sha256": base._sha(posterior)},
            "predictive_figure": {"path": str(predictive), "sha256": base._sha(predictive)},
            "posterior_sources": posterior_sources,
            "predictive_sources": predictive_sources,
        }
        print(variant, posterior.name, predictive.name, flush=True)
    overview = overview_plot(args.audit.resolve(), figure_dir)
    manifest["overview"] = {"path": str(overview), "sha256": base._sha(overview)}
    path = figure_dir / "phase31_figure_manifest.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    readme = ["# Phase 31 figures", "",
              "All panels are descriptive for the repeatedly reused current split.", "",
              "- `phase31_score_overview.png`: three-seed score comparison."]
    for variant in MODEL_ORDER:
        readme.append(
            f"- `{variant}`: `phase31_{variant}_posterior.png`, "
            f"`phase31_{variant}_predcheck.png`")
    (figure_dir / "README.md").write_text("\n".join(readme) + "\n")
    print("overview", overview.name); print("manifest", path)


if __name__ == "__main__":
    main()
