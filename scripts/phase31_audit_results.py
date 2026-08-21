#!/usr/bin/env python3
"""Audit and aggregate the completed Phase-31 current-split experiments.

This script is read-only with respect to model artifacts.  It validates the
24 candidate reports (eight variants x three training seeds), their raw joint
forecast tensors, posterior tensors, metadata, checkpoints, and matched
Student-t references.  It then averages paired event-level score differences
across seeds and performs one event-cluster bootstrap per variant.

The resulting intervals describe event-sampling uncertainty conditional on the
three fitted ensembles.  They are exploratory because this 57-event split was
used repeatedly during model development; they are not a pristine test claim.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


VARIANTS = [
    "km_exp", "km_matern32", "km_matern32_nugget", "smooth_mmi_v2",
    "separate_corr", "impact_tau", "vulnerability_scale", "twofactor_lmc",
]
SEEDS = [31, 32, 33]
METRICS = ["C", "S", "T", "Z", "zero_fraction_crps", "variogram"]
EXTENSION_PARAMETERS = {
    "km_exp": [],
    "km_matern32": [],
    "km_matern32_nugget": ["eta_nugget"],
    "smooth_mmi_v2": ["mmi_transition_halfwidth"],
    "separate_corr": ["rho_event", "rho_local"],
    "impact_tau": ["tau_mort", "tau_disp", "tau_bd"],
    "vulnerability_scale": ["a_disp", "a_bd"],
    "twofactor_lmc": ["w_short_mort", "w_short_disp", "w_short_bd"],
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def local_artifact(directory: Path, recorded: object, fallback: str) -> Path:
    value = str(recorded or "")
    candidates = [directory / Path(value).name, directory / fallback]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"artifact is missing: {fallback}; recorded={value}")


def validate_count_artifact(path: Path) -> dict:
    value = torch.load(path, map_location="cpu", weights_only=True)
    required = {"total_count", "poly_count", "replicate"}
    if not isinstance(value, dict) or not required.issubset(value):
        raise RuntimeError(f"invalid count schema: {path}")
    total, polygon, replicate = (
        value["total_count"], value["poly_count"], value["replicate"])
    if total.shape != (4096, 170) or polygon.shape != (4096, 1225) \
            or replicate.shape != (4096,) \
            or total.dtype != torch.int64 or polygon.dtype != torch.int64 \
            or replicate.dtype != torch.int64 \
            or not torch.equal(replicate[:2048], torch.zeros(2048, dtype=torch.int64)) \
            or not torch.equal(replicate[2048:], torch.ones(2048, dtype=torch.int64)) \
            or bool((total < 0).any()) or bool((polygon < 0).any()):
        raise RuntimeError(f"invalid raw count tensor: {path}")
    return {"total_shape": list(total.shape), "polygon_shape": list(polygon.shape)}


def validate_posterior(path: Path, expected_order: list[str]) -> torch.Tensor:
    value = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(value, dict) or "posterior" not in value \
            or list(value.get("parameter_order", [])) != expected_order:
        raise RuntimeError(f"invalid posterior schema: {path}")
    posterior = value["posterior"]
    if posterior.shape != (4096, len(expected_order)) \
            or not bool(torch.isfinite(posterior).all()):
        raise RuntimeError(f"invalid posterior values: {path}")
    return posterior


def report_metric_rows(report: dict) -> dict[int, dict]:
    result = {}
    for row in report["event_score_rows"]:
        event = int(row["global_event_index"])
        if event in result:
            raise RuntimeError("duplicated event row in gate report")
        for metric in ("C", "S", "T", "Z"):
            expected = float(row[f"candidate_{metric}"]) \
                - float(row[f"reference_{metric}"])
            if abs(expected - float(row[f"delta_{metric}"])) > 2e-12:
                raise RuntimeError(f"event delta arithmetic failed: {metric}")
        result[event] = row
    if len(result) != 57:
        raise RuntimeError("gate report does not contain 57 heldout events")
    return result


def audit_run(candidate_dir: Path, reference_dir: Path, checkpoint_dir: Path,
              variant: str, seed: int) -> tuple[dict, dict[int, dict], list[dict]]:
    name = f"phase31_{variant}_s{seed}"
    report_path = candidate_dir / f"{name}_current_split_gate.json"
    metadata_path = candidate_dir / f"{name}_meta.json"
    posterior_path = candidate_dir / f"{name}_posterior.pt"
    count_path = candidate_dir / f"{name}_predictive_counts.pt"
    checkpoint_path = checkpoint_dir / f"{name}.pt"
    for path in (report_path, metadata_path, posterior_path, count_path,
                 checkpoint_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    report = json.loads(report_path.read_text())
    metadata = json.loads(metadata_path.read_text())
    if report.get("schema") != "phase17-current-split-evaluation-v1" \
            or report.get("shortlist_decision", {}).get("passed") is not False \
            or report.get("raw_integer_joint_counts_used") is not True \
            or report.get("forecasts_validated_before_test_outcomes_loaded") is not True:
        raise RuntimeError(f"gate report contract failed: {report_path}")
    if metadata.get("candidate") != name \
            or int(metadata.get("replicate_seed", -1)) != seed \
            or metadata.get("simulation_only_gates", {}).get("passed") is not True \
            or metadata.get("raw_integer_joint_counts_used") is not True \
            or metadata.get("joint_predictive_rows_paired") is not True:
        raise RuntimeError(f"metadata contract failed: {metadata_path}")

    candidate = report["candidate"]
    if candidate.get("metadata_sha256") != sha256(metadata_path) \
            or candidate.get("counts_sha256") != sha256(count_path):
        raise RuntimeError(f"report/candidate hash mismatch: {name}")
    artifacts = metadata.get("artifacts", {})
    if artifacts.get("posterior", {}).get("sha256") != sha256(posterior_path) \
            or artifacts.get("predictive_counts", {}).get("sha256") != sha256(count_path) \
            or metadata.get("checkpoint", {}).get("sha256") != sha256(checkpoint_path):
        raise RuntimeError(f"metadata artifact hash mismatch: {name}")

    count_shapes = validate_count_artifact(count_path)
    parameter_order = list(metadata.get("parameter_order", []))
    posterior = validate_posterior(posterior_path, parameter_order)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("state"), dict):
        raise RuntimeError(f"invalid checkpoint schema: {checkpoint_path}")

    reference = report["reference"]
    reference_meta = local_artifact(
        reference_dir, reference.get("metadata_path"),
        f"phase17_student_reference_s{seed}_meta.json")
    reference_count = local_artifact(
        reference_dir, reference.get("counts_path"),
        f"phase17_student_reference_s{seed}_predictive_counts.pt")
    if sha256(reference_meta) != reference.get("metadata_sha256") \
            or sha256(reference_count) != reference.get("counts_sha256"):
        raise RuntimeError(f"reference hash mismatch for seed {seed}")
    validate_count_artifact(reference_count)

    event_rows = report_metric_rows(report)
    for metric in METRICS:
        values = []
        for row in event_rows.values():
            raw = row.get(f"delta_{metric}")
            if raw is not None and np.isfinite(float(raw)):
                values.append(float(raw))
        stored = report["paired_event_bootstrap"]["metrics"][metric]
        if abs(float(np.mean(values)) - float(stored["mean_difference"])) > 2e-12:
            raise RuntimeError(f"stored score mean changed: {name} {metric}")

    extension = []
    for parameter in EXTENSION_PARAMETERS[variant]:
        index = parameter_order.index(parameter)
        quantile = torch.quantile(
            posterior[:, index], torch.tensor([.025, .05, .5, .95, .975]))
        extension.append({
            "parameter": parameter, "mean": float(posterior[:, index].mean()),
            "sd": float(posterior[:, index].std()),
            "q025": float(quantile[0]), "q05": float(quantile[1]),
            "median": float(quantile[2]), "q95": float(quantile[3]),
            "q975": float(quantile[4]),
        })

    summary = {
        "variant": variant, "seed": seed, "name": name,
        "shortlist_passed": False,
        "monte_carlo_gate_passed": bool(report["monte_carlo_gate"]["passed"]),
        "same_law_ppc_passed": bool(report["candidate_same_law_joint_ppc"]["passed"]),
        "report_sha256": sha256(report_path),
        "metadata_sha256": sha256(metadata_path),
        "posterior_sha256": sha256(posterior_path),
        "counts_sha256": sha256(count_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "count_shapes": count_shapes, "parameter_dimension": len(parameter_order),
        "extension_posterior": extension,
    }
    for metric in METRICS:
        stored = report["paired_event_bootstrap"]["metrics"][metric]
        summary[f"delta_{metric}"] = float(stored["mean_difference"])
        summary[f"delta_{metric}_lower95"] = float(stored["percentile_95_interval"][0])
        summary[f"delta_{metric}_upper95"] = float(stored["percentile_95_interval"][1])
        summary[f"reference_{metric}"] = float(stored["reference_mean"])
    sources = [
        {"path": str(path), "sha256": sha256(path)}
        for path in (report_path, metadata_path, posterior_path, count_path,
                     checkpoint_path, reference_meta, reference_count)
    ]
    return summary, event_rows, sources


def pooled_bootstrap(seed_rows: list[dict[int, dict]], metric: str,
                     generator: np.random.Generator, n_bootstrap: int) -> dict:
    event_ids = sorted(seed_rows[0])
    if any(sorted(rows) != event_ids for rows in seed_rows[1:]):
        raise RuntimeError("seed reports do not share the same heldout events")
    matrix = np.asarray([
        [np.nan if rows[event].get(f"delta_{metric}") is None
         else float(rows[event][f"delta_{metric}"])
         for event in event_ids]
        for rows in seed_rows], dtype=float)
    eligible = np.all(np.isfinite(matrix), axis=0)
    matrix = matrix[:, eligible]
    event_ids = np.asarray(event_ids)[eligible]
    event_mean = matrix.mean(axis=0)
    indices = generator.integers(0, len(event_mean),
                                size=(n_bootstrap, len(event_mean)))
    replicates = event_mean[indices].mean(axis=1)
    return {
        "mean_difference": float(event_mean.mean()),
        "percentile_95_interval": [
            float(np.quantile(replicates, .025)),
            float(np.quantile(replicates, .975))],
        "upper_90": float(np.quantile(replicates, .90)),
        "upper_95": float(np.quantile(replicates, .95)),
        "n_events": int(len(event_mean)),
        "event_indices_sha256": hashlib.sha256(
            event_ids.astype(np.int64).tobytes()).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-dir", type=Path,
                        default=Path("outputs/phase31_pod_backup"))
    parser.add_argument("--reference-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--checkpoint-dir", type=Path,
                        default=Path("cache/phase31_pod_backup"))
    parser.add_argument("--output-prefix", type=Path,
                        default=Path("outputs/phase31_results_audit"))
    parser.add_argument("--bootstrap", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=31_910_001)
    args = parser.parse_args()

    candidate_dir = args.candidate_dir.resolve()
    reference_dir = args.reference_dir.resolve()
    checkpoint_dir = args.checkpoint_dir.resolve()
    prefix = args.output_prefix.resolve()
    prefix.parent.mkdir(parents=True, exist_ok=True)
    all_runs, variants, sources = [], {}, []
    for variant_index, variant in enumerate(VARIANTS):
        runs, event_rows = [], []
        for seed in SEEDS:
            summary, rows, run_sources = audit_run(
                candidate_dir, reference_dir, checkpoint_dir, variant, seed)
            runs.append(summary); event_rows.append(rows); sources.extend(run_sources)
        generator = np.random.default_rng(args.seed + variant_index * 1009)
        pooled = {
            metric: pooled_bootstrap(event_rows, metric, generator, args.bootstrap)
            for metric in METRICS
        }
        variants[variant] = {
            "runs": runs, "pooled_seed_averaged_event_bootstrap": pooled,
            "all_three_C_negative": all(run["delta_C"] < 0 for run in runs),
            "all_three_S_negative": all(run["delta_S"] < 0 for run in runs),
            "all_three_T_negative": all(run["delta_T"] < 0 for run in runs),
            "strict_shortlist_passes": sum(run["shortlist_passed"] for run in runs),
            "monte_carlo_gate_passes": sum(
                run["monte_carlo_gate_passed"] for run in runs),
        }
        all_runs.extend(runs)

    audit = {
        "schema": "phase31-final-results-audit-v1",
        "scope": "exploratory repeatedly reused current 113/57 split",
        "complete_runs": len(all_runs), "expected_runs": 24,
        "variants": variants, "seeds": SEEDS,
        "bootstrap": {"replicates": args.bootstrap, "base_seed": args.seed,
                      "unit": "whole heldout event after averaging three seeds"},
        "all_artifact_hashes_validated": True,
        "all_simulation_gates_passed": True,
        "all_shortlist_decisions": "NO_GO",
        "sources": sorted({(x["path"], x["sha256"]) for x in sources}),
        "caveat": (
            "Intervals condition on the three fitted forecast ensembles and "
            "capture heldout-event sampling only; this is not a pristine test."),
    }
    audit["sources"] = [
        {"path": path, "sha256": digest} for path, digest in audit["sources"]]
    atomic_json(prefix.with_suffix(".json"), audit)

    fields = ["variant", "seed", "shortlist_passed",
              "monte_carlo_gate_passed", "same_law_ppc_passed"]
    for metric in METRICS:
        fields.extend([f"delta_{metric}", f"delta_{metric}_lower95",
                       f"delta_{metric}_upper95", f"reference_{metric}"])
    with prefix.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(all_runs)

    lines = [
        "# Phase 31 audited results", "",
        "All 24 runs passed their simulation gates and failed the strict current-split shortlist. ",
        "Pooled values average each event over seeds 31–33 before a 20,000-replicate whole-event bootstrap.", "",
        "| variant | ΔC [95%] | ΔS [95%] | ΔT [95%] | C/S sign | MC passes |",
        "|---|---:|---:|---:|:---:|---:|",
    ]
    for variant in VARIANTS:
        value = variants[variant]
        def cell(metric: str) -> str:
            item = value["pooled_seed_averaged_event_bootstrap"][metric]
            return (f'{item["mean_difference"]:+.4f} '
                    f'[{item["percentile_95_interval"][0]:+.4f}, '
                    f'{item["percentile_95_interval"][1]:+.4f}]')
        sign = (f'{sum(x["delta_C"] < 0 for x in value["runs"])}/3; '
                f'{sum(x["delta_S"] < 0 for x in value["runs"])}/3')
        lines.append(
            f'| `{variant}` | {cell("C")} | {cell("S")} | {cell("T")} | '
            f'{sign} | {value["monte_carlo_gate_passes"]}/3 |')
    lines.extend(["", audit["caveat"], ""])
    prefix.with_suffix(".md").write_text("\n".join(lines))
    print(json.dumps({"runs": len(all_runs), "json": str(prefix.with_suffix('.json')),
                      "csv": str(prefix.with_suffix('.csv')),
                      "markdown": str(prefix.with_suffix('.md'))}, indent=2))


if __name__ == "__main__":
    main()
