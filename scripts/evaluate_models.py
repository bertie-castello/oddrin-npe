#!/usr/bin/env python3
"""Evaluate every registered model through one mortality scoring pipeline."""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from oddrin_npe.core.config import (  # noqa: E402
    ABCSMC_FILE,
    ARTIFACT_DIR,
    COMPARISON_DIR,
    DATA_DIR,
    LEGACY_OUTPUT_DIR,
    LOG_OFFSET,
    OUTPUT_DIR,
    resolve_sim_device,
)
from oddrin_npe.core.data import (  # noqa: E402
    load_events_cached,
    load_multi_impacts_cached,
    multi_observed_vectors,
)
from oddrin_npe.core.evaluation import (  # noqa: E402
    METRIC_DEFINITIONS,
    score_mortality_predictions,
)
from oddrin_npe.core.model_registry import load_registry, model_output_dir  # noqa: E402
from oddrin_npe.core.reference import load_abc_smc_mortality_posterior  # noqa: E402
from oddrin_npe.models import get_core_model  # noqa: E402


STANDARDIZED_PROTOCOL = "mortality-v2-nonempty-polygons"
ABC_CACHE_SCHEMA = "abc-smc-mortality-predictive-v1"
EVALUATION_SEED = 20260821


def _read_tensor_parquet(path: Path) -> np.ndarray:
    frame = pd.read_parquet(path)
    if "tensor" not in frame:
        raise ValueError(f"{path}: expected a 'tensor' column")
    return np.asarray(frame["tensor"].tolist(), dtype=float)


def _display_path(path: Path) -> str:
    for base, prefix in (
        (ROOT, Path()),
        (OUTPUT_DIR, Path("outputs")),
        (ARTIFACT_DIR, Path("artifacts")),
        (DATA_DIR, Path("data") / "processed" / "oddrin"),
    ):
        try:
            return str(prefix / path.relative_to(base))
        except ValueError:
            continue
    return str(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_abc_reference_predictions(
    model: dict,
    events,
    *,
    rebuild: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[str]] | None:
    """Build/cache ABC mortality forecasts with the public fixed simulator."""
    specification = model.get("prediction", {}).get("abc_smc_reference")
    if not specification:
        return None
    if not ABCSMC_FILE.is_file():
        raise FileNotFoundError(
            f"ABC-SMC reference evaluation requires {ABCSMC_FILE}; restore the "
            "reference bundle or set ODDRIN_ABCSMC_FILE."
        )

    posterior_draws = int(specification.get("posterior_draws", 1000))
    posterior_seed = int(specification.get("posterior_seed", 0))
    predictive_seed = int(specification.get("predictive_seed", 99))
    device = resolve_sim_device(specification.get("device"))
    source_sha256 = _sha256(ABCSMC_FILE)
    cache = (
        model_output_dir(model["id"])
        / "raw"
        / f"abc_smc_mortality_predictive_{device.type}.pt"
    )
    expected = {
        "schema": ABC_CACHE_SCHEMA,
        "source_sha256": source_sha256,
        "posterior_draws": posterior_draws,
        "posterior_seed": posterior_seed,
        "predictive_seed": predictive_seed,
        "device": str(device),
    }
    if cache.is_file() and not rebuild:
        payload = torch.load(cache, map_location="cpu", weights_only=True)
        metadata = payload.get("metadata", {})
        if all(metadata.get(key) == value for key, value in expected.items()):
            return (
                payload["total_log"].numpy(),
                payload["polygon_log"].numpy(),
                [_display_path(ABCSMC_FILE), _display_path(cache)],
            )

    posterior, posterior_metadata = load_abc_smc_mortality_posterior(
        path=ABCSMC_FILE, draws=posterior_draws, seed=posterior_seed
    )
    simulator = get_core_model("univariate_gaussian").build_simulator(
        events, device=device
    )
    predictive = simulator.simulate(
        posterior, subset="All", seed=predictive_seed, log_scale=True
    )
    metadata = {**expected, **posterior_metadata}
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "total_log": predictive["total"],
            "polygon_log": predictive["poly"],
            "metadata": metadata,
        },
        cache,
    )
    return (
        predictive["total"].numpy(),
        predictive["poly"].numpy(),
        [_display_path(ABCSMC_FILE), _display_path(cache)],
    )


def _prediction_candidates(model: dict, specification: str) -> list[Path]:
    """Resolve old flat paths and new model/raw paths without hardcoding."""
    specified = Path(specification)
    parts = specified.parts[1:] if specified.parts[:1] == ("outputs",) else specified.parts
    candidates = [
        ROOT / specified,
        OUTPUT_DIR.joinpath(*parts),
        LEGACY_OUTPUT_DIR.joinpath(*parts),
        model_output_dir(model["id"]) / "raw" / specified.name,
        OUTPUT_DIR / specified.name,
        LEGACY_OUTPUT_DIR / specified.name,
    ]
    run_candidates = sorted(
        model_output_dir(model["id"]).glob(f"runs/*/artifacts/{specified.name}"),
        reverse=True,
    )
    candidates = run_candidates + candidates
    unique = []
    for candidate in candidates:
        if candidate not in unique:
            unique.append(candidate)
    return unique


def _load_count_files(
    model: dict, pattern: str
) -> tuple[np.ndarray, np.ndarray, list[str]] | None:
    paths = []
    for candidate in _prediction_candidates(model, pattern):
        paths.extend(Path(path) for path in glob.glob(str(candidate)))
    paths = sorted(set(paths))
    if not paths:
        return None
    total, polygon = [], []
    for path in paths:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        total.append(payload["total_count"].numpy())
        polygon.append(payload["poly_count"].numpy())
    return (
        np.log(np.concatenate(total, axis=0) + LOG_OFFSET),
        np.log(np.concatenate(polygon, axis=0) + LOG_OFFSET),
        [_display_path(path) for path in paths],
    )


def load_predictions(
    model: dict, events=None, *, rebuild_reference: bool = False
) -> tuple[np.ndarray, np.ndarray, list[str]] | None:
    prediction = model.get("prediction")
    if not prediction:
        return None
    if prediction.get("abc_smc_reference"):
        events = events or load_events_cached()
        return _load_abc_reference_predictions(
            model, events, rebuild=rebuild_reference
        )
    if prediction.get("counts_glob"):
        loaded = _load_count_files(model, prediction["counts_glob"])
        if loaded is not None:
            return loaded
    total_path = next(
        (path for path in _prediction_candidates(model, prediction.get("total", ""))
         if path.is_file()), None)
    polygon_path = next(
        (path for path in _prediction_candidates(model, prediction.get("polygon", ""))
         if path.is_file()), None)
    if total_path is None or polygon_path is None:
        return None
    total = _read_tensor_parquet(total_path)
    polygon = _read_tensor_parquet(polygon_path)
    sources = [_display_path(total_path), _display_path(polygon_path)]
    if prediction.get("layout") == "multivariate":
        events = events or load_events_cached()
        impacts = load_multi_impacts_cached(events)
        observation = multi_observed_vectors(impacts)
        total = total.reshape(total.shape[0], len(events), 3)[:, :, 0]
        mortality = observation["impact_index"].numpy() == 0
        polygon = polygon[:, mortality]
    return total, polygon, sources


def _flatten_score(score: dict) -> dict:
    event = score["event"]
    polygon = score["polygon_nonempty"]
    return {
        "predictive_draws": score["predictive_draws"],
        "event_n": event["n"],
        "event_crps": event["crps"],
        "event_coverage50": event["coverage50"],
        "event_coverage90": event["coverage90"],
        "event_coverage95": event["coverage95"],
        "event_residual_mean": event["residual_mean"],
        "event_twcrps100": event["twcrps100"],
        "event_zero_brier": event["zero_brier"],
        "polygon_n": polygon["n"],
        "polygon_crps": polygon["crps"],
        "polygon_crps_equal_event": score["polygon_crps_equal_event"],
        "polygon_coverage50": polygon["coverage50"],
        "polygon_coverage90": polygon["coverage90"],
        "polygon_coverage95": polygon["coverage95"],
        "polygon_residual_mean": polygon["residual_mean"],
        "polygon_twcrps100": polygon["twcrps100"],
        "polygon_twcrps100_equal_event": score["polygon_twcrps100_equal_event"],
        "polygon_zero_brier": polygon["zero_brier"],
        "polygon_zero_brier_equal_event": score["polygon_zero_brier_equal_event"],
        "structurally_empty_polygons": score["structurally_empty_polygons"],
        "C": score["C"],
        "T": score["T"],
        "Z": score["Z"],
        "S": score["S"],
    }


def _legacy_metrics() -> dict[str, dict]:
    path = LEGACY_OUTPUT_DIR / "phase5_comparison.csv"
    if not path.is_file():
        return {}
    frame = pd.read_csv(path)
    return {str(row["model"]): row.to_dict() for _, row in frame.iterrows()}


def _phase3_tail_metrics() -> dict[str, dict]:
    path = LEGACY_OUTPUT_DIR / "phase3_metrics.csv"
    if not path.is_file():
        return {}
    frame = pd.read_csv(path)
    return {str(row["model"]): row.to_dict() for _, row in frame.iterrows()}


def _legacy_for_model(model: dict, legacy: dict[str, dict]) -> tuple[str, dict] | None:
    aliases = model.get("artifact_aliases", [])
    for alias in aliases:
        if alias in legacy:
            return alias, legacy[alias]
    return None


def _gate_reports(model: dict) -> list[tuple[Path, dict]]:
    aliases = [str(alias).lower() for alias in model.get("artifact_aliases", [])]
    registry_aliases = [
        str(alias).lower()
        for candidate in load_registry()["models"]
        for alias in candidate.get("artifact_aliases", [])
    ]
    reports = []
    paths = []
    for directory in (LEGACY_OUTPUT_DIR, OUTPUT_DIR):
        paths.extend(directory.glob("*_current_split_gate.json"))
        paths.extend(directory.glob("*_gate"))
    for path in sorted(set(paths)):
        if not path.is_file() or "pre_real" in path.name or "pre_outcome" in path.name:
            continue
        name = path.name.lower()
        own_lengths = [len(alias) for alias in aliases if alias in name]
        if not own_lengths:
            continue
        best_length = max(
            [len(alias) for alias in registry_aliases if alias in name], default=0)
        if max(own_lengths) < best_length:
            continue
        try:
            payload = json.loads(path.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        metrics = payload.get("paired_event_bootstrap", {}).get("metrics")
        if isinstance(metrics, dict) and all(metric in metrics for metric in ("C", "S", "T", "Z")):
            reports.append((path, payload))
    return reports


def _aggregate_gate_metrics(reports: list[tuple[Path, dict]]) -> dict:
    result = {"gate_runs": len(reports)}
    for metric in ("C", "S", "T", "Z", "zero_fraction_crps", "variogram"):
        values = []
        for _, report in reports:
            record = report["paired_event_bootstrap"]["metrics"].get(metric)
            if record:
                values.append(record)
        if not values:
            continue
        result[metric] = float(np.mean([value["candidate_mean"] for value in values]))
        result[f"delta_{metric}"] = float(
            np.mean([value["mean_difference"] for value in values]))
        result[f"delta_{metric}_lower95"] = float(
            np.mean([value["percentile_95_interval"][0] for value in values]))
        result[f"delta_{metric}_upper95"] = float(
            np.mean([value["percentile_95_interval"][1] for value in values]))
        result[f"reference_{metric}"] = float(
            np.mean([value["reference_mean"] for value in values]))
    return result


def _add_legacy_values(row: dict, values: dict, tail: dict | None) -> None:
    mapping = {
        "ev_crps": "event_crps", "ev_cov50": "event_coverage50",
        "ev_cov90": "event_coverage90", "ev_cov95": "event_coverage95",
        "ev_resid_mean": "event_residual_mean", "poly_crps": "polygon_crps",
        "poly_cov50": "polygon_coverage50", "poly_cov90": "polygon_coverage90",
        "poly_cov95": "polygon_coverage95", "poly_resid_mean": "polygon_residual_mean",
    }
    for source, target in mapping.items():
        if source in values and pd.notna(values[source]):
            row[target] = values[source]
    if tail:
        for source, target in (
            ("ev_twcrps100", "event_twcrps100"),
            ("poly_twcrps100", "polygon_twcrps100"),
        ):
            if pd.notna(tail.get(source)):
                row[target] = tail[source]


def _multivariate_by_impact() -> pd.DataFrame:
    paths = sorted({
        path
        for directory in (LEGACY_OUTPUT_DIR, OUTPUT_DIR)
        for path in directory.glob("phase4_*_metrics_byimpact.csv")
    })
    frames = []
    for path in paths:
        frame = pd.read_csv(path)
        frame.insert(0, "source_file", _display_path(path))
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True)
    return combined.drop_duplicates(subset=[
        "model", "impact", "level", "n", "crps", "cov50", "cov90", "cov95",
        "resid_mean", "n_big", "resid_big", "frac_above_big",
    ])


def _crosssplit_aggregates() -> pd.DataFrame:
    paths = [LEGACY_OUTPUT_DIR / "phase21_crosssplit_aggregate_v3.json"]
    paths.extend(sorted({
        path
        for directory in (LEGACY_OUTPUT_DIR, OUTPUT_DIR)
        for path in directory.glob("phase30x_*_aggregate.json")
    }))
    rows = []
    for path in paths:
        if not path.is_file():
            continue
        payload = json.loads(path.read_text())
        metric_block = payload.get("paired_event_bootstrap", {}).get("metrics", {})
        label = payload.get("variant") or (
            "covariate_contamination" if path.name.startswith("phase21")
            else path.stem.replace("phase30x_", "").replace("_aggregate", "")
        )
        row = {
            "model": label, "source_file": _display_path(path),
            "decision_passed": payload.get("decision", {}).get("passed"),
        }
        for metric in ("C", "S", "T", "Z", "zero_fraction_crps", "variogram"):
            record = metric_block.get(metric)
            if not record:
                continue
            row[f"candidate_{metric}"] = record.get("candidate_mean")
            row[f"reference_{metric}"] = record.get("reference_mean")
            row[f"delta_{metric}"] = record.get("mean_difference")
            interval = record.get("percentile_95_interval", [None, None])
            row[f"delta_{metric}_lower95"] = interval[0]
            row[f"delta_{metric}_upper95"] = interval[1]
            row[f"n_events_{metric}"] = record.get("n_events")
        rows.append(row)
    return pd.DataFrame(rows)


def _renyi_sweep() -> pd.DataFrame:
    """Return every scored Renyi run, not just the registry's family row."""
    frames = []
    for variant, filename in (
        ("Gaussian simulator", "phase5_renyi_sweep_base.csv"),
        ("Student-t simulator", "phase5_renyi_sweep_t.csv"),
    ):
        path = next(
            (directory / filename for directory in (LEGACY_OUTPUT_DIR, OUTPUT_DIR)
             if (directory / filename).is_file()),
            None,
        )
        if path is None:
            continue
        frame = pd.read_csv(path)
        frame.insert(0, "variant", variant)
        frame.insert(0, "source_file", _display_path(path))
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _method_sweeps() -> pd.DataFrame:
    """Collect scored generalised-Bayes hyperparameter sweeps in long form."""
    paths = sorted({
        path
        for directory in (LEGACY_OUTPUT_DIR, OUTPUT_DIR)
        for pattern in ("phase5_ace_*_betasweep.csv", "phase5_npe_mmdpb*_summary.csv")
        for path in directory.glob(pattern)
    })
    frames = []
    for path in paths:
        frame = pd.read_csv(path)
        frame.insert(0, "source_file", _display_path(path))
        frame.insert(1, "method", path.stem.replace("phase5_", ""))
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True, sort=False)


def _legacy_run_table() -> pd.DataFrame:
    """Preserve every row of the prior common comparison with provenance."""
    path = LEGACY_OUTPUT_DIR / "phase5_comparison.csv"
    if not path.is_file():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    frame.insert(0, "source_file", _display_path(path))
    return frame


def _attach_core_benchmark(frame: pd.DataFrame) -> pd.DataFrame:
    """Attach controlled core-run CRPS without hiding seed or encoder choices.

    ``all_models.csv`` remains one row per historical registry id.  The seed-0
    sweep and the multi-seed table remain the authoritative long-form views;
    this function gives the corresponding canonical rows explicit pointers and
    promotes the most robust like-for-like mortality CRPS into the headline
    columns used by the common comparison plot.
    """
    metric_columns = [
        f"{impact}_{level}_crps"
        for impact in ("mortality", "displacement", "building_damage")
        for level in ("event", "polygon")
    ]
    seed0_path = COMPARISON_DIR / "core_model_benchmark_seed0.csv"
    if not seed0_path.is_file():
        return frame
    seed0 = pd.read_csv(seed0_path)
    seed0_selectors = {
        "abc_smc": {"model_id": "abc_smc"},
        "gaussian_npe": {
            "model_id": "univariate_gaussian", "bank_size": 61_440,
            "encoder": "hierarchical_mortality",
        },
        "student_t_npe": {
            "model_id": "univariate_student_t", "bank_size": 61_440,
            "encoder": "hierarchical_mortality",
        },
        "multivariate_gaussian": {
            "model_id": "multivariate_gaussian", "bank_size": 61_440,
            "encoder": "pooled_across_impacts",
        },
        "multivariate_gaussian_245k": {
            "model_id": "multivariate_gaussian", "bank_size": 245_760,
            "encoder": "pooled_across_impacts",
        },
        "multivariate_student_t_245k": {
            "model_id": "multivariate_student_t", "bank_size": 245_760,
            "encoder": "pooled_across_impacts",
        },
    }
    for target, selector in seed0_selectors.items():
        matches = seed0
        for column, value in selector.items():
            matches = matches.loc[matches[column] == value]
        if len(matches) != 1:
            continue
        source = matches.iloc[0]
        destination = frame["model_id"] == target
        frame.loc[destination, "benchmark_run_id"] = source["run_id"]
        frame.loc[destination, "benchmark_encoder"] = source["encoder"]
        frame.loc[destination, "benchmark_bank_size"] = source["bank_size"]
        frame.loc[destination, "benchmark_seed"] = source["trial_seed"]
        for column in metric_columns:
            frame.loc[destination, column] = source.get(column)
        frame.loc[destination, "event_crps"] = source.get("mortality_event_crps")
        frame.loc[destination, "polygon_crps"] = source.get("mortality_polygon_crps")
        frame.loc[destination, "predictive_draws"] = source.get("predictive_draws")
        frame.loc[destination, "metric_source"] = "controlled seed-0 benchmark CRPS"
        frame.loc[destination, "source_artifacts"] = _display_path(seed0_path)

    # Three independent fits were requested only for the focused pooled
    # configurations.  Keep their mean and ensemble separate: the former
    # quantifies initialization sensitivity, while the latter is the actual
    # equal-weight predictive distribution used for the final headline CRPS.
    multiseed_path = COMPARISON_DIR / "core_model_benchmark_all_seeds.csv"
    if not multiseed_path.is_file():
        return frame
    multiseed = pd.read_csv(multiseed_path)
    multiseed_selectors = {
        "abc_smc": {"model_id": "abc_smc", "bank_size": 2_500_000},
        "gaussian_npe": {
            "model_id": "univariate_gaussian", "bank_size": 61_440,
            "encoder": "hierarchical_mortality",
        },
        "student_t_npe": {
            "model_id": "univariate_student_t", "bank_size": 61_440,
            "encoder": "hierarchical_mortality",
        },
        "multivariate_gaussian_245k": {
            "model_id": "multivariate_gaussian", "bank_size": 245_760,
            "encoder": "pooled_across_impacts",
        },
        # The retained registry id records the older 245k fit.  These explicit
        # follow-up columns identify the requested >500k pooled benchmark and
        # avoid pretending that the historical artifact itself used 524,288.
        "multivariate_student_t_245k": {
            "model_id": "multivariate_student_t", "bank_size": 524_288,
            "encoder": "pooled_across_impacts",
        },
    }
    for target, selector in multiseed_selectors.items():
        destination = frame["model_id"] == target
        if not destination.any():
            continue
        subset = multiseed
        for column, value in selector.items():
            subset = subset.loc[subset[column] == value]
        reference = subset.loc[subset["result_type"] == "reference"]
        means = subset.loc[subset["result_type"] == "seed_mean"]
        ensembles = subset.loc[subset["result_type"] == "seed_ensemble"]
        if target == "abc_smc" and len(reference) == 1:
            source = reference.iloc[0]
            frame.loc[destination, "event_crps"] = source["mortality_event_crps"]
            frame.loc[destination, "polygon_crps"] = source["mortality_polygon_crps"]
            frame.loc[destination, "benchmark_multiseed_result_type"] = "reference"
            frame.loc[destination, "benchmark_multiseed_bank_size"] = source["bank_size"]
            continue
        if len(means) != 1 or len(ensembles) != 1:
            continue
        mean = means.iloc[0]
        ensemble = ensembles.iloc[0]
        frame.loc[destination, "benchmark_multiseed_result_type"] = "three_seed_mean_and_ensemble"
        frame.loc[destination, "benchmark_multiseed_encoder"] = ensemble["encoder"]
        frame.loc[destination, "benchmark_multiseed_bank_size"] = ensemble["bank_size"]
        frame.loc[destination, "benchmark_multiseed_seeds"] = ensemble["seed_list"]
        frame.loc[destination, "benchmark_multiseed_predictive_draws"] = (
            ensemble["predictive_draws"]
        )
        for column in metric_columns:
            frame.loc[destination, f"benchmark_seed_mean_{column}"] = mean.get(column)
            frame.loc[destination, f"benchmark_seed_sd_{column}"] = mean.get(
                f"{column}_seed_sd"
            )
            frame.loc[destination, f"benchmark_ensemble_{column}"] = ensemble.get(column)

        # Promote only exact registry-budget matches.  The 524k Student-t
        # follow-up remains explicit benchmark metadata on the retained 245k
        # registry row and is never silently relabelled.
        registered_budget = pd.to_numeric(
            frame.loc[destination, "simulation_budget"], errors="coerce"
        ).iloc[0]
        if registered_budget == int(ensemble["bank_size"]):
            frame.loc[destination, "event_crps"] = ensemble["mortality_event_crps"]
            frame.loc[destination, "polygon_crps"] = ensemble["mortality_polygon_crps"]
            frame.loc[destination, "predictive_draws"] = ensemble["predictive_draws"]
            frame.loc[destination, "metric_source"] = (
                "controlled three-seed predictive ensemble"
            )
            frame.loc[destination, "source_artifacts"] = _display_path(multiseed_path)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="*", default=[], help="model ids; default: all")
    parser.add_argument("--split", choices=["Train", "Test"], default="Test")
    parser.add_argument(
        "--rebuild-reference",
        action="store_true",
        help="ignore the cached ABC-SMC predictive and regenerate it",
    )
    args = parser.parse_args()

    registry = load_registry()
    models = registry["models"]
    if args.models:
        selected = set(args.models)
        unknown = selected - set(registry["by_id"])
        if unknown:
            raise SystemExit(f"unknown models: {', '.join(sorted(unknown))}")
        models = [model for model in models if model["id"] in selected]

    events = load_events_cached()
    legacy = _legacy_metrics()
    phase3 = _phase3_tail_metrics()
    renyi = _renyi_sweep()
    rows = []
    raw_scores = {}
    for model in models:
        budget = model.get("simulation_budget")
        row = {
            "model_id": model["id"], "label": model["label"],
            "scope": model["scope"], "family": model["family"],
            "status": model["status"], "n_parameters": model.get("n_parameters"),
            "simulation_budget": budget,
            "budget_fraction_of_abc": (
                budget / registry["abc_smc_budget"] if budget is not None else None),
            "metric_source": "not available", "source_artifacts": "",
            "comparison_eligible": False,
            "evaluation_protocol": "not standardized",
            "evaluation_split": args.split,
            "evaluation_seed": EVALUATION_SEED,
            "evaluation_target": "mortality marginal",
            "conditioning_outcomes": (
                "mortality + displacement + building damage"
                if model["id"] == "abc_smc" or model["scope"] == "multivariate"
                else "mortality"
            ),
            "polygon_mask": "not recorded",
            "notes": model.get("notes", ""),
        }
        prediction = load_predictions(
            model, events, rebuild_reference=args.rebuild_reference
        )
        gates = _gate_reports(model)
        if prediction is not None:
            total, polygon, sources = prediction
            score = score_mortality_predictions(
                events, total, polygon, split=args.split,
                seed=EVALUATION_SEED)
            row.update(_flatten_score(score))
            row["metric_source"] = "standardized predictive re-evaluation"
            row["source_artifacts"] = "; ".join(sources)
            row["comparison_eligible"] = True
            row["evaluation_protocol"] = STANDARDIZED_PROTOCOL
            row["polygon_mask"] = "held-out structurally non-empty polygons"
            raw_scores[model["id"]] = score
        else:
            match = _legacy_for_model(model, legacy)
            if match:
                legacy_name, values = match
                _add_legacy_values(row, values, phase3.get(legacy_name))
                row["metric_source"] = "legacy common comparison"
                row["source_artifacts"] = "outputs/legacy/phase5_comparison.csv"
                row["polygon_mask"] = "legacy mask; structurally empty polygons included"
            elif model["id"] == "renyi_npe" and not renyi.empty:
                # The registry row represents a family. Use its best held-out
                # event CRPS only as a headline, while retaining every alpha in
                # renyi_sweep.csv so the selection is fully visible.
                best = renyi.loc[renyi["ev_crps"].astype(float).idxmin()].to_dict()
                _add_legacy_values(row, best, None)
                row["metric_source"] = "Renyi sweep best event CRPS"
                row["source_artifacts"] = str(best["source_file"])
                row["notes"] = (
                    f"Headline is {best['name']} (alpha={best['alpha']}); "
                    "all variants are in renyi_sweep.csv."
                )
        if gates:
            gate_values = _aggregate_gate_metrics(gates)
            for key, value in gate_values.items():
                if key in {"C", "S", "T", "Z"} and pd.notna(row.get(key)):
                    continue
                row[key] = value
            gate_sources = "; ".join(_display_path(path) for path, _ in gates)
            if row["metric_source"] == "not available":
                row["metric_source"] = "current-split gate aggregate"
            row["source_artifacts"] = "; ".join(
                value for value in (row["source_artifacts"], gate_sources) if value)
        rows.append(row)

    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
    frame = _attach_core_benchmark(pd.DataFrame(rows))
    frame.to_csv(COMPARISON_DIR / "all_models.csv", index=False)
    output_rows = json.loads(frame.to_json(orient="records"))
    for row in output_rows:
        metric_dir = model_output_dir(row["model_id"]) / "metrics"
        metric_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([row]).to_csv(
            metric_dir / "standardized_metrics.csv", index=False)
    (COMPARISON_DIR / "all_models.json").write_text(
        json.dumps(output_rows, indent=2, allow_nan=False) + "\n")
    pd.DataFrame(METRIC_DEFINITIONS).to_csv(
        COMPARISON_DIR / "metric_definitions.csv", index=False)

    multi = _multivariate_by_impact()
    multi.to_csv(COMPARISON_DIR / "multivariate_by_impact.csv", index=False)
    phase31 = LEGACY_OUTPUT_DIR / "phase31_results_audit.csv"
    if phase31.is_file():
        pd.read_csv(phase31).to_csv(
            COMPARISON_DIR / "phase31_seed_audit.csv", index=False)
    _crosssplit_aggregates().to_csv(
        COMPARISON_DIR / "crosssplit_aggregates.csv", index=False)
    _renyi_sweep().to_csv(COMPARISON_DIR / "renyi_sweep.csv", index=False)
    _method_sweeps().to_csv(COMPARISON_DIR / "method_sweeps.csv", index=False)
    _legacy_run_table().to_csv(
        COMPARISON_DIR / "legacy_model_runs.csv", index=False)

    source_manifest = {
        "schema_version": 1,
        "split": args.split,
        "model_registry": _display_path(Path(registry["path"])),
        "rows": len(rows),
        "standardized_models": sorted(raw_scores),
        "standardized_protocol": STANDARDIZED_PROTOCOL,
        "comparison_eligible_models": sorted(
            row["model_id"] for row in rows if row["comparison_eligible"]
        ),
        "legacy_source": "outputs/legacy/phase5_comparison.csv",
        "metric_definitions": "outputs/comparison/metric_definitions.csv",
        "per_model_metrics": "outputs/models/<model_id>/metrics/standardized_metrics.csv",
        "detailed_tables": [
            "core_model_benchmark_all_seeds.csv",
            "core_model_benchmark_multiseed_metric_definitions.csv",
            "core_model_benchmark_paired_bootstrap.csv",
            "core_model_benchmark_paired_bootstrap_definitions.csv",
            "core_model_benchmark_seed0.csv",
            "core_model_benchmark_metric_definitions.csv",
            "multivariate_by_impact.csv", "phase31_seed_audit.csv",
            "crosssplit_aggregates.csv", "renyi_sweep.csv",
            "method_sweeps.csv", "legacy_model_runs.csv",
            "model_registry_audit.csv",
            "script_inventory.csv",
        ],
    }
    (COMPARISON_DIR / "manifest.json").write_text(
        json.dumps(source_manifest, indent=2, sort_keys=True) + "\n")
    print(
        f"wrote {len(rows)} model rows ({len(raw_scores)} re-evaluated from "
        f"predictive artifacts) to {COMPARISON_DIR}"
    )


if __name__ == "__main__":
    main()
