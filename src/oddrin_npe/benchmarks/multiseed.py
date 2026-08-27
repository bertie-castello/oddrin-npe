"""Aggregate core-model benchmark seeds and score equal-weight ensembles."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .core_models import EVALUATION_SEED, _flatten_scores, _metric_columns
from ..core.config import COMPARISON_DIR, OUTPUT_DIR
from ..core.data import load_events_cached, load_multi_impacts_cached
from ..core.evaluation import (
    score_mortality_predictions,
    score_multivariate_predictions,
)


SCORE_SUFFIXES = ("_crps", "_coverage90", "_residual_mean")


def _completed_rows(seed_roots: list[Path]) -> tuple[pd.DataFrame, dict[str, Path]]:
    rows: list[dict] = []
    run_directories: dict[str, Path] = {}
    for root in seed_roots:
        for path in sorted((root / "runs").glob("*/metrics.json")):
            row = json.loads(path.read_text())
            run_id = row["run_id"]
            if row.get("model_id") == "abc_smc" and any(
                existing.get("model_id") == "abc_smc" for existing in rows
            ):
                continue
            rows.append(row)
            run_directories[run_id] = path.parent
    if not rows:
        raise RuntimeError("no completed benchmark metrics were found")
    frame = pd.DataFrame(rows)
    for metric in _metric_columns():
        if metric not in frame:
            frame[metric] = np.nan
    frame["result_type"] = np.where(
        frame["model_id"].eq("abc_smc"), "reference", "single_seed"
    )
    frame["n_seeds"] = 1
    frame["seed_list"] = frame.get("trial_seed", pd.Series(index=frame.index)).map(
        lambda value: "" if pd.isna(value) else str(int(value))
    )
    frame["total_training_simulations"] = frame["bank_size"]
    frame["total_bank_fraction_of_abc"] = frame["bank_fraction_of_abc"]
    return frame, run_directories


def _score_columns(frame: pd.DataFrame) -> list[str]:
    return [
        column for column in frame.columns
        if column.endswith(SCORE_SUFFIXES)
        and not column.endswith("_delta_vs_abc")
        and not column.endswith("_seed_sd")
    ]


def _aggregate_rows(frame: pd.DataFrame) -> pd.DataFrame:
    npe = frame.loc[frame["result_type"].eq("single_seed")]
    score_columns = _score_columns(frame)
    rows: list[dict] = []
    for keys, group in npe.groupby(
        ["model_id", "encoder", "bank_size"], dropna=False, sort=False
    ):
        if group["trial_seed"].nunique() < 2:
            continue
        row = group.iloc[0].to_dict()
        seeds = sorted(int(seed) for seed in group["trial_seed"].dropna().unique())
        row.update({
            "schema": "core-model-benchmark-multiseed-v1",
            "run_id": f"{keys[0]}__{keys[1]}__n{int(keys[2])}__seed_mean",
            "result_type": "seed_mean",
            "trial_seed": np.nan,
            "training_seed": np.nan,
            "posterior_seed": np.nan,
            "seed_list": ",".join(map(str, seeds)),
            "n_seeds": len(seeds),
            "predictive_draws": int(group["predictive_draws"].iloc[0]),
            "training_minutes": float(group["training_minutes"].mean()),
            "training_minutes_total": float(group["training_minutes"].sum()),
            "total_training_simulations": int(keys[2]) * len(seeds),
            "total_bank_fraction_of_abc": float(
                group["bank_fraction_of_abc"].iloc[0] * len(seeds)
            ),
            "run_directory": "",
        })
        for column in score_columns:
            values = pd.to_numeric(group[column], errors="coerce")
            row[column] = float(values.mean()) if values.notna().any() else np.nan
            row[f"{column}_seed_sd"] = (
                float(values.std(ddof=1)) if values.notna().sum() > 1 else np.nan
            )
        for column in [name for name in frame.columns if name.endswith("_n")]:
            row[column] = group[column].dropna().iloc[0] if group[column].notna().any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _ensemble_rows(
    frame: pd.DataFrame,
    run_directories: dict[str, Path],
    destination: Path,
) -> pd.DataFrame:
    individuals = frame.loc[frame["result_type"].eq("single_seed")]
    events = load_events_cached()
    multi = None
    rows: list[dict] = []
    for keys, group in individuals.groupby(
        ["model_id", "encoder", "bank_size"], dropna=False, sort=False
    ):
        if group["trial_seed"].nunique() < 2:
            continue
        group = group.sort_values("trial_seed")
        totals, polygons, seeds = [], [], []
        for item in group.itertuples(index=False):
            run_dir = run_directories[item.run_id]
            payload = torch.load(
                run_dir / "predictive.pt", map_location="cpu", weights_only=False
            )
            totals.append(payload["total_log"])
            polygons.append(payload["polygon_log"])
            seeds.append(int(item.trial_seed))
        total = torch.cat(totals, dim=0)
        polygon = torch.cat(polygons, dim=0)
        multivariate = group["scope"].iloc[0] == "multivariate"
        if multivariate:
            if multi is None:
                multi = load_multi_impacts_cached(events)
            score = score_multivariate_predictions(
                events, multi, total.numpy(), polygon.numpy(), seed=EVALUATION_SEED
            )
        else:
            score = score_mortality_predictions(
                events, total.numpy(), polygon.numpy(), seed=EVALUATION_SEED
            )
        row = group.iloc[0].to_dict()
        run_id = f"{keys[0]}__{keys[1]}__n{int(keys[2])}__seed_ensemble"
        ensemble_dir = destination / "ensembles" / run_id
        ensemble_dir.mkdir(parents=True, exist_ok=True)
        metadata = {
            "schema": "core-model-benchmark-multiseed-v1",
            "result_type": "equal_weight_seed_ensemble",
            "source_run_ids": group["run_id"].tolist(),
            "seed_list": seeds,
            "draws_per_seed": [int(tensor.shape[0]) for tensor in totals],
        }
        torch.save(
            {"total_log": total, "polygon_log": polygon, "metadata": metadata},
            ensemble_dir / "predictive.pt",
        )
        row.update({
            "schema": metadata["schema"],
            "run_id": run_id,
            "result_type": "seed_ensemble",
            "trial_seed": np.nan,
            "training_seed": np.nan,
            "posterior_seed": np.nan,
            "seed_list": ",".join(map(str, seeds)),
            "n_seeds": len(seeds),
            "predictive_draws": int(total.shape[0]),
            "training_minutes": float(group["training_minutes"].mean()),
            "training_minutes_total": float(group["training_minutes"].sum()),
            "total_training_simulations": int(keys[2]) * len(seeds),
            "total_bank_fraction_of_abc": float(
                group["bank_fraction_of_abc"].iloc[0] * len(seeds)
            ),
            "run_directory": str(ensemble_dir.resolve()),
            **_flatten_scores(score, multivariate),
        })
        metrics = {key: value for key, value in row.items() if not pd.isna(value)}
        (ensemble_dir / "metrics.json").write_text(
            json.dumps(metrics, indent=2, allow_nan=False) + "\n"
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _add_reference_deltas(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    abc = frame.loc[frame["result_type"].eq("reference")]
    if len(abc) != 1:
        return frame
    reference = abc.iloc[0]
    for metric in _metric_columns():
        frame[f"{metric}_delta_vs_abc"] = frame[metric] - reference[metric]
    return frame


def _metric_definitions(frame: pd.DataFrame) -> pd.DataFrame:
    definitions = [
        (
            "result_type", "not a metric",
            "Reference, single seed, seed mean, or equal-weight seed ensemble.",
        ),
        (
            "trial_seed", "not a metric",
            "Training trial seed for single-seed rows; blank for aggregate rows.",
        ),
        ("seed_list", "not a metric", "Comma-separated training seeds represented by the row."),
        (
            "n_seeds", "more seeds give stronger initialization evidence",
            "Number of independent training seeds represented.",
        ),
        ("encoder", "not a metric", "Observation embedding/pooling architecture."),
        ("bank_size", "lower is cheaper", "Prior-predictive simulations used per independent fit."),
        (
            "total_training_simulations", "lower is cheaper",
            "Bank size multiplied by the number of independently trained seeds.",
        ),
        (
            "total_bank_fraction_of_abc", "lower is cheaper",
            "Total training simulations divided by the 2,500,000 ABC-SMC budget.",
        ),
    ]
    for metric in _metric_columns():
        definitions.extend((
            (
                metric, "lower is better",
                "Mean ensemble CRPS on log(count+10) for the named held-out "
                "impact and aggregation level.",
            ),
            (
                f"{metric}_seed_sd",
                "lower means less initialization sensitivity",
                "Sample standard deviation of the single-seed CRPS values; "
                "populated on seed-mean rows.",
            ),
            (
                f"{metric}_delta_vs_abc", "negative favors NPE",
                "CRPS minus the regenerated joint ABC-SMC reference.",
            ),
        ))
    for column in [name for name in frame.columns if name.endswith("_coverage90")]:
        definitions.append((
            column, "closer to 0.90 is better",
            "Empirical central 90% predictive-interval coverage.",
        ))
    for column in [name for name in frame.columns if name.endswith("_residual_mean")]:
        definitions.append((
            column, "closer to zero is better",
            "Observed minus predictive-median log(count+10); positive means "
            "underprediction.",
        ))
    return pd.DataFrame(
        definitions, columns=["column", "direction", "definition"]
    ).drop_duplicates("column")


def plot_multiseed_crps(frame: pd.DataFrame, destination: Path) -> None:
    """Plot seed means/SDs and equal-weight ensembles for all six CRPS metrics."""
    means = frame.loc[frame["result_type"].eq("seed_mean")].copy()
    ensembles = frame.loc[frame["result_type"].eq("seed_ensemble")].copy()
    abc = frame.loc[frame["result_type"].eq("reference")]
    means["key"] = list(zip(means["model_id"], means["encoder"], means["bank_size"]))
    ensembles["key"] = list(zip(
        ensembles["model_id"], ensembles["encoder"], ensembles["bank_size"]
    ))
    labels = [
        f"{row.model_id.replace('_', ' ')}\n{int(row.bank_size):,}"
        for row in means.itertuples(index=False)
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for axis, metric in zip(axes.ravel(), _metric_columns()):
        x = np.arange(len(means))
        values = means[metric].to_numpy(dtype=float)
        errors = means.get(
            f"{metric}_seed_sd", pd.Series(np.nan, index=means.index)
        ).to_numpy(dtype=float)
        valid = np.isfinite(values)
        axis.errorbar(
            x[valid], values[valid], yerr=errors[valid], fmt="o", capsize=4,
            label="seed mean ± SD",
        )
        ensemble_by_key = ensembles.set_index("key") if not ensembles.empty else pd.DataFrame()
        ensemble_values = np.array([
            ensemble_by_key.at[key, metric] if key in ensemble_by_key.index else np.nan
            for key in means["key"]
        ], dtype=float)
        ensemble_valid = np.isfinite(ensemble_values)
        axis.scatter(
            x[ensemble_valid], ensemble_values[ensemble_valid], marker="D",
            s=34, label="equal-weight ensemble",
        )
        if len(abc) == 1 and pd.notna(abc.iloc[0][metric]):
            axis.axhline(
                abc.iloc[0][metric], color="black", linestyle="--",
                linewidth=1.1, label="ABC-SMC",
            )
        axis.set_title(metric.replace("_crps", "").replace("_", " "))
        axis.set_xticks(x, labels, rotation=22, ha="right", fontsize=7)
        axis.set_ylabel("CRPS (lower is better)")
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=170)
    plt.close(fig)


def write_multiseed_summary(
    seed_roots: list[str | Path],
    *,
    output_root: str | Path | None = None,
    publish: bool = True,
) -> pd.DataFrame:
    """Write the individual, mean, and ensemble core-model comparison table."""
    roots = [Path(path) for path in seed_roots]
    destination = Path(output_root or OUTPUT_DIR / "benchmarks" / "core_models_multiseed")
    destination.mkdir(parents=True, exist_ok=True)
    individuals, run_directories = _completed_rows(roots)
    means = _aggregate_rows(individuals)
    ensembles = _ensemble_rows(individuals, run_directories, destination)
    frame = pd.concat([individuals, means, ensembles], ignore_index=True, sort=False)
    frame = _add_reference_deltas(frame)
    order = pd.Categorical(
        frame["result_type"],
        categories=["reference", "single_seed", "seed_mean", "seed_ensemble"],
        ordered=True,
    )
    frame = frame.assign(_order=order).sort_values(
        ["_order", "scope", "model_id", "encoder", "bank_size", "trial_seed"],
        kind="stable",
    ).drop(columns="_order").reset_index(drop=True)
    definitions = _metric_definitions(frame)
    frame.to_csv(destination / "core_model_benchmark_all_seeds.csv", index=False)
    (destination / "core_model_benchmark_all_seeds.json").write_text(
        json.dumps(json.loads(frame.to_json(orient="records")), indent=2) + "\n"
    )
    definitions.to_csv(destination / "metric_definitions.csv", index=False)
    plot_multiseed_crps(frame, destination / "crps_multiseed.png")
    if publish:
        COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
        plot_dir = COMPARISON_DIR / "plots"
        frame.to_csv(COMPARISON_DIR / "core_model_benchmark_all_seeds.csv", index=False)
        definitions.to_csv(
            COMPARISON_DIR / "core_model_benchmark_multiseed_metric_definitions.csv",
            index=False,
        )
        plot_multiseed_crps(frame, plot_dir / "core_model_benchmark_multiseed.png")
    return frame
