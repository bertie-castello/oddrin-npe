"""Controlled seed-level benchmark for the four core ODDRIN models.

Every NPE run uses the same architecture outside the explicitly recorded
model, encoder, and simulation-bank size. ABC-SMC is regenerated through the
current 19-parameter Gaussian joint simulator so the held-out impact scores
have exactly the same observation layout and masks as multivariate NPE.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from ..core.config import (ABCSMC_FILE, CACHE_DIR, COMPARISON_DIR,
                           MULTI_IMPACT_T_UNIFORM_BOUNDS,
                           MULTI_T_UNIFORM_BOUNDS, MULTI_UNIFORM_BOUNDS,
                           UNIFORM_BOUNDS, resolve_sim_device)
from ..core.data import (IMPACT_TYPES, load_events_cached,
                         load_multi_impacts_cached, multi_event_totals,
                         multi_observed_vectors, observed_vectors)
from ..core.embedding import MultiEmbedding
from ..core.evaluation import (score_mortality_predictions,
                               score_multivariate_predictions)
from ..core.flows import ParamTransform
from ..core.reference import load_abc_smc_joint_posterior
from ..models import get_model
from ..simulation import bank as simbank
from ..simulation.robust import NU_MAX, NU_MIN
from ..strategies.npe import NPEModel, save_model, train_npe


ABC_SIMULATION_BUDGET = 2_500_000
EVALUATION_SEED = 20260821
PREDICTIVE_SEED = 99
ABC_POSTERIOR_SEED = 0
BENCHMARK_SCHEMA = "core-model-comparison-v1"


@dataclass(frozen=True)
class RunSpec:
    model_id: str
    bank_size: int
    encoder: str
    context_dim: int = 128

    @property
    def run_stub(self) -> str:
        stub = f"{self.model_id}__{self.encoder}__n{self.bank_size}"
        return stub if self.context_dim == 128 else f"{stub}__ctx{self.context_dim}"


DEFAULT_RUNS = (
    RunSpec("univariate_gaussian", 61_440, "hierarchical_mortality"),
    RunSpec("univariate_student_t", 61_440, "hierarchical_mortality"),
    RunSpec("multivariate_gaussian", 61_440, "pooled_across_impacts"),
    RunSpec("multivariate_gaussian", 61_440, "per_impact"),
    RunSpec("multivariate_gaussian", 245_760, "pooled_across_impacts"),
    RunSpec("multivariate_gaussian", 245_760, "per_impact"),
    RunSpec("multivariate_gaussian", 524_288, "pooled_across_impacts"),
    RunSpec("multivariate_student_t", 61_440, "pooled_across_impacts"),
    RunSpec("multivariate_student_t", 61_440, "per_impact"),
    RunSpec("multivariate_student_t", 245_760, "pooled_across_impacts"),
    RunSpec("multivariate_student_t", 245_760, "per_impact"),
    RunSpec("multivariate_student_t", 524_288, "pooled_across_impacts"),
)

# Focused, independently initialized follow-up after the seed-0 encoder/budget
# sweep.  Keeping this contract in code prevents broad CLI filters from
# accidentally retraining every smaller multivariate bank on later seeds.
CONFIRMATORY_RUNS = (
    RunSpec("univariate_gaussian", 61_440, "hierarchical_mortality"),
    RunSpec("univariate_student_t", 61_440, "hierarchical_mortality"),
    RunSpec("multivariate_gaussian", 245_760, "pooled_across_impacts"),
    RunSpec("multivariate_student_t", 524_288, "pooled_across_impacts"),
)

# One-factor ablation of the final pooled observation bottleneck.  Polygon and
# event feature widths, simulation bank, flow, optimizer, and evaluation
# protocol remain fixed, so only the context passed to the flow changes.
BOTTLENECK_RUNS = tuple(
    RunSpec(
        "multivariate_gaussian", 245_760, "pooled_across_impacts", context_dim,
    )
    for context_dim in (128, 64, 32)
)

IMPACT_TAIL_RUNS = (
    RunSpec(
        "multivariate_student_t_impact_tails", 245_760,
        "pooled_across_impacts",
    ),
)


BANK_NAMES = {
    "univariate_gaussian": "simbank",
    "univariate_student_t": "simbank_t",
    "multivariate_gaussian": "simbank_multi",
    "multivariate_student_t": "simbank_multi_t",
    "multivariate_student_t_impact_tails": "simbank_multi_t_impact_tails",
}
BANK_SEEDS = {
    "univariate_gaussian": 1_000,
    "univariate_student_t": 7_000,
    "multivariate_gaussian": 21_000,
    "multivariate_student_t": 23_000,
    "multivariate_student_t_impact_tails": 25_000,
}


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _runtime_versions() -> dict[str, str | None]:
    return {
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
    }


def _source_sha256() -> str:
    """Hash the active Python implementation, independent of Git availability."""
    package_root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(package_root.rglob("*.py")):
        digest.update(str(path.relative_to(package_root)).encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _bounds(model_id: str) -> dict:
    if model_id == "univariate_gaussian":
        return UNIFORM_BOUNDS
    if model_id == "univariate_student_t":
        return {**UNIFORM_BOUNDS, 12: (NU_MIN, NU_MAX)}
    if model_id == "multivariate_gaussian":
        return MULTI_UNIFORM_BOUNDS
    if model_id == "multivariate_student_t":
        return MULTI_T_UNIFORM_BOUNDS
    if model_id == "multivariate_student_t_impact_tails":
        return MULTI_IMPACT_T_UNIFORM_BOUNDS
    raise KeyError(model_id)


def bank_directory(model_id: str, bank_root: str | Path | None = None) -> Path:
    root = Path(bank_root) if bank_root is not None else CACHE_DIR
    return root / BANK_NAMES[model_id]


def _seed_manifest(trial_seed: int) -> dict[str, int]:
    return {
        "trial_seed": int(trial_seed),
        "initialization_seed": int(trial_seed),
        "training_seed": int(1_000_003 + trial_seed),
        "posterior_seed": int(2_000_003 + trial_seed),
        "predictive_seed": PREDICTIVE_SEED,
        "evaluation_seed": EVALUATION_SEED,
    }


def _flatten_scores(scores: dict, multivariate: bool) -> dict:
    row = {}
    if multivariate:
        impact_scores = scores["impacts"]
        for impact in IMPACT_TYPES:
            key = "building_damage" if impact == "buildDam" else impact
            for level in ("event", "polygon"):
                block = impact_scores[impact][level]
                row[f"{key}_{level}_n"] = block["n"]
                row[f"{key}_{level}_crps"] = block["crps"]
                row[f"{key}_{level}_coverage90"] = block["coverage90"]
                row[f"{key}_{level}_residual_mean"] = block["residual_mean"]
            row[f"{key}_polygon_crps_equal_event"] = impact_scores[impact][
                "polygon_crps_equal_event"
            ]
    else:
        row.update({
            "mortality_event_n": scores["event"]["n"],
            "mortality_event_crps": scores["event"]["crps"],
            "mortality_event_coverage90": scores["event"]["coverage90"],
            "mortality_event_residual_mean": scores["event"]["residual_mean"],
            "mortality_polygon_n": scores["polygon_nonempty"]["n"],
            "mortality_polygon_crps": scores["polygon_nonempty"]["crps"],
            "mortality_polygon_coverage90": scores["polygon_nonempty"]["coverage90"],
            "mortality_polygon_residual_mean": scores["polygon_nonempty"]["residual_mean"],
        })
    return row


def _conditioning_data(events, multi, bank: dict, model_id: str):
    multivariate = model_id.startswith("multivariate")
    train_event = torch.tensor([event.flag == "Train" for event in events])
    if multivariate:
        observation = multi_observed_vectors(multi)
        log_total, available = multi_event_totals(events, multi)
        return {
            "poly_bank": bank["poly"][:, observation["train"]],
            "event_bank": bank["total"][:, train_event, :],
            "poly_observed": observation["log_obs"][observation["train"]][None, :],
            "event_observed": log_total[train_event][None, :, :],
            "available": available,
        }

    log_total, log_polygon, _, _, train_event_obs, train_polygon = observed_vectors(events)
    return {
        "poly_bank": bank["poly"][:, train_polygon],
        "event_bank": bank["total"][:, train_event_obs],
        "poly_observed": log_polygon[train_polygon][None, :],
        "event_observed": log_total[train_event_obs][None, :],
        "available": None,
    }


def _build_model(events, multi, data: dict, spec: RunSpec, trial_seed: int) -> NPEModel:
    # Seed before constructing either the embedding or the flow.  Seeding only
    # immediately before NPEModel would leave the embedding initialization on
    # PyTorch's process-global startup stream and make a nominal trial seed
    # irreproducible across fresh processes.
    torch.manual_seed(trial_seed)
    definition = get_model(spec.model_id)
    dim = len(definition.parameter_names)
    if definition.scope == "multivariate":
        embedding = MultiEmbedding(
            events, multi, data["available"], subset="Train", pooling=spec.encoder,
            d_out=spec.context_dim,
        )
    else:
        if spec.encoder != "hierarchical_mortality":
            raise ValueError("univariate runs require encoder=hierarchical_mortality")
        embedding = None
    return NPEModel(
        events, subset="Train", dim=dim,
        transform=ParamTransform(dim, _bounds(spec.model_id)),
        embedding=embedding, d_ctx=spec.context_dim,
    )


def _simulator(definition, events, multi, sim_device):
    kwargs = {"device": resolve_sim_device(sim_device)}
    if definition.scope == "multivariate":
        return definition.build_simulator(events, multi=multi, **kwargs)
    return definition.build_simulator(events, **kwargs)


def run_npe(
    spec: RunSpec,
    *,
    trial_seed: int,
    output_root: str | Path,
    bank_root: str | Path | None = None,
    sim_device: str = "cpu",
    max_epochs: int = 600,
    patience: int = 30,
    batch_size: int = 512,
    posterior_draws: int = 2_000,
    predictive_draws: int = 1_000,
    force: bool = False,
) -> dict:
    """Fit and score one NPE run, writing a self-contained run directory."""
    run_id = f"{spec.run_stub}__seed{trial_seed}"
    run_dir = Path(output_root) / "runs" / run_id
    metrics_path = run_dir / "metrics.json"
    if metrics_path.is_file() and not force:
        return json.loads(metrics_path.read_text())
    run_dir.mkdir(parents=True, exist_ok=True)

    seeds = _seed_manifest(trial_seed)
    definition = get_model(spec.model_id)
    source_bank = bank_directory(spec.model_id, bank_root)
    available_sims = simbank.size_of(source_bank)
    if available_sims < spec.bank_size:
        raise RuntimeError(
            f"{source_bank} has {available_sims:,} simulations; "
            f"{run_id} requires {spec.bank_size:,}"
        )
    print(f"\n[{run_id}] loading {spec.bank_size:,} simulations from {source_bank}",
          flush=True)
    bank = simbank.load(spec.bank_size, bank_dir=source_bank)
    events = load_events_cached()
    multi = load_multi_impacts_cached(events) if definition.scope == "multivariate" else None
    data = _conditioning_data(events, multi, bank, spec.model_id)
    model = _build_model(events, multi, data, spec, trial_seed)

    started = time.time()
    history = train_npe(
        model, bank["theta"], data["poly_bank"], data["event_bank"],
        batch_size=batch_size, max_epochs=max_epochs, patience=patience,
        seed=seeds["training_seed"],
    )
    train_seconds = time.time() - started
    metadata = {
        "schema": BENCHMARK_SCHEMA,
        "run_id": run_id,
        "spec": asdict(spec),
        "seeds": seeds,
        "source_bank": str(source_bank.resolve()),
        "bank_seed0": BANK_SEEDS[spec.model_id],
        "bank_size_available": available_sims,
        "git_commit": _git_commit(),
        "source_sha256": _source_sha256(),
        "runtime": _runtime_versions(),
        "training_config": {
            "max_epochs": int(max_epochs),
            "patience": int(patience),
            "batch_size": int(batch_size),
        },
        "epochs_run": len(history["train"]),
        "best_validation_loss": float(history["best_val"]),
        "training_seconds": train_seconds,
    }
    save_model(model, path=run_dir / "checkpoint.pt", meta=metadata)
    (run_dir / "training_history.json").write_text(json.dumps(
        {"train": history["train"], "validation": history["val"]}, indent=2
    ) + "\n")

    torch.manual_seed(seeds["posterior_seed"])
    posterior = model.sample(
        posterior_draws, data["poly_observed"], data["event_observed"],
    ).cpu()
    simulator = _simulator(definition, events, multi, sim_device)
    predictive = simulator.simulate(
        posterior[:predictive_draws], subset="All",
        seed=seeds["predictive_seed"], log_scale=True,
    )
    torch.save({"theta": posterior, "metadata": metadata}, run_dir / "posterior.pt")
    torch.save({
        "total_log": predictive["total"], "polygon_log": predictive["poly"],
        "metadata": metadata,
    }, run_dir / "predictive.pt")

    if definition.scope == "multivariate":
        score = score_multivariate_predictions(
            events, multi, predictive["total"].numpy(), predictive["poly"].numpy(),
            seed=EVALUATION_SEED,
        )
    else:
        score = score_mortality_predictions(
            events, predictive["total"].numpy(), predictive["poly"].numpy(),
            seed=EVALUATION_SEED,
        )
    row = {
        "schema": BENCHMARK_SCHEMA,
        "run_id": run_id,
        "status": "complete",
        "model_id": spec.model_id,
        "label": definition.label,
        "inference": "NPE",
        "scope": definition.scope,
        "error_distribution": definition.error_distribution,
        "encoder": spec.encoder,
        "context_dim": spec.context_dim,
        "bank_size": spec.bank_size,
        "bank_fraction_of_abc": spec.bank_size / ABC_SIMULATION_BUDGET,
        **seeds,
        "posterior_draws": posterior_draws,
        "predictive_draws": predictive_draws,
        "max_epochs_configured": max_epochs,
        "patience_configured": patience,
        "batch_size": batch_size,
        "epochs_run": len(history["train"]),
        "best_validation_loss": float(history["best_val"]),
        "training_minutes": train_seconds / 60.0,
        "source_bank": str(source_bank.resolve()),
        "bank_seed0": BANK_SEEDS[spec.model_id],
        "run_directory": str(run_dir.resolve()),
        "git_commit": metadata["git_commit"],
        "source_sha256": metadata["source_sha256"],
        **metadata["runtime"],
        **_flatten_scores(score, definition.scope == "multivariate"),
    }
    metrics_path.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
    print(
        f"[{run_id}] mortality event/polygon CRPS "
        f"{row['mortality_event_crps']:.5f}/{row['mortality_polygon_crps']:.5f}",
        flush=True,
    )
    return row


def run_abc_reference(
    *, output_root: str | Path, sim_device: str = "cpu",
    posterior_draws: int = 1_000, predictive_draws: int = 1_000,
    force: bool = False,
) -> dict:
    """Regenerate and score the joint ABC-SMC reference under this protocol."""
    run_dir = Path(output_root) / "runs" / "abc_smc__joint_reference"
    metrics_path = run_dir / "metrics.json"
    if metrics_path.is_file() and not force:
        return json.loads(metrics_path.read_text())
    run_dir.mkdir(parents=True, exist_ok=True)
    events = load_events_cached()
    multi = load_multi_impacts_cached(events)
    posterior, abc_metadata = load_abc_smc_joint_posterior(
        path=ABCSMC_FILE, draws=posterior_draws, seed=ABC_POSTERIOR_SEED,
    )
    definition = get_model("multivariate_gaussian")
    simulator = _simulator(definition, events, multi, sim_device)
    predictive = simulator.simulate(
        posterior[:predictive_draws], subset="All", seed=PREDICTIVE_SEED,
        log_scale=True,
    )
    score = score_multivariate_predictions(
        events, multi, predictive["total"].numpy(), predictive["poly"].numpy(),
        seed=EVALUATION_SEED,
    )
    metadata = {
        "schema": BENCHMARK_SCHEMA,
        "source": str(ABCSMC_FILE.resolve()),
        "abc": abc_metadata,
        "predictive_seed": PREDICTIVE_SEED,
        "evaluation_seed": EVALUATION_SEED,
        "git_commit": _git_commit(),
        "source_sha256": _source_sha256(),
        "runtime": _runtime_versions(),
    }
    torch.save({"theta": posterior, "metadata": metadata}, run_dir / "posterior.pt")
    torch.save({
        "total_log": predictive["total"], "polygon_log": predictive["poly"],
        "metadata": metadata,
    }, run_dir / "predictive.pt")
    row = {
        "schema": BENCHMARK_SCHEMA,
        "run_id": "abc_smc__joint_reference",
        "status": "complete",
        "model_id": "abc_smc",
        "label": "ABC-SMC (joint reference)",
        "inference": "ABC-SMC",
        "scope": "multivariate",
        "error_distribution": "gaussian",
        "encoder": "not_applicable",
        "context_dim": None,
        "bank_size": ABC_SIMULATION_BUDGET,
        "bank_fraction_of_abc": 1.0,
        "trial_seed": None,
        "initialization_seed": None,
        "training_seed": None,
        "posterior_seed": ABC_POSTERIOR_SEED,
        "predictive_seed": PREDICTIVE_SEED,
        "evaluation_seed": EVALUATION_SEED,
        "posterior_draws": posterior_draws,
        "predictive_draws": predictive_draws,
        "epochs_run": None,
        "best_validation_loss": None,
        "training_minutes": None,
        "source_bank": str(ABCSMC_FILE.resolve()),
        "bank_seed0": None,
        "run_directory": str(run_dir.resolve()),
        "git_commit": metadata["git_commit"],
        "source_sha256": metadata["source_sha256"],
        **metadata["runtime"],
        **_flatten_scores(score, True),
    }
    metrics_path.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
    return row


def _metric_columns() -> list[str]:
    return [
        f"{'building_damage' if impact == 'buildDam' else impact}_{level}_crps"
        for impact in IMPACT_TYPES for level in ("event", "polygon")
    ]


def write_summary(output_root: str | Path, *, publish: bool = True) -> pd.DataFrame:
    """Consolidate completed run metrics and derive deltas from ABC-SMC."""
    root = Path(output_root)
    rows = [json.loads(path.read_text())
            for path in sorted((root / "runs").glob("*/metrics.json"))]
    if not rows:
        raise RuntimeError(f"no completed benchmark runs under {root}")
    frame = pd.DataFrame(rows)
    if "context_dim" not in frame:
        frame["context_dim"] = np.nan
    legacy_npe = frame["context_dim"].isna() & frame["inference"].eq("NPE")
    frame.loc[legacy_npe, "context_dim"] = 128
    abc = frame.loc[frame["model_id"] == "abc_smc"]
    if len(abc) == 1:
        reference = abc.iloc[0]
        for metric in _metric_columns():
            frame[f"{metric}_delta_vs_abc"] = frame[metric] - reference[metric]
    frame = frame.sort_values(
        ["scope", "model_id", "encoder", "bank_size", "context_dim"],
        kind="stable",
    ).reset_index(drop=True)
    csv_path = root / "core_model_benchmark.csv"
    frame.to_csv(csv_path, index=False)
    # pandas float columns retain NaN when ``where(..., None)`` is used;
    # round-trip through its JSON encoder so missing cells become real nulls.
    records = json.loads(frame.to_json(orient="records"))
    (root / "core_model_benchmark.json").write_text(
        json.dumps(records, indent=2, allow_nan=False) + "\n"
    )
    definitions = [
        {
            "column": "encoder",
            "direction": "not a metric",
            "definition": "Observation embedding/pooling architecture used by the fit.",
        },
        {
            "column": "context_dim",
            "direction": "architecture hyperparameter; compare empirically",
            "definition": (
                "Width of the pooled observation context passed to the posterior flow."
            ),
        },
        {
            "column": "bank_size",
            "direction": "cost; larger is more simulations",
            "definition": "Number of prior-predictive simulations used to train the NPE.",
        },
        {
            "column": "bank_fraction_of_abc",
            "direction": "lower is cheaper",
            "definition": "Training bank size divided by 2,500,000 ABC-SMC simulations.",
        },
    ]
    for metric in _metric_columns():
        impact, level, _ = metric.rsplit("_", 2)
        definitions.append({
            "column": metric,
            "direction": "lower is better",
            "definition": (
                f"Mean ensemble CRPS for held-out usable {impact} {level} "
                "observations on log(count+10)."
            ),
        })
        definitions.append({
            "column": f"{metric}_delta_vs_abc",
            "direction": "negative means NPE outperforms ABC-SMC",
            "definition": f"{metric} minus the joint ABC-SMC reference value.",
        })
        prefix = metric.removesuffix("_crps")
        definitions.extend((
            {
                "column": f"{prefix}_n",
                "direction": "not a metric",
                "definition": f"Number of held-out usable {impact} {level} observations.",
            },
            {
                "column": f"{prefix}_coverage90",
                "direction": "closer to 0.90 is better calibrated",
                "definition": (
                    f"Empirical coverage of the central 90% predictive interval for "
                    f"held-out usable {impact} {level} observations, with randomized ties."
                ),
            },
            {
                "column": f"{prefix}_residual_mean",
                "direction": "closer to zero is better",
                "definition": (
                    f"Mean observed minus predictive-median log(count+10) for {impact} "
                    f"{level} observations; positive means underprediction."
                ),
            },
        ))
    for impact in ("mortality", "displacement", "building_damage"):
        definitions.append({
            "column": f"{impact}_polygon_crps_equal_event",
            "direction": "lower is better",
            "definition": (
                f"Mean held-out {impact} polygon CRPS after first averaging "
                "within each event, so every event receives equal weight."
            ),
        })
    pd.DataFrame(definitions).to_csv(root / "metric_definitions.csv", index=False)
    plot_crps_summary(frame, root / "crps_by_bank_size.png")
    if publish:
        COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
        comparison_plot_dir = COMPARISON_DIR / "plots"
        published_name = root.name.replace(
            "core_models_", "core_model_benchmark_", 1,
        ) + ".csv"
        frame.to_csv(COMPARISON_DIR / published_name, index=False)
        pd.DataFrame(definitions).to_csv(
            COMPARISON_DIR / "core_model_benchmark_metric_definitions.csv", index=False
        )
        plot_crps_summary(
            frame,
            comparison_plot_dir / f"{Path(published_name).stem}.png",
        )
    return frame


def plot_crps_summary(frame: pd.DataFrame, destination: str | Path) -> None:
    """One plotting path for all six impact/aggregation CRPS comparisons."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    abc = frame.loc[frame["model_id"] == "abc_smc"]
    npe = frame.loc[frame["inference"] == "NPE"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=False)
    for axis, metric in zip(axes.ravel(), _metric_columns()):
        if metric not in frame.columns:
            axis.set_title(metric.replace("_crps", "").replace("_", " "))
            axis.text(
                0.5, 0.5, "not available for completed runs",
                ha="center", va="center", transform=axis.transAxes,
            )
            axis.set_axis_off()
            continue
        if len(abc) == 1 and pd.notna(abc.iloc[0].get(metric)):
            axis.axhline(abc.iloc[0][metric], color="black", linestyle="--",
                         linewidth=1.2, label="ABC-SMC")
        group_columns = ["model_id", "encoder"]
        if "context_dim" in npe and npe["context_dim"].nunique(dropna=True) > 1:
            group_columns.append("context_dim")
        for keys, group in npe.groupby(group_columns):
            valid = group.loc[group[metric].notna()].sort_values("bank_size")
            if valid.empty:
                continue
            model_id, encoder, *context = keys
            label = f"{model_id.replace('_', ' ')} | {encoder.replace('_', ' ')}"
            if context:
                label += f" | ctx={int(context[0])}"
            axis.plot(valid["bank_size"], valid[metric], marker="o", label=label)
        axis.set_title(metric.replace("_crps", "").replace("_", " "))
        axis.set_xlabel("simulation-bank size")
        axis.set_ylabel("CRPS (lower is better)")
        axis.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def run_benchmark(
    *, trial_seed: int, output_root: str | Path,
    runs: tuple[RunSpec, ...] = DEFAULT_RUNS,
    bank_root: str | Path | None = None, sim_device: str = "cpu",
    train_device: str | None = None, max_epochs: int = 600,
    patience: int = 30, batch_size: int = 512,
    posterior_draws: int = 2_000, predictive_draws: int = 1_000,
    include_abc: bool = True, force: bool = False,
) -> pd.DataFrame:
    """Run or resume the fixed benchmark suite, then write its wide table."""
    if train_device:
        os.environ["ODDRIN_TRAIN_DEVICE"] = train_device
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    if include_abc:
        run_abc_reference(
            output_root=root, sim_device=sim_device,
            predictive_draws=predictive_draws, force=force,
        )
    for spec in runs:
        run_npe(
            spec, trial_seed=trial_seed, output_root=root, bank_root=bank_root,
            sim_device=sim_device, max_epochs=max_epochs, patience=patience,
            batch_size=batch_size, posterior_draws=posterior_draws,
            predictive_draws=predictive_draws, force=force,
        )
        write_summary(root)
    return write_summary(root)
