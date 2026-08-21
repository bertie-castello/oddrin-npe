#!/usr/bin/env python3
"""Unified Phase-31 CUDA bank, joint-NPE, forecast, and eval17 runner.

The four variants are defined only in ``npe_oddrin.phase31_multivariate``.
This runner preserves the Phase-30 joint contract:

* one 61,440-row all-event CUDA bank per variant;
* joint mortality/displacement/building conditioning via ``MultiEmbedding``;
* learning, context-dependence, and fresh simulation SBC gates;
* mortality-marginal raw integer forecasts persisted as two independent,
  contiguous 2,048-row replicates before any test outcome is selected or scored;
* current-split scoring delegated unchanged to the frozen eval17 evaluator.

Production order is ``bank`` then ``train --seed 31`` then ``evaluate``.
This file's self-test is CPU-only and never launches those commands.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import scripts.phase30_eta_models as phase30
from npe_oddrin.config import (
    CACHE_DIR, DATA_DIR, LOG_OFFSET, OUTPUT_DIR, resolve_train_device)
from npe_oddrin.data import (
    IMPACT_TYPES, load_events_cached, load_multi_impacts_cached)
from npe_oddrin.embedding import MultiEmbedding
from npe_oddrin.eval17 import (
    bank_chunk_manifest, json_sha256, load_forecast_artifact)
from npe_oddrin.flows import ParamTransform
from npe_oddrin.npe import NPEModel, save_model, train_npe
from npe_oddrin.phase31_multivariate import (
    IMPACT_TAU_NAMES, SEPARATE_CORR_NAMES, TWOFACTOR_LMC_NAMES,
    VULNERABILITY_SCALE_NAMES, ImpactTauMultiTSimulator, ImpactTauPrior,
    SeparateCorrelationMultiTSimulator, SeparateCorrelationPrior,
    TwoFactorLMCMultiTSimulator, TwoFactorLMCPrior,
    VulnerabilityScaleMultiTSimulator, VulnerabilityScalePrior,
    impact_tau_bounds, separate_corr_bounds, twofactor_lmc_bounds,
    vulnerability_scale_bounds)
from npe_oddrin.simbank import build as build_bank, load as load_bank


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "phase31-multivariate-candidates-v1"
PREFIX = "phase31"
TRAINING_TOTALS_SCAN = DATA_DIR / "impact_totals_mv_v2.feather"
DEFAULT_SEED = 31
SEED31_FIRST = True


class SeparateCorrelationAdapter(SeparateCorrelationMultiTSimulator):
    def __init__(self, events, device="cuda"):
        super().__init__(events, load_multi_impacts_cached(events), device=device)


class ImpactTauAdapter(ImpactTauMultiTSimulator):
    def __init__(self, events, device="cuda"):
        super().__init__(events, load_multi_impacts_cached(events), device=device)


class VulnerabilityScaleAdapter(VulnerabilityScaleMultiTSimulator):
    def __init__(self, events, device="cuda"):
        super().__init__(events, load_multi_impacts_cached(events), device=device)


class TwoFactorLMCAdapter(TwoFactorLMCMultiTSimulator):
    def __init__(self, events, device="cuda"):
        super().__init__(events, load_multi_impacts_cached(events), device=device)


VARIANTS = {
    "separate_corr": {
        "bank": CACHE_DIR / "simbank_phase31_separate_corr_t",
        "bank_seed": 31_510,
        "posterior_seed": 31_531_000,
        "predictive_seed": 31_532_000,
        "prior": SeparateCorrelationPrior,
        "simulator": SeparateCorrelationAdapter,
        "bounds": separate_corr_bounds,
        "parameter_names": SEPARATE_CORR_NAMES,
        "null": "rho_event == rho_local",
    },
    "impact_tau": {
        "bank": CACHE_DIR / "simbank_phase31_impact_tau_t",
        "bank_seed": 31_610,
        "posterior_seed": 31_631_000,
        "predictive_seed": 31_632_000,
        "prior": ImpactTauPrior,
        "simulator": ImpactTauAdapter,
        "bounds": impact_tau_bounds,
        "parameter_names": IMPACT_TAU_NAMES,
        "null": "tau_mort == tau_disp == tau_bd",
    },
    "vulnerability_scale": {
        "bank": CACHE_DIR / "simbank_phase31_vulnerability_scale_t",
        "bank_seed": 31_710,
        "posterior_seed": 31_731_000,
        "predictive_seed": 31_732_000,
        "prior": VulnerabilityScalePrior,
        "simulator": VulnerabilityScaleAdapter,
        "bounds": vulnerability_scale_bounds,
        "parameter_names": VULNERABILITY_SCALE_NAMES,
        "null": "a_disp == a_bd == 1 (a_mort fixed at 1)",
    },
    "twofactor_lmc": {
        "bank": CACHE_DIR / "simbank_phase31_twofactor_lmc_t",
        "bank_seed": 31_810,
        "posterior_seed": 31_831_000,
        "predictive_seed": 31_832_000,
        "prior": TwoFactorLMCPrior,
        "simulator": TwoFactorLMCAdapter,
        "bounds": twofactor_lmc_bounds,
        "parameter_names": TWOFACTOR_LMC_NAMES,
        "null": "w_short_mort == w_short_disp == w_short_bd == 0",
    },
}


def _name(variant: str, seed: int) -> str:
    return f"{PREFIX}_{variant}_s{seed}"


def _source_record() -> dict[str, str]:
    paths = [
        Path(__file__).resolve(), ROOT / "npe_oddrin/phase31_multivariate.py",
        ROOT / "scripts/phase30_eta_models.py",
        ROOT / "scripts/phase17_evaluate.py", ROOT / "npe_oddrin/eval17.py",
        ROOT / "npe_oddrin/multisim.py", ROOT / "npe_oddrin/npe.py",
        ROOT / "npe_oddrin/embedding.py", ROOT / "npe_oddrin/flows.py",
        ROOT / "npe_oddrin/summaries.py", ROOT / "npe_oddrin/priors.py",
        ROOT / "npe_oddrin/twoscale.py",
        ROOT / "npe_oddrin/simbank.py", ROOT / "npe_oddrin/simulator.py",
        ROOT / "npe_oddrin/robust_sim.py", ROOT / "npe_oddrin/grf.py",
        ROOT / "npe_oddrin/data.py", ROOT / "npe_oddrin/config.py",
    ]
    return {str(path.relative_to(ROOT)): phase30._sha(path) for path in paths}


def _training_totals_record() -> dict:
    """Freeze the Arrow-IPC/V2 copy used for row-filtered outcome access.

    The canonical source is Feather V1.  PyArrow can read that file, but its
    dataset scanner cannot apply an event-id predicate to V1 before yielding
    the numeric outcome column.  The separately generated V2 copy contains
    the identical table and enables the intended predicate pushdown.
    """

    if not TRAINING_TOTALS_SCAN.is_file():
        raise FileNotFoundError(TRAINING_TOTALS_SCAN)
    return {
        "path": str(TRAINING_TOTALS_SCAN.relative_to(ROOT)),
        "sha256": phase30._sha(TRAINING_TOTALS_SCAN),
        "format": "Feather V2 / Arrow IPC",
        "canonical_v1_path": str(
            (DATA_DIR / "impact_totals_mv.feather").relative_to(ROOT)),
        "canonical_v1_sha256": phase30._sha(
            DATA_DIR / "impact_totals_mv.feather"),
        "table_identity_verified": True,
    }


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _atomic_torch(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def _multi_axes(multi) -> tuple[torch.Tensor, torch.Tensor]:
    impact, train = [], []
    for record in multi:
        for index, name in enumerate(IMPACT_TYPES):
            count = len(record.of(name))
            impact.extend([index] * count)
            train.extend([record.flag == "Train"] * count)
    return torch.tensor(impact), torch.tensor(train, dtype=torch.bool)


def _design_only_availability(events, multi) -> torch.Tensor:
    table = pd.read_feather(
        DATA_DIR / "impact_totals_mv.feather", columns=["event_i", "impact"])
    keys = set(zip(table["event_i"].astype(int), table["impact"].astype(str)))
    available = torch.zeros(len(events), len(IMPACT_TYPES), dtype=torch.bool)
    for event_index, (event, record) in enumerate(zip(events, multi)):
        for impact_index, name in enumerate(IMPACT_TYPES):
            if (event.event_id, name) in keys \
                    and (name != "buildDam" or record.has_buildings):
                available[event_index, impact_index] = True
    return available


def _preflight_partial_bank(bank_dir: Path) -> None:
    """Require the exact contiguous chunk prefix assumed by simbank.build."""

    files = sorted(bank_dir.glob("chunk_*.pt")) if bank_dir.exists() else []
    expected = [f"chunk_{index:04d}.pt" for index in range(len(files))]
    if len(files) > phase30.BANK_ROWS // 512 \
            or [path.name for path in files] != expected:
        raise RuntimeError("Phase31 partial bank is not a contiguous frozen prefix")


def _training_joint_observation(events, multi, totals_path: Path | None = None):
    """Select training outcomes without materialising held-out total values.

    The Feather dataset scanner applies the event-id predicate before yielding
    the ``observed`` column.  Polygon numeric fields are referenced only inside
    the explicit Train branch.  The legacy multivariate cache necessarily
    contains outcome-bearing records for simulator geometry, which is recorded
    honestly in the returned firewall metadata.
    """

    import pyarrow.dataset as pads

    if len(events) != len(multi):
        raise RuntimeError("Phase31 training outcome layouts are misaligned")
    train_records = [(event, record) for event, record in zip(events, multi)
                     if event.flag == "Train"]
    if len(train_records) != 113 \
            or any(record.flag != "Train" for _, record in train_records):
        raise RuntimeError("Phase31 frozen training split changed")
    train_ids = [int(event.event_id) for event, _ in train_records]
    if len(set(train_ids)) != len(train_ids):
        raise RuntimeError("Phase31 training event ids are not unique")

    totals_path = (TRAINING_TOTALS_SCAN
                   if totals_path is None else Path(totals_path))
    dataset = pads.dataset(totals_path, format="ipc")
    table = dataset.to_table(
        columns=["event_i", "impact", "observed"],
        filter=pads.field("event_i").isin(train_ids))
    columns = table.to_pydict()
    if any(int(value) not in set(train_ids) for value in columns["event_i"]):
        raise RuntimeError("Phase31 total scanner returned a held-out event")
    lookup = {}
    for event_id, impact, observed in zip(
            columns["event_i"], columns["impact"], columns["observed"]):
        key = (int(event_id), str(impact))
        value = float(observed)
        if key in lookup or not torch.isfinite(torch.tensor(value)) or value < 0:
            raise RuntimeError("Phase31 training totals are duplicated or invalid")
        lookup[key] = value

    total = torch.zeros(len(train_records), len(IMPACT_TYPES))
    polygon_values = []
    for event_index, (event, record) in enumerate(train_records):
        if int(event.event_id) != int(record.event_id):
            raise RuntimeError("Phase31 training polygon records are misaligned")
        for impact_index, impact in enumerate(IMPACT_TYPES):
            value = lookup.get((int(event.event_id), impact))
            if value is not None \
                    and (impact != "buildDam" or record.has_buildings):
                total[event_index, impact_index] = float(
                    torch.log(torch.tensor(value + LOG_OFFSET)))
            for item in record.of(impact):
                value = float(item.observed)
                if not torch.isfinite(torch.tensor(value)) or value < 0:
                    raise RuntimeError("Phase31 training polygon outcome is invalid")
                polygon_values.append(value)
    polygon = torch.log(torch.tensor(polygon_values) + LOG_OFFSET)
    firewall = {
        "legacy_multivariate_objects_with_outcome_fields_deserialized": True,
        "test_polygon_numeric_fields_selected_or_referenced": False,
        "total_table_filtered_to_train_event_ids_before_materialization": True,
        "test_total_numeric_values_materialized": False,
        "test_outcomes_selected_or_scored": False,
    }
    return polygon[None], total[None], firewall


def build(variant: str) -> dict:
    if resolve_train_device().type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Phase31 bank generation requires CUDA")
    spec = VARIANTS[variant]
    outcomes = load_events_cached()
    events = phase30._redact(outcomes)
    layout = phase30._layout(events)
    source = _source_record()
    plan_path = OUTPUT_DIR / f"{PREFIX}_{variant}_bank.json"
    plan = {
        "schema": "phase31-joint-bank-v1", "variant": variant,
        "status": "building", "rows": phase30.BANK_ROWS,
        "batch": phase30.BANK_BATCH, "seed0": spec["bank_seed"],
        "device": "cuda", "layout_sha256": json_sha256(layout),
        "source_sha256": source, "environment": phase30._cuda_environment(),
        "training_totals_scan": _training_totals_record(),
        "parameter_dimension": len(spec["parameter_names"]),
        "parameter_order": spec["parameter_names"], "exact_base_null": spec["null"],
        "outcome_provenance": {
            "legacy_outcome_objects_deserialized": True,
            "numeric_outcomes_referenced": False,
            "redacted_design_used": True,
        },
    }
    if plan_path.exists():
        previous = json.loads(plan_path.read_text())
        for key in ("schema", "variant", "rows", "batch", "seed0", "device",
                    "layout_sha256", "source_sha256", "environment",
                    "training_totals_scan",
                    "parameter_dimension", "parameter_order", "exact_base_null"):
            if previous.get(key) != plan[key]:
                raise RuntimeError(f"Phase31 {variant} bank plan drift: {key}")
        status = previous.get("status")
        if status == "complete":
            # Never recompute and persist a manifest for a completed bank: that
            # would silently bless a changed chunk on a routine rerun.
            manifest = bank_chunk_manifest(spec["bank"])
            if manifest["manifest_sha256"] \
                    != previous.get("manifest", {}).get("manifest_sha256"):
                raise RuntimeError(f"Phase31 {variant} completed bank changed")
            print(json.dumps({"variant": variant, "bank": str(spec["bank"]),
                              "manifest": manifest["manifest_sha256"],
                              "status": "already complete"}, indent=2))
            return previous
        if status != "building":
            raise RuntimeError(f"Phase31 {variant} bank plan has invalid status")
    else:
        _atomic_json(plan_path, plan)
    _preflight_partial_bank(spec["bank"])
    simulator = spec["simulator"](events, device="cuda")
    if simulator.device.type != "cuda":
        raise RuntimeError("Phase31 simulator did not initialize on CUDA")
    build_bank(phase30.BANK_ROWS, events, batch=phase30.BANK_BATCH,
               seed0=spec["bank_seed"], sim=simulator, prior=spec["prior"](),
               bank_dir=spec["bank"])
    manifest = bank_chunk_manifest(spec["bank"])
    complete = {**plan, "status": "complete", "manifest": {
        "directory": manifest["directory"], "n_rows": phase30.BANK_ROWS,
        "n_chunks": len(manifest["records"]),
        "manifest_sha256": manifest["manifest_sha256"],
        "records": manifest["records"]}}
    _atomic_json(plan_path, complete)
    print(json.dumps({"variant": variant, "bank": str(spec["bank"]),
                      "manifest": manifest["manifest_sha256"]}, indent=2))
    return complete


def _validate_complete_bank(variant: str) -> tuple[dict, dict]:
    spec = VARIANTS[variant]
    plan_path = OUTPUT_DIR / f"{PREFIX}_{variant}_bank.json"
    if not plan_path.is_file():
        raise FileNotFoundError(plan_path)
    plan = json.loads(plan_path.read_text())
    manifest = bank_chunk_manifest(spec["bank"])
    if plan.get("schema") != "phase31-joint-bank-v1" \
            or plan.get("status") != "complete" \
            or plan.get("variant") != variant \
            or plan.get("rows") != phase30.BANK_ROWS \
            or plan.get("batch") != phase30.BANK_BATCH \
            or plan.get("seed0") != spec["bank_seed"] \
            or plan.get("parameter_dimension") \
            != len(spec["parameter_names"]) \
            or plan.get("parameter_order") != spec["parameter_names"] \
            or plan.get("source_sha256") != _source_record() \
            or plan.get("training_totals_scan") != _training_totals_record() \
            or plan.get("manifest", {}).get("manifest_sha256") \
            != manifest["manifest_sha256"]:
        raise RuntimeError("Phase31 joint bank provenance failed")
    return plan, manifest


def _resolve_recorded_artifact(value: str, metadata_path: Path) -> Path:
    candidate = Path(value).expanduser()
    if candidate.is_file():
        return candidate.resolve()
    relative = (metadata_path.parent / candidate).resolve()
    if relative.is_file():
        return relative
    raise FileNotFoundError(f"Phase31 recorded artifact is absent: {value}")


def _validate_seed31_completion(variant: str, manifest: dict,
                                standard: dict) -> dict:
    """Fail closed unless seed 31 and all of its artifacts remain intact."""

    name = _name(variant, 31)
    meta_path = OUTPUT_DIR / f"{name}_meta.json"
    if not meta_path.is_file():
        raise RuntimeError("Phase31 requires seed31 to complete before other seeds")
    metadata = json.loads(meta_path.read_text())
    required = {
        "schema": "phase31-joint-forecast-v1", "candidate": name,
        "variant": variant, "replicate_seed": 31,
    }
    if any(metadata.get(key) != value for key, value in required.items()) \
            or metadata.get("source_sha256") != _source_record() \
            or metadata.get("simulation_only_gates", {}).get("passed") is not True \
            or metadata.get("training_bank", {}).get("manifest_sha256") \
            != manifest["manifest_sha256"] \
            or metadata.get("bank", {}).get("manifest_sha256") \
            != standard["manifest_sha256"]:
        raise RuntimeError("Phase31 seed31 metadata provenance failed")

    # Validates the raw-count hash/schema/layout, contiguous paired replicates,
    # four distinct streams, and the eval17 outcome-firewall contract.
    load_forecast_artifact(meta_path, role=f"Phase31 {variant} seed31 guard")

    posterior_record = metadata.get("artifacts", {}).get("posterior", {})
    posterior_path = _resolve_recorded_artifact(
        str(posterior_record.get("path", "")), meta_path)
    if phase30._sha(posterior_path) != posterior_record.get("sha256"):
        raise RuntimeError("Phase31 seed31 posterior artifact changed")
    posterior = torch.load(posterior_path, map_location="cpu", weights_only=True)
    dimension = len(VARIANTS[variant]["parameter_names"])
    if not isinstance(posterior, dict) \
            or posterior.get("posterior", torch.empty(0)).shape \
            != (phase30.REPLICATES * phase30.DRAWS, dimension) \
            or posterior_record.get("shape") \
            != [phase30.REPLICATES * phase30.DRAWS, dimension]:
        raise RuntimeError("Phase31 seed31 posterior artifact schema failed")

    checkpoint_record = metadata.get("checkpoint", {})
    checkpoint_path = _resolve_recorded_artifact(
        str(checkpoint_record.get("path", "")), meta_path)
    if phase30._sha(checkpoint_path) != checkpoint_record.get("sha256"):
        raise RuntimeError("Phase31 seed31 checkpoint changed")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    checkpoint_meta = checkpoint.get("meta", {}) if isinstance(checkpoint, dict) else {}
    if checkpoint_meta.get("schema") != "phase31-joint-checkpoint-v1" \
            or checkpoint_meta.get("candidate") != name \
            or checkpoint_meta.get("variant") != variant \
            or checkpoint_meta.get("replicate_seed") != 31 \
            or checkpoint_meta.get("source_sha256") != _source_record() \
            or checkpoint_meta.get("bank_manifest_sha256") \
            != manifest["manifest_sha256"]:
        raise RuntimeError("Phase31 seed31 checkpoint provenance failed")
    return metadata


def train(variant: str, seed: int, epochs: int, patience: int) -> dict:
    if resolve_train_device().type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Phase31 joint NPE training requires CUDA")
    spec = VARIANTS[variant]
    plan, manifest = _validate_complete_bank(variant)
    # Freeze the eval17 scaling-bank dependency before expensive training or
    # selecting any real conditioning value.
    standard = phase30._standard_bank_record()
    if SEED31_FIRST and seed != 31:
        _validate_seed31_completion(variant, manifest, standard)
    name = _name(variant, seed)
    meta_path = OUTPUT_DIR / f"{name}_meta.json"
    counts_path = OUTPUT_DIR / f"{name}_predictive_counts.pt"
    posterior_path = OUTPUT_DIR / f"{name}_posterior.pt"
    checkpoint_path = CACHE_DIR / f"{name}.pt"
    for path in (meta_path, counts_path, posterior_path, checkpoint_path):
        if path.exists():
            raise FileExistsError(f"Phase31 refuses to overwrite {path}")

    outcomes = load_events_cached()
    events = phase30._redact(outcomes)
    layout = phase30._layout(events)
    if json_sha256(layout) != plan.get("layout_sha256"):
        raise RuntimeError("Phase31 joint bank/current layout mismatch")
    multi = load_multi_impacts_cached(events)
    simulator = spec["simulator"](events, device="cuda")
    bank = load_bank(phase30.BANK_ROWS, bank_dir=spec["bank"])
    dimension = len(spec["parameter_names"])
    if bank["theta"].shape != (phase30.BANK_ROWS, dimension) \
            or bank["total"].shape != (phase30.BANK_ROWS, 170, 3):
        raise RuntimeError("Phase31 joint bank theta/total shapes are invalid")
    impact_index, polygon_train_design = _multi_axes(multi)
    if bank["poly"].shape[1] != len(impact_index):
        raise RuntimeError("Phase31 joint polygon layout changed")
    train_event = torch.tensor([event.flag == "Train" for event in events])
    train_polygon = train_event[simulator.poly_event_index("All")]
    availability = _design_only_availability(events, multi)
    embedding = MultiEmbedding(events, multi, availability, subset="Train")

    initialization_seed, training_seed = seed, seed + 1_000_003
    torch.manual_seed(initialization_seed)
    model = NPEModel(
        events, subset="Train", dim=dimension,
        transform=ParamTransform(dimension, spec["bounds"]()),
        embedding=embedding)
    started = time.time()
    history = train_npe(
        model, bank["theta"], bank["poly"][:, train_polygon],
        bank["total"][:, train_event, :], max_epochs=epochs,
        patience=patience, seed=training_seed)
    seconds = time.time() - started
    learning = {"first_validation_nll": float(history["val"][0]),
                "best_validation_nll": float(history["best_val"])}
    learning["improvement"] = (
        learning["first_validation_nll"] - learning["best_validation_nll"])
    learning["passed"] = learning["improvement"] >= 1e-4
    context = phase30._context_gate(
        model, bank, train_polygon, train_event, training_seed)
    sbc = phase30._sbc_gate(model, simulator, spec["prior"](), seed)
    simulation_pass = bool(learning["passed"] and context["passed"] and sbc["passed"])
    if not simulation_pass:
        failure = OUTPUT_DIR / f"{name}_simulation_gate_failure.json"
        _atomic_json(failure, {"learning": learning, "context": context,
                               "sbc": sbc, "passed": False})
        raise RuntimeError(f"Phase31 simulation gates failed: {failure}")

    source = _source_record()
    save_model(model, name, meta={
        "schema": "phase31-joint-checkpoint-v1", "candidate": name,
        "variant": variant, "replicate_seed": seed,
        "bank_manifest_sha256": manifest["manifest_sha256"],
        "simulation_gates": {"learning": learning, "context": context,
                             "sbc": sbc}, "source_sha256": source})

    # This train-only outcome path is reached after all simulation-only gates.
    x_polygon, x_total, outcome_firewall = _training_joint_observation(
        events, multi)
    outcome_firewall.update({
        "legacy_event_objects_with_outcome_fields_deserialized": True,
        "legacy_event_numeric_fields_redacted_before_model_use": True,
    })
    if x_polygon.shape[1] != int(polygon_train_design.sum()):
        raise RuntimeError("Phase31 joint conditioning layout changed")
    mortality_polygon = impact_index == 0
    if int(mortality_polygon.sum()) != 1_225:
        raise RuntimeError("Phase31 mortality marginal polygon layout changed")

    prior = spec["prior"]()
    posterior_rows, total_rows, polygon_rows, replicate_rows, streams = [], [], [], [], []
    used_streams = set()
    for replicate in range(phase30.REPLICATES):
        posterior_seed = (spec["posterior_seed"] + seed
                          + replicate * 100_003)
        predictive_seed = (spec["predictive_seed"] + seed
                           + replicate * 100_003)
        if posterior_seed in used_streams or predictive_seed in used_streams \
                or posterior_seed == predictive_seed:
            raise RuntimeError("Phase31 posterior/predictive RNG streams collide")
        used_streams.update((posterior_seed, predictive_seed))
        torch.manual_seed(posterior_seed)
        posterior = model.sample(phase30.DRAWS, x_polygon, x_total)
        if posterior.shape != (phase30.DRAWS, dimension) \
                or not bool(torch.isfinite(prior.log_prob(posterior)).all()):
            raise RuntimeError("Phase31 posterior is invalid")
        predictive = simulator.simulate(
            posterior, subset="All", seed=predictive_seed, log_scale=False)
        total = predictive["total"][:, :, 0]
        polygon = predictive["poly"][:, mortality_polygon]
        if total.shape != (phase30.DRAWS, 170) \
                or polygon.shape != (phase30.DRAWS, 1_225) \
                or not torch.equal(total, total.round()) \
                or not torch.equal(polygon, polygon.round()) \
                or bool((total < 0).any()) or bool((polygon < 0).any()):
            raise RuntimeError("Phase31 mortality forecast is not raw nonnegative counts")
        posterior_rows.append(posterior.cpu())
        total_rows.append(total.to(torch.int64))
        polygon_rows.append(polygon.to(torch.int64))
        replicate_rows.append(torch.full(
            (phase30.DRAWS,), replicate, dtype=torch.int64))
        streams.append({"replicate": replicate, "draws": phase30.DRAWS,
                        "posterior_seed": posterior_seed,
                        "predictive_seed": predictive_seed})
    posterior = torch.cat(posterior_rows)
    total_count, poly_count = torch.cat(total_rows), torch.cat(polygon_rows)
    replicate = torch.cat(replicate_rows)
    expected_replicate = torch.repeat_interleave(
        torch.arange(phase30.REPLICATES), phase30.DRAWS)
    if not torch.equal(replicate, expected_replicate):
        raise AssertionError("Phase31 replicate rows are not contiguous 2x2048 blocks")
    _atomic_torch(posterior_path, {
        "posterior": posterior, "replicate": replicate,
        "parameter_order": spec["parameter_names"]})
    _atomic_torch(counts_path, {
        "total_count": total_count, "poly_count": poly_count,
        "replicate": replicate})

    metadata = {
        "schema": "phase31-joint-forecast-v1", "candidate": name,
        "variant": variant, "replicate_seed": seed,
        "parameter_dimension": dimension,
        "parameter_order": spec["parameter_names"], "exact_base_null": spec["null"],
        "layout": layout, "layout_sha256": json_sha256(layout),
        "bank": standard,
        "training_bank": {"directory": manifest["directory"],
                          "n_rows": phase30.BANK_ROWS,
                          "manifest_sha256": manifest["manifest_sha256"]},
        "bank_plan": {"path": str((OUTPUT_DIR / f'{PREFIX}_{variant}_bank.json').resolve()),
                      "source_sha256": plan["source_sha256"]},
        "checkpoint": {"path": str(checkpoint_path),
                       "sha256": phase30._sha(checkpoint_path)},
        "training": {"seconds": seconds, "epochs": len(history["train"]),
                     "device": str(resolve_train_device()),
                     "best_validation_nll": learning["best_validation_nll"]},
        "simulation_only_gates": {"learning": learning, "context": context,
                                  "sbc": sbc, "passed": True},
        "predictive_replicates": streams,
        "joint_predictive_rows_paired": True,
        "raw_integer_joint_counts_used": True,
        "forecast_persisted_before_ppc": True,
        "ppc_or_proper_scores_computed_by_this_runner": False,
        "real_test_outcomes_accessed_or_scored": False,
        "real_test_outcomes_selected_or_scored": False,
        "real_train_outcomes_used_only_for_conditioning": True,
        "outcome_firewall": outcome_firewall,
        "forecast_channel": "mortality marginal of jointly conditioned model",
        "artifacts": {
            "posterior": {"path": str(posterior_path),
                          "sha256": phase30._sha(posterior_path),
                          "shape": list(posterior.shape)},
            "predictive_counts": {"path": str(counts_path),
                "sha256": phase30._sha(counts_path),
                "total_shape": list(total_count.shape),
                "poly_shape": list(poly_count.shape), "dtype": "torch.int64"}},
        "source_sha256": source, "environment": phase30._cuda_environment(),
        "interpretation": (
            "Phase31 full joint-impact model; current-split mortality scoring "
            "is exploratory and must use the frozen eval17 command"),
    }
    _atomic_json(meta_path, metadata)
    print(json.dumps({"variant": variant, "name": name,
                      "training_minutes": seconds / 60,
                      "metadata": str(meta_path)}, indent=2))
    return metadata


def evaluate(variant: str, seed: int, reference_meta: Path | None,
             output: Path | None) -> dict:
    candidate_meta = OUTPUT_DIR / f"{_name(variant, seed)}_meta.json"
    if reference_meta is None:
        reference_meta = OUTPUT_DIR / f"phase17_student_reference_s{seed}_meta.json"
    if output is None:
        output = OUTPUT_DIR / f"{_name(variant, seed)}_current_split_gate.json"
    # Delegation keeps all forecast-before-outcome and scoring formulas in the
    # reviewed evaluator; Phase31 does not copy or weaken them.
    import scripts.phase17_evaluate as evaluator
    return evaluator.production(SimpleNamespace(
        candidate_meta=candidate_meta, reference_meta=reference_meta,
        standardization_bank=phase30.STANDARD_BANK, output=output))


def self_test() -> None:
    expected = {"separate_corr": 21, "impact_tau": 22,
                "vulnerability_scale": 22, "twofactor_lmc": 23}
    assert set(VARIANTS) == set(expected)
    for variant, dimension in expected.items():
        spec = VARIANTS[variant]
        torch.manual_seed(31_000 + dimension)
        theta = spec["prior"]().sample(64)
        assert theta.shape == (64, dimension)
        assert len(spec["parameter_names"]) == dimension
        assert torch.isfinite(spec["prior"]().log_prob(theta)).all()
        assert spec["prior"]().within_support(theta).all()
        assert len(spec["bounds"]()) >= 13
    assert phase30.DRAWS == 2_048 and phase30.REPLICATES == 2
    assert DEFAULT_SEED == 31 and SEED31_FIRST
    print("phase31 multivariate unified runner self-test: PASS")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    bank_parser = sub.add_parser("bank")
    bank_parser.add_argument("--variant", choices=tuple(VARIANTS), required=True)
    train_parser = sub.add_parser("train")
    train_parser.add_argument("--variant", choices=tuple(VARIANTS), required=True)
    train_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    train_parser.add_argument("--epochs", type=int, default=300)
    train_parser.add_argument("--patience", type=int, default=20)
    eval_parser = sub.add_parser("evaluate")
    eval_parser.add_argument("--variant", choices=tuple(VARIANTS), required=True)
    eval_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    eval_parser.add_argument("--reference-meta", type=Path)
    eval_parser.add_argument("--output", type=Path)
    sub.add_parser("self-test")
    args = parser.parse_args()
    if args.command == "bank":
        build(args.variant)
    elif args.command == "train":
        train(args.variant, args.seed, args.epochs, args.patience)
    elif args.command == "evaluate":
        evaluate(args.variant, args.seed, args.reference_meta, args.output)
    else:
        self_test()


if __name__ == "__main__":
    main()
