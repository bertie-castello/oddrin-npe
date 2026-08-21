#!/usr/bin/env python3
"""Build/train the active-R threshold-ordering alternative ablation.

This is an isolated current-split workflow.  It never evaluates test outcomes.
Production has two explicit steps::

    .venv/bin/python scripts/phase22_active_r_threshold.py bank \
        --sim-device cuda
    ODDRIN_TRAIN_DEVICE=cuda .venv/bin/python \
        scripts/phase22_active_r_threshold.py train \
        --sim-device cuda --seed 31 --name phase22_active_r_threshold_s31

``bank`` builds 61,440 prior-predictive rows over all 170 events on CUDA.
``train`` fits the current 113-event NPE, passes simulation-only learning and
context-dependence gates, then and only then reads the 113 training outcomes.
It persists two independent 2,048-row *joint raw integer* forecasts over all
events.  Test outcomes remain sealed for the separate strict proper-score
evaluator.

The candidate is always labelled ``alternative_ablation``.  It is not a
thesis correction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from npe_oddrin.active_r_threshold22 import (
    ActiveRThresholdStudentTPrior, ActiveRThresholdStudentTSimulator,
    CANDIDATE_CLASSIFICATION, SCHEMA as FORMULA_SCHEMA,
    randomized_sbc_ranks,
)
from npe_oddrin.config import (
    CACHE_DIR, OUTPUT_DIR, PARAM_NAMES, UNIFORM_BOUNDS, resolve_train_device,
)
from npe_oddrin.data import Event, load_events_cached
from npe_oddrin.eval17 import bank_chunk_manifest
from npe_oddrin.flows import ParamTransform
from npe_oddrin.npe import NPEModel, save_model, train_npe
from npe_oddrin.robust_sim import NU_MAX, NU_MIN
from npe_oddrin.simbank import CHUNK, build as build_bank, load as load_bank


PIPELINE_SCHEMA = "phase22-active-r-threshold-current-split-v1"
BANK_PLAN_SCHEMA = "phase22-active-r-threshold-bank-plan-v1"
FORECAST_SCHEMA = "phase22-active-r-threshold-forecast-v1"
BANK_ROWS = 61_440
BANK_CHUNKS = BANK_ROWS // CHUNK
BANK_BATCH = 1_024
BANK_SEED0 = 22_100_001
TRAIN_SEED_OFFSET = 1_000_003
CONTEXT_SEED_OFFSET = 2_000_003
POSTERIOR_SEED0 = 22_500_001
PREDICTIVE_SEED0 = 22_600_001
SBC_THETA_SEED0 = 22_700_001
SBC_SIMULATOR_SEED0 = 22_800_001
SBC_POSTERIOR_SEED0 = 22_900_001
SBC_TIE_SEED0 = 23_000_001
SBC_POSTERIOR_SEED_STRIDE = 1_009
SBC_OBSERVATIONS = 32
SBC_DRAWS = 256
REPLICATE_SEED_STRIDE = 100_003
PREDICTIVE_REPLICATES = 2
DRAWS_PER_REPLICATE = 2_048
EXPECTED_EVENTS = 170
EXPECTED_POLYGONS = 1_225
EXPECTED_TRAIN_EVENTS = 113
DEFAULT_BANK = CACHE_DIR / "simbank_active_r_threshold_t"
DEFAULT_STANDARDIZATION_BANK = CACHE_DIR / "simbank_t"
EXPECTED_LAYOUT_SHA256 = (
    "02e775a6654a414d0b955582bc130b609fbfc922f019ff33d4f8775015b2f2f0")
EXPECTED_STANDARDIZATION_MANIFEST_SHA256 = (
    "d71e0c7eceec7d1c029d36b482b363fffc733f673d965e12b0add1767dfe1885")


def _sha_path(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_sha(value) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _tensor_sha(value: torch.Tensor) -> str:
    array = value.detach().cpu().contiguous().numpy()
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(json.dumps(array.shape).encode("ascii"))
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n"); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


def _atomic_torch(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def _source_record() -> dict:
    root = Path(__file__).resolve().parents[1]
    dissertation = root.parent
    paths = {
        "NPE/npe_oddrin/active_r_threshold22.py": (
            root / "npe_oddrin/active_r_threshold22.py"),
        "NPE/scripts/phase22_active_r_threshold.py": Path(__file__).resolve(),
        "NPE/npe_oddrin/simbank.py": root / "npe_oddrin/simbank.py",
        "NPE/npe_oddrin/simulator.py": root / "npe_oddrin/simulator.py",
        "NPE/npe_oddrin/robust_sim.py": root / "npe_oddrin/robust_sim.py",
        "NPE/npe_oddrin/priors.py": root / "npe_oddrin/priors.py",
        "NPE/npe_oddrin/grf.py": root / "npe_oddrin/grf.py",
        "NPE/npe_oddrin/npe.py": root / "npe_oddrin/npe.py",
        "NPE/npe_oddrin/embedding.py": root / "npe_oddrin/embedding.py",
        "NPE/npe_oddrin/summaries.py": root / "npe_oddrin/summaries.py",
        "NPE/npe_oddrin/flows.py": root / "npe_oddrin/flows.py",
        "NPE/npe_oddrin/config.py": root / "npe_oddrin/config.py",
        "NPE/npe_oddrin/data.py": root / "npe_oddrin/data.py",
        "NPE/npe_oddrin/eval17.py": root / "npe_oddrin/eval17.py",
        "NPE/PHASE17_EXPERIMENT_REGISTRY.md": (
            root / "PHASE17_EXPERIMENT_REGISTRY.md"),
        "ODDRIN/RCode/Model.R": dissertation / "ODDRIN/RCode/Model.R",
        "ODDRIN/RCode/ODDobj.R": dissertation / "ODDRIN/RCode/ODDobj.R",
    }
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Phase22 source bundle is incomplete: {missing}")
    return {name: _sha_path(path) for name, path in paths.items()}


def _redacted_design(outcome_events) -> list[Event]:
    """Construct new design objects without reading numeric outcome fields."""

    events = []
    for event in outcome_events:
        n_poly = len(event.poly_cell_idx)
        events.append(Event(
            event_id=event.event_id, name=event.name, flag=event.flag,
            pop=event.pop, covs=event.covs, haz_mmi=event.haz_mmi,
            night=event.night, first_haz=event.first_haz,
            first_haz_night=event.first_haz_night,
            exposed_idx=event.exposed_idx, nrow=event.nrow, ncol=event.ncol,
            total_mort=float("nan"),
            poly_obs=torch.full((n_poly,), torch.nan, dtype=event.pop.dtype),
            poly_cell_idx=event.poly_cell_idx, poly_empty=event.poly_empty))
    if any(not np.isnan(event.total_mort)
           or bool(torch.isfinite(event.poly_obs).any()) for event in events):
        raise RuntimeError("Phase22 design redaction failed")
    return events


def _layout(events) -> dict:
    value = {
        "event_names": [event.name for event in events],
        "event_ids": [int(event.event_id) for event in events],
        "event_flags": [event.flag for event in events],
        "polygons_per_event": [int(event.n_poly) for event in events],
    }
    if len(value["event_ids"]) != EXPECTED_EVENTS \
            or len(set(value["event_ids"])) != EXPECTED_EVENTS \
            or value["event_flags"].count("Train") != EXPECTED_TRAIN_EVENTS \
            or value["event_flags"].count("Test") != 57 \
            or sum(value["polygons_per_event"]) != EXPECTED_POLYGONS:
        raise RuntimeError("Phase22 event/polygon layout is not the frozen split")
    if _json_sha(value) != EXPECTED_LAYOUT_SHA256:
        raise RuntimeError("Phase22 current-split semantic layout hash changed")
    return value


def _chunk_manifest(bank_dir: Path, *, require_complete: bool) -> dict:
    directory = bank_dir.expanduser().resolve()
    files = sorted(directory.glob("chunk_*.pt"))
    expected = [f"chunk_{index:04d}.pt" for index in range(len(files))]
    if [path.name for path in files] != expected:
        raise RuntimeError("Phase22 bank chunks are not contiguous from zero")
    if require_complete and len(files) != BANK_CHUNKS:
        raise RuntimeError(
            f"Phase22 bank requires {BANK_CHUNKS} chunks, found {len(files)}")
    records = [{"name": path.name, "bytes": path.stat().st_size,
                "sha256": _sha_path(path)} for path in files]
    return {
        "directory": str(directory), "n_chunks": len(files),
        "n_rows": len(files) * CHUNK, "records": records,
        "manifest_sha256": _json_sha(records),
    }


def _validate_chunk_payloads(bank_dir: Path, layout: dict) -> dict:
    theta_hash, total_hash, poly_hash = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
    rows = 0
    for index, path in enumerate(sorted(bank_dir.glob("chunk_*.pt"))):
        raw = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(raw, dict) or set(raw) != {"theta", "total", "poly"}:
            raise RuntimeError(f"invalid Phase22 chunk schema: {path}")
        shapes = {"theta": (CHUNK, 13), "total": (CHUNK, EXPECTED_EVENTS),
                  "poly": (CHUNK, EXPECTED_POLYGONS)}
        for key, shape in shapes.items():
            value = raw[key]
            if tuple(value.shape) != shape or not bool(torch.isfinite(value).all()):
                raise RuntimeError(f"Phase22 chunk {index} invalid {key}")
            array = value.detach().cpu().contiguous().numpy()
            {"theta": theta_hash, "total": total_hash,
             "poly": poly_hash}[key].update(memoryview(array).cast("B"))
        rows += CHUNK
    if rows != BANK_ROWS:
        raise RuntimeError("Phase22 bank payload validation did not consume 61,440 rows")
    return {
        "rows": rows, "theta_raw_bytes_sha256": theta_hash.hexdigest(),
        "total_raw_bytes_sha256": total_hash.hexdigest(),
        "poly_raw_bytes_sha256": poly_hash.hexdigest(),
        "layout_sha256": _json_sha(layout),
    }


def _cuda_environment(device: torch.device) -> dict:
    return {
        "python": platform.python_version(), "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "device": str(device), "gpu": torch.cuda.get_device_name(device),
    }


def _finish_interrupted_bank_pair(
        bank_dir: Path, simulator: ActiveRThresholdStudentTSimulator,
        prior: ActiveRThresholdStudentTPrior, n_chunks: int,
) -> bool:
    """Recover the second half of an interrupted 1,024-row bank pass.

    ``simbank.build`` seeds once per 1,024-row pass and writes two 512-row
    chunks. Blindly resuming from an odd number of chunks would seed at the odd
    chunk index and silently make the bank depend on when it was stopped.
    Replay the whole pass, verify its existing first half bit-for-bit, and
    atomically persist only the missing half. A platform/RNG mismatch fails
    closed without overwriting the reviewed chunk.
    """

    if n_chunks % 2 == 0:
        return False
    first_index = n_chunks - 1
    first_path = bank_dir / f"chunk_{first_index:04d}.pt"
    existing = torch.load(first_path, map_location="cpu", weights_only=True)
    torch.manual_seed(BANK_SEED0 + first_index)
    theta = prior.sample(BANK_BATCH)
    simulated = simulator.simulate(theta, subset="All")
    replay = {"theta": theta.cpu(), "total": simulated["total"],
              "poly": simulated["poly"]}
    if not isinstance(existing, dict) or set(existing) != set(replay):
        raise RuntimeError("Phase22 interrupted first chunk has invalid schema")
    for key in ("theta", "total", "poly"):
        if not torch.equal(existing[key], replay[key][:CHUNK]):
            raise RuntimeError(
                "Phase22 interrupted bank pass cannot be replayed bit-exact; "
                f"existing {first_path.name} differs for {key}")
    second = {key: value[CHUNK:2 * CHUNK] for key, value in replay.items()}
    _atomic_torch(bank_dir / f"chunk_{first_index + 1:04d}.pt", second)
    return True


def production_bank(args) -> dict:
    if args.target != BANK_ROWS or args.batch != BANK_BATCH:
        raise ValueError("Phase22 bank is frozen at 61,440 rows and batch 1,024")
    if args.sim_device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Phase22 production bank requires explicit CUDA")
    bank_dir = args.bank_dir.expanduser().resolve()
    bank_dir.mkdir(parents=True, exist_ok=True)
    plan_path = bank_dir / "phase22_bank_manifest.json"
    outcome_events = load_events_cached()
    events = _redacted_design(outcome_events)
    del outcome_events
    layout = _layout(events)
    source = _source_record()
    source_bundle = _json_sha(source)
    generation_environment = _cuda_environment(torch.device("cuda"))
    planned = {
        "schema": BANK_PLAN_SCHEMA, "status": "planned",
        "candidate_classification": CANDIDATE_CLASSIFICATION,
        "interpretation": "alternative ablation; never a thesis correction",
        "formula_schema": FORMULA_SCHEMA, "target_rows": BANK_ROWS,
        "chunk_rows": CHUNK, "batch_rows": BANK_BATCH,
        "bank_seed0": BANK_SEED0, "subset": "All",
        "layout": layout, "layout_sha256": _json_sha(layout),
        "source_sha256": source, "source_bundle_sha256": source_bundle,
        "generation_environment": generation_environment,
        "outcome_firewall": {
            "outcome_bearing_legacy_objects_deserialized": True,
            "numeric_outcome_attributes_directly_referenced": False,
            "fresh_design_objects_have_nan_outcomes": True,
            "test_outcomes_accessed_or_scored": False,
        },
    }
    existing_chunks = sorted(bank_dir.glob("chunk_*.pt"))
    if plan_path.exists():
        previous = json.loads(plan_path.read_text())
        for key in ("schema", "candidate_classification", "formula_schema",
                    "target_rows", "chunk_rows", "batch_rows", "bank_seed0",
                    "layout_sha256", "source_bundle_sha256",
                    "generation_environment"):
            if previous.get(key) != planned.get(key):
                raise RuntimeError(f"Phase22 bank resume plan drift at {key}")
    elif existing_chunks:
        raise RuntimeError("unprovenanced Phase22 chunks exist without a bank plan")
    else:
        _atomic_json(plan_path, planned)

    # Check contiguity before the generic len(files)-based resume logic can
    # choose an index. Gaps must never cause a later reviewed chunk to be
    # overwritten.
    partial_manifest = _chunk_manifest(bank_dir, require_complete=False)
    if partial_manifest["n_chunks"] > BANK_CHUNKS:
        raise RuntimeError("Phase22 bank has more chunks than the frozen target")
    simulator = ActiveRThresholdStudentTSimulator(events, device=args.sim_device)
    if simulator.device.type != "cuda":
        raise RuntimeError("Phase22 simulator did not resolve to CUDA")
    prior = ActiveRThresholdStudentTPrior()
    _finish_interrupted_bank_pair(
        bank_dir, simulator, prior, partial_manifest["n_chunks"])
    build_bank(BANK_ROWS, events, batch=BANK_BATCH, seed0=BANK_SEED0,
               sim=simulator, prior=prior,
               bank_dir=bank_dir)
    manifest = _chunk_manifest(bank_dir, require_complete=True)
    payload = _validate_chunk_payloads(bank_dir, layout)
    completed = {
        **planned, "status": "complete", "chunk_manifest": manifest,
        "payload_validation": payload,
        "environment": generation_environment,
        "completed_without_real_outcome_use": True,
    }
    _atomic_json(plan_path, completed)
    print(json.dumps({"bank": str(bank_dir), "rows": manifest["n_rows"],
                      "manifest_sha256": manifest["manifest_sha256"],
                      "plan": str(plan_path)}, indent=2))
    return completed


def _load_verified_training_bank(bank_dir: Path, layout: dict) -> tuple[dict, dict]:
    plan_path = bank_dir / "phase22_bank_manifest.json"
    if not plan_path.is_file():
        raise FileNotFoundError("Phase22 bank plan is absent")
    plan = json.loads(plan_path.read_text())
    if plan.get("schema") != BANK_PLAN_SCHEMA or plan.get("status") != "complete" \
            or plan.get("candidate_classification") != CANDIDATE_CLASSIFICATION \
            or plan.get("formula_schema") != FORMULA_SCHEMA \
            or plan.get("target_rows") != BANK_ROWS \
            or plan.get("chunk_rows") != CHUNK \
            or plan.get("batch_rows") != BANK_BATCH \
            or plan.get("bank_seed0") != BANK_SEED0 \
            or plan.get("subset") != "All" \
            or plan.get("layout_sha256") != _json_sha(layout) \
            or not isinstance(plan.get("generation_environment"), dict) \
            or not str(plan["generation_environment"].get(
                "device", "")).startswith("cuda") \
            or plan.get("environment") != plan.get("generation_environment") \
            or plan.get("completed_without_real_outcome_use") is not True:
        raise RuntimeError("Phase22 bank plan identity/layout mismatch")
    source = _source_record()
    if plan.get("source_bundle_sha256") != _json_sha(source) \
            or plan.get("source_sha256") != source:
        raise RuntimeError("Phase22 bank source bundle changed after generation")
    manifest = _chunk_manifest(bank_dir, require_complete=True)
    if plan.get("chunk_manifest", {}).get("manifest_sha256") \
            != manifest["manifest_sha256"]:
        raise RuntimeError("Phase22 bank chunks changed after completion")
    bank = load_bank(BANK_ROWS, bank_dir=bank_dir)
    shapes = {"theta": (BANK_ROWS, 13), "total": (BANK_ROWS, EXPECTED_EVENTS),
              "poly": (BANK_ROWS, EXPECTED_POLYGONS)}
    for key, shape in shapes.items():
        if tuple(bank[key].shape) != shape or not bool(torch.isfinite(bank[key]).all()):
            raise RuntimeError(f"loaded Phase22 bank has invalid {key}")
    return bank, {"plan_path": str(plan_path),
                  "plan_sha256": _sha_path(plan_path), **manifest}


def _validation_indices(n_rows: int, split_seed: int) -> torch.Tensor:
    """Reconstruct exactly the validation partition used by ``train_npe``."""

    if n_rows < 10:
        raise ValueError("Phase22 validation reconstruction needs >=10 rows")
    generator = torch.Generator().manual_seed(split_seed)
    permutation = torch.randperm(n_rows, generator=generator)
    return permutation[:int(n_rows * 0.1)]


@torch.no_grad()
def _context_dependence_gate(model: NPEModel, theta: torch.Tensor,
                             polygon: torch.Tensor, total: torch.Tensor, *,
                             split_seed: int, permutation_seed: int) -> dict:
    validation = _validation_indices(len(theta), split_seed)
    generator = torch.Generator().manual_seed(permutation_seed)
    rows = validation[torch.randperm(
        len(validation), generator=generator)[:min(512, len(validation))]]
    mismatched = rows.roll(1)
    if bool((rows == mismatched).any()):
        raise RuntimeError("Phase22 context mismatch has a fixed point")
    correct = float(-model.log_prob(theta[rows], polygon[rows], total[rows]).mean())
    wrong = float(-model.log_prob(
        theta[rows], polygon[mismatched], total[mismatched]).mean())
    margin = wrong - correct
    return {
        "rows": len(rows), "split_seed": split_seed,
        "permutation_seed": permutation_seed,
        "validation_rows": len(validation),
        "validation_index_sha256": _tensor_sha(validation),
        "row_sha256": _tensor_sha(rows),
        "correct_context_nll": correct, "mismatched_context_nll": wrong,
        "margin": margin, "required_margin": 0.01,
        "passed": bool(np.isfinite(margin) and margin >= 0.01),
    }


@torch.no_grad()
def _simulation_sbc_gate(
        model: NPEModel, simulator: ActiveRThresholdStudentTSimulator,
        *, replicate_seed: int,
) -> dict:
    """Fresh simulation-based gross-calibration gate before real conditioning."""

    theta_seed = SBC_THETA_SEED0 + replicate_seed
    simulator_seed = SBC_SIMULATOR_SEED0 + replicate_seed
    posterior_seed_first = SBC_POSTERIOR_SEED0 + replicate_seed
    tie_seed = SBC_TIE_SEED0 + replicate_seed
    torch.manual_seed(theta_seed)
    truth = ActiveRThresholdStudentTPrior().sample(SBC_OBSERVATIONS)
    observation = simulator.simulate(
        truth, subset="Train", seed=simulator_seed, log_scale=True)
    posterior, posterior_seeds = [], []
    for row in range(SBC_OBSERVATIONS):
        seed = posterior_seed_first + row * SBC_POSTERIOR_SEED_STRIDE
        posterior_seeds.append(seed)
        torch.manual_seed(seed)
        draws = model.sample(
            SBC_DRAWS, observation["poly"][row:row + 1],
            observation["total"][row:row + 1])
        posterior.append(draws.detach().cpu())
    posterior = torch.stack(posterior)
    support = torch.stack([
        torch.isfinite(ActiveRThresholdStudentTPrior().log_prob(row))
        for row in posterior])
    tie_generator = torch.Generator().manual_seed(tie_seed)
    rank = randomized_sbc_ranks(
        posterior, truth, tie_generator=tie_generator)
    lower = posterior.quantile(0.05, dim=1)
    upper = posterior.quantile(0.95, dim=1)
    covered = (truth >= lower) & (truth <= upper)
    posterior_sd = posterior.std(1, unbiased=False)
    posterior_median = posterior.median(1).values
    parameter_names = list(PARAM_NAMES) + ["nu"]
    rows = []
    for parameter, name in enumerate(parameter_names):
        rank_value = rank[:, parameter]
        occupied = int(torch.unique(torch.clamp(
            (rank_value * 10).floor().to(torch.long), 0, 9)).numel())
        rows.append({
            "parameter": name,
            "coverage90": float(covered[:, parameter].float().mean()),
            "rank_mean": float(rank_value.mean()),
            "rank_sd": float(rank_value.std(unbiased=False)),
            "occupied_rank_deciles": occupied,
            "median_posterior_sd": float(posterior_sd[:, parameter].median()),
            "median_absolute_error": float((
                posterior_median[:, parameter] - truth[:, parameter]
            ).abs().median()),
        })
    coverage = [row["coverage90"] for row in rows]
    rank_mean = [row["rank_mean"] for row in rows]
    rank_sd = [row["rank_sd"] for row in rows]
    occupied = [row["occupied_rank_deciles"] for row in rows]
    dispersion = [row["median_posterior_sd"] for row in rows]
    thresholds = {
        "minimum_parameter_coverage90": 0.50,
        "minimum_mean_coverage90": 0.75,
        "rank_mean_interval": [0.20, 0.80],
        "minimum_rank_sd": 0.10,
        "minimum_occupied_rank_deciles": 3,
        "minimum_median_posterior_sd": 1e-4,
    }
    stream_values = [theta_seed, simulator_seed, tie_seed, *posterior_seeds]
    gates = {
        "all_values_finite_and_within_prior_support": bool(
            torch.isfinite(posterior).all() and torch.isfinite(rank).all()
            and support.all()),
        "all_rng_stream_seeds_distinct": len(stream_values) == len(
            set(stream_values)),
        "minimum_parameter_coverage90_at_least_0.50": (
            min(coverage) >= thresholds["minimum_parameter_coverage90"]),
        "mean_parameter_coverage90_at_least_0.75": (
            float(np.mean(coverage)) >= thresholds["minimum_mean_coverage90"]),
        "every_rank_mean_in_0.20_0.80": all(
            thresholds["rank_mean_interval"][0] <= value
            <= thresholds["rank_mean_interval"][1] for value in rank_mean),
        "every_rank_sd_at_least_0.10": min(rank_sd)
        >= thresholds["minimum_rank_sd"],
        "every_parameter_occupies_at_least_3_rank_deciles": min(occupied)
        >= thresholds["minimum_occupied_rank_deciles"],
        "every_median_posterior_sd_at_least_1e-4": min(dispersion)
        >= thresholds["minimum_median_posterior_sd"],
    }
    return {
        "status": "simulation_only_gross_calibration_gate",
        "purpose": (
            "hard-fail obvious amortized-posterior collapse; thresholds are "
            "not a claim of exact calibration and are not tuned on outcomes"),
        "observations": SBC_OBSERVATIONS,
        "posterior_draws_each": SBC_DRAWS,
        "parameters": rows, "thresholds": thresholds, "gates": gates,
        "passed": bool(all(gates.values())),
        "seeds": {
            "theta": theta_seed, "simulator": simulator_seed,
            "posterior_first": posterior_seed_first,
            "posterior_stride": SBC_POSTERIOR_SEED_STRIDE,
            "posterior_all_sha256": _json_sha(posterior_seeds),
            "tie": tie_seed,
        },
        "artifacts_not_persisted": True,
        "truth_sha256": _tensor_sha(truth),
        "rank_sha256": _tensor_sha(rank),
    }


def _train_outcomes_only(outcome_events) -> tuple[torch.Tensor, torch.Tensor]:
    # Conditional expressions ensure no numeric Test attribute is evaluated.
    total = torch.tensor([event.total_mort for event in outcome_events
                          if event.flag == "Train"], dtype=torch.float32)
    polygons = torch.cat([event.poly_obs.detach().cpu() for event in outcome_events
                          if event.flag == "Train"]).to(torch.float32)
    if tuple(total.shape) != (EXPECTED_TRAIN_EVENTS,) or len(polygons) != 576 \
            or not bool(torch.isfinite(total).all()) \
            or not bool(torch.isfinite(polygons).all()) \
            or bool((total < 0).any()) or bool((polygons < 0).any()):
        raise RuntimeError("Phase22 train-only conditioning outcomes are invalid")
    if not torch.equal(total, total.round()) or not torch.equal(
            polygons, polygons.round()):
        raise RuntimeError("Phase22 conditioning outcomes are not integer counts")
    return total, polygons


def _baseline_standardization_manifest(path: Path) -> dict:
    # eval17's loader deliberately reads no observed dataset fields.
    value = bank_chunk_manifest(path)
    if value["manifest_sha256"] != EXPECTED_STANDARDIZATION_MANIFEST_SHA256:
        raise RuntimeError(
            "Phase22 proper-score standardization bank differs from the "
            "reviewed Student-t reference bank")
    records = value["records"]
    return {
        "directory": value["directory"], "n_rows": BANK_ROWS,
        "n_chunks": len(records), "manifest_sha256": value["manifest_sha256"],
        "records": records,
        "role": "frozen Student-t bank used only for paired score standardization",
    }


def _ensure_new(paths: list[Path]) -> None:
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        raise FileExistsError(f"Phase22 refuses to overwrite artifacts: {existing}")


def production_train(args) -> dict:
    if args.max_sims != BANK_ROWS or args.predictive_replicates != 2 \
            or args.draws_per_replicate != DRAWS_PER_REPLICATE:
        raise ValueError("Phase22 production is frozen at 61,440 and 2x2,048")
    if args.sim_device != "cuda" or not torch.cuda.is_available() \
            or resolve_train_device().type != "cuda":
        raise RuntimeError(
            "Phase22 production requires explicit CUDA simulation and training")
    name = args.name or f"phase22_active_r_threshold_s{args.seed}"
    output_dir = args.output_dir.expanduser().resolve()
    bank_dir = args.bank_dir.expanduser().resolve()
    checkpoint_path = CACHE_DIR / f"{name}.pt"
    pre_real_path = output_dir / f"{name}_pre_real_gate.json"
    posterior_path = output_dir / f"{name}_posterior.pt"
    count_path = output_dir / f"{name}_predictive_counts.pt"
    meta_path = output_dir / f"{name}_meta.json"
    _ensure_new([checkpoint_path, pre_real_path, posterior_path,
                 count_path, meta_path])

    # Legacy outcomes are present in memory because of the project loader, but
    # no numeric outcome attribute is referenced before the two gates below.
    outcome_events = load_events_cached()
    events = _redacted_design(outcome_events)
    layout = _layout(events)
    layout_sha = _json_sha(layout)
    bank, training_manifest = _load_verified_training_bank(bank_dir, layout)
    source_at_start = _source_record()
    score_standardization = _baseline_standardization_manifest(
        args.standardization_bank.expanduser().resolve())
    train_event = torch.tensor([event.flag == "Train" for event in events])
    simulator = ActiveRThresholdStudentTSimulator(events, device=args.sim_device)
    train_polygon = train_event[simulator.poly_event_index("All")]
    if int(train_event.sum()) != EXPECTED_TRAIN_EVENTS \
            or int(train_polygon.sum()) != 576:
        raise RuntimeError("Phase22 training axes disagree with frozen split")

    bounds = {**UNIFORM_BOUNDS, 12: (NU_MIN, NU_MAX)}
    init_seed = int(args.seed)
    train_seed = int(args.seed) + TRAIN_SEED_OFFSET
    torch.manual_seed(init_seed)
    model = NPEModel(
        events, subset="Train", use_poly=True, dim=13,
        transform=ParamTransform(13, bounds))
    started = time.time()
    history = train_npe(
        model, bank["theta"], bank["poly"][:, train_polygon],
        bank["total"][:, train_event], max_epochs=args.epochs,
        patience=args.patience, seed=train_seed)
    train_seconds = time.time() - started
    first_validation = float(history["val"][0])
    best_validation = float(history["best_val"])
    learning = {
        "first_validation_nll": first_validation,
        "best_validation_nll": best_validation,
        "improvement": first_validation - best_validation,
        "minimum_improvement": 1e-4,
    }
    learning["passed"] = bool(
        np.isfinite(learning["improvement"])
        and learning["improvement"] >= learning["minimum_improvement"])
    context = _context_dependence_gate(
        model, bank["theta"], bank["poly"][:, train_polygon],
        bank["total"][:, train_event], split_seed=train_seed,
        permutation_seed=args.seed + CONTEXT_SEED_OFFSET)
    sbc = _simulation_sbc_gate(model, simulator, replicate_seed=args.seed)
    gates_passed = bool(
        learning["passed"] and context["passed"] and sbc["passed"])
    pre_real = {
        "schema": PIPELINE_SCHEMA, "candidate": name,
        "candidate_classification": CANDIDATE_CLASSIFICATION,
        "interpretation": "alternative ablation; never a thesis correction",
        "formula_schema": FORMULA_SCHEMA, "learning_gate": learning,
        "context_dependence_gate": context,
        "fresh_simulation_sbc_gate": sbc,
        "all_simulation_only_gates_passed": gates_passed,
        "layout_sha256": layout_sha,
        "training_bank_manifest_sha256": training_manifest["manifest_sha256"],
        "outcome_firewall": {
            "outcome_bearing_legacy_objects_deserialized": True,
            "numeric_outcome_attributes_directly_referenced_before_gates": False,
            "redacted_design_used_for_bank_model_and_simulator": True,
            "test_outcomes_accessed_or_scored": False,
        },
    }
    _atomic_json(pre_real_path, pre_real)
    if not gates_passed:
        raise RuntimeError(
            f"Phase22 simulation-only gates failed; real outcomes remain sealed: "
            f"{pre_real_path}")

    # Save the reviewed inference state before conditioning on any real value.
    checkpoint_meta = {
        "schema": PIPELINE_SCHEMA, "candidate": name,
        "candidate_classification": CANDIDATE_CLASSIFICATION,
        "variant": "active_r_threshold_ordering_student_t",
        "replicate_seed": args.seed, "formula_schema": FORMULA_SCHEMA,
        "layout_sha256": layout_sha, "n_sims": BANK_ROWS,
        "training_bank": training_manifest,
        "simulation_only_gates": {
            "learning": learning, "context": context,
            "fresh_simulation_sbc": sbc, "passed": True},
        "normalization": "simulation-training partition only (train_npe)",
        "seeds": {"model_initialization": init_seed,
                  "split_and_minibatches": train_seed,
                  "context_gate": args.seed + CONTEXT_SEED_OFFSET},
        "source_sha256": source_at_start,
        "source_bundle_sha256": _json_sha(source_at_start),
    }
    if _source_record() != source_at_start:
        raise RuntimeError("Phase22 source bundle changed during training")
    save_model(model, name, meta=checkpoint_meta)
    checkpoint_sha = _sha_path(checkpoint_path)

    # Only the 113 train labels are now referenced for posterior conditioning.
    total_count_train, polygon_count_train = _train_outcomes_only(outcome_events)
    log_total = torch.log(total_count_train + 10.0)
    log_polygon = torch.log(polygon_count_train + 10.0)
    posterior_rows, total_rows, polygon_rows, replicate_rows = [], [], [], []
    replicate_meta = []
    for replicate in range(PREDICTIVE_REPLICATES):
        posterior_seed = (POSTERIOR_SEED0 + args.seed
                          + replicate * REPLICATE_SEED_STRIDE)
        predictive_seed = (PREDICTIVE_SEED0 + args.seed
                           + replicate * REPLICATE_SEED_STRIDE)
        torch.manual_seed(posterior_seed)
        posterior = model.sample(
            DRAWS_PER_REPLICATE, log_polygon[None, :], log_total[None, :])
        if tuple(posterior.shape) != (DRAWS_PER_REPLICATE, 13) \
                or not bool(torch.isfinite(posterior).all()) \
                or not bool(torch.isfinite(
                    ActiveRThresholdStudentTPrior().log_prob(posterior)).all()):
            raise RuntimeError("Phase22 posterior is invalid or outside prior support")
        predictive = simulator.simulate(
            posterior, subset="All", seed=predictive_seed, log_scale=False)
        total = predictive["total"]
        polygon = predictive["poly"]
        if tuple(total.shape) != (DRAWS_PER_REPLICATE, EXPECTED_EVENTS) \
                or tuple(polygon.shape) != (DRAWS_PER_REPLICATE,
                                             EXPECTED_POLYGONS) \
                or not bool(torch.isfinite(total).all()) \
                or not bool(torch.isfinite(polygon).all()) \
                or bool((total < 0).any()) or bool((polygon < 0).any()) \
                or not torch.equal(total, total.round()) \
                or not torch.equal(polygon, polygon.round()):
            raise RuntimeError("Phase22 simulator did not return exact raw counts")
        posterior_rows.append(posterior.cpu())
        total_rows.append(total.to(torch.int64))
        polygon_rows.append(polygon.to(torch.int64))
        replicate_rows.append(torch.full(
            (DRAWS_PER_REPLICATE,), replicate, dtype=torch.int64))
        replicate_meta.append({
            "replicate": replicate, "draws": DRAWS_PER_REPLICATE,
            "posterior_seed": posterior_seed,
            "predictive_seed": predictive_seed,
        })
    posterior = torch.cat(posterior_rows)
    total_count = torch.cat(total_rows)
    polygon_count = torch.cat(polygon_rows)
    replicate = torch.cat(replicate_rows)
    if not (len(posterior) == len(total_count) == len(polygon_count) == 4096) \
            or not torch.equal(
                replicate, torch.arange(2).repeat_interleave(2048)):
        raise RuntimeError("Phase22 joint predictive replicate layout failed")
    source = _source_record()
    if source != source_at_start:
        raise RuntimeError("Phase22 source bundle changed during production run")

    # Atomic persistence is the firewall transition.  No train/test PPC or
    # proper-score routine is imported or called by this runner.
    _atomic_torch(posterior_path, {
        "posterior": posterior,
        "replicate": replicate,
        "parameter_order": [
            "sigma", "tau", "mu", "kappa", "b_PDens", "b_SHDI",
            "b_GNIc", "b_Vs30", "b_EQFreq", "b_night", "b_firsthaz",
            "b_night_x_firsthaz", "nu"],
    })
    _atomic_torch(count_path, {
        "total_count": total_count, "poly_count": polygon_count,
        "replicate": replicate,
    })
    artifacts = {
        "posterior": {"path": str(posterior_path),
                      "sha256": _sha_path(posterior_path),
                      "shape": list(posterior.shape), "dtype": str(posterior.dtype)},
        "predictive_counts": {"path": str(count_path),
                              "sha256": _sha_path(count_path),
                              "total_shape": list(total_count.shape),
                              "poly_shape": list(polygon_count.shape),
                              "dtype": "torch.int64"},
    }
    meta = {
        "schema": FORECAST_SCHEMA, "candidate": name,
        "candidate_classification": CANDIDATE_CLASSIFICATION,
        "interpretation": (
            "active-R threshold-ordering alternative ablation; this is never "
            "a correction to the thesis/Python whole-D threshold"),
        "variant": "active_r_threshold_ordering_student_t",
        "formula_schema": FORMULA_SCHEMA, "replicate_seed": args.seed,
        "parameter_dimension": 13, "parameter_prior": "unchanged Student-t prior",
        "layout": layout, "layout_sha256": layout_sha,
        # ``bank`` is intentionally the common baseline bank used by eval17
        # to standardize dependence features for both candidate/reference.
        "bank": score_standardization,
        "training_bank": training_manifest,
        "checkpoint": {"path": str(checkpoint_path),
                       "sha256": checkpoint_sha},
        "training": {"seconds": train_seconds,
                     "epochs_run": len(history["train"]),
                     "best_validation_nll": best_validation,
                     "device": str(resolve_train_device())},
        "simulation_only_gates": {
            "learning": learning, "context": context,
            "fresh_simulation_sbc": sbc, "passed": True},
        "predictive_replicates": replicate_meta,
        "joint_predictive_rows_paired": True,
        "raw_integer_joint_counts_used": True,
        "forecast_persisted_before_ppc": True,
        "ppc_or_proper_scores_computed_by_this_runner": False,
        "real_test_outcomes_accessed_or_scored": False,
        "real_train_outcomes_used_only_for_conditioning": True,
        "outcome_provenance": {
            "outcome_bearing_legacy_objects_deserialized": True,
            "fresh_design_objects_contained_only_nan_outcomes": True,
            "numeric_train_attributes_referenced_only_after_simulation_gates": True,
            "numeric_test_outcome_attributes_referenced_or_scored": False,
            "observed_vectors_called": False,
        },
        "simulation_device": str(simulator.device),
        "environment": _cuda_environment(simulator.device),
        "artifacts": artifacts, "source_sha256": source,
        "source_bundle_sha256": _json_sha(source),
        "evaluation_handoff": {
            "compatible_loader": "npe_oddrin.eval17.load_forecast_artifact",
            "strict_score_runner": "scripts/phase17_evaluate.py",
            "standardization_bank": score_standardization["directory"],
            "test_outcomes_must_not_be_loaded_until_candidate/reference "
            "forecast hashes and layouts validate": True,
        },
    }
    _atomic_json(meta_path, meta)
    print(json.dumps({
        "candidate": name, "classification": CANDIDATE_CLASSIFICATION,
        "training_minutes": train_seconds / 60,
        "predictive_counts_sha256": artifacts["predictive_counts"]["sha256"],
        "meta": str(meta_path),
        "test_outcomes_accessed_or_scored": False,
    }, indent=2))
    return meta


def self_test() -> None:
    import unittest
    from tests.test_active_r_threshold22 import ActiveRThreshold22Tests
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(
            ActiveRThreshold22Tests))
    raise SystemExit(0 if result.wasSuccessful() else 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    bank = subparsers.add_parser("bank")
    bank.add_argument("--bank-dir", type=Path, default=DEFAULT_BANK)
    bank.add_argument("--target", type=int, default=BANK_ROWS)
    bank.add_argument("--batch", type=int, default=BANK_BATCH)
    bank.add_argument("--sim-device", choices=("cpu", "cuda"), default="cuda")
    train = subparsers.add_parser("train")
    train.add_argument("--bank-dir", type=Path, default=DEFAULT_BANK)
    train.add_argument("--standardization-bank", type=Path,
                       default=DEFAULT_STANDARDIZATION_BANK)
    train.add_argument("--name")
    train.add_argument("--seed", type=int, required=True)
    train.add_argument("--max-sims", type=int, default=BANK_ROWS)
    train.add_argument("--epochs", type=int, default=300)
    train.add_argument("--patience", type=int, default=20)
    train.add_argument("--predictive-replicates", type=int,
                       default=PREDICTIVE_REPLICATES)
    train.add_argument("--draws-per-replicate", type=int,
                       default=DRAWS_PER_REPLICATE)
    train.add_argument("--sim-device", choices=("cpu", "cuda"), default="cuda")
    train.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    subparsers.add_parser("self-test")
    args = parser.parse_args()
    if args.command == "bank":
        production_bank(args)
    elif args.command == "train":
        production_train(args)
    else:
        self_test()


if __name__ == "__main__":
    main()
