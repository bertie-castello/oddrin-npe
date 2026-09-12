#!/usr/bin/env python3
"""Run observation-anchored multi-fidelity ACE on the 61,440 Gaussian bank.

The workflow is deliberately fail-closed.  Although the cached event objects
contain every split, held-out outcomes are not used by any computation until
the final predictive evaluation, after all release gates have passed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from oddrin_npe.core.config import (
    CACHE_DIR,
    MODEL_OUTPUT_DIR,
    UNIFORM_BOUNDS,
)
from oddrin_npe.core.data import load_events_cached, observed_vectors
from oddrin_npe.core.evaluation import score_mortality_predictions
from oddrin_npe.models import get_core_model
from oddrin_npe.simulation.bank import (
    CHUNK,
    size_of,
)
from oddrin_npe.simulation.bank import (
    load as load_bank,
)
from oddrin_npe.strategies import ace_multifidelity, npe
from oddrin_npe.strategies.ace_multifidelity import (
    AnchoredCostEnsemble,
    LabelComponent,
    beta_validation_failures,
    beta_validation_record,
    combine_importance_results,
    compute_anchor_labels,
    deterministic_mixture_weights,
    device_prior_log_prob,
    gumbel_topk,
    importance_failures,
    importance_replicate_stability,
    predict_anchor_cost,
    save_model,
    select_largest_contiguous_beta,
    simulate_anchor_labels,
    systematic_resample_shuffled,
    tensor_sha256,
    train_anchor_residual,
    train_global_amortiser,
    uncertainty_aware_indices,
)
from oddrin_npe.simulation.paired_bank import (
    build_pair_bank,
    load_pair_bank,
)

from oddrin_npe.core.conditioning import renumber_events

SCHEMA = "gaussian_observation_anchored_multifidelity_ace_v1"


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _write_json(path: Path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(_jsonable(value), indent=2, sort_keys=True))
    temporary.replace(path)


def _torch_save(value, path: Path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _stage(metadata: dict, path: Path, name: str, **values):
    metadata["stage"] = name
    metadata.setdefault("timeline", []).append({
        "stage": name,
        "utc": datetime.now(timezone.utc).isoformat(),
        **values,
    })
    _write_json(path, metadata)
    print(f"\n=== {name} ===", flush=True)


def _label_metadata(labels: dict) -> dict:
    return {key: value for key, value in labels.items()
            if not isinstance(value, torch.Tensor)}


def _average_independent_labels(estimates: list[dict]) -> dict:
    """Average unbiased CRPS estimates and propagate independent MC error."""
    if len(estimates) < 2:
        raise ValueError("at least two independent label estimates are required")
    cost = torch.stack([value["cost"] for value in estimates])
    per_event = torch.stack([value["per_event"] for value in estimates])
    cost_mc_se = torch.stack([value["cost_mc_se"] for value in estimates])
    if cost.ndim != 2 or per_event.ndim != 3:
        raise ValueError("independent label estimates have invalid shapes")
    return {
        "cost": cost.mean(dim=0),
        "per_event": per_event.mean(dim=0),
        "cost_mc_se": torch.sqrt((cost_mc_se ** 2).sum(dim=0)) / len(estimates),
        "n_theta": int(cost.shape[1]),
        "n_draws": int(sum(value["n_draws"] for value in estimates)),
        "n_draws_per_replicate": [
            int(value["n_draws"]) for value in estimates],
        "n_replicates": len(estimates),
        "n_simulations": int(sum(
            value["n_simulations"] for value in estimates)),
        "seed0": [int(value["seed0"]) for value in estimates],
        "chunk_seeds": [value["chunk_seeds"] for value in estimates],
        "aggregation": (
            "arithmetic mean of independent unbiased CRPS estimates; "
            "not represented as one pooled-draw CRPS"),
        "simulator_device": estimates[0]["simulator_device"],
        "score_device": estimates[0]["score_device"],
        "empty_polygon_policy": estimates[0]["empty_polygon_policy"],
    }


def _direct_agreement_record(first: dict, second: dict, label: str):
    """Require two direct-simulation streams to resolve the local signal."""
    zeros = np.zeros(len(first["cost"]), dtype=float)
    forward = beta_validation_record(
        first["cost"].numpy(), second["cost"].numpy(), zeros, beta=1.0)
    reverse = beta_validation_record(
        second["cost"].numpy(), first["cost"].numpy(), zeros, beta=1.0)
    for key in list(forward):
        if key.startswith("beta_"):
            forward.pop(key)
    failures = []
    for metric in ("pearson_r", "spearman_r"):
        if not np.isfinite(forward[metric]) or forward[metric] < 0.95:
            failures.append(
                f"{label}: direct/direct {metric} "
                f"{forward[metric]:.4f} < 0.95")
    if forward["affine_nrmse"] > 0.25:
        failures.append(
            f"{label}: direct/direct affine NRMSE "
            f"{forward['affine_nrmse']:.4f} > 0.25")
    for direction, slope in (("forward", forward["slope"]),
                             ("reverse", reverse["slope"])):
        if not 0.90 <= slope <= 1.10:
            failures.append(
                f"{label}: direct/direct {direction} slope {slope:.4f} "
                "outside [0.90,1.10]")
    forward.update(
        reverse_slope=reverse["slope"], gate_passed=not failures,
        failures=failures)
    return forward, failures


def _beta_validation_draws(base_draws: int, beta: float) -> int:
    """Power-of-two J schedule calibrated at beta=0.1."""
    required = max(int(base_draws), math.ceil(base_draws * (beta / 0.1) ** 2))
    return 1 << (required - 1).bit_length()


def _sample_prior(prior, n: int, seed: int, dim=12) -> torch.Tensor:
    torch.manual_seed(int(seed))
    return prior.sample(int(n))[:, :dim].cpu()


@torch.no_grad()
def _sample_npe(model, poly_x_o, event_x_o, n: int, *, device, seed: int):
    torch.manual_seed(int(seed))
    model.to(device).eval()
    return model.sample(
        int(n), poly_x_o.to(device), event_x_o.to(device)).cpu()


def _candidate_pool(npe_model, prior, poly_x_o, event_x_o, n: int, *,
                    npe_fraction: float, device: str, seed: int):
    n_q = round(n * npe_fraction)
    n_prior = n - n_q
    if min(n_q, n_prior) < 1:
        raise ValueError("candidate pool needs both NPE and prior rows")
    q = _sample_npe(npe_model, poly_x_o, event_x_o, n_q,
                    device=device, seed=seed + 1)
    p = _sample_prior(prior, n_prior, seed + 2)
    theta = torch.cat((q, p))
    component = torch.cat((torch.ones(n_q, dtype=torch.int8),
                           torch.zeros(n_prior, dtype=torch.int8)))
    generator = torch.Generator().manual_seed(seed + 3)
    order = torch.randperm(n, generator=generator)
    return theta[order], component[order]


def _assert_unique_rows(theta: torch.Tensor, label: str):
    if torch.unique(theta, dim=0).shape[0] != len(theta):
        raise RuntimeError(f"{label} contains duplicate theta values")


def _row_byte_keys(theta: torch.Tensor) -> set[bytes]:
    return {row.detach().cpu().contiguous().numpy().tobytes() for row in theta}


def _prediction_record(model, theta, truth, poly_x_o, event_x_o, *,
                       device, label):
    mean, spread = predict_anchor_cost(
        model, theta, poly_x_o, event_x_o, device=device)
    record = beta_validation_record(
        truth["cost"].double().numpy(), mean, spread, beta=1.0,
        direct_mc_se=truth.get("cost_mc_se"))
    # These are cost-scale diagnostics, not a beta=1 release decision.
    for key in list(record):
        if key.startswith("beta_"):
            record.pop(key)
    failures = []
    for metric in ("pearson_r", "spearman_r"):
        if not np.isfinite(record[metric]) or record[metric] < 0.90:
            failures.append(f"{label}: {metric} {record[metric]:.4f} < 0.90")
    if record["affine_nrmse"] > 0.35:
        failures.append(
            f"{label}: affine NRMSE {record['affine_nrmse']:.4f} > 0.35")
    if not 0.90 <= record["slope"] <= 1.10:
        failures.append(
            f"{label}: slope {record['slope']:.4f} outside [0.90,1.10]")
    record.update(
        gate_passed=not failures, failures=failures,
        theta_sha256=tensor_sha256(theta),
        direct_cost=truth["cost"].tolist(),
        surrogate_cost=mean.tolist(), member_sd=spread.tolist(),
        label_generation=_label_metadata(truth))
    return record, failures


@torch.no_grad()
def _build_proposal_replicate(npe_model, cost_model, prior, poly_x_o,
                              event_x_o, n: int, *, npe_fraction: float,
                              device: str, seed: int, batch=4096):
    theta, component = _candidate_pool(
        npe_model, prior, poly_x_o, event_x_o, n,
        npe_fraction=npe_fraction, device=device, seed=seed)
    dev = torch.device(device)
    npe_model.to(dev).eval()
    cost_model.to(dev).eval()
    npe_context = npe_model.embedding(
        poly_x_o.to(dev), event_x_o.to(dev))[0]
    cost_context = cost_model.context(
        poly_x_o.to(dev), event_x_o.to(dev))
    log_q, log_prior, cost = [], [], []
    for lo in range(0, n, batch):
        current = theta[lo:lo + batch].to(dev)
        context = npe_context[None, :].expand(len(current), -1)
        log_q.append(npe_model.flow.log_prob(current, context).cpu())
        log_prior.append(device_prior_log_prob(
            current, UNIFORM_BOUNDS).cpu())
        members = cost_model.total_member_costs(current, cost_context)
        cost.append(members.mean(dim=1).cpu())
    output = {
        "theta": theta, "component": component,
        "log_q": torch.cat(log_q), "log_prior": torch.cat(log_prior),
        "cost": torch.cat(cost), "seed": int(seed),
        "theta_sha256": tensor_sha256(theta),
    }
    for key in ("log_q", "log_prior", "cost"):
        if not torch.isfinite(output[key]).all():
            raise RuntimeError(f"proposal has non-finite {key}")
    return output


def _weight_proposal(proposal: dict, beta: float):
    return deterministic_mixture_weights(
        proposal["theta"], proposal["component"], proposal["log_q"],
        proposal["log_prior"], proposal["cost"], beta)


def _posterior_region_theta(combined: dict, n: int, *, seed: int,
                            excluded_index: set[int] | None = None):
    eligible = torch.arange(len(combined["theta"]))
    if excluded_index:
        keep = torch.ones(len(eligible), dtype=torch.bool)
        keep[torch.tensor(sorted(excluded_index), dtype=torch.long)] = False
        eligible = eligible[keep]
    if len(eligible) < n:
        raise RuntimeError("too few unused proposal rows for direct validation")
    oversample = min(len(eligible), max(n * 4, n))
    local_candidates = gumbel_topk(
        combined["log_normalized_weight"][eligible], oversample, seed=seed)
    candidates = eligible[local_candidates]
    order = candidates[torch.argsort(combined["cost"][candidates])]
    positions = torch.linspace(0, len(order) - 1, n).round().long()
    selected = order[positions]
    if selected.unique().numel() != n:
        raise RuntimeError("posterior-region validation theta are not unique")
    return combined["theta"][selected], selected


def _posterior_summary(theta: torch.Tensor, names) -> dict:
    value = theta.double()
    quantiles = torch.quantile(value, torch.tensor([0.05, 0.5, 0.95],
                                                   dtype=value.dtype), dim=0)
    return {
        name: {"mean": float(value[:, index].mean()),
               "sd": float(value[:, index].std()),
               "q05": float(quantiles[0, index]),
               "median": float(quantiles[1, index]),
               "q95": float(quantiles[2, index])}
        for index, name in enumerate(names)
    }




def parser():
    argument = argparse.ArgumentParser()
    argument.add_argument("--run-id", default="gaussian_mf_ace_s113")
    argument.add_argument("--seed", type=int, default=113)
    argument.add_argument("--device", default="cpu")
    argument.add_argument("--sim-device", default="cpu")
    argument.add_argument("--allow-cpu", action="store_true")
    argument.add_argument("--bank-size", type=int, default=61_440)
    argument.add_argument("--pair-batch", type=int, default=512)
    argument.add_argument("--targets-per-theta", type=int, default=4)
    argument.add_argument("--structured-noise-sd", type=float, default=0.35)
    argument.add_argument("--members", type=int, default=3)
    argument.add_argument("--global-epochs", type=int, default=50)
    argument.add_argument("--global-patience", type=int, default=10)
    argument.add_argument("--global-batch", type=int, default=384)
    argument.add_argument("--low-epochs", type=int, default=70)
    argument.add_argument("--low-patience", type=int, default=12)
    argument.add_argument("--low-steps", type=int, default=64)
    argument.add_argument("--active-rounds", type=int, default=2)
    argument.add_argument("--active-epochs", type=int, default=90)
    argument.add_argument("--active-patience", type=int, default=15)
    argument.add_argument("--active-steps", type=int, default=64)
    argument.add_argument("--total-loss-weight", type=float, default=1.0)
    argument.add_argument("--broad-regularizer-weight", type=float,
                          default=0.10)
    argument.add_argument("--train-batch", type=int, default=512)
    argument.add_argument("--npe-model", default="npe_subnat")
    argument.add_argument("--npe-checkpoint", type=Path, help="Gaussian checkpoint from models/train.py")
    argument.add_argument("--bank", type=Path, help="Gaussian bank from models/build_bank.py")
    argument.add_argument("--candidate-npe-fraction", type=float, default=0.50)
    argument.add_argument("--active-train-candidates", type=int, default=32_768)
    argument.add_argument("--active-validation-candidates", type=int,
                          default=16_384)
    argument.add_argument("--active-train-theta", type=int, default=2_048)
    argument.add_argument("--active-validation-theta", type=int, default=512)
    argument.add_argument("--active-low-fraction", type=float, default=0.25)
    argument.add_argument("--acquisition-kappa", type=float, default=2.0)
    argument.add_argument("--active-train-j", type=int, default=64)
    argument.add_argument("--active-j-growth", type=float, default=2.0)
    argument.add_argument("--active-validation-j", type=int, default=256)
    argument.add_argument("--truth-theta", type=int, default=256)
    argument.add_argument("--truth-j", type=int, default=512)
    argument.add_argument("--proposal-candidates", type=int, default=65_536)
    argument.add_argument("--proposal-replicates", type=int, default=2)
    argument.add_argument("--proposal-npe-fraction", type=float, default=0.80)
    argument.add_argument("--betas", type=float, nargs="+",
                          default=[0.01, 0.0316, 0.1, 0.316, 1.0, 3.16, 10.0],
                          help="Inverse temperatures multiplying SUMMED event cost; report beta_mean=113*beta_sum (3.57 corresponds to 0.0316)")
    argument.add_argument("--beta-check-theta", type=int, default=96)
    argument.add_argument("--beta-check-j", type=int, default=128)
    argument.add_argument("--max-beta-check-j", type=int, default=2_048)
    argument.add_argument("--confirmation-j", type=int, default=256)
    argument.add_argument("--sim-batch", type=int, default=512)
    argument.add_argument("--posterior-samples", type=int, default=8192)
    argument.add_argument("--predictive-samples", type=int, default=1000)
    argument.add_argument("--smoke", action="store_true")
    return argument


def _apply_smoke(args):
    if not args.smoke:
        return
    args.run_id += "_smoke"
    args.bank_size = 1024
    args.global_epochs = 2
    args.global_patience = 2
    args.low_epochs = 2
    args.low_steps = 2
    args.active_rounds = 1
    args.active_epochs = 2
    args.active_steps = 2
    args.active_train_candidates = 256
    args.active_validation_candidates = 128
    args.active_train_theta = 32
    args.active_validation_theta = 16
    args.active_train_j = 4
    args.active_validation_j = 8
    args.truth_theta = 8
    args.truth_j = 8
    args.proposal_candidates = 512
    args.beta_check_theta = 8
    args.beta_check_j = 8
    args.confirmation_j = 8
    args.posterior_samples = 128
    args.predictive_samples = 32
    args.betas = [0.01, 0.1]


def run(args):
    _apply_smoke(args)
    betas = [float(value) for value in args.betas]
    if betas != sorted(set(betas)) or any(value <= 0 for value in betas):
        raise SystemExit("--betas must be sorted, unique, and positive")
    if args.active_rounds < 1:
        raise SystemExit("--active-rounds must be positive")
    if args.total_loss_weight < 0:
        raise SystemExit("--total-loss-weight cannot be negative")
    if not 0 < args.broad_regularizer_weight < 1:
        raise SystemExit("--broad-regularizer-weight must lie in (0,1)")
    if args.active_j_growth < 1:
        raise SystemExit("--active-j-growth must be at least 1")
    if args.beta_check_j < 2 or args.max_beta_check_j < args.beta_check_j:
        raise SystemExit(
            "beta-check J values require 2 <= base <= maximum")
    os.environ["ODDRIN_SIM_DEVICE"] = args.sim_device
    os.environ["ODDRIN_TRAIN_DEVICE"] = args.device
    run_dir = MODEL_OUTPUT_DIR / "gaussian_mf_ace" / "runs" / args.run_id
    if run_dir.exists():
        raise FileExistsError(
            f"run directory exists: {run_dir}; choose a new --run-id")
    run_dir.mkdir(parents=True)
    metadata_path = run_dir / "run.json"
    metadata = {
        "schema": SCHEMA, "status": "running",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "command": [sys.executable, *sys.argv],
        "configuration": vars(args),
        "core_model": "univariate_gaussian",
        "paper": "Gao, Deistler & Macke (NeurIPS 2023), arXiv:2305.15208",
        "source_sha256": {
            "runner": _sha256_file(Path(__file__)),
            "strategy": _sha256_file(Path(ace_multifidelity.__file__)),
        },
        "test_outcomes_used_before_release": False,
    }
    _write_json(metadata_path, metadata)

    try:
        seed = args.seed
        _stage(metadata, metadata_path, "load_and_validate_gaussian_bank")
        events = load_events_cached()
        core = get_core_model("univariate_gaussian")
        if core.error_distribution != "gaussian" or core.scope != "univariate":
            raise RuntimeError("core-model registry did not resolve univariate Gaussian")
        prior = core.build_prior()
        simulator = core.build_simulator(events, device=args.sim_device)
        bank_dir = args.bank or CACHE_DIR / "simbank"
        expected_bank = 1024 if args.smoke else 61_440
        available = size_of(bank_dir)
        if not args.smoke and available != expected_bank:
            raise RuntimeError(
                f"expected exact 61,440-row bank; cache reports {available}")
        if args.bank_size > available:
            raise RuntimeError("requested bank is larger than available cache")
        bank = load_bank(args.bank_size, bank_dir=bank_dir)
        if bank["theta"].shape != (args.bank_size, 12):
            raise RuntimeError(f"wrong Gaussian theta shape {bank['theta'].shape}")
        if bank["poly"].shape[1] != sum(event.n_poly for event in events):
            raise RuntimeError("bank polygon layout does not match event data")
        if not all(torch.isfinite(value).all() for value in bank.values()):
            raise RuntimeError("Gaussian bank contains non-finite tensors")
        chunk_files = sorted(bank_dir.glob("chunk_*.pt"))
        if not args.smoke and len(chunk_files) != 120:
            raise RuntimeError("Gaussian bank is not exactly 120 complete chunks")
        if list(bank_dir.glob("*.tmp")):
            raise RuntimeError("Gaussian bank contains partial temporary files")

        (log_total, log_poly, polygon_event, polygon_empty,
         train_event, _train_polygon) = observed_vectors(events)
        polygon_is_train, train_event_index = renumber_events(
            polygon_event, train_event)
        train_nonempty = ~polygon_empty[polygon_is_train]
        n_events = int(train_event.sum())
        poly_x_o = log_poly[polygon_is_train][None, :].contiguous()
        event_x_o = log_total[train_event][None, :].contiguous()
        poly_bank = bank["poly"][:, polygon_is_train].contiguous()
        event_bank = bank["total"][:, train_event].contiguous()
        metadata["bank"] = {
            "directory": str(bank_dir), "available_rows": available,
            "used_rows": args.bank_size, "chunks": len(chunk_files),
            "theta_shape": list(bank["theta"].shape),
            "poly_shape": list(bank["poly"].shape),
            "total_shape": list(bank["total"].shape),
            "theta_sha256": tensor_sha256(bank["theta"]),
            "first_chunk_sha256": _sha256_file(chunk_files[0]),
            "last_chunk_sha256": _sha256_file(chunk_files[-1]),
            "train_events": n_events,
            "train_polygons": int(polygon_is_train.sum()),
            "train_nonempty_polygons": int(train_nonempty.sum()),
            "train_empty_polygons_excluded": int((~train_nonempty).sum()),
            "observation_poly_sha256": tensor_sha256(poly_x_o),
            "observation_event_sha256": tensor_sha256(event_x_o),
        }
        _write_json(metadata_path, metadata)

        _stage(metadata, metadata_path, "build_or_verify_fingerprinted_pair")
        pair_dir = CACHE_DIR / (
            "simbank_pair_base_anchor_smoke1024"
            if args.smoke else "simbank_pair_base_anchor_v1")
        build_pair_bank(
            events, bank["theta"], batch=args.pair_batch,
            seed0=731_000, verbose=True, sim=simulator,
            pair_dir=pair_dir)
        pair = load_pair_bank(
            args.bank_size, pair_dir=pair_dir, bank_theta=bank["theta"])
        pair_files = sorted(pair_dir.glob("chunk_*.pt"))
        if len(pair_files) != math.ceil(args.bank_size / CHUNK):
            raise RuntimeError("fingerprinted pair bank has incomplete chunks")
        if list(pair_dir.glob("*.tmp")):
            raise RuntimeError("fingerprinted pair bank contains partial files")
        first_pair = torch.load(pair_files[0], map_location="cpu", weights_only=True)
        aligned_a = event_bank.mean(dim=1).double()
        aligned_b = pair["total2"][:, train_event].mean(dim=1).double()
        aligned_r = float(torch.corrcoef(torch.stack((aligned_a, aligned_b)))[0, 1])
        if aligned_r < 0.98:
            raise RuntimeError(
                f"fresh same-theta pair alignment correlation {aligned_r:.4f} < 0.98")
        metadata["pair_bank"] = {
            "directory": str(pair_dir), "chunks": len(pair_files),
            "rows": len(pair["poly2"]), "alignment_correlation": aligned_r,
            "first_theta_sha256": first_pair["theta_sha256"],
            "simulator_manifest": first_pair["simulator_manifest"],
            "legacy_pair_cache_used": False,
        }
        draws = torch.stack((
            poly_bank,
            pair["poly2"][:, polygon_is_train].contiguous(),
        ), dim=1)
        _write_json(metadata_path, metadata)

        _stage(metadata, metadata_path, "split_and_compute_exact_anchor_labels")
        generator = torch.Generator().manual_seed(seed)
        permutation = torch.randperm(args.bank_size, generator=generator)
        n_validation = max(128, round(0.10 * args.bank_size))
        validation_index = permutation[:n_validation]
        train_index = permutation[n_validation:]
        anchor_labels = compute_anchor_labels(
            draws, poly_x_o, train_event_index, n_events,
            polygon_mask=train_nonempty, batch=2048)
        if anchor_labels.shape != (args.bank_size, n_events):
            raise RuntimeError("broad anchor labels have the wrong shape")
        if (not torch.isfinite(anchor_labels).all()
                or float(anchor_labels.min()) < -1e-5):
            raise RuntimeError("broad anchor CRPS labels are invalid")
        _torch_save({
            "schema": SCHEMA, "theta_sha256": tensor_sha256(bank["theta"]),
            "observation_sha256": tensor_sha256(poly_x_o),
            "low_j": 2, "per_event": anchor_labels,
            "train_index": train_index, "validation_index": validation_index,
            "empty_polygon_policy": "exclude 77 structural empties",
        }, run_dir / "broad_anchor_labels.pt")
        metadata["split"] = {
            "seed": seed, "train_rows": len(train_index),
            "validation_rows": len(validation_index),
            "train_index_sha256": tensor_sha256(train_index),
            "validation_index_sha256": tensor_sha256(validation_index),
        }
        metadata["broad_anchor_labels"] = {
            "shape": list(anchor_labels.shape), "J": 2,
            "minimum": float(anchor_labels.min()),
            "total_cost_mean": float(anchor_labels.sum(1).mean()),
            "total_cost_sd": float(anchor_labels.sum(1).std()),
            "artifact": str(run_dir / "broad_anchor_labels.pt"),
        }
        _write_json(metadata_path, metadata)

        _stage(metadata, metadata_path, "global_gao_target_training")
        model = AnchoredCostEnsemble(
            events, dim=12, n_members=args.members,
            d_poly=24, d_event=32, d_ctx=48, hidden=64,
            head_width=96, head_depth=2, init_seed=seed,
            bounds=UNIFORM_BOUNDS)
        global_history = train_global_amortiser(
            model, bank["theta"], draws, poly_bank, event_bank,
            poly_x_o, event_x_o, train_event_index,
            train_index, validation_index,
            score_polygon_mask=train_nonempty, device=args.device,
            targets_per_theta=args.targets_per_theta,
            structured_noise_sd=args.structured_noise_sd,
            batch=args.global_batch, max_epochs=args.global_epochs,
            patience=args.global_patience, seed=seed, verbose=True)
        global_checkpoint = save_model(
            model, run_dir / "global_cost_checkpoint.pt",
            {"history": global_history,
             "observation_poly_sha256": tensor_sha256(poly_x_o)})
        metadata["global_training"] = {
            "checkpoint": str(global_checkpoint), "history": global_history,
            "network": model.config(),
        }
        _write_json(metadata_path, metadata)

        _stage(metadata, metadata_path, "broad_low_j_anchor_residual")
        broad_train = LabelComponent(
            "broad_low_j", bank["theta"][train_index],
            anchor_labels[train_index])
        broad_validation = LabelComponent(
            "broad_low_j", bank["theta"][validation_index],
            anchor_labels[validation_index])
        low_history = train_anchor_residual(
            model, poly_x_o, event_x_o, [broad_train], [broad_validation],
            device=args.device, batch=args.train_batch,
            steps_per_epoch=args.low_steps, max_epochs=args.low_epochs,
            patience=args.low_patience, total_loss_weight=0.0,
            seed=seed + 10_000, verbose=True)
        save_model(model, run_dir / "low_j_anchor_checkpoint.pt",
                   {"history": low_history})
        metadata["low_j_residual"] = low_history
        _write_json(metadata_path, metadata)

        npe_path = args.npe_checkpoint or CACHE_DIR / f"{args.npe_model}.pt"
        if not npe_path.exists():
            raise FileNotFoundError(f"Gaussian proposal checkpoint missing: {npe_path}")
        metadata["proposal_checkpoint"] = {
            "path": str(npe_path),
            "sha256": _sha256_file(npe_path),
        }
        _write_json(metadata_path, metadata)
        npe_model = npe.load_model(events, path=npe_path)
        if npe_model.hparams["dim"] != 12:
            raise RuntimeError("proposal is not the 12-parameter Gaussian NPE")
        active_train_theta_parts = []
        active_validation_theta_parts = []
        active_train_label_parts = []
        active_validation_label_parts = []
        seen_train_rows: set[bytes] = set()
        seen_validation_rows: set[bytes] = set()
        refinement_rounds = []
        metadata["active_rounds"] = refinement_rounds
        for round_index in range(args.active_rounds):
            round_number = round_index + 1
            round_seed = seed + 1_000_000 * round_index
            _stage(
                metadata, metadata_path,
                f"uncertainty_aware_active_acquisition_round_{round_number}")
            train_candidates, train_component = _candidate_pool(
                npe_model, prior, poly_x_o, event_x_o,
                args.active_train_candidates,
                npe_fraction=args.candidate_npe_fraction,
                device=args.device, seed=round_seed + 20_000)
            validation_candidates, validation_component = _candidate_pool(
                npe_model, prior, poly_x_o, event_x_o,
                args.active_validation_candidates,
                npe_fraction=args.candidate_npe_fraction,
                device=args.device, seed=round_seed + 30_000)
            train_mean, train_sd = predict_anchor_cost(
                model, train_candidates, poly_x_o, event_x_o,
                device=args.device)
            validation_mean, validation_sd = predict_anchor_cost(
                model, validation_candidates, poly_x_o, event_x_o,
                device=args.device)
            theta_mean = model.theta_mean.detach().cpu()
            theta_std = model.theta_std.detach().cpu()
            train_features = (train_candidates - theta_mean) / theta_std
            validation_features = (
                validation_candidates - theta_mean) / theta_std
            active_train_index, active_train_selection = (
                uncertainty_aware_indices(
                    torch.from_numpy(train_mean),
                    torch.from_numpy(train_sd), train_features,
                    args.active_train_theta,
                    low_fraction=args.active_low_fraction,
                    uncertainty_weight=args.acquisition_kappa))
            active_validation_index, active_validation_selection = (
                uncertainty_aware_indices(
                    torch.from_numpy(validation_mean),
                    torch.from_numpy(validation_sd), validation_features,
                    args.active_validation_theta,
                    low_fraction=args.active_low_fraction,
                    uncertainty_weight=args.acquisition_kappa))
            active_train_theta = train_candidates[active_train_index]
            active_validation_theta = (
                validation_candidates[active_validation_index])
            _assert_unique_rows(
                active_train_theta,
                f"active training design round {round_number}")
            _assert_unique_rows(
                active_validation_theta,
                f"active validation design round {round_number}")
            train_keys = _row_byte_keys(active_train_theta)
            validation_keys = _row_byte_keys(active_validation_theta)
            if (train_keys & validation_keys
                    or train_keys & seen_train_rows
                    or validation_keys & seen_validation_rows
                    or train_keys & seen_validation_rows
                    or validation_keys & seen_train_rows):
                raise RuntimeError(
                    "independent active train/validation designs overlap")
            seen_train_rows.update(train_keys)
            seen_validation_rows.update(validation_keys)
            design_path = run_dir / f"active_round_{round_number}_design.pt"
            _torch_save({
                "schema": SCHEMA,
                "round": round_number,
                "train_theta": active_train_theta,
                "validation_theta": active_validation_theta,
                "train_component": train_component[active_train_index],
                "validation_component": (
                    validation_component[active_validation_index]),
                "train_selection": active_train_selection,
                "validation_selection": active_validation_selection,
            }, design_path)
            design_record = {
                "train": active_train_selection,
                "validation": active_validation_selection,
                "train_theta_sha256": tensor_sha256(active_train_theta),
                "validation_theta_sha256": tensor_sha256(
                    active_validation_theta),
                "independent_candidate_seeds": [
                    round_seed + 20_000, round_seed + 30_000],
                "selection_uses_direct_labels": False,
                "selection_uses_test_outcomes": False,
                "artifact": str(design_path),
            }
            round_record = {
                "round": round_number,
                "status": "design_complete",
                "design": design_record,
            }
            refinement_rounds.append(round_record)
            _write_json(metadata_path, metadata)

            _stage(
                metadata, metadata_path,
                f"fresh_multifidelity_labels_round_{round_number}")
            round_train_j = round(
                args.active_train_j * args.active_j_growth ** round_index)
            active_train_labels = simulate_anchor_labels(
                simulator, active_train_theta, poly_x_o, polygon_is_train,
                train_nonempty, train_event_index, n_events,
                n_draws=round_train_j, simulator_batch=args.sim_batch,
                seed0=seed + 40_000_000 + 2_000_000 * round_index,
                score_device=args.device)
            active_validation_labels = simulate_anchor_labels(
                simulator, active_validation_theta, poly_x_o,
                polygon_is_train, train_nonempty, train_event_index,
                n_events, n_draws=args.active_validation_j,
                simulator_batch=args.sim_batch,
                seed0=seed + 41_000_000 + 2_000_000 * round_index,
                score_device=args.device)
            label_path = run_dir / f"active_round_{round_number}_labels.pt"
            _torch_save({
                "train": active_train_labels,
                "validation": active_validation_labels,
                "train_theta_sha256": tensor_sha256(active_train_theta),
                "validation_theta_sha256": tensor_sha256(
                    active_validation_theta),
            }, label_path)
            label_record = {
                "train": _label_metadata(active_train_labels),
                "validation": _label_metadata(active_validation_labels),
                "train_theta_sha256": tensor_sha256(active_train_theta),
                "validation_theta_sha256": tensor_sha256(
                    active_validation_theta),
                "file_sha256": _sha256_file(label_path),
                "artifact": str(label_path),
            }
            round_record.update(
                status="labels_complete", labels=label_record)
            _write_json(metadata_path, metadata)
            active_train_theta_parts.append(active_train_theta)
            active_validation_theta_parts.append(active_validation_theta)
            active_train_label_parts.append(active_train_labels["per_event"])
            active_validation_label_parts.append(
                active_validation_labels["per_event"])

            cumulative_train_theta = torch.cat(active_train_theta_parts)
            cumulative_validation_theta = torch.cat(
                active_validation_theta_parts)
            cumulative_train_labels = torch.cat(active_train_label_parts)
            cumulative_validation_labels = torch.cat(
                active_validation_label_parts)
            active_train_component = LabelComponent(
                "active_high_j", cumulative_train_theta,
                cumulative_train_labels)
            active_validation_component = LabelComponent(
                "active_high_j", cumulative_validation_theta,
                cumulative_validation_labels)
            _stage(
                metadata, metadata_path,
                f"multifidelity_residual_refinement_round_{round_number}")
            active_history = train_anchor_residual(
                model, poly_x_o, event_x_o,
                [broad_train, active_train_component],
                [broad_validation, active_validation_component],
                device=args.device, batch=args.train_batch,
                steps_per_epoch=args.active_steps,
                max_epochs=args.active_epochs, patience=args.active_patience,
                total_loss_weight=args.total_loss_weight,
                total_loss_components=("active_high_j",),
                component_weights={
                    "broad_low_j": args.broad_regularizer_weight,
                    "active_high_j": 1.0 - args.broad_regularizer_weight,
                },
                bootstrap_seed=seed + 137_777,
                seed=round_seed + 60_000, verbose=True)
            round_checkpoint = save_model(
                model,
                run_dir / f"multifidelity_cost_round_{round_number}.pt",
                {"history": active_history,
                 "bank_theta_sha256": metadata["bank"]["theta_sha256"],
                 "observation_poly_sha256": tensor_sha256(poly_x_o),
                 "observation_event_sha256": tensor_sha256(event_x_o),
                 "active_train_theta_sha256": tensor_sha256(
                     cumulative_train_theta),
                 "active_validation_theta_sha256": tensor_sha256(
                     cumulative_validation_theta),
                 "latest_label_file_sha256": _sha256_file(label_path),
                 "source_sha256": metadata["source_sha256"]})
            validation_prediction, validation_spread = predict_anchor_cost(
                model, cumulative_validation_theta, poly_x_o, event_x_o,
                device=args.device)
            active_validation_record = beta_validation_record(
                cumulative_validation_labels.sum(dim=1).numpy(),
                validation_prediction, validation_spread, beta=1.0)
            round_record.update({
                "status": "refinement_complete",
                "history": active_history,
                "checkpoint": str(round_checkpoint),
                "cumulative_train_theta": len(cumulative_train_theta),
                "cumulative_validation_theta": len(
                    cumulative_validation_theta),
                "cumulative_train_theta_sha256": tensor_sha256(
                    cumulative_train_theta),
                "cumulative_validation_theta_sha256": tensor_sha256(
                    cumulative_validation_theta),
                "cross_split_overlap_rows": 0,
                "active_validation_descriptive": active_validation_record,
            })
            metadata["multifidelity_refinement"] = {
                "rounds": refinement_rounds,
                "total_loss_weight": args.total_loss_weight,
            }
            _write_json(metadata_path, metadata)

        final_checkpoint = save_model(
            model, run_dir / "multifidelity_cost_checkpoint.pt",
            {"rounds": refinement_rounds,
             "bank_theta_sha256": metadata["bank"]["theta_sha256"],
             "observation_poly_sha256": tensor_sha256(poly_x_o),
             "observation_event_sha256": tensor_sha256(event_x_o),
             "source_sha256": metadata["source_sha256"]})
        metadata["multifidelity_refinement"]["checkpoint"] = str(
            final_checkpoint)
        _write_json(metadata_path, metadata)

        _stage(metadata, metadata_path, "independent_global_and_local_truth_gates")
        global_theta = _sample_prior(prior, args.truth_theta, seed + 70_000)
        local_theta = _sample_npe(
            npe_model, poly_x_o, event_x_o, args.truth_theta,
            device=args.device, seed=seed + 80_000)
        global_truth_parts = [simulate_anchor_labels(
            simulator, global_theta, poly_x_o, polygon_is_train,
            train_nonempty, train_event_index, n_events,
            n_draws=args.truth_j, simulator_batch=args.sim_batch,
            seed0=seed + 70_000_000 + 1_000_000 * replicate,
            score_device=args.device)
            for replicate in range(2)]
        local_truth_parts = [simulate_anchor_labels(
            simulator, local_theta, poly_x_o, polygon_is_train,
            train_nonempty, train_event_index, n_events,
            n_draws=args.truth_j, simulator_batch=args.sim_batch,
            seed0=seed + 80_000_000 + 1_000_000 * replicate,
            score_device=args.device)
            for replicate in range(2)]
        global_agreement, global_agreement_failures = (
            _direct_agreement_record(
                global_truth_parts[0], global_truth_parts[1],
                "global_truth"))
        local_agreement, local_agreement_failures = _direct_agreement_record(
            local_truth_parts[0], local_truth_parts[1], "local_truth")
        global_truth = _average_independent_labels(global_truth_parts)
        local_truth = _average_independent_labels(local_truth_parts)
        global_record, global_failures = _prediction_record(
            model, global_theta, global_truth, poly_x_o, event_x_o,
            device=args.device, label="global_truth")
        local_record, local_failures = _prediction_record(
            model, local_theta, local_truth, poly_x_o, event_x_o,
            device=args.device, label="local_truth")
        _torch_save({
            "global_theta": global_theta,
            "global_truth_replicates": global_truth_parts,
            "global_truth": global_truth,
            "local_theta": local_theta,
            "local_truth_replicates": local_truth_parts,
            "local_truth": local_truth,
        }, run_dir / "independent_truth.pt")
        prerequisite_failures = (
            global_agreement_failures + local_agreement_failures
            + global_failures + local_failures)
        metadata["independent_truth"] = {
            "global_direct_agreement": global_agreement,
            "local_direct_agreement": local_agreement,
            "global": global_record, "local": local_record,
            "gate_passed": not prerequisite_failures,
            "failures": prerequisite_failures,
            "artifact": str(run_dir / "independent_truth.pt"),
        }
        _write_json(metadata_path, metadata)
        print("global truth:", global_record, flush=True)
        print("local truth:", local_record, flush=True)
        print("global direct agreement:", global_agreement, flush=True)
        print("local direct agreement:", local_agreement, flush=True)
        if prerequisite_failures:
            raise RuntimeError(
                "independent surrogate gates failed: "
                + "; ".join(prerequisite_failures))

        _stage(metadata, metadata_path, "beta_independent_importance_proposals")
        proposals = []
        for replicate in range(args.proposal_replicates):
            proposal = _build_proposal_replicate(
                npe_model, model, prior, poly_x_o, event_x_o,
                args.proposal_candidates,
                npe_fraction=args.proposal_npe_fraction,
                device=args.device,
                seed=seed + 90_000 + 1000 * replicate)
            proposals.append(proposal)
            _torch_save(proposal, run_dir / f"proposal_rep{replicate}.pt")
        metadata["proposals"] = [{
            "replicate": index, "rows": len(value["theta"]),
            "seed": value["seed"], "theta_sha256": value["theta_sha256"],
            "artifact": str(run_dir / f"proposal_rep{index}.pt")}
            for index, value in enumerate(proposals)]
        _write_json(metadata_path, metadata)

        _stage(metadata, metadata_path, "beta_specific_high_j_validation")
        beta_records = []
        combined_by_beta = {}
        used_beta_validation_index: set[int] = set()
        for beta_index, beta in enumerate(betas):
            weighted = [_weight_proposal(proposal, beta)
                        for proposal in proposals]
            failures = []
            replicate_records = []
            for replicate, value in enumerate(weighted):
                current_failures = importance_failures(value["diagnostics"])
                failures.extend(
                    [f"IS replicate {replicate}: {item}"
                     for item in current_failures])
                replicate_records.append({
                    **value["diagnostics"],
                    "gate_passed": not current_failures,
                    "failures": current_failures,
                })
            stability = importance_replicate_stability(weighted)
            failures.extend([f"IS stability: {item}"
                             for item in stability["failures"]])
            combined = combine_importance_results(weighted)
            combined_failures = importance_failures(
                combined["diagnostics"], min_ess=1000.0)
            failures.extend([f"combined IS: {item}"
                             for item in combined_failures])
            combined_by_beta[beta] = combined
            validation_draws = _beta_validation_draws(
                args.beta_check_j, beta)
            if not failures and validation_draws > args.max_beta_check_j:
                failures.append(
                    "direct-cost precision schedule requires "
                    f"J={validation_draws}, above the locked "
                    f"J={args.max_beta_check_j} budget")
            direct_record = None
            if not failures:
                check_theta, selected_index = _posterior_region_theta(
                    combined, args.beta_check_theta,
                    seed=seed + 100_000 + beta_index,
                    excluded_index=used_beta_validation_index)
                used_beta_validation_index.update(selected_index.tolist())
                truth = simulate_anchor_labels(
                    simulator, check_theta, poly_x_o, polygon_is_train,
                    train_nonempty, train_event_index, n_events,
                    n_draws=validation_draws,
                    simulator_batch=max(args.sim_batch, validation_draws),
                    seed0=seed + 100_000_000 + beta_index * 1_000_000,
                    score_device=args.device)
                prediction, spread = predict_anchor_cost(
                    model, check_theta, poly_x_o, event_x_o,
                    device=args.device)
                direct_record = beta_validation_record(
                    truth["cost"].numpy(), prediction, spread, beta,
                    direct_mc_se=truth["cost_mc_se"].numpy())
                direct_failures = beta_validation_failures(direct_record)
                failures.extend([f"direct cost: {item}"
                                 for item in direct_failures])
                direct_record.update(
                    theta_sha256=tensor_sha256(check_theta),
                    selected_proposal_index=selected_index.tolist(),
                    label_generation=_label_metadata(truth),
                    direct_cost=truth["cost"].tolist(),
                    surrogate_cost=prediction.tolist(),
                    member_sd=spread.tolist(),
                    direct_mc_se=truth["cost_mc_se"].tolist())
                _torch_save(
                    {"theta": check_theta, "truth": truth,
                     "record": direct_record},
                    run_dir / f"beta_{beta:g}_truth.pt")
            record = {
                "beta": beta, "importance_replicates": replicate_records,
                "importance_stability": stability,
                "importance_combined": combined["diagnostics"],
                "scheduled_validation_draws": validation_draws,
                "direct_validation": direct_record,
                "gate_passed": not failures, "failures": failures,
            }
            beta_records.append(record)
            print(f"beta {beta:g}: {'PASS' if not failures else 'FAIL'}",
                  *failures, sep="\n  ", flush=True)
            metadata["beta_validation"] = beta_records
            _write_json(metadata_path, metadata)
            if failures:
                break

        selected_candidate = select_largest_contiguous_beta(beta_records)
        metadata["beta_selection"] = {
            "rule": "largest contiguous passing beta from the lowest rung",
            "provisional": selected_candidate,
        }
        _write_json(metadata_path, metadata)
        if selected_candidate is None:
            raise RuntimeError("no beta passed the contiguous release ladder")

        _stage(metadata, metadata_path, "fresh_selected_beta_confirmation")
        confirmation_proposals = []
        for replicate in range(args.proposal_replicates):
            proposal = _build_proposal_replicate(
                npe_model, model, prior, poly_x_o, event_x_o,
                args.proposal_candidates,
                npe_fraction=args.proposal_npe_fraction,
                device=args.device,
                seed=seed + 190_000 + 1000 * replicate)
            confirmation_proposals.append(proposal)
            _torch_save(
                proposal,
                run_dir / f"confirmation_proposal_rep{replicate}.pt")
        original_proposal_rows = set().union(*[
            _row_byte_keys(value["theta"]) for value in proposals])
        confirmation_proposal_rows = set().union(*[
            _row_byte_keys(value["theta"])
            for value in confirmation_proposals])
        if original_proposal_rows & confirmation_proposal_rows:
            raise RuntimeError(
                "confirmation and provisional proposal pools overlap")
        metadata["beta_selection"]["confirmation_proposals"] = [{
            "replicate": index,
            "rows": len(value["theta"]),
            "seed": value["seed"],
            "theta_sha256": value["theta_sha256"],
            "artifact": str(
                run_dir / f"confirmation_proposal_rep{index}.pt"),
        } for index, value in enumerate(confirmation_proposals)]
        metadata["beta_selection"]["proposal_pool_overlap_rows"] = 0
        _write_json(metadata_path, metadata)
        passing = [record["beta"] for record in beta_records
                   if record["gate_passed"] and record["beta"] <= selected_candidate]
        confirmation_records = []
        used_confirmation_index: set[int] = set()
        locked_beta = None
        for confirmation_index, beta in enumerate(reversed(passing)):
            confirmation_weighted = [
                _weight_proposal(proposal, beta)
                for proposal in confirmation_proposals]
            failures = []
            replicate_records = []
            for replicate, value in enumerate(confirmation_weighted):
                current_failures = importance_failures(value["diagnostics"])
                failures.extend([
                    f"confirmation IS replicate {replicate}: {item}"
                    for item in current_failures])
                replicate_records.append({
                    **value["diagnostics"],
                    "gate_passed": not current_failures,
                    "failures": current_failures,
                })
            stability = importance_replicate_stability(
                confirmation_weighted)
            failures.extend([
                f"confirmation IS stability: {item}"
                for item in stability["failures"]])
            combined = combine_importance_results(confirmation_weighted)
            combined_failures = importance_failures(
                combined["diagnostics"], min_ess=1000.0)
            failures.extend([
                f"confirmation combined IS: {item}"
                for item in combined_failures])
            confirmation_draws = max(
                args.confirmation_j,
                _beta_validation_draws(args.beta_check_j, beta))
            record = {
                "beta": beta,
                "scheduled_validation_draws": confirmation_draws,
                "importance_replicates": replicate_records,
                "importance_stability": stability,
                "importance_combined": combined["diagnostics"],
            }
            if not failures:
                theta, selected_index = _posterior_region_theta(
                    combined, args.beta_check_theta,
                    seed=seed + 200_000 + confirmation_index,
                    excluded_index=used_confirmation_index)
                used_confirmation_index.update(selected_index.tolist())
                truth = simulate_anchor_labels(
                    simulator, theta, poly_x_o, polygon_is_train,
                    train_nonempty, train_event_index, n_events,
                    n_draws=confirmation_draws,
                    simulator_batch=max(args.sim_batch, confirmation_draws),
                    seed0=(seed + 200_000_000
                           + confirmation_index * 1_000_000),
                    score_device=args.device)
                prediction, spread = predict_anchor_cost(
                    model, theta, poly_x_o, event_x_o, device=args.device)
                direct_record = beta_validation_record(
                    truth["cost"].numpy(), prediction, spread, beta,
                    direct_mc_se=truth["cost_mc_se"].numpy())
                failures.extend(beta_validation_failures(direct_record))
                record.update(direct_record)
                record.update(
                    theta_sha256=tensor_sha256(theta),
                    selected_proposal_index=selected_index.tolist(),
                    label_generation=_label_metadata(truth))
                _torch_save(
                    {"theta": theta, "truth": truth, "record": record},
                    run_dir / f"beta_{beta:g}_confirmation.pt")
            record.update(gate_passed=not failures, failures=failures)
            confirmation_records.append(record)
            if not failures:
                locked_beta = beta
                break
        metadata["beta_selection"].update(
            confirmation=confirmation_records, locked_beta=locked_beta)
        _write_json(metadata_path, metadata)
        if locked_beta is None:
            raise RuntimeError("no provisionally passing beta survived confirmation")

        _stage(metadata, metadata_path, "locked_posterior_and_predictive_check")
        combined = combined_by_beta[locked_beta]
        posterior_index = systematic_resample_shuffled(
            combined["normalized_weight"], args.posterior_samples,
            seed=seed + 300_000)
        posterior = combined["theta"][posterior_index].float()
        if posterior.shape != (args.posterior_samples, 12):
            raise RuntimeError("final posterior sample has the wrong shape")
        posterior_path = run_dir / "posterior.parquet"
        pd.DataFrame(posterior.numpy(), columns=core.parameter_names).to_parquet(
            posterior_path, index=False)
        _torch_save(
            {"posterior": posterior, "source_index": posterior_index,
             "beta": locked_beta}, run_dir / "posterior.pt")

        # This is intentionally the first computational use of test outcomes.
        prediction = simulator.simulate(
            posterior[:args.predictive_samples], subset="All",
            seed=seed + 400_000)
        pred_total = prediction["total"].numpy()
        pred_poly = prediction["poly"].numpy()
        pd.DataFrame(pred_total).to_parquet(
            run_dir / "predictive_total.parquet", index=False)
        pd.DataFrame(pred_poly).to_parquet(
            run_dir / "predictive_poly.parquet", index=False)
        metrics = score_mortality_predictions(
            events, pred_total, pred_poly, split="Test", seed=seed + 500_000)
        _write_json(run_dir / "metrics.json", metrics)
        metadata.update({
            "status": "complete",
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "test_outcomes_used_before_release": False,
            "test_outcomes_first_used_at_stage":
                "locked_posterior_and_predictive_check",
            "locked_beta": locked_beta,
            "posterior": {
                "samples": len(posterior), "unique_rows": int(
                    torch.unique(posterior, dim=0).shape[0]),
                "summary": _posterior_summary(
                    posterior, core.parameter_names),
                "artifact": str(posterior_path),
            },
            "predictive": {
                "samples": args.predictive_samples,
                "metrics": metrics,
            },
        })
        _write_json(metadata_path, metadata)
        print(json.dumps(_jsonable({
            "status": metadata["status"], "locked_beta": locked_beta,
            "metrics": metrics, "run_dir": run_dir,
        }), indent=2), flush=True)
        return run_dir
    except Exception as error:
        metadata.update({
            "status": "failed", "failed_utc": datetime.now(timezone.utc).isoformat(),
            "failure": {"type": type(error).__name__, "message": str(error),
                        "traceback": traceback.format_exc()},
        })
        _write_json(metadata_path, metadata)
        raise


def main():
    args = parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
