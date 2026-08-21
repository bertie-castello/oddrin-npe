#!/usr/bin/env python3
"""Clean Gaussian mortality NPE training and full simulation-based calibration.

This is an isolated successor to the historical ``phase1_sbc.py``.  It fixes
the old theta/simulator seed reuse, trains a fresh 12-parameter Gaussian-error
baseline with distinct initialization and split/minibatch streams, verifies
that the flow learns and uses its context, and saves randomized-rank ECDFs for
every parameter.

Production example (CUDA):

    ODDRIN_TRAIN_DEVICE=cuda .venv/bin/python \
        scripts/phase32_gaussian_sbc.py all --device cuda --sim-device cuda
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from npe_oddrin import simbank
from npe_oddrin.config import (CACHE_DIR, OUTPUT_DIR, PARAM_NAMES,
                               resolve_train_device)
from npe_oddrin.data import load_events_cached
from npe_oddrin.npe import NPEModel, load_model, save_model, train_npe
from npe_oddrin.priors import Prior
from npe_oddrin.sbc32 import (SCHEMA, diagnostics, plot_rank_ecdfs,
                              randomized_normalized_ranks)
from npe_oddrin.simulator import MortalitySimulator


DEFAULT_NAME = "phase32_npe_gaussian_clean_s31"
DEFAULT_BANK = CACHE_DIR / "simbank_phase32_gaussian"
BANK_SEED0 = 32_100_001
INIT_TRAIN_OFFSET = 1_000_003
DEFAULT_SEEDS = {
    "model_initialization": 31,
    "split_and_minibatch": 31 + INIT_TRAIN_OFFSET,
    "theta": 34_000_041,
    "simulator": 35_000_047,
    "posterior_base": 36_000_053,
    "ties": 37_000_061,
    "prior_reference": 38_000_069,
}
SOURCE_PATHS = (
    Path(__file__).resolve(),
    Path(__file__).resolve().parent.parent / "npe_oddrin" / "sbc32.py",
    Path(__file__).resolve().parent.parent / "npe_oddrin" / "npe.py",
    Path(__file__).resolve().parent.parent / "npe_oddrin" / "flows.py",
    Path(__file__).resolve().parent.parent / "npe_oddrin" / "embedding.py",
    Path(__file__).resolve().parent.parent / "npe_oddrin" / "simulator.py",
    Path(__file__).resolve().parent.parent / "npe_oddrin" / "grf.py",
    Path(__file__).resolve().parent.parent / "npe_oddrin" / "priors.py",
    Path(__file__).resolve().parent.parent / "npe_oddrin" / "simbank.py",
    Path(__file__).resolve().parent.parent / "npe_oddrin" / "data.py",
    Path(__file__).resolve().parent.parent / "npe_oddrin" / "config.py",
)


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while True:
            block = stream.read(8 << 20)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _json_hash(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _array_hash(value: torch.Tensor | np.ndarray) -> str:
    array = value.detach().cpu().contiguous().numpy() \
        if isinstance(value, torch.Tensor) else np.ascontiguousarray(value)
    return hashlib.sha256(memoryview(array)).hexdigest()


def _source_hashes() -> dict[str, str]:
    return {str(path.relative_to(Path(__file__).resolve().parent.parent)):
            _sha(path) for path in SOURCE_PATHS}


def _environment() -> dict:
    return {
        "python": platform.python_version(),
        # torch.__version__ is a TorchVersion subclass under Torch 2.8.  Cast
        # it so checkpoints remain loadable with the fail-closed
        # weights_only=True loader and require no pickle allowlist.
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "gpu": (torch.cuda.get_device_name(0)
                if torch.cuda.is_available() else None),
    }


def _layout(events) -> dict:
    payload = {
        "event_ids": [int(event.event_id) for event in events],
        "event_names": [event.name for event in events],
        "event_flags": [event.flag for event in events],
        "polygons_per_event": [int(event.n_poly) for event in events],
    }
    return {"payload": payload, "sha256": _json_hash(payload)}


def audit_bank(bank_dir: Path, events, expected_rows: int) -> dict:
    """Hash and validate every Gaussian prior-predictive bank chunk."""

    bank_dir = Path(bank_dir).resolve()
    files = sorted(bank_dir.glob("chunk_*.pt"))
    expected_chunks = int(math.ceil(expected_rows / simbank.CHUNK))
    if len(files) != expected_chunks:
        raise RuntimeError(
            f"expected {expected_chunks} bank chunks, found {len(files)}")
    prior = Prior()
    total_events = len(events)
    total_polygons = sum(int(event.n_poly) for event in events)
    theta_stream = hashlib.sha256()
    total_stream = hashlib.sha256()
    poly_stream = hashlib.sha256()
    chunks = []
    rows = 0
    for index, path in enumerate(files):
        if path.name != f"chunk_{index:04d}.pt":
            raise RuntimeError(f"noncontiguous bank chunk at {path.name}")
        item = torch.load(path, weights_only=True)
        if set(item) != {"theta", "total", "poly"}:
            raise RuntimeError(f"unexpected bank schema in {path.name}")
        theta, total, poly = item["theta"], item["total"], item["poly"]
        if theta.shape != (simbank.CHUNK, 12) \
                or total.shape != (simbank.CHUNK, total_events) \
                or poly.shape != (simbank.CHUNK, total_polygons):
            raise RuntimeError(f"unexpected tensor shape in {path.name}")
        if not bool(torch.isfinite(theta).all()) \
                or not bool(torch.isfinite(total).all()) \
                or not bool(torch.isfinite(poly).all()):
            raise RuntimeError(f"nonfinite value in {path.name}")
        if not bool(prior.within_support(theta).all()):
            raise RuntimeError(f"prior support violation in {path.name}")
        for digest, value in ((theta_stream, theta), (total_stream, total),
                              (poly_stream, poly)):
            digest.update(memoryview(value.contiguous().numpy()))
        chunks.append({"name": path.name, "sha256": _sha(path)})
        rows += len(theta)
    if rows != expected_rows:
        raise RuntimeError(f"bank has {rows} rows, expected {expected_rows}")
    result = {
        "schema": "phase32-gaussian-bank-audit-v1",
        "path": str(bank_dir),
        "rows": rows,
        "chunks": len(files),
        "chunk_rows": simbank.CHUNK,
        "theta_shape": [rows, 12],
        "total_shape": [rows, total_events],
        "poly_shape": [rows, total_polygons],
        "theta_stream_sha256": theta_stream.hexdigest(),
        "total_stream_sha256": total_stream.hexdigest(),
        "poly_stream_sha256": poly_stream.hexdigest(),
        "chunk_files": chunks,
        "layout": _layout(events),
    }
    result["manifest_sha256"] = _json_hash(result)
    return result


def _split_indices(n: int, train_seed: int, val_frac: float = 0.1):
    generator = torch.Generator(device="cpu").manual_seed(int(train_seed))
    permutation = torch.randperm(int(n), generator=generator)
    n_val = int(n * val_frac)
    return permutation[n_val:], permutation[:n_val]


def _context_gate(model, theta, poly, total, validation_index,
                  device: torch.device, n_check: int = 512) -> dict:
    index = validation_index[:min(int(n_check), len(validation_index))]
    mismatch = torch.roll(index, shifts=1)
    if len(index) < 2 or bool((index == mismatch).any()):
        raise RuntimeError("context gate requires a no-fixed-point mismatch")
    model.to(device).eval()
    with torch.no_grad():
        correct = model.log_prob(
            theta[index].to(device), poly[index].to(device),
            total[index].to(device)).cpu()
        wrong = model.log_prob(
            theta[index].to(device), poly[mismatch].to(device),
            total[mismatch].to(device)).cpu()
    model.cpu().eval()
    delta = correct - wrong
    mean = float(delta.mean())
    se = float(delta.std(unbiased=True) / math.sqrt(len(delta)))
    lower95 = mean - 1.645 * se
    return {
        "n": int(len(delta)),
        "correct_mean_log_prob": float(correct.mean()),
        "mismatched_mean_log_prob": float(wrong.mean()),
        "paired_margin": mean,
        "paired_margin_se": se,
        "one_sided_lower95": lower95,
        "fraction_correct_better": float((delta > 0).float().mean()),
        "minimum_margin": 0.01,
        "passed": bool(lower95 > 0.01),
        "validation_index_sha256": _array_hash(index),
        "mismatch_index_sha256": _array_hash(mismatch),
    }


def train_clean(args) -> Path:
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA training was requested but is unavailable")
    os.environ["ODDRIN_TRAIN_DEVICE"] = args.device
    events = load_events_cached()
    bank_dir = Path(args.bank_dir)
    if args.build_bank:
        if args.bank_sim_device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA bank simulation was requested but is unavailable")
        plan_path = OUTPUT_DIR / f"phase32_{args.name}_bank_plan.json"
        frozen = {
            "schema": "phase32-gaussian-bank-plan-v1",
            "bank_dir": str(bank_dir.resolve()),
            "rows": int(args.bank_rows),
            "batch": int(args.bank_batch),
            "seed0": int(args.bank_seed0),
            "simulator": "MortalitySimulator, Gaussian event and local errors",
            "prior": "Prior, 12 parameters",
            "simulator_device": args.bank_sim_device,
            "layout": _layout(events),
            "source_hashes": _source_hashes(),
            "environment": _environment(),
        }
        if plan_path.exists():
            old = json.loads(plan_path.read_text())
            for key, value in frozen.items():
                if old.get(key) != value:
                    raise RuntimeError(f"Phase32 bank plan drift: {key}")
        else:
            if bank_dir.exists() and any(bank_dir.iterdir()):
                raise RuntimeError("refusing an unplanned nonempty Phase32 bank")
            bank_dir.mkdir(parents=True, exist_ok=True)
            plan_path.write_text(json.dumps({**frozen, "status": "building"},
                                            indent=2))
        simbank.build(
            args.bank_rows, events, batch=args.bank_batch,
            seed0=args.bank_seed0,
            sim=MortalitySimulator(events, device=args.bank_sim_device),
            prior=Prior(), bank_dir=bank_dir)
    audit = audit_bank(bank_dir, events, args.bank_rows)
    bank_audit_path = OUTPUT_DIR / f"phase32_{args.name}_bank_audit.json"
    bank_audit_path.write_text(json.dumps(audit, indent=2))
    if args.build_bank:
        plan = json.loads(plan_path.read_text())
        plan.update({"status": "complete",
                     "bank_audit_path": str(bank_audit_path.resolve()),
                     "bank_audit_sha256": _sha(bank_audit_path),
                     "manifest_sha256": audit["manifest_sha256"]})
        plan_path.write_text(json.dumps(plan, indent=2))
    bank = simbank.load(args.bank_rows, bank_dir=bank_dir)
    train_event = torch.tensor([event.flag == "Train" for event in events])
    simulator = MortalitySimulator(events, device="cpu")
    train_polygon = train_event[simulator.poly_event_index("All")]
    poly = bank["poly"][:, train_polygon]
    total = bank["total"][:, train_event]
    if poly.shape != (args.bank_rows, 576) \
            or total.shape != (args.bank_rows, 113):
        raise RuntimeError("Gaussian train conditioning layout changed")

    init_seed = int(args.init_seed)
    train_seed = int(args.train_seed)
    if init_seed == train_seed:
        raise RuntimeError("initialization and training streams must differ")
    torch.manual_seed(init_seed)
    model = NPEModel(events, subset="Train", use_poly=True)
    started = time.time()
    history = train_npe(
        model, bank["theta"], poly, total, max_epochs=args.epochs,
        patience=args.patience, seed=train_seed)
    elapsed = time.time() - started
    if not history["val"] or not np.isfinite(history["val"]).all():
        raise RuntimeError("training produced an invalid validation history")
    improvement = float(history["val"][0] - history["best_val"])
    learning_gate = {
        "initial_validation_nll": float(history["val"][0]),
        "best_validation_nll": float(history["best_val"]),
        "improvement": improvement,
        "minimum_improvement": 0.01,
        "passed": bool(improvement > 0.01),
    }
    fit_index, validation_index = _split_indices(args.bank_rows, train_seed)
    context_gate = _context_gate(
        model, bank["theta"], poly, total, validation_index,
        resolve_train_device(args.device))
    state_finite = bool(all(torch.isfinite(value).all()
                            for value in model.state_dict().values()))
    if not (learning_gate["passed"] and context_gate["passed"] and state_finite):
        raise RuntimeError(
            "clean Gaussian training failed a learning/context/finite gate")

    sources = _source_hashes()
    checkpoint_meta = {
        "schema": "phase32-clean-gaussian-checkpoint-v1",
        "model_family": "12-parameter univariate mortality NPE",
        "error_model": "Gaussian event-wide error plus Gaussian GRF local error",
        "target": "Train-event totals and polygons",
        "uses_real_outcomes": False,
        "event_objects_deserialized_with_outcomes_present": True,
        "observed_vectors_called": False,
        "bank_rows": int(args.bank_rows),
        "bank_audit_path": str(bank_audit_path.resolve()),
        "bank_audit_sha256": _sha(bank_audit_path),
        "bank_manifest_sha256": audit["manifest_sha256"],
        "layout_sha256": audit["layout"]["sha256"],
        "fit_rows": int(len(fit_index)),
        "validation_rows": int(len(validation_index)),
        "fit_index_sha256": _array_hash(fit_index),
        "validation_index_sha256": _array_hash(validation_index),
        "seeds": {
            "model_initialization": init_seed,
            "split_and_minibatch": train_seed,
        },
        "normalization": "fit partition only",
        "training_device": str(resolve_train_device(args.device)),
        "epochs_run": len(history["train"]),
        "train_seconds": elapsed,
        "learning_gate": learning_gate,
        "context_gate": context_gate,
        "state_finite": state_finite,
        "source_hashes": sources,
        "environment": _environment(),
    }
    save_model(model, args.name, meta=checkpoint_meta)
    checkpoint_path = CACHE_DIR / f"{args.name}.pt"
    reloaded = load_model(events, args.name)
    for key, value in model.state_dict().items():
        if not torch.equal(value, reloaded.state_dict()[key]):
            raise RuntimeError(f"checkpoint reload changed state tensor {key}")

    report = {
        **checkpoint_meta,
        "checkpoint": {"path": str(checkpoint_path.resolve()),
                       "sha256": _sha(checkpoint_path)},
        "history": {"train": [float(value) for value in history["train"]],
                    "validation": [float(value) for value in history["val"]]},
        "checkpoint_reload_bit_exact": True,
        "passed": True,
    }
    report_path = OUTPUT_DIR / f"phase32_{args.name}_training.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps({"training_report": str(report_path),
                      "checkpoint": str(checkpoint_path),
                      "best_validation_nll": history["best_val"],
                      "context_margin": context_gate["paired_margin"]},
                     indent=2), flush=True)
    return report_path


def _validate_checkpoint(events, name: str) -> tuple[Path, dict]:
    path = CACHE_DIR / f"{name}.pt"
    if not path.exists():
        raise FileNotFoundError(path)
    checkpoint = torch.load(path, weights_only=True)
    meta = checkpoint.get("meta", {})
    if meta.get("schema") != "phase32-clean-gaussian-checkpoint-v1" \
            or checkpoint.get("subset") != "Train" \
            or checkpoint.get("use_poly") is not True \
            or checkpoint.get("hparams", {}).get("dim") != 12 \
            or checkpoint.get("multi", False):
        raise RuntimeError("checkpoint is not the clean Phase-32 Gaussian baseline")
    if meta.get("learning_gate", {}).get("passed") is not True \
            or meta.get("context_gate", {}).get("passed") is not True \
            or meta.get("state_finite") is not True:
        raise RuntimeError("checkpoint training gates did not pass")
    current_sources = _source_hashes()
    if meta.get("source_hashes") != current_sources:
        raise RuntimeError("runtime source drift from the trained checkpoint")
    if meta.get("layout_sha256") != _layout(events)["sha256"]:
        raise RuntimeError("event/polygon layout drift from the checkpoint")
    return path, meta


def _posterior_ensembles(model, poly: torch.Tensor, total: torch.Tensor,
                         *, n_draws: int, seed: int, device: torch.device,
                         observation_batch: int) -> torch.Tensor:
    """Batched posterior draws with an explicit private base-normal stream."""

    model.to(device).eval()
    m = len(total)
    d = int(model.hparams["dim"])
    output = torch.empty(m, int(n_draws), d, dtype=torch.float32)
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    with torch.no_grad():
        for start in range(0, m, int(observation_batch)):
            stop = min(m, start + int(observation_batch))
            context = model.embedding(poly[start:stop].to(device),
                                      total[start:stop].to(device))
            base_cpu = torch.randn(stop - start, int(n_draws), d,
                                   generator=generator)
            base = base_cpu.to(device).reshape(-1, d)
            expanded = context[:, None, :].expand(
                stop - start, int(n_draws), context.shape[-1]).reshape(
                    -1, context.shape[-1])
            sample = model.flow.push_base(base, expanded).reshape(
                stop - start, int(n_draws), d)
            output[start:stop] = sample.cpu()
            print(f"posterior SBC {stop}/{m}", flush=True)
    model.cpu().eval()
    return output


def run_sbc(args) -> Path:
    if args.sim_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA simulation was requested but is unavailable")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA posterior sampling was requested but is unavailable")
    seeds = {
        "theta": int(args.theta_seed),
        "simulator": int(args.simulator_seed),
        "posterior_base": int(args.posterior_seed),
        "ties": int(args.tie_seed),
        "prior_reference": int(args.prior_reference_seed),
    }
    if len(set(seeds.values())) != len(seeds):
        raise RuntimeError("all SBC RNG streams must have distinct seeds")
    events = load_events_cached()
    checkpoint_path, checkpoint_meta = _validate_checkpoint(events, args.name)
    model = load_model(events, args.name)
    prior = Prior()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seeds["theta"])
        truth = prior.sample(int(args.n_sbc)).cpu()
    simulator = MortalitySimulator(events, device=args.sim_device)
    simulation = simulator.simulate(
        truth, subset="Train", seed=seeds["simulator"])
    if simulation["poly"].shape != (args.n_sbc, 576) \
            or simulation["total"].shape != (args.n_sbc, 113):
        raise RuntimeError("fresh SBC simulator returned an unexpected layout")
    posterior = _posterior_ensembles(
        model, simulation["poly"], simulation["total"],
        n_draws=args.n_post, seed=seeds["posterior_base"],
        device=torch.device(args.device),
        observation_batch=args.observation_batch)
    if not bool(torch.isfinite(posterior).all()) \
            or not bool(prior.within_support(posterior.reshape(-1, 12)).all()):
        raise RuntimeError("posterior SBC draws are nonfinite or outside prior support")
    tie_generator = torch.Generator(device="cpu").manual_seed(seeds["ties"])
    ranks = randomized_normalized_ranks(
        posterior, truth, tie_generator=tie_generator)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seeds["prior_reference"])
        prior_reference = prior.sample(int(args.prior_reference_draws)).cpu()
    result = diagnostics(
        ranks, posterior, truth, prior_reference, PARAM_NAMES,
        alpha=args.alpha)
    result["calibration_gate"] = {
        "criterion": "every parameter ECDF lies inside the 95% familywise DKW band",
        "passed": result["all_parameters_inside_familywise_dkw_band"],
        "note": "finite simulation diagnostic, not proof of calibration or real-data fit",
    }

    output_dir = OUTPUT_DIR / f"phase32_sbc_{args.name}"
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "phase32_gaussian_sbc_raw.pt"
    torch.save({
        "schema": SCHEMA,
        "checkpoint_sha256": _sha(checkpoint_path),
        "theta_true": truth,
        "simulated_poly": simulation["poly"],
        "simulated_total": simulation["total"],
        "posterior": posterior,
        "randomized_normalized_ranks": ranks,
        "seeds": seeds,
    }, raw_path)
    plot_paths = plot_rank_ecdfs(
        ranks, result, output_dir, stem="phase32_gaussian_sbc_ecdf")
    plot_manifest = [{"path": str(path.resolve()), "sha256": _sha(path),
                      "bytes": path.stat().st_size} for path in plot_paths]
    report = {
        "schema": SCHEMA,
        "model": {
            "name": args.name,
            "family": "univariate mortality NPE with Gaussian event/local errors",
            "parameters": list(PARAM_NAMES),
            "checkpoint_path": str(checkpoint_path.resolve()),
            "checkpoint_sha256": _sha(checkpoint_path),
            "training_meta": checkpoint_meta,
        },
        "procedure": {
            "theta": "fresh independent draws from the exact 12-parameter prior",
            "x": "fresh MortalitySimulator draws for all 113 Train events",
            "posterior": "trained NPE conditioned on each simulated full count panel",
            "rank": result["rank_definition"],
            "n_sbc": int(args.n_sbc),
            "n_posterior": int(args.n_post),
            "simulator_device": args.sim_device,
            "model_device": args.device,
            "real_outcomes_used": False,
            "event_objects_deserialized_with_outcomes_present": True,
            "observed_vectors_called": False,
        },
        "seeds": seeds,
        "rng_streams_distinct": True,
        "diagnostics": result,
        "raw_artifact": {"path": str(raw_path.resolve()),
                         "sha256": _sha(raw_path),
                         "bytes": raw_path.stat().st_size},
        "plots": plot_manifest,
        "source_hashes": _source_hashes(),
        "environment": _environment(),
    }
    report_path = output_dir / "phase32_gaussian_sbc_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps({
        "report": str(report_path),
        "raw": str(raw_path),
        "combined_plot": str(plot_paths[-1]),
        "calibration_passed": result["calibration_gate"]["passed"],
        "aggregate_coverage": result["aggregate_coverage"],
        "bonferroni_minimum_cvm_p": result["bonferroni_minimum_cvm_p"],
    }, indent=2), flush=True)
    return report_path


def self_test() -> None:
    posterior = torch.tensor([
        [[0.0, 2.0], [1.0, 2.0], [2.0, 4.0]],
        [[1.0, 0.0], [2.0, 1.0], [3.0, 2.0]],
    ])
    truth = torch.tensor([[1.0, 3.0], [0.0, 3.0]])
    generator_a = torch.Generator().manual_seed(123)
    generator_b = torch.Generator().manual_seed(123)
    rank_a = randomized_normalized_ranks(
        posterior, truth, tie_generator=generator_a)
    rank_b = randomized_normalized_ranks(
        posterior, truth, tie_generator=generator_b)
    assert torch.equal(rank_a, rank_b)
    uniform = torch.rand((1000, 3), generator=torch.Generator().manual_seed(1))
    assert all(ecdf <= 0.08 for ecdf in [
        __import__("npe_oddrin.sbc32", fromlist=["ecdf_max_deviation"])
        .ecdf_max_deviation(uniform[:, i].numpy()) for i in range(3)])
    assert DEFAULT_SEEDS["model_initialization"] \
        != DEFAULT_SEEDS["split_and_minibatch"]
    print("phase32 Gaussian SBC self-test PASS")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    def add_train(target, *, common=True):
        if common:
            target.add_argument("--name", default=DEFAULT_NAME)
            target.add_argument("--device", default="cuda")
        target.add_argument("--bank-dir", type=Path, default=DEFAULT_BANK)
        target.add_argument("--bank-rows", type=int, default=61_440)
        target.add_argument("--build-bank", action="store_true")
        target.add_argument("--bank-sim-device", default="cuda")
        target.add_argument("--bank-batch", type=int, default=512)
        target.add_argument("--bank-seed0", type=int, default=BANK_SEED0)
        target.add_argument("--epochs", type=int, default=300)
        target.add_argument("--patience", type=int, default=20)
        target.add_argument("--init-seed", type=int,
                            default=DEFAULT_SEEDS["model_initialization"])
        target.add_argument("--train-seed", type=int,
                            default=DEFAULT_SEEDS["split_and_minibatch"])

    def add_sbc(target, *, common=True):
        if common:
            target.add_argument("--name", default=DEFAULT_NAME)
            target.add_argument("--device", default="cuda")
        target.add_argument("--n-sbc", type=int, default=500)
        target.add_argument("--n-post", type=int, default=1000)
        target.add_argument("--prior-reference-draws", type=int, default=100_000)
        target.add_argument("--observation-batch", type=int, default=8)
        target.add_argument("--alpha", type=float, default=0.05)
        target.add_argument("--sim-device", default="cuda")
        target.add_argument("--theta-seed", type=int,
                            default=DEFAULT_SEEDS["theta"])
        target.add_argument("--simulator-seed", type=int,
                            default=DEFAULT_SEEDS["simulator"])
        target.add_argument("--posterior-seed", type=int,
                            default=DEFAULT_SEEDS["posterior_base"])
        target.add_argument("--tie-seed", type=int,
                            default=DEFAULT_SEEDS["ties"])
        target.add_argument("--prior-reference-seed", type=int,
                            default=DEFAULT_SEEDS["prior_reference"])

    add_train(sub.add_parser("train"))
    add_sbc(sub.add_parser("sbc"))
    both = sub.add_parser("all")
    add_train(both)
    add_sbc(both, common=False)
    sub.add_parser("self-test")
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.command == "self-test":
        self_test()
    elif args.command == "train":
        train_clean(args)
    elif args.command == "sbc":
        run_sbc(args)
    elif args.command == "all":
        train_clean(args)
        run_sbc(args)
    else:  # pragma: no cover
        raise AssertionError(args.command)


if __name__ == "__main__":
    main()
