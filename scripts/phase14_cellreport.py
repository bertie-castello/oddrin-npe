"""Phase 14: conservation-correct cell-field reporting dropout.

This is a preregistered, isolated replacement for the rejected polygon-level
ZIPoly subtraction.  It uses the established Student-t simulator plus one
parameter, ``pi_drop``.  The suppression scale is fixed a priori at exactly one
latent death and cannot be tuned from the CLI.  Dropout is applied to disjoint
finest-polygon cell groups before totals or polygons are aggregated.

The real test-event outcome attributes are not referenced until the final
predictive has been drawn and saved.  Legacy Event objects contain them, so all
design copies replace outcomes by NaN sentinels immediately after extracting
train-only conditioning values.  Training/early stopping use prior simulations;
null and SBC controls use fresh simulated observations.  Since this
dissertation's test split has already been inspected by earlier phases, Phase
14 remains a repeated-benchmark result, not a newly pristine external set.

GPU production:
  python scripts/phase14_cellreport.py --device cuda

CPU-only implementation tests:
  python scripts/phase14_cellreport.py --self-test
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from _common import (crps_ensemble, metrics_block, pred_plot, randomized_pit,
                     threshold_weighted_crps)
from _phase5 import test_metrics
from npe_oddrin.cellreport import (
    CELLREPORT_BOUNDS, CELLREPORT_DIM, CELLREPORT_NAMES, DROP_COUNT_SCALE,
    PI_DROP_MAX, REPORTING_RULE, CellReportingPrior,
    CellReportingStudentTSimulator, event_design_sha256, mapping_record,
    null_equivalence,
    self_test as cellreport_self_test)
from npe_oddrin.config import (CACHE_DIR, LOG_OFFSET, OUTPUT_DIR,
                               TRAIN_DEVICE_ENV)
from npe_oddrin.data import load_events_cached, observed_vectors
from npe_oddrin.flows import ParamTransform
from npe_oddrin.npe import NPEModel, load_model, save_model, train_npe
from npe_oddrin.robust_sim import StudentTSimulator


SCHEMA = "phase14_cellreport_v1"
CHUNK = 512
PRIOR_SEED0 = 141_000
BASE_SIM_SEED0 = 241_000
REPORT_SIM_SEED0 = 341_000
MODEL_INIT_SEED = 14
MODEL_TRAIN_SEED = 1_000_017
NULL_THETA_SEED = 441_000
NULL_SIM_SEED = 441_100
AUDIT_SIM_SEED = 441_200
SBC_THETA_SEED = 541_000
SBC_SIM_SEED = 541_100
SBC_POST_SEED = 541_200
NULL_CONTROL_THETA_SEED = 641_000
NULL_CONTROL_SIM_SEED = 641_100
NULL_CONTROL_POST_SEED = 641_200
REAL_POST_SEED = 741_000
TRAIN_PPC_SEED = 841_000
FINAL_PPC_SEED = 941_000
NULL_PI_MEAN_MAX = 0.25

PREREGISTRATION = {
    "model": "Student-t mortality plus finest-disjoint-cell-group dropout",
    "drop_probability": "pi_drop / (1 + latent_group_count / 1 death)",
    "drop_count_scale": DROP_COUNT_SCALE,
    "drop_count_scale_tunable": False,
    "assignment_rule": REPORTING_RULE,
    "pi_prior": [0.0, PI_DROP_MAX],
    "null": "pi_drop=0 bit-exact Student-t simulator",
    "null_control_gate": f"mean inferred pi_drop < {NULL_PI_MEAN_MAX}",
    "sbc_gate": (
        "fresh prior-predictive SBC must be finite and avoid obvious collapse: "
        ">=3 occupied decile bins, abs(mean rank-.5)<=.45, coverage90>=.25 "
        "for every parameter"),
    "selection_policy": "one fixed model; no lambda/model sweep",
    "test_policy": (
        "test outcome attributes first referenced after checkpoint, posterior, "
        "controls, train-only PPC, and final predictive are fixed"),
}


def _sha_path(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha_tensor(value: torch.Tensor) -> str:
    return hashlib.sha256(
        value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _json(path: Path, value: dict):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def source_record() -> dict:
    root = Path(__file__).resolve().parent.parent
    files = [
        root / "npe_oddrin" / "cellreport.py", Path(__file__).resolve(),
        root / "npe_oddrin" / "simulator.py",
        root / "npe_oddrin" / "robust_sim.py",
        root / "npe_oddrin" / "npe.py",
        root / "npe_oddrin" / "embedding.py",
        root / "npe_oddrin" / "flows.py",
        root / "npe_oddrin" / "priors.py",
        root / "npe_oddrin" / "config.py",
    ]
    return {str(path.relative_to(root)): _sha_path(path) for path in files}


def load_redacted_design_and_train_observation():
    """Expose train outcomes only; make test values inaccessible pre-release."""
    loaded = load_events_cached()
    train_total = torch.log(torch.tensor([
        event.total_mort for event in loaded if event.flag == "Train"])
        + LOG_OFFSET)
    train_poly = torch.cat([
        torch.log(event.poly_obs + LOG_OFFSET)
        for event in loaded if event.flag == "Train"])
    events = [replace(
        event, total_mort=float("nan"),
        poly_obs=torch.full((len(event.poly_cell_idx),), float("nan"),
                            dtype=event.pop.dtype))
        for event in loaded]
    del loaded
    if not all(np.isnan(event.total_mort)
               and bool(torch.isnan(event.poly_obs).all()) for event in events):
        raise AssertionError("event outcome redaction failed")
    provenance = {
        "legacy_event_objects_loaded": True,
        "train_outcome_values_extracted_for_conditioning": True,
        "test_outcome_attributes_referenced_before_predictive_save": False,
        "all_design_event_outcome_fields_replaced_by_nan": True,
        "observed_vectors_called_before_predictive_save": False,
    }
    return events, train_total, train_poly, provenance


def bank_identity(events, device) -> dict:
    resolved = torch.device(device)
    accelerator = None
    if resolved.type == "cuda":
        accelerator = {
            "name": torch.cuda.get_device_name(resolved),
            "capability": list(torch.cuda.get_device_capability(resolved)),
            "cudnn_version": torch.backends.cudnn.version(),
        }
    return {
        "schema": SCHEMA,
        "simulator": "CellReportingStudentTSimulator",
        "dimension": CELLREPORT_DIM,
        "bounds": {str(k): list(v) for k, v in CELLREPORT_BOUNDS.items()},
        "preregistration": PREREGISTRATION,
        "mapping": mapping_record(events),
        "device": str(resolved), "accelerator": accelerator,
        "dtype": "torch.float32",
        "chunk_rows": CHUNK,
        "seed_schedule": {
            "prior": "PRIOR_SEED0 + chunk_index",
            "base_simulator": "BASE_SIM_SEED0 + chunk_index",
            "reporting": "REPORT_SIM_SEED0 + chunk_index",
            "values": [PRIOR_SEED0, BASE_SIM_SEED0, REPORT_SIM_SEED0],
        },
        "source_sha256": source_record(),
        "event_design_sha256_outcomes_excluded": event_design_sha256(events),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "platform": platform.platform(),
    }


def _identity_digest(identity: dict) -> str:
    raw = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def training_split_record(n_rows: int) -> dict:
    """Reproduce core ``train_npe``'s first seeded permutation for provenance."""
    generator = torch.Generator(device="cpu").manual_seed(MODEL_TRAIN_SEED)
    permutation = torch.randperm(int(n_rows), generator=generator)
    n_validation = int(n_rows * 0.1)
    validation = permutation[:n_validation]
    fit = permutation[n_validation:]
    return {
        "seed": MODEL_TRAIN_SEED,
        "n_fit": int(len(fit)), "n_validation": int(len(validation)),
        "fit_index_sha256": _sha_tensor(fit),
        "validation_index_sha256": _sha_tensor(validation),
        "performed_before_training": True,
        "outcome_blind_prior_simulation_rows": True,
    }


def build_bank(target: int, events, sim, prior, bank_dir: Path, *,
               device) -> dict:
    """Build a resumable bank with fail-closed configuration provenance."""
    if target < CHUNK or target % CHUNK:
        raise ValueError(f"bank target must be a positive multiple of {CHUNK}")
    bank_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = bank_dir / "manifest.json"
    identity = bank_identity(events, device)
    digest = _identity_digest(identity)
    old = None
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if old.get("identity_digest") != digest:
            raise RuntimeError(
                "existing reporting bank manifest does not match code, data, "
                "device, mapping, seeds, or preregistered model")
    else:
        _json(manifest_path, {
            "identity": identity, "identity_digest": digest,
            "completed_rows": 0, "chunks": [],
        })

    n_events = len(events)
    n_polygons = sum(len(event.poly_cell_idx) for event in events)

    def validate_chunk(path, index):
        item = torch.load(path, map_location="cpu", weights_only=True)
        if set(item) != {"theta", "total", "poly", "metadata"}:
            raise RuntimeError(f"invalid fields in {path}")
        metadata = item["metadata"]
        expected_metadata = {
            "schema": SCHEMA, "identity_digest": digest,
            "chunk_index": index, "prior_seed": PRIOR_SEED0 + index,
            "base_simulator_seed": BASE_SIM_SEED0 + index,
            "reporting_seed": REPORT_SIM_SEED0 + index,
        }
        for key, expected in expected_metadata.items():
            if metadata.get(key) != expected:
                raise RuntimeError(f"invalid {key} in {path}")
        expected_shapes = {
            "theta": (CHUNK, CELLREPORT_DIM),
            "total": (CHUNK, n_events),
            "poly": (CHUNK, n_polygons),
        }
        for key, expected_shape in expected_shapes.items():
            tensor = item[key]
            if tensor.shape != expected_shape or tensor.dtype != torch.float32:
                raise RuntimeError(f"invalid {key} shape/dtype in {path}")
            if not bool(torch.isfinite(tensor).all()):
                raise RuntimeError(f"non-finite {key} in {path}")
            if metadata.get(f"{key}_sha256") != _sha_tensor(tensor):
                raise RuntimeError(f"stored {key} hash mismatch in {path}")
        return item

    files = sorted(bank_dir.glob("chunk_*.pt"))
    recorded_chunks = [] if old is None else old.get("chunks", [])
    if old is not None and old.get("completed_rows") != len(recorded_chunks) * CHUNK:
        raise RuntimeError("bank manifest completed_rows/chunks disagree")
    if len(recorded_chunks) > len(files):
        raise RuntimeError("bank manifest names chunks missing from disk")
    for index, path in enumerate(files):
        if path.name != f"chunk_{index:04d}.pt":
            raise RuntimeError("bank chunks are not contiguous")
        validate_chunk(path, index)
        if index < len(recorded_chunks):
            recorded = recorded_chunks[index]
            if recorded.get("file") != path.name \
                    or recorded.get("sha256") != _sha_path(path):
                raise RuntimeError(f"manifest file hash mismatch for {path}")
    needed = target // CHUNK
    start = time.time()
    for index in range(len(files), needed):
        prior_seed = PRIOR_SEED0 + index
        base_seed = BASE_SIM_SEED0 + index
        reporting_seed = REPORT_SIM_SEED0 + index
        torch.manual_seed(prior_seed)
        theta = prior.sample(CHUNK)
        # Audit the first generated chunk.  The pure primitive and mandatory
        # preflight test every invariant; avoiding 170 GPU synchronizations in
        # every later chunk keeps the production build fast.
        audit_this = index == 0
        out = sim.simulate(
            theta, subset="All", seed=base_seed,
            reporting_seed=reporting_seed, return_audit=audit_this)
        if audit_this:
            audit = out.pop("audit")
            gates = [audit["all_common_field_equalities_exact"],
                     audit["all_nested_pairs_monotone"],
                     audit["all_partition_events_conserve"],
                     audit["all_removal_balances_exact"],
                     audit["all_cells_nonincreasing"]]
            if not all(gates):
                raise RuntimeError(f"first-bank-chunk invariant failure: {audit}")
            audit = {k: v for k, v in audit.items() if k != "rows"}
        else:
            audit = {"audited": False,
                     "reason": "construction identical; preflight/first chunk audited"}
        payload = {
            "theta": theta.cpu(), "total": out["total"], "poly": out["poly"],
            "metadata": {
                "schema": SCHEMA, "identity_digest": digest,
                "chunk_index": index, "prior_seed": prior_seed,
                "base_simulator_seed": base_seed,
                "reporting_seed": reporting_seed, "audit": audit,
                "theta_sha256": _sha_tensor(theta),
                "total_sha256": _sha_tensor(out["total"]),
                "poly_sha256": _sha_tensor(out["poly"]),
            },
        }
        path = bank_dir / f"chunk_{index:04d}.pt"
        tmp = path.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        tmp.replace(path)
        elapsed = max(time.time() - start, 1e-9)
        print(f"bank {index + 1}/{needed}: {(index-len(files)+1)*CHUNK} new rows "
              f"at {(index-len(files)+1)*CHUNK/elapsed:.1f}/s", flush=True)

    chunks, theta, total, poly = [], [], [], []
    all_files = sorted(bank_dir.glob("chunk_*.pt"))
    for index, path in enumerate(all_files):
        item = validate_chunk(path, index)
        chunks.append({
            "file": path.name, "sha256": _sha_path(path),
            **item["metadata"],
        })
        if index < needed:
            theta.append(item["theta"]); total.append(item["total"])
            poly.append(item["poly"])
    manifest = {
        "identity": identity, "identity_digest": digest,
        "completed_rows": len(all_files) * CHUNK, "chunks": chunks,
    }
    _json(manifest_path, manifest)
    return {"theta": torch.cat(theta), "total": torch.cat(total),
            "poly": torch.cat(poly), "manifest": manifest,
            "manifest_path": str(manifest_path)}


@torch.no_grad()
def sample_model(model, n, poly, total, *, seed: int, device) -> torch.Tensor:
    torch.manual_seed(int(seed))
    model.to(device).eval()
    return model.sample(n, poly.to(device), total.to(device)).cpu()


def simulated_controls(model, sim, prior, train_event_mask,
                       polygon_train_mask, *, args) -> dict:
    """Prior SBC plus a boundary-null control, using simulated data only."""
    torch.manual_seed(SBC_THETA_SEED)
    truth = prior.sample(args.control_obs)
    out = sim.simulate(
        truth, subset="All", seed=SBC_SIM_SEED,
        reporting_seed=SBC_SIM_SEED + 1)
    ranks = []
    for row in range(args.control_obs):
        post = sample_model(
            model, args.control_draws,
            out["poly"][row:row + 1, polygon_train_mask],
            out["total"][row:row + 1, train_event_mask],
            seed=SBC_POST_SEED + row, device=args.device)
        ranks.append((post < truth[row]).float().mean(dim=0))
    ranks = torch.stack(ranks)
    sbc = {
        "n_observations": args.control_obs,
        "draws_per_observation": args.control_draws,
        "rank_mean": ranks.mean(0).tolist(),
        "coverage50": float(((ranks >= .25) & (ranks <= .75)).float().mean()),
        "coverage90": float(((ranks >= .05) & (ranks <= .95)).float().mean()),
        "ranks_sha256": _sha_tensor(ranks),
        "finite": bool(torch.isfinite(ranks).all()),
    }
    failures = []
    for index, name in enumerate(CELLREPORT_NAMES):
        values = ranks[:, index]
        occupied = int(torch.unique(
            torch.clamp((values * 10).long(), max=9)).numel())
        coverage90 = float(((values >= .05) & (values <= .95)).float().mean())
        if occupied < 3:
            failures.append(f"{name}: fewer than 3 occupied rank bins")
        if abs(float(values.mean()) - 0.5) > 0.45:
            failures.append(f"{name}: all ranks at one extreme")
        if coverage90 < 0.25:
            failures.append(f"{name}: 90% coverage below 25%")
    if not sbc["finite"]:
        failures.append("non-finite posterior rank")
    sbc["gate"] = {
        "passed": not failures, "hard_failures": failures,
        "thresholds": {"minimum_occupied_rank_bins": 3,
                       "maximum_absolute_mean_rank_from_half": 0.45,
                       "minimum_per_parameter_coverage90": 0.25},
    }
    if failures:
        raise RuntimeError(f"simulated SBC collapse gate failed: {failures}")

    torch.manual_seed(NULL_CONTROL_THETA_SEED)
    null_theta = prior.base.sample(args.null_control_obs)
    augmented = torch.cat((null_theta, torch.zeros(args.null_control_obs, 1)), 1)
    null_out = sim.simulate(
        augmented, subset="All", seed=NULL_CONTROL_SIM_SEED,
        reporting_seed=NULL_CONTROL_SIM_SEED + 1)
    pi_means, pi_medians = [], []
    for row in range(args.null_control_obs):
        post = sample_model(
            model, args.control_draws,
            null_out["poly"][row:row + 1, polygon_train_mask],
            null_out["total"][row:row + 1, train_event_mask],
            seed=NULL_CONTROL_POST_SEED + row, device=args.device)
        pi_means.append(float(post[:, -1].mean()))
        pi_medians.append(float(post[:, -1].median()))
    null_mean = float(np.mean(pi_means))
    null_control = {
        "n_observations": args.null_control_obs,
        "draws_per_observation": args.control_draws,
        "pi_mean_by_observation": pi_means,
        "pi_median_by_observation": pi_medians,
        "mean_pi": null_mean, "gate_max_mean_pi": NULL_PI_MEAN_MAX,
        "gate_passed": null_mean < NULL_PI_MEAN_MAX,
        "uses_real_outcomes": False,
    }
    if not null_control["gate_passed"]:
        raise RuntimeError(
            f"pi=0 simulated control failed: mean inferred pi={null_mean:.3f}")
    return {"prior_sbc": sbc, "pi0_boundary_control": null_control}


def zero_metrics(y_log, predictive_log, mask) -> dict:
    y = np.rint(np.exp(y_log[mask]) - LOG_OFFSET).clip(min=0)
    pred = np.rint(np.exp(predictive_log[:, mask]) - LOG_OFFSET).clip(min=0)
    probability = (pred < .5).mean(0)
    observed = (y < .5).astype(float)
    return {
        "n": int(mask.sum()),
        "brier": float(np.square(probability - observed).mean()),
        "predicted_nonzero": float((pred >= .5).sum(1).mean()),
        "observed_nonzero": int((y >= .5).sum()),
        "probability_sha256": hashlib.sha256(
            np.ascontiguousarray(probability).tobytes()).hexdigest(),
    }


def save_final_outputs(name, post, prediction, setup, metadata, *, args,
                       predictive_path: Path):
    """Score an already-persisted predictive and save standard artifacts."""
    prefix = f"phase14_{name}"
    if not predictive_path.exists():
        raise RuntimeError("final predictive was not persisted before scoring")
    metadata["artifacts"]["predictive_pt"] = {
        "path": str(predictive_path), "sha256": _sha_path(predictive_path)}

    # Only now expose the held-out masks/outcomes to metric code.
    total = prediction["total"].numpy()
    poly = prediction["poly"].numpy()
    metrics = test_metrics(setup, total, poly)
    y_total, y_poly = setup.log_total.numpy(), setup.log_poly.numpy()
    train_event = setup.train_ev.numpy()
    train_polygon = setup.train_poly.numpy()
    zero = {
        "train": zero_metrics(y_poly, poly, train_polygon),
        "test": zero_metrics(y_poly, poly, ~train_polygon),
    }
    metadata["test_metrics"] = metrics
    metadata["zero_diagnostics"] = zero
    metadata["test_outcome_values_first_referenced_after_predictive_save"] = True

    posterior_parquet = OUTPUT_DIR / f"{prefix}_posterior.parquet"
    poly_parquet = OUTPUT_DIR / f"{prefix}_predictive_poly.parquet"
    total_parquet = OUTPUT_DIR / f"{prefix}_predictive_total.parquet"
    pd.DataFrame({"tensor": post.tolist()}).to_parquet(posterior_parquet)
    pd.DataFrame({"tensor": poly.tolist()}).to_parquet(poly_parquet)
    pd.DataFrame({"tensor": total.tolist()}).to_parquet(total_parquet)
    for label, path in (("posterior_parquet", posterior_parquet),
                        ("predictive_poly_parquet", poly_parquet),
                        ("predictive_total_parquet", total_parquet)):
        metadata["artifacts"][label] = {
            "path": str(path), "sha256": _sha_path(path)}

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    pred_plot(axes[0], y_total, total, train_event, f"{name} -- TOTAL")
    pred_plot(axes[1], y_poly, poly, train_polygon, f"{name} -- SUBNATIONAL")
    fig.tight_layout()
    figure_path = OUTPUT_DIR / f"{prefix}_predcheck.png"
    fig.savefig(figure_path, dpi=150); plt.close(fig)
    metadata["artifacts"]["predictive_plot"] = {
        "path": str(figure_path), "sha256": _sha_path(figure_path)}

    metrics_path = OUTPUT_DIR / f"{prefix}_metrics.txt"
    with metrics_path.open("w") as handle:
        handle.write("Phase 14 conservation-correct cell-field reporting dropout\n")
        handle.write(json.dumps(PREREGISTRATION, indent=2) + "\n\n")
        handle.write("posterior means:\n")
        for index, parameter in enumerate(CELLREPORT_NAMES):
            handle.write(f"  {parameter:22s} {post[:, index].mean():+.4f} "
                         f"(sd {post[:, index].std():.4f})\n")
        handle.write("\nproper test metrics:\n")
        for key, value in metrics.items():
            handle.write(f"  {key:24s} {value:+.6f}\n")
        handle.write(f"\nzero diagnostics: {json.dumps(zero, indent=2)}\n\n")
        metrics_block(y_total, total, train_event, "total / train", handle)
        metrics_block(y_total, total, ~train_event, "total / test", handle)
        metrics_block(y_poly, poly, train_polygon, "polygon / train", handle)
        metrics_block(y_poly, poly, ~train_polygon, "polygon / test", handle)
    metadata["artifacts"]["metrics"] = {
        "path": str(metrics_path), "sha256": _sha_path(metrics_path)}
    return metrics


def parser():
    value = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter)
    value.add_argument("--self-test", action="store_true")
    value.add_argument("--name", default="npe_cellreport_t_scale1")
    value.add_argument("--device", default="cuda")
    value.add_argument("--allow-cpu", action="store_true")
    value.add_argument("--bank-target", type=int, default=61440)
    value.add_argument("--epochs", type=int, default=300)
    value.add_argument("--patience", type=int, default=20)
    value.add_argument("--batch-size", type=int, default=512)
    value.add_argument("--post-samples", type=int, default=4000)
    value.add_argument("--n-pred", type=int, default=2000)
    value.add_argument("--control-obs", type=int, default=24)
    value.add_argument("--null-control-obs", type=int, default=12)
    value.add_argument("--control-draws", type=int, default=512)
    value.add_argument("--skip-train", action="store_true")
    value.add_argument("--overwrite", action="store_true")
    return value


def main():
    args = parser().parse_args()
    if args.self_test:
        print(json.dumps(cellreport_self_test(), indent=2))
        return
    device = torch.device(args.device)
    if device.type != "cuda" and not args.allow_cpu:
        raise SystemExit("production requires CUDA; --allow-cpu is smoke-only")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    if min(args.post_samples, args.n_pred, args.control_obs,
           args.null_control_obs, args.control_draws) < 2:
        raise SystemExit("sample/control counts must be at least two")
    if args.n_pred > args.post_samples:
        raise SystemExit("--n-pred cannot exceed --post-samples")
    os.environ[TRAIN_DEVICE_ENV] = str(device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    (events, train_total_observation, train_polygon_observation,
     outcome_provenance) = load_redacted_design_and_train_observation()
    mapping = mapping_record(events)
    sim = CellReportingStudentTSimulator(events, device=device)
    prior = CellReportingPrior()
    train_event_mask = torch.tensor([event.flag == "Train" for event in events])
    polygon_event = sim.poly_event_index("All")
    polygon_train_mask = train_event_mask[polygon_event]

    # Mandatory actual-simulator null and non-null invariant preflight.
    torch.manual_seed(NULL_THETA_SEED)
    theta_null = prior.base.sample(2)
    base = StudentTSimulator(events, device=device)
    null = null_equivalence(
        base, sim, theta_null, subset="All", seed=NULL_SIM_SEED)
    if not all(null[key] for key in
               ("total_bit_exact", "polygon_bit_exact", "report_rng_unchanged")):
        raise RuntimeError(f"bit-exact null preflight failed: {null}")
    torch.manual_seed(NULL_THETA_SEED + 1)
    theta_audit = prior.sample(2)
    audited = sim.simulate(
        theta_audit, subset="All", seed=AUDIT_SIM_SEED,
        reporting_seed=AUDIT_SIM_SEED + 1, return_audit=True)["audit"]
    if not all(audited[key] for key in (
            "all_common_field_equalities_exact",
            "all_nested_pairs_monotone",
            "all_partition_events_conserve",
            "all_removal_balances_exact",
            "all_cells_nonincreasing")):
        raise RuntimeError(f"common-field preflight failed: {audited}")

    bank_dir = CACHE_DIR / "simbank_cellreport_t_scale1_v1"
    bank = build_bank(args.bank_target, events, sim, prior, bank_dir,
                      device=device)
    theta = bank["theta"]
    total_train = bank["total"][:, train_event_mask].contiguous()
    poly_train = bank["poly"][:, polygon_train_mask].contiguous()

    checkpoint_path = CACHE_DIR / f"{args.name}.pt"
    if checkpoint_path.exists() and not args.skip_train and not args.overwrite:
        raise FileExistsError(
            f"{checkpoint_path} exists; use --skip-train or explicit --overwrite")
    training = {}
    if args.skip_train:
        model = load_model(events, args.name)
        checkpoint = torch.load(checkpoint_path, map_location="cpu",
                                weights_only=True)
        saved = checkpoint.get("meta", {})
        if saved.get("bank_identity_digest") != bank["manifest"]["identity_digest"]:
            raise RuntimeError("checkpoint bank/config provenance mismatch")
        training = saved.get("training", {})
        if training.get("n_simulations") != args.bank_target:
            raise RuntimeError(
                "checkpoint simulation count differs from requested bank target")
    else:
        torch.manual_seed(MODEL_INIT_SEED)
        model = NPEModel(
            events, subset="Train", use_poly=True, dim=CELLREPORT_DIM,
            transform=ParamTransform(CELLREPORT_DIM, CELLREPORT_BOUNDS))
        start = time.time()
        history = train_npe(
            model, theta, poly_train, total_train,
            batch_size=args.batch_size, max_epochs=args.epochs,
            patience=args.patience, seed=MODEL_TRAIN_SEED)
        training = {
            "model_initialisation_seed": MODEL_INIT_SEED,
            "training_split_and_minibatch_seed": MODEL_TRAIN_SEED,
            "initialisation_and_training_streams_distinct": True,
            "minutes": (time.time() - start) / 60,
            "history": history, "n_simulations": len(theta),
            "split": training_split_record(len(theta)),
            "normalization_fit_on_simulation_training_partition_only": True,
            "conditioning_dimensions": {
                "train_events": int(train_event_mask.sum()),
                "train_polygons": int(polygon_train_mask.sum()),
            },
        }
        save_model(model, args.name, meta={
            "schema": SCHEMA, "simulator": "CellReportingStudentTSimulator",
            "preregistration": PREREGISTRATION, "mapping": mapping,
            "bank_manifest": bank["manifest_path"],
            "bank_identity_digest": bank["manifest"]["identity_digest"],
            "source_sha256": source_record(), "training": training,
        })

    controls = simulated_controls(
        model, sim, prior, train_event_mask, polygon_train_mask, args=args)

    # Train observations were extracted without touching test outcome
    # attributes, and design Event objects carry only NaN outcome sentinels.
    # The canonical all-event accessor remains deferred until after release.
    real_post = sample_model(
        model, args.post_samples, train_polygon_observation[None, :],
        train_total_observation[None, :], seed=REAL_POST_SEED,
        device=device)
    if not bool(torch.isfinite(real_post).all()):
        raise RuntimeError("real posterior contains non-finite values")
    posterior_pt = OUTPUT_DIR / f"phase14_{args.name}_posterior.pt"
    torch.save({"schema": SCHEMA, "samples": real_post,
                "seed": REAL_POST_SEED}, posterior_pt)

    # Train-only PPC is diagnostic, not a tuning step.
    train_pred = sim.simulate(
        real_post[:args.n_pred], subset="Train", seed=TRAIN_PPC_SEED,
        reporting_seed=TRAIN_PPC_SEED + 1)
    train_zero = zero_metrics(
        train_polygon_observation.numpy(), train_pred["poly"].numpy(),
        np.ones(len(train_polygon_observation), dtype=bool))

    # Fix and persist the final predictive before test masks/outcomes are used.
    prediction = sim.simulate(
        real_post[:args.n_pred], subset="All", seed=FINAL_PPC_SEED,
        reporting_seed=FINAL_PPC_SEED + 1, return_audit=True)
    if not all(prediction["audit"][key] for key in (
            "all_common_field_equalities_exact",
            "all_nested_pairs_monotone",
            "all_partition_events_conserve",
            "all_removal_balances_exact",
            "all_cells_nonincreasing")):
        raise RuntimeError("final predictive invariant gate failed")

    predictive_path = OUTPUT_DIR / f"phase14_{args.name}_predictive.pt"
    torch.save({
        "schema": SCHEMA, "posterior": real_post,
        "total": prediction["total"], "poly": prediction["poly"],
        "event_index": prediction["event_index"],
        "audit": prediction["audit"],
        "seeds": {"posterior": REAL_POST_SEED,
                  "predictive_base": FINAL_PPC_SEED,
                  "predictive_reporting": FINAL_PPC_SEED + 1},
    }, predictive_path)

    # First explicit construction/indexing of held-out outcomes: every model,
    # control, posterior and predictive choice above is already immutable.
    observed_events = load_events_cached()
    log_total, log_poly, _, _, train_event, train_polygon = observed_vectors(
        observed_events)
    del observed_events
    if not torch.equal(train_event, train_event_mask) \
            or not torch.equal(train_polygon, polygon_train_mask):
        raise RuntimeError("observed masks do not align with predictive design")
    if prediction["total"].shape[1] != len(log_total) \
            or prediction["poly"].shape[1] != len(log_poly):
        raise RuntimeError("final predictive columns do not align with observations")
    if not torch.equal(prediction["event_index"], torch.arange(len(log_total))):
        raise RuntimeError("final predictive event ordering is not canonical All order")
    if not torch.equal(train_total_observation, log_total[train_event]) \
            or not torch.equal(train_polygon_observation, log_poly[train_polygon]):
        raise RuntimeError("pre-release train observations changed alignment")

    class SetupView:
        pass
    setup = SetupView()
    setup.log_total, setup.log_poly = log_total, log_poly
    setup.train_ev, setup.train_poly = train_event, train_polygon
    setup.dim, setup.param_names, setup.sim = (
        CELLREPORT_DIM, CELLREPORT_NAMES, sim)

    meta_path = OUTPUT_DIR / f"phase14_{args.name}_meta.json"
    metadata = {
        "schema": SCHEMA, "arguments": vars(args),
        "preregistration": PREREGISTRATION,
        "repeated_benchmark_caveat": (
            "Earlier phases inspected this test split; no Phase-14 choice uses "
            "it, but only an external dataset can provide pristine confirmation."),
        "mapping": mapping, "null_equivalence": null,
        "preflight_audit": {k: v for k, v in audited.items() if k != "rows"},
        "bank_manifest": bank["manifest_path"],
        "bank_identity_digest": bank["manifest"]["identity_digest"],
        "training": training, "simulated_controls": controls,
        "outcome_access_provenance": outcome_provenance,
        "final_predictive_alignment": {
            "event_mask_exact": True, "polygon_mask_exact": True,
            "event_index_canonical": True,
            "train_observation_recheck_exact": True,
            "total_shape": list(prediction["total"].shape),
            "polygon_shape": list(prediction["poly"].shape),
        },
        "train_only_zero_diagnostic": train_zero,
        "seeds": {
            "prior_bank0": PRIOR_SEED0, "base_bank0": BASE_SIM_SEED0,
            "report_bank0": REPORT_SIM_SEED0,
            "model_initialisation": MODEL_INIT_SEED,
            "model_training": MODEL_TRAIN_SEED,
            "null_theta": NULL_THETA_SEED, "null_sim": NULL_SIM_SEED,
            "audit_sim": AUDIT_SIM_SEED, "sbc_theta": SBC_THETA_SEED,
            "sbc_sim": SBC_SIM_SEED, "sbc_posterior0": SBC_POST_SEED,
            "null_control_theta": NULL_CONTROL_THETA_SEED,
            "null_control_sim": NULL_CONTROL_SIM_SEED,
            "null_control_posterior0": NULL_CONTROL_POST_SEED,
            "real_posterior": REAL_POST_SEED,
            "train_predictive": TRAIN_PPC_SEED,
            "final_predictive": FINAL_PPC_SEED,
        },
        "source_sha256": source_record(),
        "artifacts": {
            "checkpoint": {"path": str(checkpoint_path),
                           "sha256": _sha_path(checkpoint_path)},
            "posterior_pt": {"path": str(posterior_pt),
                             "sha256": _sha_path(posterior_pt)},
        },
    }
    save_final_outputs(args.name, real_post, prediction, setup, metadata,
                       args=args, predictive_path=predictive_path)
    metadata["all_gates_passed"] = True
    _json(meta_path, metadata)
    print(f"Phase 14 complete: {meta_path}", flush=True)


if __name__ == "__main__":
    main()
