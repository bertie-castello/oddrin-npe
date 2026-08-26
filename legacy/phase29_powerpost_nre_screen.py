#!/usr/bin/env python3
"""CUDA-only, outcome-blind Student-t power-posterior feasibility screen.

This script answers only whether calibrated NRE likelihood ratios support
stable self-normalised importance weights.  It cannot load real outcomes,
score test events, or train a beta-conditioned NPE.  A pass means
``GO_REVIEW_BETA_NPE`` rather than production authorization.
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

from npe_oddrin.config import CACHE_DIR, OUTPUT_DIR
from npe_oddrin.powerpost29 import (
    AffineCalibrator,
    BETA_GRID,
    Phase29RatioNetwork,
    SCHEMA,
    array_sha256,
    assert_dependency_locks,
    calibrated_grid,
    calibrated_role_logits,
    classifier_metrics,
    correlation_audit,
    deterministic_derangement,
    evaluate_release_gate,
    file_sha256,
    fit_affine_calibrator,
    frozen_bank_roles,
    load_locked_student_bank,
    load_redacted_design,
    retrieval_metrics,
    snis_diagnostics,
    train_ratio_estimator,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REDACTED = OUTPUT_DIR / "phase21_crosssplit_redacted_design_v2.pt"
DEFAULT_BANK = CACHE_DIR / "simbank_t"
DEFAULT_OUTPUT = OUTPUT_DIR / "phase29_student_powerpost_nre_feasibility.json"
DEFAULT_CHECKPOINT_DIR = CACHE_DIR / "phase29_powerpost_nre"

MODEL_SEEDS = (29_013_001, 29_013_002)
STREAM_OFFSETS = {
    "minibatch": 100_003,
    "training_negative": 200_003,
}
ROLE_NEGATIVE_SEEDS = {
    "early": 29_014_001,
    "calibration": 29_014_002,
    "audit": 29_014_003,
}
CONTEXT_SELECTION_SEED = 29_015_001
POOL_SELECTION_SEED = 29_015_002
N_CONTEXTS = 256
POOL_SIZE = 4_096


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _atomic_torch(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def _source_hashes() -> dict:
    package = ROOT / "npe_oddrin"
    return {
        "phase29_module_sha256": file_sha256(package / "powerpost29.py"),
        "phase29_script_sha256": file_sha256(Path(__file__).resolve()),
        "locked_dependencies": assert_dependency_locks(package),
    }


def _fixed_selection(roles) -> tuple[np.ndarray, np.ndarray, dict]:
    context_rng = np.random.default_rng(CONTEXT_SELECTION_SEED)
    context = np.sort(context_rng.choice(
        roles.audit, size=N_CONTEXTS, replace=False)).astype(np.int64)
    pool_source = np.concatenate((roles.early, roles.calibration))
    pool_rng = np.random.default_rng(POOL_SELECTION_SEED)
    pool = pool_rng.choice(pool_source, size=POOL_SIZE,
                           replace=False).astype(np.int64)
    if len(np.intersect1d(context, pool)):
        raise AssertionError("held-out contexts overlap the independent prior pool")
    return context, pool, {
        "context_selection_seed": CONTEXT_SELECTION_SEED,
        "pool_selection_seed": POOL_SELECTION_SEED,
        "n_contexts": len(context), "pool_size": len(pool),
        "contexts_from_final_audit_only": True,
        "pool_from_early_and_calibration_roles_only": True,
        "context_index_sha256": array_sha256(context),
        "pool_index_sha256": array_sha256(pool),
    }


def _build_calibrator(model, theta, poly, total, roles, negative, device,
                      batch_size) -> tuple[AffineCalibrator, dict]:
    # Identity is used only to fetch raw logits; the fitted affine map uses the
    # calibration role and is then frozen before the audit role is touched.
    raw_pos, raw_neg = calibrated_role_logits(
        model, theta, poly, total, roles.calibration,
        negative["calibration"], AffineCalibrator(0.0, 1.0),
        device=device, batch_size=batch_size)
    raw = np.concatenate((raw_pos, raw_neg))
    label = np.concatenate((np.ones(len(raw_pos)), np.zeros(len(raw_neg))))
    calibrator = fit_affine_calibrator(raw, label)
    return calibrator, {
        "fit_role": "calibration", "n_balanced_pairs": len(raw),
        "intercept": calibrator.intercept, "slope": calibrator.slope,
        "raw_calibration_metrics": classifier_metrics(raw_pos, raw_neg),
        "calibration_role_unused_for_early_stopping": True,
        "audit_role_unused_for_calibrator_fit": True,
    }


def _ensemble_result(replica_arrays: list[dict]) -> tuple[dict, dict]:
    audit_pos = np.mean([item["audit_pos"] for item in replica_arrays], axis=0)
    audit_neg = np.mean([item["audit_neg"] for item in replica_arrays], axis=0)
    grid = np.mean([item["grid"] for item in replica_arrays], axis=0)
    truth = np.mean([item["truth"] for item in replica_arrays], axis=0)
    result = {
        "construction": "arithmetic mean of independently calibrated log ratios",
        "classification": classifier_metrics(audit_pos, audit_neg),
        "retrieval": retrieval_metrics(truth, grid),
        "snis": snis_diagnostics(audit_pos, grid, BETA_GRID),
    }
    stability = {
        "audit_pairs": correlation_audit(
            np.concatenate((replica_arrays[0]["audit_pos"],
                            replica_arrays[0]["audit_neg"])),
            np.concatenate((replica_arrays[1]["audit_pos"],
                            replica_arrays[1]["audit_neg"]))),
        "conditional_grid": correlation_audit(
            replica_arrays[0]["grid"], replica_arrays[1]["grid"]),
        "truth_pair_logratios": correlation_audit(
            replica_arrays[0]["truth"], replica_arrays[1]["truth"]),
    }
    return result, stability


def _cpu_smoke(redacted: Path) -> None:
    events, _, _, _ = load_redacted_design(redacted)
    n = 40
    generator = torch.Generator(device="cpu").manual_seed(29_099_001)
    theta = torch.randn(n, 13, generator=generator)
    # Put bounded dimensions inside their supports.
    theta[:, 0] = .1 + 2.9 * torch.rand(n, generator=generator)
    theta[:, 1] = .1 + 1.9 * torch.rand(n, generator=generator)
    theta[:, 10] = -2.0 + 4.0 * torch.rand(n, generator=generator)
    theta[:, 11] = .1 + 9.9 * torch.rand(n, generator=generator)
    theta[:, 12] = 2.0 + 28.0 * torch.rand(n, generator=generator)
    poly = torch.randn(n, 576, generator=generator)
    total = torch.randn(n, 113, generator=generator)
    fit = np.arange(32, dtype=np.int64)
    early = np.arange(32, 40, dtype=np.int64)
    negative = deterministic_derangement(early, 29_099_002)
    torch.manual_seed(29_099_003)
    model = Phase29RatioNetwork(events, d_joint=16, hidden=24)
    history = train_ratio_estimator(
        model, theta, poly, total, fit, early, negative,
        device=torch.device("cpu"), minibatch_seed=29_099_004,
        negative_seed=29_099_005, batch_size=16, max_epochs=1,
        patience=1, verbose=False)
    if not np.isfinite(history["best_early_stop_bce"]):
        raise AssertionError("CPU smoke NRE loss is non-finite")
    pos, neg = calibrated_role_logits(
        model, theta, poly, total, early, negative,
        AffineCalibrator(0.0, 1.0), device=torch.device("cpu"), batch_size=8)
    if pos.shape != (8,) or neg.shape != (8,) or not np.isfinite(pos).all():
        raise AssertionError("CPU smoke logits are invalid")
    diagnostic = snis_diagnostics(pos, np.tile(neg, (3, 1)), BETA_GRID)
    if diagnostic["rows"][3]["global"]["ess"] != len(pos):
        raise AssertionError("beta=1 global ESS endpoint is not exactly uniform")
    print("phase29 power-posterior NRE CPU smoke PASS")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--redacted-design", type=Path, default=DEFAULT_REDACTED)
    parser.add_argument("--bank-dir", type=Path, default=DEFAULT_BANK)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--checkpoint-dir", type=Path,
                        default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cpu-smoke", action="store_true")
    args = parser.parse_args()

    if args.cpu_smoke:
        _cpu_smoke(args.redacted_design)
        return
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise SystemExit("production Phase29 is CUDA-only")
    if args.epochs < 20 or args.patience < 5 or args.batch_size < 128:
        raise SystemExit("production Phase29 training settings are below frozen floors")

    torch.set_float32_matmul_precision("high")
    source_hashes = _source_hashes()
    roles = frozen_bank_roles()
    events, design, train_event, train_poly = load_redacted_design(
        args.redacted_design)
    theta, poly, total, bank = load_locked_student_bank(
        args.bank_dir, train_event, train_poly)
    if len(theta) != 61_440:
        raise AssertionError("locked bank row count changed")
    print("locked exact 61,440-row Student bank and redacted 113-event design",
          flush=True)

    negatives = {
        name: deterministic_derangement(getattr(roles, name), seed)
        for name, seed in ROLE_NEGATIVE_SEEDS.items()
    }
    negative_audit = {
        name: {"seed": ROLE_NEGATIVE_SEEDS[name],
               "mapping_sha256": array_sha256(value),
               "exact_derangement": bool(np.all(value != getattr(roles, name)))}
        for name, value in negatives.items()
    }
    context_indices, pool_indices, selection = _fixed_selection(roles)

    replica_reports, replica_arrays, checkpoints = [], [], []
    started = time.time()
    for replica, seed in enumerate(MODEL_SEEDS):
        print(f"training independent Phase29 NRE replica {replica + 1}/2 "
              f"(seed {seed})", flush=True)
        torch.manual_seed(seed)
        model = Phase29RatioNetwork(events)
        stream = {
            name: seed + offset for name, offset in STREAM_OFFSETS.items()}
        history = train_ratio_estimator(
            model, theta, poly, total, roles.fit, roles.early,
            negatives["early"], device=device,
            minibatch_seed=stream["minibatch"],
            negative_seed=stream["training_negative"],
            batch_size=args.batch_size, lr=args.learning_rate,
            max_epochs=args.epochs, patience=args.patience)
        theta_d, poly_d, total_d = (theta.to(device), poly.to(device),
                                     total.to(device))
        calibrator, calibration_audit = _build_calibrator(
            model, theta_d, poly_d, total_d, roles,
            negatives, device, max(args.batch_size, 1024))
        audit_pos, audit_neg = calibrated_role_logits(
            model, theta_d, poly_d, total_d,
            roles.audit, negatives["audit"], calibrator, device=device,
            batch_size=max(args.batch_size, 1024))
        grid, truth = calibrated_grid(
            model, theta_d, poly_d, total_d,
            context_indices, pool_indices, calibrator, device=device,
            context_batch=4)
        classification = classifier_metrics(audit_pos, audit_neg)
        retrieval = retrieval_metrics(truth, grid)
        snis = snis_diagnostics(audit_pos, grid, BETA_GRID)
        checkpoint_path = args.checkpoint_dir / f"phase29_nre_s{seed}.pt"
        _atomic_torch(checkpoint_path, {
            "schema": SCHEMA, "replica": replica, "seed": seed,
            "state": {key: value.detach().cpu()
                      for key, value in model.state_dict().items()},
            "hparams": {"d_joint": model.d_joint, "hidden": model.hidden},
            "calibrator": {"intercept": calibrator.intercept,
                           "slope": calibrator.slope},
            "fit_index_sha256": roles.provenance["hashes"]["fit"],
            "source_hashes": source_hashes,
            "contains_real_outcomes": False,
        })
        checkpoint = {"path": str(checkpoint_path.resolve()),
                      "sha256": file_sha256(checkpoint_path)}
        checkpoints.append(checkpoint)
        replica_reports.append({
            "replica": replica, "initialization_seed": seed,
            "rng_streams": stream, "training": history,
            "calibrator": {"intercept": calibrator.intercept,
                           "slope": calibrator.slope},
            "calibration_audit": calibration_audit,
            "classification": classification, "retrieval": retrieval,
            "snis": snis, "checkpoint": checkpoint,
        })
        replica_arrays.append({"audit_pos": audit_pos, "audit_neg": audit_neg,
                               "grid": grid, "truth": truth})
        print(f"replica {replica + 1}: audit AUC={classification['auc']:.4f} "
              f"BCE={classification['bce']:.4f} ECE={classification['ece']:.4f} "
              f"retrieval={retrieval['mean_percentile']:.4f}", flush=True)
        model.cpu()
        del theta_d, poly_d, total_d
        torch.cuda.empty_cache()

    ensemble, stability = _ensemble_result(replica_arrays)
    release = evaluate_release_gate(replica_reports, ensemble, stability)
    elapsed = (time.time() - started) / 60.0
    report = {
        "schema": SCHEMA,
        "method": {
            "target": "p_beta(theta|x) proportional to p(theta)p(x|theta)^beta",
            "ratio_identity": "balanced NRE logit = log p(theta,x)/(p(theta)p(x))",
            "global_log_weight": "(beta-1)*log_ratio on joint pairs",
            "conditional_log_weight": "beta*log_ratio for prior theta pool at fixed x",
            "weights_truncated_or_clipped": False,
            "beta_grid": list(BETA_GRID),
            "models": "two independently initialised interaction NREs",
            "affine_calibration": (
                "fit on heldout calibration role, frozen before final audit"),
        },
        "scope_firewall": {
            "redacted_design_only": True,
            "synthetic_bank_pairs_only": True,
            "real_train_outcomes_loaded_or_referenced": False,
            "real_test_outcomes_loaded_referenced_or_scored": False,
            "beta_npe_trained": False,
            "predictive_forecast_generated": False,
            "test_metric_computed": False,
            "pass_authorizes_only_independent_next_stage_review": True,
        },
        "operation_order": [
            "verify dependency and redacted-design byte locks",
            "construct and hash train/validation roles",
            "verify exact bank manifest, layout and tensor stream",
            "fit normalization on 49152 fit rows only",
            "train with early-stop role only",
            "fit affine ratio calibrator on disjoint calibration role",
            "evaluate classification/ranking/SNIS on final-audit contexts",
        ],
        "design": design, "bank": bank, "split": roles.provenance,
        "negative_pair_streams": negative_audit,
        "conditional_evaluation_selection": selection,
        "source_hashes": source_hashes,
        "software": {
            "python": platform.python_version(), "torch": torch.__version__,
            "numpy": np.__version__, "device": str(device),
            "cuda_device": torch.cuda.get_device_name(device),
        },
        "training_minutes": elapsed,
        "replicas": replica_reports, "ensemble": ensemble,
        "replica_stability": stability, "release_gate": release,
        "decision": release["decision"],
        "scientific_interpretation": (
            "A NO_GO means the existing bank plus learned ratio cannot support "
            "reliable likelihood tempering; it is not evidence against the "
            "scientific Student-t simulator itself. A GO still requires a "
            "separate beta-NPE protocol and authorization."),
    }
    _atomic_json(args.output, report)
    report_sha = file_sha256(args.output)
    print(f"Phase29 decision: {release['decision']}", flush=True)
    print(f"report {args.output} sha256={report_sha}", flush=True)
    for checkpoint in checkpoints:
        print(f"checkpoint sha256={checkpoint['sha256']} {checkpoint['path']}",
              flush=True)


if __name__ == "__main__":
    main()
