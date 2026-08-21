#!/usr/bin/env python3
"""Train and persist the two Phase-17 Student-t contamination candidates.

The Student-t bank is augmented post hoc with a private reporting-error RNG,
so no earthquake simulation bank is regenerated.  Fresh simulations are used
for recovery/control checks and for the final joint posterior predictive.
Real test outcomes are not scored or directly referenced by this script; the
saved, row-paired forecasts are evaluated by ``phase11_metric_audit.py``.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch

from npe_oddrin.config import CACHE_DIR, OUTPUT_DIR, resolve_train_device
from npe_oddrin.data import load_events_cached
from npe_oddrin.flows import ParamTransform
from npe_oddrin.npe import NPEModel, save_model, train_npe
from npe_oddrin.phase17_contam import (
    REPORT_POISSON_SEED_OFFSET,
    StudentTContaminationPrior, StudentTContaminationSimulator,
    augment_log_counts, phase17_bounds, phase17_names,
    sample_report_parameters)
from npe_oddrin.robust_sim import CONTAMX_FEATURES, contamination_features
from npe_oddrin.simbank import load as load_bank


SCHEMA = "phase17-contamination-v1"
DEFAULT_BANK = CACHE_DIR / "simbank_t"
BANK_AUGMENT_SEEDS = {"constant": 17_100_001, "covariate": 17_200_001}
INIT_OFFSET = 0
TRAIN_OFFSET = 1_000_003
RECOVERY_THETA_SEED = 17_300_001
RECOVERY_SIM_SEED = 17_400_001
RECOVERY_POST_SEED = 17_500_001
CONTROL_SIM_SEED = 17_600_001
CONTROL_POST_SEED = 17_700_001
REAL_POST_SEED = 17_800_001
PREDICTIVE_SEED = 17_900_001
PREDICTIVE_SEED_STRIDE = 100_003
EXPECTED_BANK_HASHES = {
    "theta": "56ae41aa1abe3cfeb45513d27674b8386c0500872f2c0a0ad63cfa830a354d1b",
    "total": "eab3078a4981c80f4a6dce022ab3215982aa0286dd6c32b9f0af71e30a93294a",
    "poly": "1b394a613ca36a8dd604da11557dd64665a25143bdbdb1679cc003d89a74476a",
    "manifest": "d71e0c7eceec7d1c029d36b482b363fffc733f673d965e12b0add1767dfe1885",
}
EXPECTED_LAYOUT_SHA256 = "02e775a6654a414d0b955582bc130b609fbfc922f019ff33d4f8775015b2f2f0"


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _json_hash(value) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _tensor_hash(value: torch.Tensor) -> str:
    value = value.detach().cpu().contiguous()
    array = value.numpy()
    h = hashlib.sha256()
    h.update(array.dtype.str.encode("ascii"))
    h.update(json.dumps(array.shape).encode("ascii"))
    h.update(memoryview(array).cast("B"))
    return h.hexdigest()


def _bank_manifest(bank_dir: Path) -> dict:
    files = sorted(bank_dir.glob("chunk_*.pt"))
    if not files:
        raise FileNotFoundError(f"no Student-t bank chunks in {bank_dir}")
    rows = []
    expected = [f"chunk_{i:04d}.pt" for i in range(len(files))]
    if [p.name for p in files] != expected:
        raise RuntimeError("Student-t bank chunks are not contiguous from zero")
    for path in files:
        rows.append({"name": path.name, "bytes": path.stat().st_size,
                     "sha256": _sha(path)})
    return {"path": str(bank_dir.resolve()), "n_chunks": len(files),
            "files": rows, "manifest_sha256": _json_hash(rows),
            "generation_device_seed_proof": "not present in legacy bank"}


def _rank(values: np.ndarray) -> np.ndarray:
    return pd.Series(values).rank(method="average").to_numpy()


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(_rank(a), _rank(b))[0, 1])


@torch.no_grad()
def _posteriors(model: NPEModel, poly: torch.Tensor, total: torch.Tensor,
                *, draws: int, seed0: int) -> torch.Tensor:
    out = []
    for i in range(len(poly)):
        torch.manual_seed(seed0 + i)
        out.append(model.sample(draws, poly[i:i + 1], total[i:i + 1]))
    ans = torch.stack(out)
    if not torch.isfinite(ans).all():
        raise RuntimeError("non-finite simulated-observation posterior")
    return ans


def _recovery(model: NPEModel, sim: StudentTContaminationSimulator,
              prior: StudentTContaminationPrior, variant: str,
              *, n_obs: int, draws: int) -> dict:
    """Simulation-only random-rank and fixed contrast controls."""
    torch.manual_seed(RECOVERY_THETA_SEED)
    theta = prior.sample(n_obs)
    obs = sim.simulate(theta, subset="Train", seed=RECOVERY_SIM_SEED)
    post = _posteriors(model, obs["poly"], obs["total"], draws=draws,
                       seed0=RECOVERY_POST_SEED)
    key = 13 if variant == "constant" else 14
    truth = theta[:, key].numpy()
    median = post[:, :, key].median(1).values.numpy()
    lo = post[:, :, key].quantile(.05, dim=1).numpy()
    hi = post[:, :, key].quantile(.95, dim=1).numpy()
    ranks = (post[:, :, key] < theta[:, key, None]).float().mean(1).numpy()
    coverage90 = float(((truth >= lo) & (truth <= hi)).mean())
    coverage_by_parameter = []
    rank_mean_by_parameter = []
    for j, parameter_name in enumerate(phase17_names(variant)):
        lo_j = post[:, :, j].quantile(.05, dim=1)
        hi_j = post[:, :, j].quantile(.95, dim=1)
        coverage_by_parameter.append({
            "parameter": parameter_name,
            "coverage90": float(((theta[:, j] >= lo_j) &
                                  (theta[:, j] <= hi_j)).float().mean())})
        rank_mean_by_parameter.append({
            "parameter": parameter_name,
            "rank_mean": float((post[:, :, j] <
                                theta[:, j, None]).float().mean())})

    # Paired base parameters make the contrast target the reporting channel.
    n_control = max(8, n_obs // 2)
    torch.manual_seed(RECOVERY_THETA_SEED + 101)
    base = prior.sample(n_control)
    null, signal = base.clone(), base.clone()
    if variant == "constant":
        null[:, 13:15] = torch.tensor([0.0, 5.0])
        signal[:, 13:15] = torch.tensor([0.12, 5.0])
    else:
        null[:, 13:17] = torch.tensor([-3.0, 0.0, 0.0, 5.0])
        signal[:, 13:17] = torch.tensor([-3.0, -1.5, 0.0, 5.0])
    null_obs = sim.simulate(null, subset="Train", seed=CONTROL_SIM_SEED)
    # Identical base/reporting random-number streams make this a true paired
    # mechanistic contrast.  Only the reporting parameter differs.
    signal_obs = sim.simulate(signal, subset="Train", seed=CONTROL_SIM_SEED)
    null_post = _posteriors(model, null_obs["poly"], null_obs["total"],
                            draws=draws, seed0=CONTROL_POST_SEED)
    signal_post = _posteriors(model, signal_obs["poly"], signal_obs["total"],
                              draws=draws, seed0=CONTROL_POST_SEED + 10_000)
    null_med = null_post[:, :, key].median(1).values
    signal_med = signal_post[:, :, key].median(1).values
    contrast = float((signal_med - null_med).mean())
    null_mean = float(null_post[:, :, key].mean())
    correlation = _spearman(truth, median)
    slope = float(np.polyfit(truth, median, 1)[0])
    if variant == "constant":
        contrast_pass = contrast >= 0.02
        null_pass = null_mean <= 0.06
        recovery_pass = bool(correlation >= 0.30 and slope >= 0.20)
        direction = "paired signal-null posterior median pi_c >= +0.02"
    else:
        contrast_pass = contrast <= -0.15
        null_pass = abs(null_mean) <= 0.50
        recovery_pass = bool(correlation >= 0.25 and slope >= 0.15)
        direction = "negative-slope minus null posterior median a_MMI <= -0.15"
    coverage_pass = coverage90 >= 0.65
    gross_all_parameter_coverage_pass = bool(
        np.mean([x["coverage90"] for x in coverage_by_parameter]) >= 0.75
        and min(x["coverage90"] for x in coverage_by_parameter) >= 0.50)
    finite_pass = bool(np.isfinite(ranks).all() and np.isfinite(median).all())
    passed = bool(contrast_pass and null_pass and recovery_pass and coverage_pass
                  and gross_all_parameter_coverage_pass and finite_pass)
    return {
        "n_random_observations": n_obs, "posterior_draws_each": draws,
        "key_parameter": phase17_names(variant)[key],
        "spearman_true_vs_posterior_median": correlation,
        "slope_true_vs_posterior_median": slope,
        "coverage90": coverage90, "randomized_rank_mean": float(ranks.mean()),
        "randomized_rank_sd": float(ranks.std()),
        "fixed_control_n": n_control,
        "fixed_contrast_posterior_median_mean": contrast,
        "fixed_null_posterior_mean": null_mean,
        "fixed_contrast_requirement": direction,
        "coverage_requirement": ">= 0.65 (gross-collapse gate only)",
        "contrast_pass": bool(contrast_pass),
        "null_contraction_pass": bool(null_pass),
        "random_recovery_pass": bool(recovery_pass),
        "coverage_pass": bool(coverage_pass), "finite_pass": finite_pass,
        "all_parameter_coverage90": coverage_by_parameter,
        "all_parameter_rank_means": rank_mean_by_parameter,
        "gross_all_parameter_coverage_pass": gross_all_parameter_coverage_pass,
        "passed": passed,
        "seeds": {"theta": RECOVERY_THETA_SEED,
                  "random_simulation": RECOVERY_SIM_SEED,
                  "random_posterior_first": RECOVERY_POST_SEED,
                  "control_simulation_first": CONTROL_SIM_SEED,
                  "control_posterior_first": CONTROL_POST_SEED},
    }


def _train_discrepancy(events, train_obs_poly: torch.Tensor,
                       train_obs_total: torch.Tensor, pred_poly: torch.Tensor,
                       pred_total: torch.Tensor) -> dict:
    """Train-only PPCs; this function is called only after forecasts persist."""
    train_ev = torch.tensor([e.flag == "Train" for e in events])
    train_poly = train_ev[StudentTContaminationSimulator(
        events, "constant").poly_event_index("All")]
    event_idx = StudentTContaminationSimulator(
        events, "constant").poly_event_index("Train")
    nonempty = ~StudentTContaminationSimulator(
        events, "constant").poly_empty_mask("Train")
    obs_count = train_obs_poly
    pred_count = (torch.exp(pred_poly[:, train_poly]) - 10).round()
    obs_total = train_obs_total
    pred_total_count = (torch.exp(pred_total[:, train_ev]) - 10).round()

    eligible_count = torch.zeros(len(obs_total), dtype=torch.int64)
    eligible_count.index_add_(0, event_idx, nonempty.to(torch.int64))
    eligible_event = eligible_count >= 2
    obs_dead = (obs_total == 0) & eligible_event
    pred_dead = (pred_total_count == 0) & eligible_event[None, :]
    obs_share = float(obs_dead.sum() / eligible_event.sum())
    sim_share = pred_dead.sum(1) / eligible_event.sum()

    z = contamination_features(events, "Train", CONTAMX_FEATURES)
    low = (z[:, 0] < 0) & nonempty
    obs_low_positive = float((obs_count[low] > 0).float().mean())
    pred_low_positive = (pred_count[:, low] > 0).float().mean(1)
    return {
        "uses_only_train_outcomes": True,
        "eligible_multi_nonempty_events": int(eligible_event.sum()),
        "observed_dead_event_share": obs_share,
        "predictive_dead_event_share": {
            "median": float(sim_share.median()),
            "q05": float(sim_share.quantile(.05)),
            "q95": float(sim_share.quantile(.95)),
            "lower_tail_probability": float((sim_share <= obs_share).float().mean()),
        },
        "low_standardized_mmi_nonempty_polygons": int(low.sum()),
        "observed_low_mmi_positive_share": obs_low_positive,
        "predictive_low_mmi_positive_share": {
            "median": float(pred_low_positive.median()),
            "q05": float(pred_low_positive.quantile(.05)),
            "q95": float(pred_low_positive.quantile(.95)),
        },
    }


def _redacted_design(events):
    """Deep-copy design, retaining shapes but replacing every outcome value."""
    design = copy.deepcopy(events)
    for event in design:
        event.total_mort = float("nan")
        event.poly_obs = torch.full_like(event.poly_obs, torch.nan)
    return design


def _train_observations(events) -> tuple[torch.Tensor, torch.Tensor]:
    """Read only training fields; no test numeric attribute is referenced."""
    total = torch.tensor([event.total_mort for event in events
                          if event.flag == "Train"], dtype=torch.float32)
    poly = torch.cat([event.poly_obs for event in events
                      if event.flag == "Train"]).to(torch.float32)
    if (not torch.isfinite(total).all() or not torch.isfinite(poly).all()
            or (total < 0).any() or (poly < 0).any()):
        raise RuntimeError("invalid training outcomes")
    return total, poly


@torch.no_grad()
def _context_dependence(model: NPEModel, theta: torch.Tensor,
                        poly: torch.Tensor, total: torch.Tensor,
                        train_seed: int) -> dict:
    """Correct validation contexts must beat a fixed no-point mismatch."""
    torch.manual_seed(train_seed)
    n_val = int(len(theta) * .1)
    validation = torch.randperm(len(theta))[:n_val]
    take = validation[:min(512, n_val)]
    mismatch = torch.roll(take, 1)
    if (take == mismatch).any():
        raise RuntimeError("context mismatch permutation has a fixed point")
    correct = -model.log_prob(theta[take], poly[take], total[take]).mean().item()
    wrong = -model.log_prob(theta[take], poly[mismatch], total[mismatch]).mean().item()
    margin = wrong - correct
    return {"rows": int(len(take)), "correct_context_nll": correct,
            "mismatched_context_nll": wrong, "margin": margin,
            "required_margin": 0.01, "passed": bool(margin >= 0.01)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("constant", "covariate"), required=True)
    parser.add_argument("--name")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--base-bank", type=Path, default=DEFAULT_BANK)
    parser.add_argument("--max-sims", type=int, default=61_440)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--predictive-draws-per-replicate", type=int, default=2_048)
    parser.add_argument("--predictive-replicates", type=int, default=2)
    parser.add_argument("--recovery-observations", type=int, default=24)
    parser.add_argument("--recovery-draws", type=int, default=256)
    parser.add_argument("--sim-device", default="auto")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        from tests.test_phase17_contam import Phase17ContaminationTests
        import unittest
        result = unittest.TextTestRunner(verbosity=2).run(
            unittest.defaultTestLoader.loadTestsFromTestCase(
                Phase17ContaminationTests))
        raise SystemExit(0 if result.wasSuccessful() else 1)

    if args.max_sims != 61_440:
        raise ValueError("production Phase 17 is frozen at exactly 61,440 rows")
    if (args.predictive_draws_per_replicate != 2_048 or
            args.predictive_replicates != 2):
        raise ValueError("production protocol requires exactly 2 x 2,048 draws")
    name = args.name or f"phase17_tcontam_{args.variant}_s{args.seed}"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_device = resolve_train_device()
    if train_device.type != "cuda" or str(args.sim_device) != "cuda":
        raise RuntimeError("production Phase 17 requires explicit CUDA training and simulation")
    manifest = _bank_manifest(args.base_bank)
    if manifest["manifest_sha256"] != EXPECTED_BANK_HASHES["manifest"]:
        raise RuntimeError("Student-t chunk manifest differs from reviewed pod bank")
    bank = load_bank(args.max_sims, bank_dir=args.base_bank)
    if bank["theta"].shape != (args.max_sims, 13):
        raise RuntimeError(f"wrong Student-t theta shape {bank['theta'].shape}")
    bank_hashes = {key: _tensor_hash(bank[key]) for key in ("theta", "total", "poly")}
    for key, expected in EXPECTED_BANK_HASHES.items():
        if key != "manifest" and bank_hashes[key] != expected:
            raise RuntimeError(f"reviewed Student-t bank {key} hash mismatch")

    # The legacy cache necessarily deserializes outcome-bearing objects.  No
    # numeric outcome attribute is referenced before the simulation-only gates:
    # every design consumer receives a deep copy whose outcome values are NaN.
    outcome_events = load_events_cached()
    events = _redacted_design(outcome_events)
    sim = StudentTContaminationSimulator(events, args.variant,
                                         device=args.sim_device)
    if sim.device.type != "cuda":
        raise RuntimeError("simulator did not resolve to CUDA")
    layout = {"event_names": [e.name for e in events],
              "event_ids": [int(e.event_id) for e in events],
              "event_flags": [e.flag for e in events],
              "polygons_per_event": [int(e.n_poly) for e in events]}
    layout_sha = _json_hash(layout)
    if layout_sha != EXPECTED_LAYOUT_SHA256:
        raise RuntimeError("event/polygon semantic layout differs from frozen project order")
    train_ev = torch.tensor([e.flag == "Train" for e in events])
    train_poly = train_ev[sim.poly_event_index("All")]
    extra_seed = BANK_AUGMENT_SEEDS[args.variant]
    extra = sample_report_parameters(args.max_sims, args.variant, seed=extra_seed)
    covariates = (None if args.variant == "constant" else
                  contamination_features(events, "All", CONTAMX_FEATURES))
    aug_poly, aug_total = augment_log_counts(
        bank["poly"], bank["total"], extra, sim.poly_event_index("All"),
        sim.poly_empty_mask("All"), variant=args.variant,
        covariates=covariates, flag_seed=extra_seed + 1,
        poisson_seed=extra_seed + 1 + REPORT_POISSON_SEED_OFFSET)
    theta = torch.cat([bank["theta"], extra], dim=1)
    augmented_hashes = {"theta": _tensor_hash(theta),
                        "total": _tensor_hash(aug_total),
                        "poly": _tensor_hash(aug_poly)}

    init_seed = args.seed + INIT_OFFSET
    train_seed = args.seed + TRAIN_OFFSET
    torch.manual_seed(init_seed)
    dim = theta.shape[1]
    model = NPEModel(events, subset="Train", use_poly=True, dim=dim,
                     transform=ParamTransform(dim, phase17_bounds(args.variant)))
    started = time.time()
    history = train_npe(model, theta, aug_poly[:, train_poly],
                        aug_total[:, train_ev], max_epochs=args.epochs,
                        patience=args.patience, seed=train_seed)
    train_seconds = time.time() - started
    learning_gate = {"first_validation_nll": float(history["val"][0]),
                     "best_validation_nll": float(history["best_val"]),
                     "minimum_improvement": 1e-4}
    learning_gate["improvement"] = (learning_gate["first_validation_nll"] -
                                     learning_gate["best_validation_nll"])
    learning_gate["passed"] = bool(learning_gate["improvement"] >= 1e-4)
    context_gate = _context_dependence(
        model, theta, aug_poly[:, train_poly], aug_total[:, train_ev], train_seed)

    recovery = _recovery(
        model, sim, StudentTContaminationPrior(args.variant), args.variant,
        n_obs=args.recovery_observations, draws=args.recovery_draws)
    pre_real = {
        "schema": SCHEMA, "candidate": name, "variant": args.variant,
        "replicate_seed": args.seed, "recovery": recovery,
        "learning_gate": learning_gate, "context_dependence_gate": context_gate,
        "all_simulation_only_gates_passed": bool(
            recovery["passed"] and learning_gate["passed"] and context_gate["passed"]),
        "outcome_bearing_objects_deserialized": True,
        "outcome_numeric_attributes_referenced_before_gate": False,
        "real_train_outcome_values_used_before_gate": False,
        "real_test_outcome_values_accessed_or_scored": False,
    }
    pre_real_path = args.output_dir / f"{name}_pre_real_gate.json"
    pre_real_path.write_text(json.dumps(pre_real, indent=2))
    if not pre_real["all_simulation_only_gates_passed"]:
        raise RuntimeError(
            f"one or more simulation-only gates failed; see {pre_real_path}. "
            "Real data were not conditioned on or scored")

    # From here onwards only the 113 training outcomes form the posterior.
    train_total_count, train_poly_count = _train_observations(outcome_events)
    if len(train_total_count) != int(train_ev.sum()) or len(train_poly_count) != int(
            train_poly.sum()):
        raise RuntimeError("training observation layout disagrees with bank layout")
    log_total_train = torch.log(train_total_count + 10.)
    log_poly_train = torch.log(train_poly_count + 10.)
    posterior_reps, poly_count_reps, total_count_reps = [], [], []
    replicate_meta = []
    for replicate in range(args.predictive_replicates):
        post_seed = REAL_POST_SEED + args.seed + replicate * PREDICTIVE_SEED_STRIDE
        pred_seed = PREDICTIVE_SEED + args.seed + replicate * PREDICTIVE_SEED_STRIDE
        torch.manual_seed(post_seed)
        post_rep = model.sample(args.predictive_draws_per_replicate,
                                log_poly_train[None, :], log_total_train[None, :])
        if not torch.isfinite(post_rep).all():
            raise RuntimeError("non-finite real posterior")
        pred_rep = sim.simulate(post_rep, subset="All", seed=pred_seed,
                                log_scale=False)
        posterior_reps.append(post_rep)
        poly_count_reps.append(pred_rep["poly"].round().to(torch.int64))
        total_count_reps.append(pred_rep["total"].round().to(torch.int64))
        replicate_meta.append({"replicate": replicate, "posterior_seed": post_seed,
                               "predictive_seed": pred_seed,
                               "draws": args.predictive_draws_per_replicate})
    posterior = torch.cat(posterior_reps)
    poly_count = torch.cat(poly_count_reps)
    total_count = torch.cat(total_count_reps)
    prediction = {"poly": torch.log(poly_count + 10.0),
                  "total": torch.log(total_count + 10.0)}

    posterior_path = args.output_dir / f"{name}_posterior.parquet"
    poly_path = args.output_dir / f"{name}_predictive_poly.parquet"
    total_path = args.output_dir / f"{name}_predictive_total.parquet"
    count_path = args.output_dir / f"{name}_predictive_counts.pt"
    pd.DataFrame({"tensor": posterior.numpy().tolist()}).to_parquet(posterior_path)
    pd.DataFrame({"tensor": prediction["poly"].numpy().tolist()}).to_parquet(poly_path)
    pd.DataFrame({"tensor": prediction["total"].numpy().tolist()}).to_parquet(total_path)
    torch.save({"poly_count": poly_count, "total_count": total_count,
                "replicate": torch.arange(args.predictive_replicates).repeat_interleave(
                    args.predictive_draws_per_replicate)}, count_path)
    if len(prediction["poly"]) != len(prediction["total"]):
        raise RuntimeError("joint predictive row count mismatch")

    # Persist the forecast before computing even train-only discrepancies.
    saved = {"posterior": {"path": str(posterior_path), "sha256": _sha(posterior_path),
                            "shape": list(posterior.shape)},
             "predictive_poly": {"path": str(poly_path), "sha256": _sha(poly_path),
                                  "shape": list(prediction["poly"].shape)},
             "predictive_total": {"path": str(total_path), "sha256": _sha(total_path),
                                   "shape": list(prediction["total"].shape)},
             "predictive_counts": {"path": str(count_path), "sha256": _sha(count_path),
                                   "poly_shape": list(poly_count.shape),
                                   "total_shape": list(total_count.shape),
                                   "dtype": "torch.int64"}}
    ppc = _train_discrepancy(events, train_poly_count, train_total_count,
                             prediction["poly"], prediction["total"])
    meta = {
        "schema": SCHEMA, "candidate": name, "variant": args.variant,
        "parameter_names": phase17_names(args.variant),
        "bounds": {str(k): list(v) for k, v in phase17_bounds(args.variant).items()},
        "replicate_seed": args.seed,
        "seeds": {"bank_reporting_parameters": extra_seed,
                  "bank_reporting_flags": extra_seed + 1,
                  "bank_reporting_poisson": (extra_seed + 1 +
                                               REPORT_POISSON_SEED_OFFSET),
                  "model_initialisation": init_seed,
                  "split_and_minibatches": train_seed,
                  "posterior_and_predictive_replicates": replicate_meta},
        "bank": {**manifest, "n_rows": args.max_sims,
                 "reviewed_hashes_enforced": True,
                 "theta_sha256": bank_hashes["theta"],
                 "total_sha256": bank_hashes["total"],
                 "poly_sha256": bank_hashes["poly"],
                 "report_parameter_sha256": _tensor_hash(extra),
                 "augmented_sha256": augmented_hashes},
        "layout": layout, "layout_sha256": layout_sha,
        "normalization": "simulation-training partition only (train_npe)",
        "training_device": str(train_device),
        "simulation_device": str(sim.device),
        "environment": {"torch_version": torch.__version__,
                        "cuda_runtime_version": torch.version.cuda,
                        "cudnn_version": torch.backends.cudnn.version(),
                        "cuda_device_name": torch.cuda.get_device_name(train_device)},
        "training": {"seconds": train_seconds,
                     "epochs_run": len(history["train"]),
                     "best_validation_nll": float(history["best_val"]),
                     "last_train_nll": float(history["train"][-1]),
                     "last_validation_nll": float(history["val"][-1])},
        "pre_real_recovery": recovery,
        "validation_learning_gate": learning_gate,
        "validation_context_dependence_gate": context_gate,
        "all_simulation_only_gates_passed": True,
        "forecast_persisted_before_ppc": True,
        "real_test_outcomes_accessed_or_scored": False,
        "real_train_outcomes_used_only_for_conditioning_and_train_ppc": True,
        "outcome_provenance": {
            "outcome_bearing_legacy_objects_deserialized": True,
            "design_copy_outcomes_replaced_with_nan_before_model_or_simulator_use": True,
            "numeric_train_outcomes_referenced_only_after_simulation_gates": True,
            "numeric_test_outcome_attributes_referenced_or_scored": False,
            "observed_vectors_called": False},
        "joint_predictive_rows_paired": True,
        "predictive_replicates": replicate_meta,
        "train_only_ppc": ppc, "artifacts": saved,
        "source_sha256": {
            "phase17_contam.py": _sha(Path(__file__).resolve().parents[1] /
                                       "npe_oddrin/phase17_contam.py"),
            "phase17_contamination.py": _sha(Path(__file__).resolve()),
            "npe.py": _sha(Path(__file__).resolve().parents[1] / "npe_oddrin/npe.py"),
            "robust_sim.py": _sha(Path(__file__).resolve().parents[1] /
                                   "npe_oddrin/robust_sim.py"),
            "simulator.py": _sha(Path(__file__).resolve().parents[1] /
                                  "npe_oddrin/simulator.py"),
            "config.py": _sha(Path(__file__).resolve().parents[1] /
                               "npe_oddrin/config.py"),
            "data.py": _sha(Path(__file__).resolve().parents[1] /
                             "npe_oddrin/data.py"),
            "embedding.py": _sha(Path(__file__).resolve().parents[1] /
                                  "npe_oddrin/embedding.py"),
            "flows.py": _sha(Path(__file__).resolve().parents[1] /
                              "npe_oddrin/flows.py"),
            "simbank.py": _sha(Path(__file__).resolve().parents[1] /
                                "npe_oddrin/simbank.py"),
            "registry": _sha(Path(__file__).resolve().parents[1] /
                             "PHASE17_EXPERIMENT_REGISTRY.md"),
        },
        "interpretation": ("exploratory current split only; shortlist using "
                           "PHASE17_EXPERIMENT_REGISTRY.md and a paired "
                           "whole-event bootstrap; observed-y tail residual "
                           "is not a bias estimate"),
    }
    save_model(model, name, meta=meta)
    checkpoint = CACHE_DIR / f"{name}.pt"
    meta["checkpoint"] = {"path": str(checkpoint), "sha256": _sha(checkpoint)}
    meta_path = args.output_dir / f"{name}_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    print(json.dumps({"candidate": name, "simulation_only_gates": "PASS",
                      "registry_shortlist_gate": "NOT_EVALUATED_HERE",
                      "best_val": history["best_val"],
                      "train_minutes": train_seconds / 60,
                      "meta": str(meta_path)}, indent=2))


if __name__ == "__main__":
    main()
