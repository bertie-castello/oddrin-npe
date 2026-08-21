"""Phase 14b: outcome-blind identifiability pilot for cell reporting.

Phase 14's conservation-correct scale-one simulator passed its structural
tests but its NPE left ``pi_drop`` at the prior under a pi=0 control.  This
isolated script tests whether a fixed larger count scale and explicit low-count
summaries solve that identifiability failure *before* any real test outcomes
are accessed.

The pilot has two stages:

1. paired prior simulations at pi={0,.4,.8} and scales {1,3,5,10}, sharing
   nuisance theta, base-simulator seed, and reporting uniforms;
2. independent 2,048-row simulation banks at the preregistered scale 5 and the
   strongest sensitivity scale 10.  An ExtraTrees regression on the six
   explicit summaries is a cheap information screen, not a posterior method.

The preregistered screen requires null mean <=.25, high-minus-null >=.20,
recovery slope >=.25 and heldout sample correlation >=.60.  The completed CPU
pilot fails, so the production branch is deliberately disabled.  A future GPU
NPE should not be launched without a new mechanism and new preregistration.

Reproduce on CPU::

    python scripts/phase14b_cellreport_summary.py --pilot

Pure implementation checks::

    python scripts/phase14b_cellreport_summary.py --self-test
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from npe_oddrin.cellreport import (
    CellReportingPrior, event_design_sha256, mapping_record, null_equivalence,
)
from npe_oddrin.cellreport_summary import (
    FIXED_COUNT_SCALE, PILOT_CANDIDATE_SCALES, SUMMARY_NAMES, SUMMARY_SCHEMA,
    ScaledCellReportingStudentTSimulator, reporting_summaries,
    self_test as implementation_self_test,
)
from npe_oddrin.config import OUTPUT_DIR
from npe_oddrin.data import load_events_cached
from npe_oddrin.robust_sim import StudentTSimulator


SCHEMA = "phase14b_cellreport_identifiability_pilot_v1"
PI_LEVELS = (0.0, 0.4, 0.8)
RECOVERY_LEVELS = (0.0, 0.2, 0.4, 0.6, 0.8)
PAIRED_SEEDS = (
    {"theta": 14_501, "base": 24_503, "reporting": 34_507},
    {"theta": 14_551, "base": 24_553, "reporting": 34_557},
)
RECOVERY_SEEDS = {
    5.0: {"bank_theta0": 15_001, "bank_base0": 25_001,
          "bank_reporting0": 35_001, "forest": 45_001,
          "control_theta": 55_001, "control_base": 65_001,
          "control_reporting": 75_001},
    10.0: {"bank_theta0": 15_101, "bank_base0": 25_101,
           "bank_reporting0": 35_101, "forest": 45_101,
           "control_theta": 55_101, "control_base": 65_101,
           "control_reporting": 75_101},
}
SCREEN_THRESHOLDS = {
    "maximum_null_mean": 0.25,
    "minimum_high_minus_null": 0.20,
    "minimum_recovery_slope": 0.25,
    "minimum_sample_pearson": 0.60,
}
RESEARCH_BASIS = {
    "explicit_interpretable_summaries": (
        "Fearnhead & Prangle (2012), Constructing Summary Statistics for "
        "Approximate Bayesian Computation, doi:10.1111/j.1467-9868.2011.01010.x"),
    "simulation_validation": (
        "Talts et al. (2018), Validating Bayesian Inference Algorithms with "
        "Simulation-Based Calibration, arXiv:1804.06788"),
    "project_pattern": (
        "npe_oddrin.zerohurdle.ExplicitDeadSummaryEmbedding; unchanged "
        "hierarchical context plus fit-row-standardized explicit summaries"),
}
PREREGISTRATION = {
    "real_test_outcomes_used": False,
    "simulator": "common-cell-field finest-group reporting dropout",
    "production_candidate_scale": FIXED_COUNT_SCALE,
    "production_scale_tunable": False,
    "candidate_scales_for_simulation_only_pilot": list(PILOT_CANDIDATE_SCALES),
    "explicit_summary_schema": SUMMARY_SCHEMA,
    "explicit_summary_names": list(SUMMARY_NAMES),
    "summary_normalization_if_trained": "NPE fit partition only",
    "outcome_weights": None,
    "recovery_screen": SCREEN_THRESHOLDS,
    "decision": (
        "no production NPE or test evaluation unless every recovery-screen "
        "gate passes; stop as unidentifiable otherwise"),
}


def _sha_tensor(value) -> str:
    array = np.ascontiguousarray(torch.as_tensor(value).detach().cpu().numpy())
    return hashlib.sha256(array.tobytes()).hexdigest()


def _sha_path(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path, value: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def design_only_events():
    """Load geometry/covariates while replacing every observed outcome."""
    loaded = load_events_cached()
    events = [replace(
        event, total_mort=float("nan"),
        poly_obs=torch.full_like(event.poly_obs, float("nan")))
        for event in loaded]
    del loaded
    if not all(np.isnan(event.total_mort)
               and bool(torch.isnan(event.poly_obs).all()) for event in events):
        raise AssertionError("outcome redaction failed")
    return events


def _summaries(sim, output):
    return reporting_summaries(
        output["poly"], output["total"],
        ~sim.poly_empty_mask("Train"), count_scale=FIXED_COUNT_SCALE).cpu()


def paired_scale_pilot(events, *, n_base=64) -> dict:
    """Paired direct-effect screen using only simulated Train-design outputs."""
    prior = CellReportingPrior()
    rows = []
    for replicate, seeds in enumerate(PAIRED_SEEDS):
        torch.manual_seed(seeds["theta"])
        base_theta = prior.base.sample(n_base)
        for scale in PILOT_CANDIDATE_SCALES:
            simulator = ScaledCellReportingStudentTSimulator(
                events, device="cpu", count_scale=scale, pilot_mode=True)
            summaries = []
            output_hashes = []
            for level in PI_LEVELS:
                theta = torch.cat((
                    base_theta,
                    torch.full((n_base, 1), float(level))), dim=1)
                output = simulator.simulate(
                    theta, subset="Train", seed=seeds["base"],
                    reporting_seed=seeds["reporting"])
                summaries.append(_summaries(simulator, output))
                output_hashes.append({
                    "pi": level,
                    "total_sha256": _sha_tensor(output["total"]),
                    "polygon_sha256": _sha_tensor(output["poly"]),
                })
            summary = torch.stack(summaries)
            delta = summary[-1] - summary[0]
            null_sd = summary[0].std(0).clamp_min(1e-6)
            standardized_shift = delta.mean(0) / null_sd
            x = np.repeat(np.asarray(PI_LEVELS), n_base)
            y = summary.reshape(-1, len(SUMMARY_NAMES)).numpy()
            correlations = np.asarray([
                np.corrcoef(x, y[:, index])[0, 1]
                for index in range(len(SUMMARY_NAMES))])
            rows.append({
                "replicate": replicate, "scale": scale,
                "n_paired_nuisance_theta": n_base,
                "theta_sha256": _sha_tensor(base_theta),
                "seeds": seeds, "output_hashes": output_hashes,
                "correlation_with_pi": dict(zip(
                    SUMMARY_NAMES, correlations.tolist())),
                "standardized_mean_shift_pi08_minus_null": dict(zip(
                    SUMMARY_NAMES, standardized_shift.tolist())),
                "paired_fraction_changed": dict(zip(
                    SUMMARY_NAMES,
                    (delta != 0).float().mean(0).tolist())),
                "mean_absolute_standardized_shift": float(
                    standardized_shift.abs().mean()),
                "maximum_absolute_correlation": float(
                    np.abs(correlations).max()),
            })
    by_scale = {}
    for scale in PILOT_CANDIDATE_SCALES:
        selected = [row for row in rows if row["scale"] == scale]
        by_scale[str(scale)] = {
            "replicates": len(selected),
            "mean_absolute_standardized_shift": float(np.mean([
                row["mean_absolute_standardized_shift"] for row in selected])),
            "mean_event_exactly_one_absolute_shift": float(np.mean([
                -row["standardized_mean_shift_pi08_minus_null"]
                    ["event_exactly_one_share_logit"] for row in selected])),
            "mean_event_exactly_one_absolute_correlation": float(np.mean([
                -row["correlation_with_pi"]
                    ["event_exactly_one_share_logit"] for row in selected])),
        }
    return {
        "uses_observed_outcomes": False,
        "subset": "Train design",
        "pi_levels": list(PI_LEVELS),
        "paired_common_nuisance_theta": True,
        "paired_common_base_rng": True,
        "paired_common_reporting_uniforms": True,
        "rows": rows, "by_scale": by_scale,
    }


def recovery_screen(events, scale: float, *, bank_rows=2048,
                    chunk=512, control_reps=96) -> dict:
    """Independent summary-only regression screen; not posterior validation."""
    if bank_rows < chunk or bank_rows % chunk:
        raise ValueError("recovery bank rows must be a positive chunk multiple")
    from sklearn.ensemble import ExtraTreesRegressor

    seeds = RECOVERY_SEEDS[float(scale)]
    simulator = ScaledCellReportingStudentTSimulator(
        events, device="cpu", count_scale=scale, pilot_mode=True)
    prior = CellReportingPrior()
    bank_summary, bank_pi, bank_hashes = [], [], []
    for block in range(bank_rows // chunk):
        theta_seed = seeds["bank_theta0"] + block
        base_seed = seeds["bank_base0"] + block
        report_seed = seeds["bank_reporting0"] + block
        torch.manual_seed(theta_seed)
        theta = prior.sample(chunk)
        output = simulator.simulate(
            theta, subset="Train", seed=base_seed,
            reporting_seed=report_seed)
        summary = _summaries(simulator, output)
        bank_summary.append(summary); bank_pi.append(theta[:, -1])
        bank_hashes.append({
            "block": block, "theta_seed": theta_seed,
            "base_seed": base_seed, "reporting_seed": report_seed,
            "theta_sha256": _sha_tensor(theta),
            "summary_sha256": _sha_tensor(summary),
        })
    x_fit = torch.cat(bank_summary).numpy()
    y_fit = torch.cat(bank_pi).numpy()
    forest = ExtraTreesRegressor(
        n_estimators=500, min_samples_leaf=12, max_features=None,
        n_jobs=-1, random_state=seeds["forest"])
    forest.fit(x_fit, y_fit)

    torch.manual_seed(seeds["control_theta"])
    base_theta = prior.base.sample(control_reps)
    level_rows, all_truth, all_prediction = [], [], []
    for level in RECOVERY_LEVELS:
        theta = torch.cat((
            base_theta, torch.full((control_reps, 1), level)), dim=1)
        output = simulator.simulate(
            theta, subset="Train", seed=seeds["control_base"],
            reporting_seed=seeds["control_reporting"])
        summary = _summaries(simulator, output)
        prediction = forest.predict(summary.numpy())
        all_truth.append(np.full(control_reps, level))
        all_prediction.append(prediction)
        level_rows.append({
            "truth_pi": level, "n": control_reps,
            "predicted_mean": float(prediction.mean()),
            "predicted_median": float(np.median(prediction)),
            "predicted_q10": float(np.quantile(prediction, .1)),
            "predicted_q90": float(np.quantile(prediction, .9)),
            "summary_sha256": _sha_tensor(summary),
            "prediction_sha256": _sha_tensor(prediction),
        })
    means = np.asarray([row["predicted_mean"] for row in level_rows])
    truth = np.concatenate(all_truth)
    prediction = np.concatenate(all_prediction)
    null_mean = level_rows[0]["predicted_mean"]
    separation = level_rows[-1]["predicted_mean"] - null_mean
    slope = float(np.polyfit(RECOVERY_LEVELS, means, 1)[0])
    pearson = float(np.corrcoef(truth, prediction)[0, 1])
    checks = {
        "pi0_boundary": null_mean <= SCREEN_THRESHOLDS["maximum_null_mean"],
        "nonzero_separation": separation >= SCREEN_THRESHOLDS[
            "minimum_high_minus_null"],
        "recovery_slope": slope >= SCREEN_THRESHOLDS[
            "minimum_recovery_slope"],
        "sample_pearson": pearson >= SCREEN_THRESHOLDS[
            "minimum_sample_pearson"],
    }
    return {
        "method": (
            "outcome-blind ExtraTrees regression on explicit summaries; "
            "cheap information screen only, not Bayesian posterior validation"),
        "scale": scale, "summary_positive_range": [1, FIXED_COUNT_SCALE],
        "uses_observed_outcomes": False,
        "bank_rows": bank_rows, "bank_chunk": chunk,
        "bank_blocks": bank_hashes,
        "independent_control_reps": control_reps,
        "control_base_theta_sha256": _sha_tensor(base_theta),
        "seeds": seeds, "levels": level_rows,
        "null_mean": null_mean, "high_minus_null": separation,
        "recovery_slope": slope, "sample_pearson": pearson,
        "feature_importance": dict(zip(
            SUMMARY_NAMES, forest.feature_importances_.tolist())),
        "thresholds": SCREEN_THRESHOLDS, "checks": checks,
        "passed": all(checks.values()),
    }


def structural_preflight(events) -> dict:
    """Actual-simulator null and non-null checks at frozen scale five."""
    prior = CellReportingPrior()
    simulator = ScaledCellReportingStudentTSimulator(events, device="cpu")
    torch.manual_seed(85_001)
    base_theta = prior.base.sample(2)
    null = null_equivalence(
        StudentTSimulator(events, device="cpu"), simulator, base_theta,
        subset="Train", seed=85_101)
    torch.manual_seed(85_201)
    theta = prior.sample(2)
    audit = simulator.simulate(
        theta, subset="Train", seed=85_301,
        reporting_seed=85_401, return_audit=True)["audit"]
    audit_checks = {
        key: audit[key] for key in (
            "all_common_field_equalities_exact",
            "all_nested_pairs_monotone",
            "all_partition_events_conserve",
            "all_removal_balances_exact",
            "all_cells_nonincreasing")}
    passed = (all(null[key] for key in (
        "total_bit_exact", "polygon_bit_exact", "report_rng_unchanged"))
              and all(audit_checks.values()))
    if not passed:
        raise RuntimeError("Phase14b structural preflight failed")
    return {"passed": True, "null": null, "nonnull_audit": audit_checks}


def source_record() -> dict:
    root = Path(__file__).resolve().parent.parent
    paths = [
        root / "npe_oddrin" / "cellreport_summary.py",
        Path(__file__).resolve(),
        root / "npe_oddrin" / "cellreport.py",
        root / "npe_oddrin" / "embedding.py",
        root / "npe_oddrin" / "npe.py",
        root / "npe_oddrin" / "simulator.py",
        root / "npe_oddrin" / "robust_sim.py",
    ]
    return {str(path.relative_to(root)): _sha_path(path) for path in paths}


def run_pilot(args) -> dict:
    started = time.time()
    events = design_only_events()
    structural = structural_preflight(events)
    paired = paired_scale_pilot(events, n_base=args.paired_reps)
    recovery = [recovery_screen(
        events, scale, bank_rows=args.recovery_bank,
        chunk=args.recovery_chunk, control_reps=args.recovery_reps)
        for scale in (FIXED_COUNT_SCALE, 10.0)]
    passed = any(screen["passed"] for screen in recovery)
    decision = (
        "GO: at least one scale passed the cheap screen; a separately "
        "preregistered NPE driver is still required"
        if passed else
        "NO-GO: pi remains weakly identified; do not launch Phase14b NPE or "
        "access held-out outcomes")
    result = {
        "schema": SCHEMA, "status": "PASS" if passed else "NO_GO",
        "decision": decision, "preregistration": PREREGISTRATION,
        "research_basis": RESEARCH_BASIS,
        "implementation_self_test": implementation_self_test(),
        "structural_preflight": structural,
        "mapping_design_only": mapping_record(events),
        "paired_scale_effect": paired,
        "summary_only_recovery_screens": recovery,
        "real_train_outcomes_accessed": False,
        "real_test_outcomes_accessed": False,
        "production_gpu_launched": False,
        "test_metrics_computed": False,
        "source_sha256": source_record(),
        "event_design_sha256_outcomes_excluded": event_design_sha256(events),
        "environment": {
            "torch": torch.__version__, "python": sys.version,
            "platform": platform.platform(), "device": "cpu"},
        "arguments": vars(args), "elapsed_seconds": time.time() - started,
    }
    _json(Path(args.output), result)
    return result


def parser():
    value = argparse.ArgumentParser()
    mode = value.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--production", action="store_true")
    value.add_argument("--paired-reps", type=int, default=64)
    value.add_argument("--recovery-bank", type=int, default=2048)
    value.add_argument("--recovery-chunk", type=int, default=512)
    value.add_argument("--recovery-reps", type=int, default=96)
    value.add_argument(
        "--output", default=str(
            OUTPUT_DIR / "phase14b_cellreport_identifiability_pilot.json"))
    return value


def main():
    args = parser().parse_args()
    if args.self_test:
        print(json.dumps(implementation_self_test(), indent=2))
        return
    if args.production:
        raise SystemExit(
            "Phase14b production is disabled: the outcome-blind recovery "
            "pilot failed pi0-boundary and nonzero-separation gates. No test "
            "outcomes were accessed. Develop a different mechanism first.")
    result = run_pilot(args)
    print(json.dumps({
        "status": result["status"], "decision": result["decision"],
        "output": args.output,
        "recovery": [{
            "scale": row["scale"], "null_mean": row["null_mean"],
            "high_minus_null": row["high_minus_null"],
            "slope": row["recovery_slope"],
            "pearson": row["sample_pearson"], "passed": row["passed"]}
            for row in result["summary_only_recovery_screens"]]}, indent=2))
    if result["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()

