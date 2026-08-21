#!/usr/bin/env python3
"""CPU-only RF preconditioning pilot for the 61,440-row Student-t bank.

This script computes observation-local weights and audit artifacts only.  It
does not build simulations, train/fine-tune an NPE, inspect test outcomes, or
run on a GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from npe_oddrin.config import CACHE_DIR, OUTPUT_DIR
from npe_oddrin.data import load_events_cached, observed_vectors
from npe_oddrin.precondition import (
    SklearnUnavailable,
    build_pilot_design,
    compact_outcome_summaries,
    effective_sample_size,
    fit_rf_proximity_weights,
    fit_standardizer,
    load_bank_pilot_arrays,
    normalize_weights,
    quantile_dict,
    rms_summary_distance,
    sha256_array,
    sha256_json,
    split_indices,
    theta_shift_audit,
    uniform_mix_for_target_ess,
    weighted_quantile,
)


def _source_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    os.replace(tmp, path)


def _atomic_npz(path: Path, **arrays) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(tmp, path)


def _fraction_tag(value: float) -> str:
    return f"ess{int(round(1000 * value)):04d}"


def _parse_fractions(raw: str) -> tuple[float, ...]:
    values = tuple(float(item.strip()) for item in raw.split(",") if item.strip())
    if not values or any(not 0 < item <= 1 for item in values):
        raise argparse.ArgumentTypeError(
            "ESS fractions must be a comma-separated list in (0,1]")
    return values


def _distance_audit(distance: np.ndarray, weights: np.ndarray) -> dict:
    w = normalize_weights(weights)
    order = np.argsort(w)[::-1]
    out = {
        "all_rows": quantile_dict(distance),
        "weighted": {
            f"q{int(round(100*p)):02d}": float(v)
            for p, v in zip(
                (0.0, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0),
                weighted_quantile(
                    distance, w, (0.0, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0)))
        },
    }
    for fraction in (0.01, 0.05, 0.10):
        n = max(1, int(np.ceil(fraction * len(w))))
        selected = order[:n]
        out[f"top_{int(100*fraction):02d}pct_weight_rows"] = {
            "n": int(n),
            "weight_mass": float(w[selected].sum()),
            "distance_quantiles": quantile_dict(distance[selected]),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank-dir", type=Path,
                        default=CACHE_DIR / "simbank_t")
    parser.add_argument("--max-sims", type=int, default=61_440)
    parser.add_argument("--validation-fraction", type=float, default=0.20)
    parser.add_argument("--split-seed", type=int, default=26_021_804)
    parser.add_argument("--rf-seed", type=int, default=26_021_804)
    parser.add_argument("--trees", type=int, default=800)
    parser.add_argument("--max-depth", type=int, default=10)
    parser.add_argument("--min-leaf", type=int, default=40)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--ess-fractions", type=_parse_fractions,
                        default=_parse_fractions("1,.5,.25,.125"))
    parser.add_argument("--out-dir", type=Path,
                        default=OUTPUT_DIR / "pnpe_rf")
    parser.add_argument("--prefix", default="phase12_pnpe_rf")
    args = parser.parse_args()
    if args.max_sims <= 0:
        parser.error("--max-sims must be positive")

    # Fail before reading the 600+ MB bank if the optional dependency is absent.
    try:
        from npe_oddrin.precondition import require_sklearn
        _, sklearn_version = require_sklearn()
    except SklearnUnavailable as exc:
        raise SystemExit(str(exc)) from exc

    print("loading fixed event design and train observation", flush=True)
    events = load_events_cached()
    design = build_pilot_design(events)
    log_total, log_poly, _, _, train_event_mask, train_poly_mask = \
        observed_vectors(events)
    # Deliberately materialize only train outcomes. Test values are never
    # indexed, summarized, hashed, scored, or written.
    observed_total = log_total[train_event_mask].cpu().numpy()
    observed_poly = log_poly[train_poly_mask].cpu().numpy()
    observed_summary, summary_names = compact_outcome_summaries(
        observed_total, observed_poly, design)
    observed_summary = observed_summary[0]

    print(f"loading {args.max_sims} Student-t rows and computing "
          f"{len(summary_names)} pilot summaries", flush=True)
    theta, summaries, loaded_names, bank_provenance = load_bank_pilot_arrays(
        args.bank_dir, design, max_sims=args.max_sims, progress=print)
    if loaded_names != summary_names:
        raise RuntimeError("observed and simulated pilot summary schemas differ")

    fit_index, validation_index = split_indices(
        len(theta), args.validation_fraction, args.split_seed)
    summary_mean, summary_scale, constant_summary = fit_standardizer(
        summaries, fit_index)
    summaries_z = (summaries - summary_mean[None, :]) / summary_scale[None, :]
    observation_z = (observed_summary - summary_mean) / summary_scale
    if not np.isfinite(observation_z).all():
        raise RuntimeError("non-finite standardized observed summary")

    print(f"fit split {len(fit_index)}, validation split "
          f"{len(validation_index)}; sklearn {sklearn_version}", flush=True)
    try:
        raw_fit, raw_validation, forest_audit, sklearn_version = \
            fit_rf_proximity_weights(
                summaries_z, theta, observation_z, fit_index,
                validation_index, n_estimators=args.trees,
                max_depth=args.max_depth, min_samples_leaf=args.min_leaf,
                random_seed=args.rf_seed, n_jobs=args.n_jobs, progress=print)
    except SklearnUnavailable as exc:
        raise SystemExit(str(exc)) from exc

    fit_distance = rms_summary_distance(
        summaries_z[fit_index], observation_z)
    validation_distance = rms_summary_distance(
        summaries_z[validation_index], observation_z)
    mix_arrays = {}
    mix_reports = []
    validation_mix_arrays = {}
    for fraction in args.ess_fractions:
        target = fraction * len(fit_index)
        weights, rho, achieved = uniform_mix_for_target_ess(raw_fit, target)
        tag = _fraction_tag(fraction)
        mix_arrays[f"fit_weights_{tag}"] = weights
        validation_weights = normalize_weights(
            (1.0 - rho) / len(validation_index) + rho * raw_validation)
        validation_mix_arrays[f"validation_weights_{tag}"] = validation_weights
        mix_reports.append({
            "tag": tag,
            "requested_fraction": float(fraction),
            "target_ess": float(target),
            "uniform_mix_rho": float(rho),
            "achieved_ess": float(achieved),
            "achieved_fraction": float(achieved / len(fit_index)),
            "max_weight": float(weights.max()),
            "min_weight": float(weights.min()),
            "positive_fraction": float(np.mean(weights > 0)),
            "weight_sha256": sha256_array(weights),
            "theta_shifts": theta_shift_audit(theta, fit_index, weights),
            "summary_distance": _distance_audit(fit_distance, weights),
        })

    args.out_dir.mkdir(parents=True, exist_ok=True)
    module_path = Path(__file__).resolve().parent.parent / "npe_oddrin" \
        / "precondition.py"
    split_payload = np.concatenate((fit_index, np.asarray([-1], dtype=np.int64),
                                    validation_index))
    config = {
        "max_sims": int(args.max_sims),
        "validation_fraction": float(args.validation_fraction),
        "split_seed": int(args.split_seed),
        "rf_seed": int(args.rf_seed),
        "n_estimators_per_parameter": int(args.trees),
        "max_depth": int(args.max_depth),
        "min_samples_leaf": int(args.min_leaf),
        "max_features": None,
        "bootstrap": True,
        "ignore_bootstrap_multiplicities_in_weights": True,
        "n_jobs": int(args.n_jobs),
        "ess_fractions": [float(item) for item in args.ess_fractions],
    }
    report = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "method": "leaf-normalized per-parameter RF NPE preconditioning",
        "scope": {
            "trains_npe": False,
            "runs_simulator": False,
            "uses_gpu": False,
            "uses_test_outcomes": False,
            "weights_are_outcome_summary_only_after_forest_fit": True,
            "uniform_mix_preserves_finite_bank_support": True,
        },
        "primary_sources": [
            "https://arxiv.org/abs/2602.18004",
            "https://arxiv.org/abs/2404.13557",
        ],
        "config": config,
        "config_sha256": sha256_json(config),
        "software": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "sklearn": sklearn_version,
        },
        "source_hashes": {
            "module_sha256": _source_sha(module_path),
            "script_sha256": _source_sha(Path(__file__).resolve()),
        },
        "bank": bank_provenance,
        "observation": {
            "n_train_events": design.n_train_events,
            "n_train_polygons": design.n_train_polygons,
            "n_structurally_nonempty_train_polygons": design.n_nonempty_polygons,
            "train_outcome_sha256": sha256_array(np.concatenate(
                (observed_total, observed_poly))),
            "summary_sha256": sha256_array(observed_summary),
            "summary_values": {
                name: float(value) for name, value in zip(
                    summary_names, observed_summary)},
            "standardized_summary_values": {
                name: float(value) for name, value in zip(
                    summary_names, observation_z)},
        },
        "design": design.metadata,
        "summary": {
            "n_features": len(summary_names),
            "names": list(summary_names),
            "standardization": "fit-partition mean and population SD",
            "constant_feature_indices": constant_summary,
            "fit_mean_sha256": sha256_array(summary_mean),
            "fit_scale_sha256": sha256_array(summary_scale),
        },
        "split": {
            "performed_before_forest_fit": True,
            "n_fit": int(len(fit_index)),
            "n_validation": int(len(validation_index)),
            "split_sha256": sha256_array(split_payload),
            "fit_index_sha256": sha256_array(fit_index),
            "validation_index_sha256": sha256_array(validation_index),
        },
        "forest": {
            "formula": "mean_{parameter,tree} 1[row in L_tree(obs)] / |L_tree(obs)|",
            "theta_role": "response used to fit partitions only; final frozen weight function takes summaries only",
            "raw_fit_weight_ess": effective_sample_size(raw_fit),
            "raw_fit_weight_max": float(raw_fit.max()),
            "raw_fit_weight_zero_fraction": float(np.mean(raw_fit == 0)),
            "raw_fit_weight_sha256": sha256_array(raw_fit),
            "raw_validation_proximity_ess": effective_sample_size(raw_validation),
            "raw_validation_proximity_max": float(raw_validation.max()),
            "per_parameter": forest_audit,
        },
        "raw_summary_distance": {
            "fit": _distance_audit(fit_distance, raw_fit),
            "validation": _distance_audit(validation_distance, raw_validation),
        },
        "ess_mixtures": mix_reports,
        "artifacts": {
            "npz": f"{args.prefix}_weights.npz",
            "json": f"{args.prefix}_audit.json",
        },
    }

    npz_path = args.out_dir / f"{args.prefix}_weights.npz"
    json_path = args.out_dir / f"{args.prefix}_audit.json"
    _atomic_npz(
        npz_path,
        theta=theta,
        summaries=summaries,
        observed_summary=observed_summary,
        summary_mean=summary_mean,
        summary_scale=summary_scale,
        summary_names=np.asarray(summary_names),
        fit_index=fit_index,
        validation_index=validation_index,
        raw_fit_weights=raw_fit,
        raw_validation_proximity=raw_validation,
        **mix_arrays,
        **validation_mix_arrays,
    )
    _atomic_json(json_path, report)

    print("RF preconditioning audit complete", flush=True)
    print(f"  raw fit ESS {effective_sample_size(raw_fit):.1f} / "
          f"{len(fit_index)}; max weight {raw_fit.max():.6g}", flush=True)
    for item in mix_reports:
        print(f"  {item['tag']}: rho={item['uniform_mix_rho']:.4f}, "
              f"ESS={item['achieved_ess']:.1f}, "
              f"max={item['max_weight']:.6g}", flush=True)
    print(f"  {json_path}", flush=True)
    print(f"  {npz_path}", flush=True)


if __name__ == "__main__":
    main()

