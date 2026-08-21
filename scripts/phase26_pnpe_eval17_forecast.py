#!/usr/bin/env python3
"""Build a score-free Eval17 forecast for one gated Phase-26 PNPE seed.

The original Phase-26 forecast used one posterior RNG stream split into two
blocks.  Eval17 deliberately requires two independent posterior and predictive
streams.  This script verifies the Phase-26 gate and the frozen matching
Student reference before loading event objects, then writes a new raw-int64
joint forecast without reading or scoring any test outcome value.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from npe_oddrin.config import CACHE_DIR, OUTPUT_DIR
from npe_oddrin.eval17 import file_sha256, load_forecast_artifact
from npe_oddrin.npe import load_model
from npe_oddrin.robust_sim import StudentTSimulator
from npe_oddrin.weighted_npe26 import sample_with_generator
from phase26_pnpe_finalize import (
    _training_observation_and_redacted_design,
    verify_gate_before_event_load,
)


N_REPLICATES = 2
N_DRAWS = 2_048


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--gate", type=Path)
    parser.add_argument("--reference-meta", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if torch.device(args.device).type != "cuda" or not torch.cuda.is_available():
        raise SystemExit("Phase-26 Eval17 forecast is CUDA-only")

    gate_path = args.gate or OUTPUT_DIR / f"phase26_{args.name}_gate.json"
    gate = verify_gate_before_event_load(args.name, gate_path)
    if int(gate.get("seed", -1)) != args.seed:
        raise ValueError("Phase-26 gate/model seed mismatch")

    # Fully validate the matching standard and copy only its outcome-blind
    # event layout/bank identities before any event object is deserialized.
    reference = load_forecast_artifact(args.reference_meta, role="reference")
    if int(reference.metadata.get("replicate_seed", -1)) != args.seed:
        raise ValueError("Student reference seed does not match PNPE seed")

    streams = {int(value) for value in gate["rng_streams"].values()}
    base = int(gate["rng_streams"]["final_evaluation_reserved"])
    posterior_seeds = [base, base + 10_007]
    predictive_seeds = [base + 1_000_003, base + 1_010_010]
    all_forecast_seeds = posterior_seeds + predictive_seeds
    if len(set(all_forecast_seeds)) != 4 \
            or (set(all_forecast_seeds) - {base}) & streams:
        raise AssertionError("Phase-26 Eval17 RNG streams collide")

    log_total, log_poly, events = _training_observation_and_redacted_design()
    model = load_model(events, args.name)
    simulator = StudentTSimulator(events, device=args.device)
    posterior_rows, total_rows, polygon_rows = [], [], []
    for posterior_seed, predictive_seed in zip(
            posterior_seeds, predictive_seeds, strict=True):
        posterior = sample_with_generator(
            model, N_DRAWS, log_poly[None], log_total[None],
            torch.Generator(device="cpu").manual_seed(posterior_seed),
            device=args.device).cpu()
        predictive = simulator.simulate(
            posterior, subset="All", seed=predictive_seed, log_scale=False)
        posterior_rows.append(posterior)
        total_rows.append(torch.round(predictive["total"]).to(torch.int64))
        polygon_rows.append(torch.round(predictive["poly"]).to(torch.int64))

    posterior = torch.cat(posterior_rows)
    total = torch.cat(total_rows)
    polygon = torch.cat(polygon_rows)
    replicate = torch.repeat_interleave(
        torch.arange(N_REPLICATES, dtype=torch.int64), N_DRAWS)
    if total.shape != (4_096, 170) or polygon.shape != (4_096, 1_225) \
            or posterior.shape != (4_096, 13):
        raise AssertionError("Phase-26 Eval17 forecast shape drift")
    if (total < 0).any() or (polygon < 0).any():
        raise AssertionError("Phase-26 Eval17 forecast contains negative counts")

    prefix = OUTPUT_DIR / f"phase26_{args.name}_eval17"
    count_path = prefix.with_name(prefix.name + "_predictive_counts.pt")
    meta_path = prefix.with_name(prefix.name + "_meta.json")
    _atomic_torch(count_path, {
        "posterior": posterior, "total_count": total,
        "poly_count": polygon, "replicate": replicate,
    })
    repetitions = [{
        "replicate": index, "posterior_seed": posterior_seeds[index],
        "predictive_seed": predictive_seeds[index], "draws": N_DRAWS,
    } for index in range(N_REPLICATES)]
    report = {
        "schema": "phase26-pnpe-eval17-forecast-v1",
        "candidate": args.name,
        "replicate_seed": args.seed,
        "real_test_outcomes_accessed_or_scored": False,
        "legacy_event_objects_containing_test_fields_deserialized": True,
        "numeric_test_outcome_fields_referenced": False,
        "joint_predictive_rows_paired": True,
        "forecast_persisted_before_ppc": True,
        "conditioning_uses_observed_train_counts_only": True,
        "layout": reference.layout,
        "layout_sha256": reference.layout_sha256,
        "bank": reference.metadata["bank"],
        "predictive_replicates": repetitions,
        "artifacts": {"predictive_counts": {
            "path": str(count_path.resolve()),
            "sha256": file_sha256(count_path),
            "total_shape": list(total.shape),
            "poly_shape": list(polygon.shape),
            "posterior_shape": list(posterior.shape),
            "dtype": "torch.int64",
        }},
        "upstream": {
            "gate_path": str(gate_path.resolve()),
            "gate_sha256": file_sha256(gate_path),
            "checkpoint_path": str((CACHE_DIR / f"{args.name}.pt").resolve()),
            "checkpoint_sha256": gate["checkpoint"]["sha256"],
            "reference_layout_meta_path": str(reference.metadata_path),
            "reference_layout_meta_sha256": reference.metadata_sha256,
        },
        "sources": {
            "script_sha256": file_sha256(Path(__file__).resolve()),
            "phase26_weighted_module_sha256": gate["source_hashes"][
                "phase26_weighted_module_sha256"],
        },
    }
    _atomic_json(meta_path, report)
    print(json.dumps({
        "metadata": str(meta_path.resolve()),
        "metadata_sha256": file_sha256(meta_path),
        "counts_sha256": file_sha256(count_path),
    }, indent=2))


if __name__ == "__main__":
    main()
