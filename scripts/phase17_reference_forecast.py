#!/usr/bin/env python3
"""Regenerate the frozen Student-t control at Phase-17 Monte-Carlo precision.

This does not train or select a model.  It conditions a named, already trained
Student-t NPE on the current 113 training events and persists two independent
2,048-row joint raw-count forecasts before any evaluation is performed.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import torch

from npe_oddrin.config import CACHE_DIR, OUTPUT_DIR
from npe_oddrin.data import load_events_cached
from npe_oddrin.npe import load_model
from npe_oddrin.eval17 import bank_chunk_manifest
from npe_oddrin.robust_sim import StudentTSimulator


SCHEMA = "phase17-reference-v1"
POSTERIOR_SEED = 17_800_001
PREDICTIVE_SEED = 17_900_001
SEED_STRIDE = 100_003


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True,
                        help="checkpoint name in cache, without .pt")
    parser.add_argument("--name", required=True,
                        help="output artifact prefix")
    parser.add_argument("--seed", type=int, required=True,
                        help="matched training replicate identifier")
    parser.add_argument("--draws-per-replicate", type=int, default=2_048)
    parser.add_argument("--replicates", type=int, default=2)
    parser.add_argument("--sim-device", default="auto")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    if args.draws_per_replicate != 2_048 or args.replicates != 2:
        raise ValueError("Phase 17 reference is frozen at exactly 2 x 2,048 draws")
    if str(args.sim_device) != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("production Phase 17 reference requires explicit CUDA")

    checkpoint = CACHE_DIR / f"{args.model}.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    ckpt = torch.load(checkpoint, weights_only=True)
    if ckpt["hparams"]["dim"] != 13:
        raise ValueError("reference checkpoint is not a 13-D Student-t NPE")
    variant = ckpt.get("meta", {}).get("variant")
    if variant not in (None, "t"):
        raise ValueError(f"checkpoint variant is {variant!r}, not Student-t")
    recorded_seed = ckpt.get("meta", {}).get("replicate_seed")
    if recorded_seed is not None and int(recorded_seed) != args.seed:
        raise ValueError("requested seed disagrees with checkpoint metadata")

    outcome_events = load_events_cached()
    events = copy.deepcopy(outcome_events)
    for event in events:
        event.total_mort = float("nan")
        event.poly_obs = torch.full_like(event.poly_obs, torch.nan)
    model = load_model(events, args.model)
    sim = StudentTSimulator(events, device=args.sim_device)
    if sim.device.type != "cuda":
        raise RuntimeError("Student-t reference simulator did not resolve to CUDA")
    train_total = torch.tensor([event.total_mort for event in outcome_events
                                if event.flag == "Train"], dtype=torch.float32)
    train_poly = torch.cat([event.poly_obs for event in outcome_events
                            if event.flag == "Train"]).to(torch.float32)
    if (not torch.isfinite(train_total).all() or not torch.isfinite(train_poly).all()
            or (train_total < 0).any() or (train_poly < 0).any()):
        raise RuntimeError("invalid training outcomes")
    log_total = torch.log(train_total + 10.)
    log_poly = torch.log(train_poly + 10.)
    post_rows, poly_rows, total_rows, reps = [], [], [], []
    replicate_meta = []
    for replicate in range(args.replicates):
        post_seed = POSTERIOR_SEED + args.seed + replicate * SEED_STRIDE
        pred_seed = PREDICTIVE_SEED + args.seed + replicate * SEED_STRIDE
        torch.manual_seed(post_seed)
        posterior = model.sample(args.draws_per_replicate,
                                 log_poly[None, :], log_total[None, :])
        prediction = sim.simulate(posterior, subset="All", seed=pred_seed,
                                  log_scale=False)
        poly = prediction["poly"]
        total = prediction["total"]
        if (not torch.isfinite(poly).all() or not torch.isfinite(total).all()
                or (poly < 0).any() or (total < 0).any()
                or not torch.equal(poly, poly.round())
                or not torch.equal(total, total.round())):
            raise RuntimeError("Student-t simulator returned invalid counts")
        post_rows.append(posterior)
        poly_rows.append(poly.to(torch.int64))
        total_rows.append(total.to(torch.int64))
        reps.append(torch.full((args.draws_per_replicate,), replicate,
                               dtype=torch.int64))
        replicate_meta.append({"replicate": replicate,
                               "posterior_seed": post_seed,
                               "predictive_seed": pred_seed,
                               "draws": args.draws_per_replicate})

    posterior = torch.cat(post_rows)
    poly_count = torch.cat(poly_rows)
    total_count = torch.cat(total_rows)
    replicate = torch.cat(reps)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    count_path = args.output_dir / f"{args.name}_predictive_counts.pt"
    posterior_path = args.output_dir / f"{args.name}_posterior.parquet"
    poly_path = args.output_dir / f"{args.name}_predictive_poly.parquet"
    total_path = args.output_dir / f"{args.name}_predictive_total.parquet"
    torch.save({"poly_count": poly_count, "total_count": total_count,
                "replicate": replicate}, count_path)
    pd.DataFrame({"tensor": posterior.numpy().tolist()}).to_parquet(posterior_path)
    pd.DataFrame({"tensor": torch.log(poly_count + 10.).numpy().tolist()}).to_parquet(
        poly_path)
    pd.DataFrame({"tensor": torch.log(total_count + 10.).numpy().tolist()}).to_parquet(
        total_path)

    layout = {"event_names": [e.name for e in events],
              "event_ids": [int(e.event_id) for e in events],
              "event_flags": [e.flag for e in events],
              "polygons_per_event": [int(e.n_poly) for e in events]}
    layout_sha256 = hashlib.sha256(json.dumps(
        layout, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    root = Path(__file__).resolve().parents[1]
    meta = {
        "schema": SCHEMA, "candidate": args.name, "variant": "student_reference",
        "source_model": args.model, "replicate_seed": args.seed,
        "checkpoint": {"path": str(checkpoint), "sha256": _sha(checkpoint),
                       "recorded_meta": ckpt.get("meta", {})},
        "predictive_replicates": replicate_meta,
        "joint_predictive_rows_paired": True,
        "forecast_persisted_before_ppc": True,
        "real_test_outcomes_accessed_or_scored": False,
        "bank": {"n_rows": 61_440,
                 "manifest_sha256": bank_chunk_manifest(
                     CACHE_DIR / "simbank_t")["manifest_sha256"]},
        "layout": layout, "layout_sha256": layout_sha256,
        "simulation_device": str(sim.device),
        "environment": {"torch_version": torch.__version__,
                        "cuda_runtime_version": torch.version.cuda,
                        "cudnn_version": torch.backends.cudnn.version(),
                        "cuda_device_name": torch.cuda.get_device_name(sim.device)},
        "artifacts": {
            "posterior": {"path": str(posterior_path), "sha256": _sha(posterior_path),
                          "shape": list(posterior.shape)},
            "predictive_poly": {"path": str(poly_path), "sha256": _sha(poly_path),
                                "shape": list(poly_count.shape)},
            "predictive_total": {"path": str(total_path), "sha256": _sha(total_path),
                                 "shape": list(total_count.shape)},
            "predictive_counts": {"path": str(count_path), "sha256": _sha(count_path),
                                  "poly_shape": list(poly_count.shape),
                                  "total_shape": list(total_count.shape),
                                  "dtype": "torch.int64"}},
        "outcome_provenance": {
            "outcome_bearing_legacy_objects_deserialized": True,
            "design_copy_outcomes_replaced_with_nan_before_model_or_simulator_use": True,
            "numeric_train_outcomes_referenced_only_for_conditioning": True,
            "numeric_test_outcome_attributes_referenced_or_scored": False,
            "observed_vectors_called": False},
        "interpretation": ("fixed Student-t control forecast; evaluation and "
                           "candidate selection occur only in the separate "
                           "Phase-17 evaluator"),
        "source_sha256": {
            "phase17_reference_forecast.py": _sha(Path(__file__)),
            "robust_sim.py": _sha(root / "npe_oddrin/robust_sim.py"),
            "simulator.py": _sha(root / "npe_oddrin/simulator.py"),
            "npe.py": _sha(root / "npe_oddrin/npe.py"),
            "flows.py": _sha(root / "npe_oddrin/flows.py"),
            "embedding.py": _sha(root / "npe_oddrin/embedding.py"),
            "config.py": _sha(root / "npe_oddrin/config.py"),
            "data.py": _sha(root / "npe_oddrin/data.py")},
    }
    meta_path = args.output_dir / f"{args.name}_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    print(json.dumps({"name": args.name, "draws": len(posterior),
                      "counts_sha256": _sha(count_path),
                      "meta": str(meta_path)}, indent=2))


if __name__ == "__main__":
    main()
