#!/usr/bin/env python3
"""Phase24 stage 2: persist every p0 train-LOO forecast before scoring.

For each held-out training event, one atomic artifact contains the complete
frozen p0 grid.  The held-out label is never released in this process.  A
separate gate process first verifies the complete 113-event manifest and every
forecast hash, writes a global forecast lock, and only then references numeric
train labels.  Test numeric outcomes are never referenced.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from npe_oddrin.calpit import atomic_json, atomic_npz
from npe_oddrin.config import CACHE_DIR, OUTPUT_DIR
from npe_oddrin.data import load_events_cached
from npe_oddrin.eventmask import (
    design_only_event_folds, file_sha256, sha256_array,
)
from npe_oddrin.fixedrescue24 import (
    P0_GRID, P0_GRID_ARRAY, AllCandidateLOOFirewall,
    load_known_p0_model, rescue_raw_counts, slice_rescue_design,
)
from npe_oddrin.rescue18 import build_rescue_design
from npe_oddrin.robust_sim import StudentTSimulator


FROZEN_FORECAST_SEED = 24_160
FROZEN_DRAWS = 2_000
FOLD_SEED = 20_260_815
EXPECTED_FOLD_SHA256 = (
    "3b4b17522bcd133154d680817e54f5f68dc46c88a1c78710cb435f7512d85ee5")


def _source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parent.parent
    paths = {
        "trainer": Path(__file__).with_name("phase24_fixed_rescue_train.py"),
        "forecast": Path(__file__).resolve(),
        "gate": Path(__file__).with_name("phase24_fixed_rescue_gate.py"),
        "fixedrescue24": root / "npe_oddrin/fixedrescue24.py",
        "rescue18": root / "npe_oddrin/rescue18.py",
        "eventmask": root / "npe_oddrin/eventmask.py",
        "calpit": root / "npe_oddrin/calpit.py",
        "flows": root / "npe_oddrin/flows.py",
        "robust_sim": root / "npe_oddrin/robust_sim.py",
        "simulator": root / "npe_oddrin/simulator.py",
        "simbank": root / "npe_oddrin/simbank.py",
        "summaries": root / "npe_oddrin/summaries.py",
        "data": root / "npe_oddrin/data.py",
        "config": root / "npe_oddrin/config.py",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise RuntimeError(f"Phase24 source bundle is incomplete: {missing}")
    return {f"{name}_sha256": file_sha256(path)
            for name, path in paths.items()}


def _bundle_sha256(value: dict[str, str]) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def _redact(events):
    result = [replace(
        event, total_mort=float("nan"),
        poly_obs=torch.full(
            (len(event.poly_cell_idx),), float("nan"), dtype=event.pop.dtype))
        for event in events]
    if not all(math.isnan(event.total_mort)
               and bool(torch.isnan(event.poly_obs).all()) for event in result):
        raise AssertionError("Phase24 forecast design redaction failed")
    return result


def _array_hash(value) -> str:
    return sha256_array(np.ascontiguousarray(value))


def _load_stage1(name: str) -> tuple[dict, Path, str, Path, str]:
    report_path = OUTPUT_DIR / f"{name}_stage1.json"
    checkpoint = CACHE_DIR / f"{name}.pt"
    if not report_path.is_file() or not checkpoint.is_file():
        raise RuntimeError("Phase24 stage1 report/checkpoint is absent")
    report = json.loads(report_path.read_text())
    report_sha, checkpoint_sha = file_sha256(report_path), file_sha256(checkpoint)
    if not report.get("downstream_authorized") \
            or not report.get("all_stage1_gates_pass") \
            or report.get("p0_grid") != list(P0_GRID) \
            or report.get("theta_dimension") != 13 \
            or not report.get("p0_is_known_context_not_inferred") \
            or report.get("checkpoint", {}).get("sha256") != checkpoint_sha:
        raise RuntimeError("Phase24 stage1 did not authorize LOO forecasting")
    current_sources = _source_hashes()
    if current_sources != report.get("source_hashes") \
            or _bundle_sha256(current_sources) != report.get(
                "source_bundle_sha256"):
        raise RuntimeError("Phase24 source bundle drifted after training")
    return report, report_path, report_sha, checkpoint, checkpoint_sha


def _load_redacted_design(stage1: dict):
    record = stage1.get("redacted_design_artifact", {})
    path = Path(record.get("path", ""))
    if not path.is_file() or file_sha256(path) != record.get("sha256") \
            or record.get("contains_finite_numeric_outcomes") is not False:
        raise RuntimeError("Phase24 redacted design artifact is absent or changed")
    # The artifact contains project Event dataclasses.  It is loaded only after
    # its SHA and stage1 provenance have been verified; every outcome field is
    # then checked as NaN before use.
    value = torch.load(path, map_location="cpu", weights_only=False)
    events = value.get("events", [])
    if value.get("kind") != "phase24_fixed_rescue_redacted_design" \
            or value.get("layout_sha256") != stage1.get("layout_sha256") \
            or value.get("rescue_design_sha256") != record.get(
                "rescue_design_sha256") \
            or not events \
            or not all(math.isnan(event.total_mort)
                       and bool(torch.isnan(event.poly_obs).all())
                       for event in events):
        raise RuntimeError("Phase24 redacted design failed validation")
    return events, path


def _integer_counts(value) -> np.ndarray:
    array = np.asarray(value)
    rounded = np.rint(array)
    if not np.isfinite(array).all() or np.any(array < 0) \
            or np.max(np.abs(array - rounded), initial=0) > 1e-6 \
            or np.any(rounded > np.iinfo(np.int64).max):
        raise RuntimeError("simulator did not return finite nonnegative counts")
    return rounded.astype(np.int64)


def _validate_forecast(
        path: Path, *, local: int, event_id: int, fold: int, draws: int,
        polygon_count: int, checkpoint_sha: str, stage1_sha: str,
        source_bundle_sha: str, context_polygon, context_total, observed_mask,
        posterior_seed: int, simulator_seed: int, occurrence_seed: int,
        allocation_seed: int,
) -> None:
    if not path.is_file():
        raise RuntimeError("Phase24 all-candidate forecast is absent")
    with np.load(path, allow_pickle=False) as value:
        required = {
            "heldout_train_local", "event_id", "fold", "p0_grid",
            "candidate_complete", "requested_draws", "checkpoint_sha256",
            "stage1_report_sha256", "stage2_source_bundle_sha256",
            "forecast_complete", "posterior_seed", "simulator_seed",
            "occurrence_seed", "allocation_seed", "posterior",
            "total_predictive_count", "polygon_predictive_count",
            "observed_event_mask", "polygon_context_sha256",
            "total_context_sha256", "common_random_numbers_across_candidates",
            "raw_simulator_counts_int64_before_rescue",
            "heldout_numeric_label_referenced", "test_outcome_fields_referenced",
        }
        if not required.issubset(value.files):
            raise RuntimeError("Phase24 forecast lacks required provenance")
        posterior = value["posterior"]
        total = value["total_predictive_count"]
        polygon = value["polygon_predictive_count"]
        complete = value["candidate_complete"]
        seeds = [int(value[key]) for key in (
            "posterior_seed", "simulator_seed", "occurrence_seed",
            "allocation_seed")]
        if int(value["heldout_train_local"]) != int(local) \
                or int(value["event_id"]) != int(event_id) \
                or int(value["fold"]) != int(fold) \
                or int(value["requested_draws"]) != int(draws) \
                or not np.array_equal(value["p0_grid"], P0_GRID_ARRAY) \
                or complete.shape != (len(P0_GRID),) \
                or not np.issubdtype(complete.dtype, np.bool_) \
                or not bool(complete.all()) \
                or str(value["checkpoint_sha256"].item()) != checkpoint_sha \
                or str(value["stage1_report_sha256"].item()) != stage1_sha \
                or str(value["stage2_source_bundle_sha256"].item()) \
                != source_bundle_sha \
                or not bool(value["forecast_complete"].item()) \
                or seeds != [posterior_seed, simulator_seed,
                             occurrence_seed, allocation_seed] \
                or len(set(seeds)) != 4 \
                or posterior.shape != (len(P0_GRID), draws, 13) \
                or total.shape != (len(P0_GRID), draws) \
                or polygon.shape != (len(P0_GRID), draws, polygon_count) \
                or not np.issubdtype(total.dtype, np.integer) \
                or not np.issubdtype(polygon.dtype, np.integer) \
                or np.any(total < 0) or np.any(polygon < 0) \
                or not np.isfinite(posterior).all() \
                or not np.array_equal(
                    value["observed_event_mask"], observed_mask.numpy()) \
                or str(value["polygon_context_sha256"].item()) \
                != _array_hash(context_polygon.numpy()) \
                or str(value["total_context_sha256"].item()) \
                != _array_hash(context_total.numpy()) \
                or not bool(value[
                    "common_random_numbers_across_candidates"].item()) \
                or not bool(value[
                    "raw_simulator_counts_int64_before_rescue"].item()) \
                or bool(value["heldout_numeric_label_referenced"].item()) \
                or bool(value["test_outcome_fields_referenced"].item()):
            raise RuntimeError("Phase24 all-candidate forecast validation failed")


def production(args) -> dict:
    if int(args.seed) != FROZEN_FORECAST_SEED \
            or int(args.draws) != FROZEN_DRAWS:
        raise RuntimeError(
            f"Phase24 forecast seed/draws are frozen at "
            f"{FROZEN_FORECAST_SEED}/{FROZEN_DRAWS}")
    if args.device != "cuda" or args.sim_device != "cuda" \
            or not torch.cuda.is_available():
        raise RuntimeError("Phase24 production forecasting is CUDA-only")
    torch.set_float32_matmul_precision("high")
    stage1, stage1_path, stage1_sha, checkpoint, checkpoint_sha = \
        _load_stage1(args.name)
    design_events, redacted_path = _load_redacted_design(stage1)
    # Outcome-bearing objects are needed only for the other 112 valid context
    # labels.  No held-out label is released/scored anywhere in this process.
    outcome_events = load_events_cached()
    if [(event.event_id, event.flag, len(event.poly_cell_idx))
            for event in outcome_events] != [
            (event.event_id, event.flag, len(event.poly_cell_idx))
            for event in design_events]:
        raise RuntimeError("Phase24 outcome/design event layout mismatch")
    train_design = [event for event in design_events if event.flag == "Train"]
    if len(train_design) != 113:
        raise RuntimeError("Phase24 requires exactly 113 training events")
    design = build_rescue_design(design_events, "Train")
    if design.digest != stage1["rescue_design"]["design_sha256"]:
        raise RuntimeError("Phase24 rescue design changed after stage1")
    folds, fold_meta = design_only_event_folds(
        design_events, n_folds=5, seed=FOLD_SEED)
    if fold_meta["fold_sha256"] != EXPECTED_FOLD_SHA256 \
            or fold_meta["fold_sha256"] != stage1[
                "design_only_folds"]["fold_sha256"]:
        raise RuntimeError("Phase24 train-event folds changed")
    model = load_known_p0_model(
        design_events, checkpoint).to(args.device).eval()
    source_hashes = _source_hashes()
    source_bundle = _bundle_sha256(source_hashes)
    directory = OUTPUT_DIR / "phase24_fixed_rescue_loo" / (
        f"{args.name}_forecastseed{args.seed}_draws{args.draws}")
    directory.mkdir(parents=True, exist_ok=True)
    firewall = AllCandidateLOOFirewall(outcome_events)
    rows = []
    used_event_stream_seeds: set[int] = set()
    for local, event in enumerate(train_design):
        path = directory / f"event_{local:03d}_{int(event.event_id)}.npz"
        posterior_seed = int(args.seed) + 1_000_003 + 1009 * local
        simulator_seed = int(args.seed) + 2_000_033 + 1013 * local
        occurrence_seed = int(args.seed) + 3_000_077 + 1019 * local
        allocation_seed = int(args.seed) + 4_000_091 + 1021 * local
        if len({posterior_seed, simulator_seed, occurrence_seed,
                allocation_seed}) != 4:
            raise AssertionError("Phase24 event forecast RNG streams collide")
        current_seeds = {posterior_seed, simulator_seed, occurrence_seed,
                         allocation_seed}
        if used_event_stream_seeds & current_seeds:
            raise AssertionError("Phase24 RNG stream collides across events")
        used_event_stream_seeds.update(current_seeds)
        firewall.begin(local)
        polygon_context, total_context, observed_mask = firewall.build_context()
        event_design = slice_rescue_design(design, local)
        if not path.is_file():
            posteriors, totals, polygons, rescue_audits = [], [], [], []
            # Reuse the event's cached FFT/GRF construction.  simulate(seed=...)
            # resets its RNG buffers for every candidate, retaining CRN pairing.
            single = StudentTSimulator([event], device=args.sim_device)
            for p0 in P0_GRID:
                # Reset to the same base-normal stream at every known p0.  This
                # is deliberate CRN pairing, not accidental RNG reuse.
                posterior = model.sample_with_generator(
                    args.draws, polygon_context[None].to(args.device),
                    total_context[None].to(args.device),
                    observed_mask[None].to(args.device), float(p0),
                    torch.Generator(device="cpu").manual_seed(posterior_seed))
                base = single.simulate(
                    posterior, subset="Train", seed=simulator_seed,
                    log_scale=False)
                base_total = _integer_counts(base["total"][:, 0].numpy())
                base_polygon = _integer_counts(base["poly"].numpy())
                rescued_total, rescued_polygon, audit = rescue_raw_counts(
                    base_total, base_polygon, float(p0), event_design,
                    occurrence_seed=occurrence_seed,
                    allocation_seed=allocation_seed)
                posteriors.append(posterior.numpy())
                totals.append(rescued_total[:, 0])
                polygons.append(rescued_polygon)
                rescue_audits.append(audit)
            atomic_npz(
                path, heldout_train_local=np.int64(local),
                event_id=np.int64(event.event_id), fold=np.int64(folds[local]),
                p0_grid=P0_GRID_ARRAY,
                candidate_complete=np.ones(len(P0_GRID), dtype=np.bool_),
                requested_draws=np.int64(args.draws),
                checkpoint_sha256=np.asarray(checkpoint_sha),
                stage1_report_sha256=np.asarray(stage1_sha),
                stage2_source_bundle_sha256=np.asarray(source_bundle),
                forecast_complete=np.bool_(True),
                posterior_seed=np.int64(posterior_seed),
                simulator_seed=np.int64(simulator_seed),
                occurrence_seed=np.int64(occurrence_seed),
                allocation_seed=np.int64(allocation_seed),
                posterior=np.stack(posteriors),
                total_predictive_count=np.stack(totals),
                polygon_predictive_count=np.stack(polygons),
                observed_event_mask=observed_mask.numpy(),
                polygon_context_sha256=np.asarray(_array_hash(
                    polygon_context.numpy())),
                total_context_sha256=np.asarray(_array_hash(
                    total_context.numpy())),
                rescue_injected_event_cells=np.asarray([
                    row["injected_event_cells"] for row in rescue_audits],
                    dtype=np.int64),
                common_random_numbers_across_candidates=np.bool_(True),
                raw_simulator_counts_int64_before_rescue=np.bool_(True),
                heldout_numeric_label_referenced=np.bool_(False),
                test_outcome_fields_referenced=np.bool_(False))
        _validate_forecast(
            path, local=local, event_id=int(event.event_id),
            fold=int(folds[local]), draws=args.draws,
            polygon_count=len(event.poly_cell_idx),
            checkpoint_sha=checkpoint_sha, stage1_sha=stage1_sha,
            source_bundle_sha=source_bundle,
            context_polygon=polygon_context, context_total=total_context,
            observed_mask=observed_mask, posterior_seed=posterior_seed,
            simulator_seed=simulator_seed,
            occurrence_seed=occurrence_seed,
            allocation_seed=allocation_seed)
        persisted = firewall.accept_all_candidates(
            path, expected_event_id=int(event.event_id),
            expected_checkpoint_sha256=checkpoint_sha, draws=args.draws,
            polygon_count=len(event.poly_cell_idx),
            expected_source_bundle_sha256=source_bundle)
        rows.append({
            "heldout_train_local": local, "event_id": int(event.event_id),
            "fold": int(folds[local]), "forecast_path": str(path),
            "forecast_sha256": persisted["sha256"],
            "all_candidates_persisted": True,
            "posterior_seed": posterior_seed,
            "simulator_seed": simulator_seed,
            "occurrence_seed": occurrence_seed,
            "allocation_seed": allocation_seed,
        })
        print(f"Phase24 forecast {local + 1:3d}/113 persisted (all p0)",
              flush=True)
    manifest = {
        "phase": 24,
        "stage": "global all-candidate train-LOO forecast persistence",
        "complete": len(rows) == 113, "n_events": len(rows),
        "p0_grid": list(P0_GRID), "draws": int(args.draws),
        "checkpoint": {"path": str(checkpoint), "sha256": checkpoint_sha},
        "stage1_report": {"path": str(stage1_path), "sha256": stage1_sha},
        "redacted_design_artifact": {
            **stage1["redacted_design_artifact"], "path": str(redacted_path)},
        "source_hashes": source_hashes,
        "source_bundle_sha256": source_bundle,
        "fold_sha256": fold_meta["fold_sha256"], "rows": rows,
        "rng": {
            "all_event_stream_seeds_distinct": (
                len(used_event_stream_seeds) == 4 * len(rows)),
            "same_stream_reset_across_p0_candidates_for_crn": True,
        },
        "outcome_firewall": {
            "legacy_outcome_bearing_objects_deserialized": True,
            "other_112_train_labels_used_as_valid_loo_context": True,
            "each_heldout_event_excluded_from_its_context": True,
            "all_p0_candidates_in_one_atomic_artifact": True,
            "heldout_numeric_labels_released_or_scored_in_this_process": False,
            "test_numeric_outcome_fields_referenced": False,
        },
        "gate_authorized": len(rows) == 113,
        "test_outcome_access_authorized": False,
    }
    manifest_path = directory / "manifest.json"
    atomic_json(manifest_path, manifest)
    return {**manifest, "manifest_path": str(manifest_path),
            "manifest_sha256": file_sha256(manifest_path)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="phase24_fixed_rescue_student_s0")
    parser.add_argument("--seed", type=int, default=FROZEN_FORECAST_SEED)
    parser.add_argument("--draws", type=int, default=FROZEN_DRAWS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--sim-device", default="cuda")
    args = parser.parse_args()
    report = production(args)
    print(json.dumps({
        "complete": report["complete"],
        "p0_grid": report["p0_grid"],
        "manifest_path": report["manifest_path"],
        "manifest_sha256": report["manifest_sha256"],
        "test_outcome_access_authorized": False,
    }, indent=2))


if __name__ == "__main__":
    main()
