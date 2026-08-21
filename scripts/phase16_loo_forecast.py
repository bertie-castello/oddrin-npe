#!/usr/bin/env python3
"""Phase-16 stage 2a: honest train-event LOO predictive artifacts.

No test outcome is referenced.  For each of the 113 train events, the model is
conditioned on the other 112 events with the held-out total and all of its
polygons masked.  The unlabeled forecast NPZ is atomically persisted and
verified before the active session is allowed to reference its held-out label.
The later train-only Cal-PIT gate consumes the forecast and score companion.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from npe_oddrin.calpit import (
    IDENTITY_BETA_MAP,
    EventLOOFirewall,
    atomic_json,
    atomic_npz,
    event_equal_compound_score,
    file_sha256,
    randomized_pit,
)
from npe_oddrin.config import CACHE_DIR, OUTPUT_DIR
from npe_oddrin.data import load_events_cached
from npe_oddrin.eventmask import (
    design_only_event_folds,
    load_eventmask_model,
    sha256_array,
)
from npe_oddrin.robust_sim import StudentTSimulator


EXPECTED_FOLD_SHA256 = (
    "3b4b17522bcd133154d680817e54f5f68dc46c88a1c78710cb435f7512d85ee5")
FROZEN_FORECAST_SEED = 16_160
FROZEN_FORECAST_DRAWS = 2_000


def _source_hashes() -> dict[str, str]:
    """Hash every current source that can change a stage-2 forecast/score."""
    root = Path(__file__).resolve().parent.parent
    paths = {
        "forecast": Path(__file__).resolve(),
        "calpit": root / "npe_oddrin" / "calpit.py",
        "eventmask": root / "npe_oddrin" / "eventmask.py",
        "flows": root / "npe_oddrin" / "flows.py",
        "robust_sim": root / "npe_oddrin" / "robust_sim.py",
        "simulator": root / "npe_oddrin" / "simulator.py",
        "summaries": root / "npe_oddrin" / "summaries.py",
        "data": root / "npe_oddrin" / "data.py",
        "config": root / "npe_oddrin" / "config.py",
    }
    return {f"{name}_sha256": file_sha256(path) for name, path in paths.items()}


def _source_bundle_sha256(source_hashes: dict[str, str]) -> str:
    encoded = json.dumps(
        source_hashes, sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def _redact(events):
    return [replace(
        event, total_mort=float("nan"),
        poly_obs=torch.full(
            (len(event.poly_cell_idx),), float("nan"), dtype=event.pop.dtype),
    ) for event in events]


def _array_hash(value: np.ndarray) -> str:
    value = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(value.dtype.str.encode("ascii"))
    digest.update(json.dumps(value.shape).encode("ascii"))
    digest.update(memoryview(value).cast("B"))
    return digest.hexdigest()


def _stage1(name: str) -> tuple[dict, Path, str]:
    report_path = OUTPUT_DIR / f"{name}_stage1.json"
    if not report_path.is_file():
        raise RuntimeError(f"missing Phase-16 stage-1 report: {report_path}")
    report = json.loads(report_path.read_text())
    if not report.get("downstream_authorized", False) \
            or not report.get("both_simulation_sbc_gates_pass", False):
        raise RuntimeError("stage-1 full/LOO simulation-SBC gates did not pass")
    checkpoint = CACHE_DIR / f"{name}.pt"
    checkpoint_sha = file_sha256(checkpoint)
    if checkpoint_sha != report["checkpoint"]["sha256"]:
        raise RuntimeError("stage-1 checkpoint hash does not match its gate report")
    # Loading the checkpoint and generating forecasts executes these current
    # modules.  A same checkpoint is not sufficient provenance if model,
    # feature, data, or simulator code has drifted since stage 1.
    current = _source_hashes()
    stage1_sources = report.get("source_hashes", {})
    shared = ("eventmask_sha256", "flows_sha256", "robust_sim_sha256",
              "simulator_sha256", "summaries_sha256", "data_sha256",
              "config_sha256")
    mismatch = [key for key in shared
                if stage1_sources.get(key) != current.get(key)]
    if mismatch:
        raise RuntimeError(
            f"stage-1 runtime source drift in {mismatch}; retrain/regate stage 1")
    return report, checkpoint, checkpoint_sha


def _artifact_paths(directory: Path, local: int, event_id: int):
    stem = f"event_{local:03d}_{event_id}"
    return directory / f"{stem}.npz", directory / f"{stem}_score.npz"


def _integer_counts(count_value: np.ndarray) -> np.ndarray:
    """Validate raw ``log_scale=False`` simulator outputs as counts.

    Recovering integers by exponentiating float32 log outputs is invalid for
    large events (the quantized log can move a million-death total by >0.25).
    Stage 2 therefore requests the simulator's common count field directly.
    """
    raw = np.asarray(count_value)
    rounded = np.rint(raw)
    if not np.isfinite(raw).all() or np.any(rounded < 0) \
            or np.max(np.abs(raw.astype(np.float64) - rounded), initial=0.0) > 0:
        raise RuntimeError("raw simulator outputs were not finite integer counts")
    return rounded.astype(np.int64)


def _validate_forecast(
        path: Path, *, local: int, event_id: int, fold: int, draws: int,
        checkpoint_sha: str, stage1_sha: str, posterior_seed: int,
        simulator_seed: int, polygon_context: torch.Tensor,
        total_context: torch.Tensor, observed_mask: torch.Tensor,
        polygon_count: int, source_bundle_sha: str,
) -> None:
    with np.load(path, allow_pickle=False) as value:
        required = {
            "heldout_train_local", "event_id", "fold", "requested_draws",
            "checkpoint_sha256", "stage1_report_sha256", "forecast_complete",
            "posterior_seed", "simulator_seed", "posterior",
            "total_predictive_count", "polygon_predictive_count",
            "observed_event_mask", "polygon_context_sha256",
            "total_context_sha256", "stage2_source_bundle_sha256",
        }
        if not required.issubset(value.files):
            raise RuntimeError("forecast artifact is missing provenance fields")
        scalar_checks = [
            (int(value["heldout_train_local"]), local),
            (int(value["event_id"]), event_id), (int(value["fold"]), fold),
            (int(value["requested_draws"]), draws),
            (int(value["posterior_seed"]), posterior_seed),
            (int(value["simulator_seed"]), simulator_seed),
        ]
        if any(actual != expected for actual, expected in scalar_checks):
            raise RuntimeError("forecast integer provenance mismatch")
        if str(value["checkpoint_sha256"].item()) != checkpoint_sha \
                or str(value["stage1_report_sha256"].item()) != stage1_sha \
                or str(value["stage2_source_bundle_sha256"].item()) \
                != source_bundle_sha \
                or not bool(value["forecast_complete"].item()):
            raise RuntimeError("forecast checkpoint/stage-1 provenance mismatch")
        if str(value["polygon_context_sha256"].item()) != _array_hash(
                polygon_context.numpy()) \
                or str(value["total_context_sha256"].item()) != _array_hash(
                    total_context.numpy()):
            raise RuntimeError("resumed forecast does not match rebuilt safe context")
        if not np.array_equal(value["observed_event_mask"], observed_mask.numpy()):
            raise RuntimeError("forecast held-out mask differs from rebuilt mask")
        posterior = value["posterior"]
        total_count = value["total_predictive_count"]
        polygon_count_value = value["polygon_predictive_count"]
        if posterior.shape != (draws, 13) or total_count.shape != (draws,) \
                or polygon_count_value.shape != (draws, polygon_count):
            raise RuntimeError("forecast draw shape mismatch")
        if not np.isfinite(posterior).all() \
                or not np.isfinite(total_count).all() \
                or not np.isfinite(polygon_count_value).all() \
                or np.any(total_count < 0) or np.any(polygon_count_value < 0) \
                or not np.issubdtype(total_count.dtype, np.integer) \
                or not np.issubdtype(polygon_count_value.dtype, np.integer):
            raise RuntimeError("forecast arrays are nonfinite or not nonnegative counts")


def _validate_score(
        path: Path, *, local: int, event_id: int, fold: int,
        checkpoint_sha: str, forecast_sha: str, pit_seed: int,
        polygon_count: int, source_bundle_sha: str,
        expected_total_observed: int, expected_polygon_observed: np.ndarray,
        expected_polygon_keep: np.ndarray,
        total_predictive: np.ndarray, polygon_predictive: np.ndarray,
) -> None:
    with np.load(path, allow_pickle=False) as value:
        required = {
            "heldout_train_local", "event_id", "fold", "checkpoint_sha256",
            "forecast_sha256", "pit_seed", "total_observed_count",
            "polygon_observed_count", "polygon_keep", "total_pit", "polygon_pit",
            "identity_compound_crps", "identity_total_block",
            "identity_polygon_block", "forecast_persisted_before_label_read",
            "test_outcome_fields_referenced", "stage2_source_bundle_sha256",
        }
        if not required.issubset(value.files):
            raise RuntimeError("score companion is missing provenance fields")
        if int(value["heldout_train_local"]) != local \
                or int(value["event_id"]) != event_id \
                or int(value["fold"]) != fold \
                or int(value["pit_seed"]) != pit_seed:
            raise RuntimeError("score companion event/RNG identity mismatch")
        if str(value["checkpoint_sha256"].item()) != checkpoint_sha \
                or str(value["forecast_sha256"].item()) != forecast_sha \
                or str(value["stage2_source_bundle_sha256"].item()) \
                != source_bundle_sha:
            raise RuntimeError("score companion forecast provenance mismatch")
        total_y = value["total_observed_count"]
        polygon_y = value["polygon_observed_count"]
        polygon_keep = value["polygon_keep"]
        polygon_pit = value["polygon_pit"]
        if total_y.shape != () or polygon_y.shape != (polygon_count,) \
                or polygon_keep.shape != (polygon_count,) \
                or polygon_pit.shape != (polygon_count,) \
                or value["total_pit"].shape != (1,):
            raise RuntimeError("score companion outcome/PIT shape mismatch")
        if not np.issubdtype(total_y.dtype, np.integer) \
                or not np.issubdtype(polygon_y.dtype, np.integer) \
                or not np.issubdtype(polygon_keep.dtype, np.bool_) \
                or int(total_y) < 0 \
                or np.any(polygon_y < 0) or not np.isfinite(polygon_pit).all() \
                or not np.isfinite(value["total_pit"]).all() \
                or np.any(polygon_pit <= 0) or np.any(polygon_pit >= 1) \
                or np.any(value["total_pit"] <= 0) or np.any(value["total_pit"] >= 1):
            raise RuntimeError("score companion counts/PIT values are invalid")
        if not bool(value["forecast_persisted_before_label_read"].item()) \
                or bool(value["test_outcome_fields_referenced"].item()):
            raise RuntimeError("score companion violates the artifact firewall")
        # Resume is not allowed to trust a self-reported companion.  The
        # caller releases the current held-out label only after accepting the
        # persisted forecast, and every outcome, mask, tie-randomized PIT and
        # identity score is recomputed here from that forecast.
        if int(total_y) != int(expected_total_observed) \
                or not np.array_equal(polygon_y, expected_polygon_observed) \
                or not np.array_equal(polygon_keep, expected_polygon_keep):
            raise RuntimeError("resumed score companion does not match held-out label/design")
        generator = np.random.default_rng(int(pit_seed))
        expected_total_pit = randomized_pit(
            total_predictive, expected_total_observed, generator)
        expected_polygon_pit = randomized_pit(
            polygon_predictive, expected_polygon_observed, generator)
        if not np.array_equal(value["total_pit"], expected_total_pit) \
                or not np.array_equal(polygon_pit, expected_polygon_pit):
            raise RuntimeError("score companion PIT does not reproduce from forecast/seed")
        identity = event_equal_compound_score(
            total_predictive, polygon_predictive, expected_total_observed,
            expected_polygon_observed, total_mapping=IDENTITY_BETA_MAP,
            polygon_mapping=IDENTITY_BETA_MAP,
            polygon_keep=expected_polygon_keep)
        expected_scores = (
            identity["compound"],
            identity["total_component"]["compound"],
            identity["mean_polygon_component"]["compound"],
        )
        stored_scores = tuple(float(value[key]) for key in (
            "identity_compound_crps", "identity_total_block",
            "identity_polygon_block"))
        if not np.isfinite(stored_scores).all() \
                or not np.allclose(stored_scores, expected_scores,
                                   rtol=0.0, atol=1e-12):
            raise RuntimeError("score companion identity proper score mismatch")


def cpu_smoke() -> dict:
    class Event:
        def __init__(self, event_id, flag, total, polygon):
            self.event_id, self.flag = event_id, flag
            self.total_mort = total
            self.poly_obs = torch.tensor(polygon, dtype=torch.float32)
            self.poly_cell_idx = [torch.tensor([0])] * len(polygon)

    events = [Event(10, "Train", 3, [1, 2]),
              Event(11, "Train", 4, [0]),
              Event(12, "Test", 999_999, [999_999])]
    firewall = EventLOOFirewall(events)
    firewall.begin(0)
    polygon, total, mask = firewall.build_context()
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / "forecast.npz"
        denied = False
        try:
            firewall.release_heldout_label()
        except RuntimeError:
            denied = True
        atomic_npz(
            path, heldout_train_local=np.int64(0), event_id=np.int64(10),
            checkpoint_sha256=np.asarray("abc"), forecast_complete=np.bool_(True),
            total_predictive=np.array([1., 2., 3.]),
            polygon_predictive=np.ones((3, 2)))
        persisted = firewall.accept_persisted_forecast(
            path, expected_event_id=10, expected_checkpoint_sha256="abc")
        observed_total, observed_polygon, audit = firewall.release_heldout_label()
    if not denied or not audit[
            "forecast_persisted_before_heldout_numeric_field_reference"]:
        raise AssertionError("artifact firewall ordering failed")
    if events[-1].total_mort != 999_999:
        raise AssertionError("test fixture was unexpectedly mutated")
    return {
        "passed": True, "pre_persistence_label_access_denied": denied,
        "context_shape": [list(polygon.shape), list(total.shape)],
        "mask": mask.tolist(), "persisted_sha256": persisted["sha256"],
        "heldout_label": [observed_total, observed_polygon.tolist()],
        "test_outcome_fields_referenced": False,
    }


def production(args) -> dict:
    if int(args.seed) != FROZEN_FORECAST_SEED \
            or int(args.draws) != FROZEN_FORECAST_DRAWS:
        raise RuntimeError(
            "LOO forecast seed/draw count are frozen at preregistration: "
            f"{FROZEN_FORECAST_SEED}/{FROZEN_FORECAST_DRAWS}")
    if args.device != "cuda" or args.sim_device != "cuda" \
            or not torch.cuda.is_available():
        raise RuntimeError("Phase-16 production LOO forecasting is CUDA-only")
    torch.set_float32_matmul_precision("high")
    stage1, checkpoint, checkpoint_sha = _stage1(args.name)
    # Legacy outcome-bearing objects are deserialized.  The firewall controls
    # direct per-session field references; it does not claim the bytes were
    # never present in process memory.
    outcome_events = load_events_cached()
    design_events = _redact(outcome_events)
    if not all(math.isnan(event.total_mort)
               and bool(torch.isnan(event.poly_obs).all())
               for event in design_events):
        raise AssertionError("stage-2 design outcome redaction failed")
    design_path = CACHE_DIR / f"{args.name}_stage2_redacted_design.pt"
    design_tmp = design_path.with_suffix(design_path.suffix + ".tmp")
    torch.save({
        "kind": "phase16_stage2_redacted_design",
        "events": design_events,
        "layout_sha256": stage1["layout_sha256"],
        "outcome_sentinels": "all total_mort and poly_obs values are NaN",
    }, design_tmp)
    os.replace(design_tmp, design_path)
    redacted_design_artifact = {
        "path": str(design_path), "sha256": file_sha256(design_path),
        "layout_sha256": stage1["layout_sha256"],
        "contains_finite_numeric_outcomes": False,
    }
    train_design = [event for event in design_events if event.flag == "Train"]
    folds, fold_metadata = design_only_event_folds(design_events)
    if fold_metadata["fold_sha256"] != EXPECTED_FOLD_SHA256:
        raise RuntimeError("frozen design-only event fold hash mismatch")
    firewall = EventLOOFirewall(outcome_events)
    if firewall.n_train != 113:
        raise RuntimeError(f"expected 113 train events, found {firewall.n_train}")
    # The trusted, SHA-locked stage-1 checkpoint records ``torch.__version__``.
    # On Torch 2.6 this value is a ``TorchVersion`` string subclass, which the
    # default weights-only unpickler does not admit.  Allowlist only that
    # inert metadata class for this already verified checkpoint load; model
    # tensors and every other checkpoint object still use ``weights_only``.
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        model = load_eventmask_model(
            design_events, args.name).to(args.device).eval()
    stage1_sha = file_sha256(OUTPUT_DIR / f"{args.name}_stage1.json")
    source_hashes = _source_hashes()
    source_bundle_sha = _source_bundle_sha256(source_hashes)
    directory = OUTPUT_DIR / "phase16_loo" / (
        f"{args.name}_forecastseed{args.seed}_draws{args.draws}")
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for local, event in enumerate(train_design):
        forecast_path, score_path = _artifact_paths(directory, local, event.event_id)
        posterior_seed = int(args.seed) + 1_000_003 + 1009 * local
        simulator_seed = int(args.seed) + 2_000_033 + 1013 * local
        pit_seed = int(args.seed) + 3_000_077 + 1019 * local
        if len({posterior_seed, simulator_seed, pit_seed}) != 3:
            raise AssertionError("event forecast RNG streams collided")
        firewall.begin(local)
        # Rebuild the held-out-safe context on every invocation, including
        # resume, then bind the artifact to its exact values before any label
        # unlock.  A same-checkpoint but stale/wrong context cannot pass.
        polygon_context, total_context, observed_mask = firewall.build_context()
        if not forecast_path.is_file():
            generator = torch.Generator(device="cpu").manual_seed(posterior_seed)
            posterior = model.sample_with_generator(
                args.draws, polygon_context[None].to(args.device),
                total_context[None].to(args.device),
                observed_mask[None].to(args.device), generator)
            single = StudentTSimulator([event], device=args.sim_device)
            predictive = single.simulate(
                posterior, subset="Train", seed=simulator_seed,
                log_scale=False)
            total_predictive = _integer_counts(
                predictive["total"][:, 0].numpy())
            polygon_predictive = _integer_counts(predictive["poly"].numpy())
            atomic_npz(
                forecast_path,
                heldout_train_local=np.int64(local),
                event_id=np.int64(event.event_id), fold=np.int64(folds[local]),
                requested_draws=np.int64(args.draws),
                checkpoint_sha256=np.asarray(checkpoint_sha),
                stage1_report_sha256=np.asarray(stage1_sha),
                stage2_source_bundle_sha256=np.asarray(source_bundle_sha),
                forecast_complete=np.bool_(True),
                posterior_seed=np.int64(posterior_seed),
                simulator_seed=np.int64(simulator_seed),
                posterior=posterior.numpy(),
                total_predictive_count=total_predictive,
                polygon_predictive_count=polygon_predictive,
                observed_event_mask=observed_mask.numpy(),
                polygon_context_sha256=np.asarray(_array_hash(
                    polygon_context.numpy())),
                total_context_sha256=np.asarray(_array_hash(total_context.numpy())))
        _validate_forecast(
            forecast_path, local=local, event_id=int(event.event_id),
            fold=int(folds[local]), draws=args.draws,
            checkpoint_sha=checkpoint_sha, stage1_sha=stage1_sha,
            posterior_seed=posterior_seed, simulator_seed=simulator_seed,
            polygon_context=polygon_context, total_context=total_context,
            observed_mask=observed_mask,
            polygon_count=len(event.poly_cell_idx),
            source_bundle_sha=source_bundle_sha)
        persisted = firewall.accept_persisted_forecast(
            forecast_path, expected_event_id=event.event_id,
            expected_checkpoint_sha256=checkpoint_sha)
        # First run and resume use the same ordering: only a persisted,
        # context-validated forecast unlocks the current held-out label.
        # Existing score companions are recomputed/checked below rather than
        # trusted on the strength of their own provenance flags.
        total_observed, polygon_observed, ordering_audit = \
            firewall.release_heldout_label()
        total_observed_count = int(round(total_observed))
        polygon_observed_count = np.rint(polygon_observed).astype(np.int64)
        if total_observed_count < 0 or np.any(polygon_observed_count < 0) \
                or abs(total_observed - total_observed_count) > 1e-6 \
                or np.max(np.abs(
                    polygon_observed - polygon_observed_count), initial=0) > 1e-6:
            raise RuntimeError("observed death outcomes are not nonnegative integers")
        polygon_keep = (~event.poly_empty).numpy()
        with np.load(forecast_path, allow_pickle=False) as forecast:
            total_predictive = forecast["total_predictive_count"]
            polygon_predictive = forecast["polygon_predictive_count"]
        if not score_path.is_file():
            pit_generator = np.random.default_rng(pit_seed)
            total_pit = randomized_pit(
                total_predictive, total_observed_count, pit_generator)
            polygon_pit = randomized_pit(
                polygon_predictive, polygon_observed_count, pit_generator)
            identity_score = event_equal_compound_score(
                total_predictive, polygon_predictive, total_observed_count,
                polygon_observed_count, total_mapping=IDENTITY_BETA_MAP,
                polygon_mapping=IDENTITY_BETA_MAP, polygon_keep=polygon_keep)
            atomic_npz(
                score_path, heldout_train_local=np.int64(local),
                event_id=np.int64(event.event_id), fold=np.int64(folds[local]),
                checkpoint_sha256=np.asarray(checkpoint_sha),
                forecast_sha256=np.asarray(persisted["sha256"]),
                stage2_source_bundle_sha256=np.asarray(source_bundle_sha),
                pit_seed=np.int64(pit_seed),
                total_observed_count=np.asarray(total_observed_count),
                polygon_observed_count=polygon_observed_count,
                polygon_keep=polygon_keep, total_pit=total_pit,
                polygon_pit=polygon_pit,
                identity_compound_crps=np.asarray(identity_score["compound"]),
                identity_total_block=np.asarray(
                    identity_score["total_component"]["compound"]),
                identity_polygon_block=np.asarray(
                    identity_score["mean_polygon_component"]["compound"]),
                forecast_persisted_before_label_read=np.bool_(ordering_audit[
                    "forecast_persisted_before_heldout_numeric_field_reference"]),
                test_outcome_fields_referenced=np.bool_(False))
        _validate_score(
            score_path, local=local, event_id=int(event.event_id),
            fold=int(folds[local]), checkpoint_sha=checkpoint_sha,
            forecast_sha=persisted["sha256"], pit_seed=pit_seed,
            polygon_count=len(event.poly_cell_idx),
            source_bundle_sha=source_bundle_sha,
            expected_total_observed=total_observed_count,
            expected_polygon_observed=polygon_observed_count,
            expected_polygon_keep=polygon_keep,
            total_predictive=total_predictive,
            polygon_predictive=polygon_predictive)
        rows.append({
            "heldout_train_local": local, "event_id": int(event.event_id),
            "fold": int(folds[local]),
            "forecast_path": str(forecast_path),
            "forecast_sha256": persisted["sha256"],
            "score_path": str(score_path), "score_sha256": file_sha256(score_path),
            "posterior_seed": posterior_seed, "simulator_seed": simulator_seed,
            "pit_seed": pit_seed,
        })
        print(f"LOO {local + 1:3d}/113 event {event.event_id} persisted+scored", flush=True)
    manifest = {
        "phase": 16, "stage": "113 honest train-event LOO forecasts",
        "complete": len(rows) == 113, "n_events": len(rows),
        "checkpoint": {"path": str(checkpoint), "sha256": checkpoint_sha},
        "stage1_report": {
            "path": str(OUTPUT_DIR / f"{args.name}_stage1.json"),
            "sha256": stage1_sha},
        "configuration": {
            "name": args.name, "forecast_seed": int(args.seed),
            "draws": int(args.draws), "posterior_device": args.device,
            "simulator_device": args.sim_device,
            "simulator_outputs": "raw counts via log_scale=False"},
        "stage1_downstream_authorized": stage1["downstream_authorized"],
        "fold_sha256": sha256_array(folds), "rows": rows,
        "source_hashes": source_hashes,
        "source_bundle_sha256": source_bundle_sha,
        "redacted_design_artifact": redacted_design_artifact,
        "outcome_firewall": {
            "legacy_outcome_bearing_objects_deserialized": True,
            "heldout_numeric_field_reference_after_atomic_forecast_per_session": True,
            "other_112_train_labels_used_as_valid_context": True,
            "test_outcome_fields_referenced": False,
        },
        "calpit_gate_authorized": len(rows) == 113,
        "final_test_access_authorized": False,
    }
    manifest_path = directory / "manifest.json"
    atomic_json(manifest_path, manifest)
    return {**manifest, "manifest_sha256": file_sha256(manifest_path)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="phase16_eventmask_student_s0")
    parser.add_argument("--seed", type=int, default=FROZEN_FORECAST_SEED)
    parser.add_argument("--draws", type=int, default=FROZEN_FORECAST_DRAWS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--sim-device", default="cuda")
    parser.add_argument("--cpu-smoke", action="store_true")
    args = parser.parse_args()
    if args.cpu_smoke:
        print(json.dumps(cpu_smoke(), indent=2, sort_keys=True))
        return
    result = production(args)
    print(json.dumps({
        "complete": result["complete"], "n_events": result["n_events"],
        "manifest_sha256": result["manifest_sha256"],
        "calpit_gate_authorized": result["calpit_gate_authorized"],
        "final_test_access_authorized": result["final_test_access_authorized"],
    }, indent=2))


if __name__ == "__main__":
    main()
