"""Fail-closed proper-score evaluation helpers for Phase 17.

This module has no dataset loader.  Callers must first validate both saved
forecast artifacts, and only then provide held-out observations explicitly.
All prediction inputs are raw, non-negative integer counts with two fixed,
row-paired 2,048-draw replicates.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from scipy.special import ndtri


LOG_OFFSET = 10.0
N_DRAWS_PER_REPLICATE = 2_048
N_REPLICATES = 2
N_DRAWS = N_DRAWS_PER_REPLICATE * N_REPLICATES
N_BLOCKS = 8
BLOCK_DRAWS = N_DRAWS // N_BLOCKS
BOOTSTRAP_REPLICATES = 20_000
BOOTSTRAP_SEED = 26_174_001
PPC_SEED = 26_175_001
BANK_SPLIT_SEED = 26_170_101
BANK_ROWS = 61_440
BANK_TRAIN_ROWS = 49_152


def file_sha256(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def json_sha256(value) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(json.dumps(array.shape).encode("ascii"))
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _resolve_artifact(path: str, metadata_path: Path) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_file():
        return candidate.resolve()
    relative = (metadata_path.parent / candidate).resolve()
    if relative.is_file():
        return relative
    raise FileNotFoundError(f"forecast artifact does not exist: {path}")


def _integer_matrix(value, name: str) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    if array.ndim != 2 or not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{name} must be a two-dimensional integer array")
    if np.any(array < 0):
        raise ValueError(f"{name} contains negative counts")
    return array.astype(np.int64, copy=False)


def _validate_layout(layout: Mapping) -> dict:
    required = ("event_names", "event_ids", "event_flags", "polygons_per_event")
    if not all(key in layout for key in required):
        raise ValueError("layout lacks required event fields")
    value = {key: list(layout[key]) for key in required}
    n = len(value["event_ids"])
    if n != 170 or any(len(value[key]) != n for key in required):
        raise ValueError("Phase17 layout must contain exactly 170 events")
    value["event_ids"] = [int(x) for x in value["event_ids"]]
    value["polygons_per_event"] = [int(x) for x in value["polygons_per_event"]]
    if len(set(value["event_ids"])) != n or any(x < 1 for x in value[
            "polygons_per_event"]):
        raise ValueError("invalid event identities or polygon counts")
    if set(value["event_flags"]) != {"Train", "Test"} \
            or value["event_flags"].count("Train") != 113 \
            or value["event_flags"].count("Test") != 57:
        raise ValueError("layout is not the frozen 113/57 split")
    if sum(value["polygons_per_event"]) != 1_225:
        raise ValueError("layout does not contain exactly 1,225 polygons")
    return value


@dataclass(frozen=True)
class ForecastArtifact:
    role: str
    label: str
    metadata_path: Path
    metadata_sha256: str
    count_path: Path
    count_sha256: str
    total_count: np.ndarray
    polygon_count: np.ndarray
    replicate: np.ndarray
    layout: dict
    layout_sha256: str
    metadata: dict


def load_forecast_artifact(metadata_path: Path | str,
                           *, role: str) -> ForecastArtifact:
    """Load one Phase17 raw-count forecast after strict provenance checks."""

    path = Path(metadata_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    metadata = json.loads(path.read_text())
    if metadata.get("real_test_outcomes_accessed_or_scored") is not False:
        raise ValueError(f"{role} metadata do not prove test-outcome isolation")
    if metadata.get("joint_predictive_rows_paired") is not True:
        raise ValueError(f"{role} polygon/total rows are not proven joint")
    if metadata.get("forecast_persisted_before_ppc") is not True:
        raise ValueError(f"{role} forecast persistence ordering is absent")
    layout = _validate_layout(metadata.get("layout", {}))
    layout_hash = json_sha256(layout)
    if metadata.get("layout_sha256") != layout_hash:
        raise ValueError(f"{role} layout hash mismatch")

    record = metadata.get("artifacts", {}).get("predictive_counts")
    if not isinstance(record, dict) or not record.get("path") \
            or not record.get("sha256"):
        raise ValueError(f"{role} raw predictive-count record is absent")
    count_path = _resolve_artifact(str(record["path"]), path)
    count_hash = file_sha256(count_path)
    if count_hash != record["sha256"]:
        raise ValueError(f"{role} predictive-count hash mismatch")
    raw = torch.load(count_path, map_location="cpu", weights_only=True)
    if not isinstance(raw, dict) or not {"total_count", "poly_count", "replicate"} \
            <= set(raw):
        raise ValueError(f"{role} predictive-count schema mismatch")
    total = _integer_matrix(raw["total_count"], f"{role} total_count")
    polygon = _integer_matrix(raw["poly_count"], f"{role} poly_count")
    replicate = np.asarray(raw["replicate"], dtype=np.int64).reshape(-1)
    if total.shape != (N_DRAWS, 170) or polygon.shape != (N_DRAWS, 1_225):
        raise ValueError(f"{role} forecast is not an all-event 2x2048 ensemble")
    expected_replicate = np.repeat(np.arange(N_REPLICATES),
                                   N_DRAWS_PER_REPLICATE)
    if not np.array_equal(replicate, expected_replicate):
        raise ValueError(f"{role} replicate rows are not fixed contiguous blocks")
    if record.get("total_shape") != list(total.shape) \
            or record.get("poly_shape") != list(polygon.shape) \
            or record.get("dtype") not in ("torch.int64", "int64"):
        raise ValueError(f"{role} predictive-count metadata shape/dtype mismatch")

    repetitions = sorted(metadata.get("predictive_replicates", []),
                         key=lambda item: item.get("replicate", -1))
    if len(repetitions) != N_REPLICATES or [row.get("replicate") for row in
            repetitions] != [0, 1] or any(row.get("draws") !=
            N_DRAWS_PER_REPLICATE for row in repetitions):
        raise ValueError(f"{role} predictive replicate metadata mismatch")
    streams = [(row.get("posterior_seed"), row.get("predictive_seed"))
               for row in repetitions]
    flat_streams = [int(seed) for pair in streams for seed in pair
                    if isinstance(seed, (int, np.integer))]
    if len(flat_streams) != 4 or len(set(flat_streams)) != 4:
        raise ValueError(f"{role} posterior/predictive RNG streams are not distinct")

    label = str(metadata.get("candidate", metadata.get("model", role)))
    return ForecastArtifact(
        role=role, label=label, metadata_path=path,
        metadata_sha256=file_sha256(path), count_path=count_path,
        count_sha256=count_hash, total_count=total, polygon_count=polygon,
        replicate=replicate, layout=layout, layout_sha256=layout_hash,
        metadata=metadata)


def validate_forecast_pair(candidate: ForecastArtifact,
                           reference: ForecastArtifact) -> None:
    if candidate.layout != reference.layout \
            or candidate.layout_sha256 != reference.layout_sha256:
        raise ValueError("candidate/reference layouts differ")
    if candidate.total_count.shape != reference.total_count.shape \
            or candidate.polygon_count.shape != reference.polygon_count.shape:
        raise ValueError("candidate/reference draw counts differ")
    if not np.array_equal(candidate.replicate, reference.replicate):
        raise ValueError("candidate/reference replicate layouts differ")


@dataclass(frozen=True)
class ObservationLayout:
    total_count: np.ndarray
    polygon_count: np.ndarray
    empty_polygon: np.ndarray
    test_event_global: np.ndarray
    test_polygon_global: np.ndarray
    polygon_event_position: np.ndarray
    nonempty_count: np.ndarray


def observations_from_events(events: Sequence, layout: Mapping) -> ObservationLayout:
    """Extract the frozen test split only after forecasts have been validated."""

    current = {
        "event_names": [event.name for event in events],
        "event_ids": [int(event.event_id) for event in events],
        "event_flags": [event.flag for event in events],
        "polygons_per_event": [int(event.n_poly) for event in events],
    }
    if _validate_layout(current) != dict(layout):
        raise ValueError("current data layout differs from forecast layout")
    total_all, polygon_all, empty_all, polygon_event_all = [], [], [], []
    for event_index, event in enumerate(events):
        total_all.append(float(event.total_mort))
        polygon = torch.as_tensor(event.poly_obs).detach().cpu().numpy()
        empty = torch.as_tensor(event.poly_empty).detach().cpu().numpy().astype(bool)
        if len(polygon) != event.n_poly or len(empty) != event.n_poly:
            raise ValueError("event polygon outcome/design length mismatch")
        polygon_all.append(polygon)
        empty_all.append(empty)
        polygon_event_all.append(np.full(event.n_poly, event_index, dtype=np.int64))
    total_all = np.asarray(total_all)
    polygon_all = np.concatenate(polygon_all)
    rounded_total, rounded_polygon = np.rint(total_all), np.rint(polygon_all)
    if not np.isfinite(total_all).all() or not np.isfinite(polygon_all).all() \
            or np.any(rounded_total < 0) or np.any(rounded_polygon < 0) \
            or np.any(total_all != rounded_total) or np.any(polygon_all != rounded_polygon):
        raise ValueError("observations are not exact finite nonnegative counts")
    event_test = np.asarray([flag == "Test" for flag in layout["event_flags"]])
    event_global = np.flatnonzero(event_test)
    event_lookup = np.full(170, -1, dtype=np.int64)
    event_lookup[event_global] = np.arange(len(event_global))
    polygon_event_all = np.concatenate(polygon_event_all)
    polygon_test = event_test[polygon_event_all]
    polygon_position = event_lookup[polygon_event_all[polygon_test]]
    empty_test = np.concatenate(empty_all)[polygon_test]
    nonempty_count = np.bincount(
        polygon_position[~empty_test], minlength=len(event_global))
    if len(event_global) != 57 or polygon_test.sum() != 649 \
            or np.any(nonempty_count < 1):
        raise ValueError("unexpected frozen test axes")
    return ObservationLayout(
        total_count=rounded_total[event_test].astype(np.int64),
        polygon_count=rounded_polygon[polygon_test].astype(np.int64),
        empty_polygon=empty_test, test_event_global=event_global,
        test_polygon_global=np.flatnonzero(polygon_test),
        polygon_event_position=polygon_position,
        nonempty_count=nonempty_count)


def ensemble_crps(observed: np.ndarray, predictive: np.ndarray) -> np.ndarray:
    """Empirical-CDF CRPS, vectorized over columns."""

    value = np.asarray(observed, dtype=np.float64).reshape(-1)
    sample = np.asarray(predictive, dtype=np.float64)
    if sample.ndim == 1:
        sample = sample[:, None]
    if sample.ndim != 2 or sample.shape[1] != len(value) or len(sample) < 2 \
            or not np.isfinite(sample).all() or not np.isfinite(value).all():
        raise ValueError("invalid CRPS arrays")
    n = len(sample)
    first = np.abs(sample - value[None]).mean(axis=0)
    ordered = np.sort(sample, axis=0)
    weight = (2 * np.arange(1, n + 1) - n - 1)[:, None]
    pair = 2 * np.sum(weight * ordered, axis=0) / (n * n)
    return first - 0.5 * pair


def _event_mean(values: np.ndarray, position: np.ndarray, n_events: int) -> np.ndarray:
    sums = np.bincount(position, weights=np.asarray(values, dtype=np.float64),
                       minlength=n_events)
    counts = np.bincount(position, minlength=n_events)
    if np.any(counts == 0):
        raise ValueError("event mean received an empty event")
    return sums / counts


def _features(total: np.ndarray, polygon: np.ndarray,
              observations: ObservationLayout) -> np.ndarray:
    """Joint per-event total/sum/zero/low-count features."""

    total = np.asarray(total, dtype=np.int64)
    polygon = np.asarray(polygon, dtype=np.int64)
    if total.ndim == 1:
        total = total[None]
    if polygon.ndim == 1:
        polygon = polygon[None]
    keep = ~observations.empty_polygon
    poly = polygon[:, keep]
    position = observations.polygon_event_position[keep]
    m, e = total.shape
    sums = np.zeros((m, e), dtype=np.float64)
    zeros = np.zeros((m, e), dtype=np.float64)
    low = np.zeros((m, e), dtype=np.float64)
    for event in range(e):
        columns = position == event
        sums[:, event] = poly[:, columns].sum(axis=1)
        zeros[:, event] = (poly[:, columns] == 0).mean(axis=1)
        low[:, event] = (poly[:, columns] <= 5).mean(axis=1)
    return np.stack((np.log(total + LOG_OFFSET),
                     np.log(sums + LOG_OFFSET), zeros, low), axis=2)


@dataclass(frozen=True)
class Standardization:
    center: np.ndarray
    scale: np.ndarray
    provenance: dict


def bank_chunk_manifest(bank_dir: Path | str) -> dict:
    """Hash the complete frozen bank without deserializing any outcomes."""

    directory = Path(bank_dir).expanduser().resolve()
    files = sorted(directory.glob("chunk_*.pt"))
    if len(files) != 120 or [path.name for path in files] != [
            f"chunk_{index:04d}.pt" for index in range(120)]:
        raise ValueError("standardization bank must contain 120 contiguous chunks")
    records = [{"name": path.name, "bytes": path.stat().st_size,
                "sha256": file_sha256(path)} for path in files]
    return {"directory": str(directory), "files": files, "records": records,
            "manifest_sha256": json_sha256(records)}


def validate_forecast_bank_manifest(manifest: Mapping,
                                    forecasts: Sequence[ForecastArtifact]) -> None:
    actual = manifest.get("manifest_sha256")
    for forecast in forecasts:
        bank = forecast.metadata.get("bank")
        if not isinstance(bank, dict) or bank.get("n_rows") != BANK_ROWS \
                or bank.get("manifest_sha256") != actual:
            raise ValueError(f"{forecast.role} bank provenance mismatch")


def standardization_from_feature_draws(feature: np.ndarray,
                                       *, provenance: dict | None = None
                                       ) -> Standardization:
    value = np.asarray(feature, dtype=np.float64)
    if value.ndim != 3 or value.shape[2] != 4 or len(value) < 2:
        raise ValueError("standardization features must have shape (N,E,4)")
    center = value.mean(axis=0)
    scale = value.std(axis=0)
    floored = scale < 1e-6
    scale = np.maximum(scale, 1e-6)
    return Standardization(center=center, scale=scale, provenance={
        **(provenance or {}), "rows": int(len(value)),
        "center_sha256": array_sha256(center),
        "scale_sha256": array_sha256(scale),
        "scale_floor": 1e-6, "n_floored": int(floored.sum())})


def build_bank_standardization(bank_dir: Path | str, layout: Mapping,
                               observations: ObservationLayout,
                               *, manifest: Mapping | None = None
                               ) -> Standardization:
    """Stream the frozen Student bank and fit scales on 49,152 rows only."""

    directory = Path(bank_dir).expanduser().resolve()
    manifest = bank_chunk_manifest(directory) if manifest is None else manifest
    if manifest.get("directory") != str(directory):
        raise ValueError("prevalidated bank manifest refers to another directory")
    files = list(manifest["files"])
    record_by_name = {row["name"]: row for row in manifest["records"]}
    order = np.random.default_rng(BANK_SPLIT_SEED).permutation(BANK_ROWS)
    train_index = np.sort(order[BANK_ROWS - BANK_TRAIN_ROWS:])
    train_mask = np.zeros(BANK_ROWS, dtype=bool)
    train_mask[train_index] = True
    chunks, chunk_records = [], []
    global_first = 0
    polygon_test = observations.test_polygon_global
    event_test = observations.test_event_global
    for path in files:
        raw = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(raw, dict) or not {"theta", "total", "poly"} <= set(raw):
            raise ValueError(f"invalid bank chunk {path}")
        total_log = raw["total"].detach().cpu().numpy()
        polygon_log = raw["poly"].detach().cpu().numpy()
        rows = len(total_log)
        if total_log.shape != (512, 170) or polygon_log.shape != (512, 1_225):
            raise ValueError(f"wrong bank chunk shapes in {path}")
        chosen = train_mask[global_first:global_first + rows]
        if chosen.any():
            # Logs themselves remain exact for the total feature.  Count
            # recovery is used only to form outcome-blind scaling moments.
            total_count = np.rint(np.exp(total_log[chosen, :][:, event_test]
                                         .astype(np.float64)) - LOG_OFFSET)
            polygon_count = np.rint(np.exp(
                polygon_log[chosen, :][:, polygon_test].astype(np.float64))
                                      - LOG_OFFSET)
            total_count = np.maximum(total_count, 0).astype(np.int64)
            polygon_count = np.maximum(polygon_count, 0).astype(np.int64)
            chunks.append(_features(total_count, polygon_count, observations))
        record = record_by_name.get(path.name)
        if record is None or record["bytes"] != path.stat().st_size:
            raise ValueError(f"bank chunk changed after manifest: {path}")
        chunk_records.append(record)
        global_first += rows
    if global_first != BANK_ROWS:
        raise ValueError("standardization bank row count mismatch")
    feature = np.concatenate(chunks)
    if len(feature) != BANK_TRAIN_ROWS:
        raise AssertionError("bank training split was not consumed exactly")
    return standardization_from_feature_draws(feature, provenance={
        "method": "Student all-event bank, simulation-training rows only",
        "directory": str(directory), "bank_rows": BANK_ROWS,
        "training_rows": BANK_TRAIN_ROWS, "split_seed": BANK_SPLIT_SEED,
        "training_index_sha256": array_sha256(train_index),
        "chunk_manifest_sha256": json_sha256(chunk_records),
        "chunk_records": chunk_records})


def validate_standardization_bank(
        standardization: Standardization,
        forecasts: Sequence[ForecastArtifact],
) -> None:
    """Bind the bank-fitted scales to both forecast metadata records."""

    actual = standardization.provenance.get("chunk_manifest_sha256")
    if not isinstance(actual, str) or len(actual) != 64:
        raise ValueError("standardization bank manifest is absent")
    for forecast in forecasts:
        bank = forecast.metadata.get("bank")
        if not isinstance(bank, dict) or bank.get("n_rows") != BANK_ROWS \
                or bank.get("manifest_sha256") != actual:
            raise ValueError(
                f"{forecast.role} is not bound to the standardization bank")


def _variogram_score(observed: np.ndarray, predictive: np.ndarray) -> np.ndarray:
    if predictive.ndim != 3 or predictive.shape[2] != 4 \
            or observed.shape != predictive.shape[1:]:
        raise ValueError("variogram arrays have incompatible shapes")
    score = np.zeros(predictive.shape[1], dtype=np.float64)
    pairs = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    for first, second in pairs:
        target = np.abs(observed[:, first] - observed[:, second]) ** 0.5
        forecast = np.mean(np.abs(
            predictive[:, :, first] - predictive[:, :, second]) ** 0.5, axis=0)
        score += (target - forecast) ** 2 / len(pairs)
    return score


def score_forecast(forecast: ForecastArtifact, observations: ObservationLayout,
                   standardization: Standardization,
                   rows: np.ndarray | slice | None = None) -> dict[str, np.ndarray]:
    row = slice(None) if rows is None else rows
    total = forecast.total_count[row][:, observations.test_event_global]
    polygon = forecast.polygon_count[row][:, observations.test_polygon_global]
    total_log = np.log(total + LOG_OFFSET)
    observed_total_log = np.log(observations.total_count + LOG_OFFSET)
    threshold = math.log(100 + LOG_OFFSET)
    total_crps = ensemble_crps(observed_total_log, total_log)
    total_tw = ensemble_crps(np.maximum(observed_total_log, threshold),
                             np.maximum(total_log, threshold))
    total_zero = ((total == 0).mean(axis=0)
                  - (observations.total_count == 0)) ** 2

    nonempty = ~observations.empty_polygon
    poly_position = observations.polygon_event_position[nonempty]
    poly = polygon[:, nonempty]
    observed_poly = observations.polygon_count[nonempty]
    poly_log = np.log(poly + LOG_OFFSET)
    observed_poly_log = np.log(observed_poly + LOG_OFFSET)
    poly_crps = ensemble_crps(observed_poly_log, poly_log)
    poly_tw = ensemble_crps(np.maximum(observed_poly_log, threshold),
                            np.maximum(poly_log, threshold))
    poly_zero = ((poly == 0).mean(axis=0) - (observed_poly == 0)) ** 2
    n_events = len(observations.total_count)
    poly_crps_event = _event_mean(poly_crps, poly_position, n_events)
    poly_tw_event = _event_mean(poly_tw, poly_position, n_events)
    poly_zero_event = _event_mean(poly_zero, poly_position, n_events)
    c_score = 0.5 * (total_crps + poly_crps_event)
    t_score = 0.5 * (total_tw + poly_tw_event)
    z_score = 0.5 * (total_zero + poly_zero_event)

    feature = _features(total, polygon, observations)
    observed_feature = _features(
        observations.total_count, observations.polygon_count, observations)[0]
    zero_fraction_crps = ensemble_crps(
        observed_feature[:, 2], feature[:, :, 2])
    center = standardization.center
    scale = standardization.scale
    if center.shape != (n_events, 4) or scale.shape != (n_events, 4):
        raise ValueError("standardization does not match the 57 test events")
    standardized_predictive = (feature - center[None]) / scale[None]
    standardized_observed = (observed_feature - center) / scale
    variogram = _variogram_score(standardized_observed,
                                 standardized_predictive)
    variogram = variogram.astype(np.float64)
    variogram[observations.nonempty_count < 2] = np.nan
    return {
        "C": c_score, "T": t_score, "Z": z_score,
        "S": c_score + t_score + 0.25 * z_score,
        "zero_fraction_crps": zero_fraction_crps,
        "variogram": variogram,
    }


def compare_scores(candidate: ForecastArtifact, reference: ForecastArtifact,
                   observations: ObservationLayout,
                   standardization: Standardization,
                   rows: np.ndarray | slice | None = None) -> dict:
    first = score_forecast(candidate, observations, standardization, rows)
    second = score_forecast(reference, observations, standardization, rows)
    return {
        "candidate": first, "reference": second,
        "delta": {key: first[key] - second[key] for key in first},
    }


def paired_event_bootstrap(comparison: dict, *, seed: int = BOOTSTRAP_SEED,
                           replicates: int = BOOTSTRAP_REPLICATES) -> dict:
    if replicates != BOOTSTRAP_REPLICATES or seed != BOOTSTRAP_SEED:
        raise ValueError("Phase17 bootstrap seed/replicate count are frozen")
    delta = comparison["delta"]
    n_events = len(delta["C"])
    generator = np.random.default_rng(seed)
    index = generator.integers(0, n_events, size=(replicates, n_events))
    output = {}
    for key, value in delta.items():
        finite = np.isfinite(value)
        picked = value[index]
        chosen = finite[index]
        denominator = chosen.sum(axis=1)
        if np.any(denominator == 0):
            raise RuntimeError(f"bootstrap contains no eligible events for {key}")
        draw = np.where(chosen, picked, 0).sum(axis=1) / denominator
        output[key] = {
            "candidate_mean": float(np.nanmean(comparison["candidate"][key])),
            "reference_mean": float(np.nanmean(comparison["reference"][key])),
            "mean_difference": float(np.nanmean(value)),
            "upper_90": float(np.quantile(draw, 0.90)),
            "upper_95": float(np.quantile(draw, 0.95)),
            "percentile_95_interval": [float(x) for x in
                                       np.quantile(draw, (0.025, 0.975))],
            "n_events": int(finite.sum()),
        }
    return {
        "seed": seed, "replicates": replicates,
        "resampling_unit": "whole test event",
        "same_event_indices_for_all_metrics": True,
        "index_sha256": array_sha256(index.astype(np.int64)),
        "metrics": output,
    }


def monte_carlo_gate(candidate: ForecastArtifact, reference: ForecastArtifact,
                     observations: ObservationLayout,
                     standardization: Standardization,
                     full_comparison: dict) -> dict:
    block_values = {"C": [], "S": []}
    for block in range(N_BLOCKS):
        rows = slice(block * BLOCK_DRAWS, (block + 1) * BLOCK_DRAWS)
        result = compare_scores(candidate, reference, observations,
                                standardization, rows)
        for key in block_values:
            block_values[key].append(float(np.nanmean(result["delta"][key])))
    replicate_values = {"C": [], "S": []}
    for replicate in range(N_REPLICATES):
        rows = slice(replicate * N_DRAWS_PER_REPLICATE,
                     (replicate + 1) * N_DRAWS_PER_REPLICATE)
        result = compare_scores(candidate, reference, observations,
                                standardization, rows)
        for key in replicate_values:
            replicate_values[key].append(float(np.nanmean(result["delta"][key])))
    metrics, passed = {}, True
    for key in ("C", "S"):
        blocks = np.asarray(block_values[key])
        event_delta = full_comparison["delta"][key]
        mcse = float(blocks.std(ddof=1) / math.sqrt(N_BLOCKS))
        event_se = float(event_delta.std(ddof=1) / math.sqrt(len(event_delta)))
        limit = 0.10 * event_se
        replicate_negative = all(value < 0 for value in replicate_values[key])
        metric_pass = bool(mcse <= limit and replicate_negative)
        passed &= metric_pass
        metrics[key] = {
            "block_differences": blocks.tolist(), "mcse": mcse,
            "event_cluster_standard_error": event_se,
            "mcse_limit_fraction": 0.10, "mcse_limit": limit,
            "replicate_differences": replicate_values[key],
            "both_replicates_negative": replicate_negative,
            "passed": metric_pass,
        }
    return {"passed": passed, "n_blocks": N_BLOCKS,
            "draws_per_block": BLOCK_DRAWS,
            "two_independent_replicates": True, "metrics": metrics}


def _row_correlation(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    x = first - first.mean(axis=1, keepdims=True)
    y = second - second.mean(axis=1, keepdims=True)
    denominator = np.sqrt(np.sum(x * x, axis=1) * np.sum(y * y, axis=1))
    result = np.zeros(len(first), dtype=np.float64)
    np.divide(np.sum(x * y, axis=1), denominator, out=result,
              where=denominator > 0)
    return result


def joint_ppc_summaries(total: np.ndarray, polygon: np.ndarray,
                        observations: ObservationLayout,
                        standardization: Standardization) -> np.ndarray:
    if np.asarray(total).ndim == 1:
        total = np.asarray(total)[None]
        polygon = np.asarray(polygon)[None]
    feature = _features(total, polygon, observations)
    nonempty = observations.nonempty_count
    pair_event = nonempty >= 2
    zero_count = feature[:, :, 2] * nonempty[None]
    pair_zero = zero_count * (zero_count - 1) / np.maximum(
        nonempty[None] * (nonempty[None] - 1), 1)
    center = standardization.center
    scale = standardization.scale
    if center.shape != (total.shape[1], 4) or scale.shape != (total.shape[1], 4):
        raise ValueError("standardization does not match PPC event axes")
    standardized = (feature - center[None]) / scale[None]
    return np.column_stack((
        (total == 0).mean(axis=1),
        feature[:, :, 2].mean(axis=1),
        feature[:, :, 3].mean(axis=1),
        pair_zero[:, pair_event].mean(axis=1),
        _row_correlation(standardized[:, :, 0], standardized[:, :, 1]),
        (total >= 100).sum(axis=1),
    ))


def same_law_joint_ppc(forecast: ForecastArtifact,
                       observations: ObservationLayout,
                       standardization: Standardization,
                       *, seed: int) -> dict:
    total = forecast.total_count[:, observations.test_event_global]
    polygon = forecast.polygon_count[:, observations.test_polygon_global]
    predictive = joint_ppc_summaries(total, polygon, observations,
                                     standardization)
    observed = joint_ppc_summaries(observations.total_count,
                                   observations.polygon_count,
                                   observations, standardization)[0]
    generator = np.random.default_rng(seed)
    observed_rank, null_rank = [], np.empty_like(predictive)
    for column in range(predictive.shape[1]):
        value = predictive[:, column]
        ordered = np.sort(value)
        less = int(np.searchsorted(ordered, observed[column], side="left"))
        equal = int(np.searchsorted(ordered, observed[column], side="right")) - less
        observed_rank.append((less + generator.random() * (equal + 1))
                             / (len(value) + 1))
        left = np.searchsorted(ordered, value, side="left")
        right = np.searchsorted(ordered, value, side="right")
        # Each row is the pseudo-observation; the all-row tie block therefore
        # equals equal_other + the pseudo-observation itself.
        null_rank[:, column] = (left + generator.random(len(value))
                                * (right - left)) / len(value)
    observed_rank = np.clip(np.asarray(observed_rank), 1e-8, 1 - 1e-8)
    null_rank = np.clip(null_rank, 1e-8, 1 - 1e-8)
    observed_max = float(np.max(np.abs(ndtri(observed_rank))))
    null_max = np.max(np.abs(ndtri(null_rank)), axis=1)
    p_value = float((1 + np.count_nonzero(null_max >= observed_max))
                    / (len(null_max) + 1))
    return {
        "summary_names": ["total_zero_fraction", "event_equal_polygon_zero_fraction",
                          "event_equal_polygon_le5_fraction",
                          "within_event_pair_zero_cooccurrence",
                          "standardized_total_polygon_sum_residual_correlation",
                          "number_total_ge100"],
        "observed_summaries": observed.tolist(),
        "observed_randomized_ranks": observed_rank.tolist(),
        "max_abs_normal_rank": observed_max,
        "same_law_null_q99": float(np.quantile(null_max, 0.99)),
        "add_one_p_value": p_value, "threshold": 0.01,
        "passed": bool(p_value >= 0.01), "tie_seed": int(seed),
        "null_rows": int(len(null_max)),
        "predictive_summary_sha256": array_sha256(predictive),
    }


def shortlist_decision(bootstrap: dict, mc_gate: dict,
                       candidate_ppc: dict) -> dict:
    metric = bootstrap["metrics"]
    conditions = {
        "C_upper95_below_zero": metric["C"]["upper_95"] < 0,
        "S_upper95_below_zero": metric["S"]["upper_95"] < 0,
        "T_upper90_within_five_percent_reference": (
            metric["T"]["upper_90"] <= 0.05 * metric["T"]["reference_mean"]),
        "Z_upper90_below_zero": metric["Z"]["upper_90"] < 0,
        "zero_fraction_point_below_zero": (
            metric["zero_fraction_crps"]["mean_difference"] < 0),
        "zero_fraction_upper90_at_most_zero": (
            metric["zero_fraction_crps"]["upper_90"] <= 0),
        "variogram_point_below_zero": metric["variogram"]["mean_difference"] < 0,
        "variogram_upper90_at_most_zero": metric["variogram"]["upper_90"] <= 0,
        "monte_carlo_gate": bool(mc_gate["passed"]),
        "joint_ppc_gate": bool(candidate_ppc["passed"]),
    }
    return {"passed": all(conditions.values()), "conditions": conditions,
            "failure_is_final_for_this_frozen_shortlist_run": True}
