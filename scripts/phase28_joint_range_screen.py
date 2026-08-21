#!/usr/bin/env python3
"""Outcome-blind joint-impact identifiability screen for spatial range.

The established multivariate Student-t simulator fixes a one-degree GRF for
mortality, displacement, and building damage.  This isolated screen asks
whether all three simulated count channels jointly identify a shared mixture
with an independent 0.15-degree field.  It uses the reviewed Phase24 loader,
the frozen Phase21 redacted event design, and fresh simulated integer counts
only.  Numeric real outcomes are never deserialized.

Production is frozen at 2,048 recovery rows, 256 common-random-number rows per
ladder point, five recovery splits, and CUDA.  ``--smoke`` is deliberately
non-authorizing and can run on CPU.  A GO authorizes only a separately reviewed
bank/NPE; this script never trains one.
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
import sklearn
import torch
from sklearn.ensemble import ExtraTreesRegressor

from npe_oddrin.config import CELL_RES, OUTPUT_DIR, RHO_H
from npe_oddrin.data import IMPACT_TYPES
from npe_oddrin.jointrange28 import (
    W_INDEX, JointRangeMultiTPrior, JointRangeMultiTSimulator)
from npe_oddrin.multisim import MultiStudentTSimulator
from npe_oddrin.priors import MultiTPrior
from npe_oddrin.twoscale import RHO_SHORT
from scripts import phase24_joint_nugget_screen as reviewed_joint


SCHEMA = "phase28-joint-impact-range-identifiability-v1"
ROWS = 2_048
CONTROL_ROWS = 256
LADDER = (0.0, 0.10, 0.25, 0.50, 0.75)
THETA_SEED = 28_100_001
SIMULATION_SEED = 28_100_101
SPLIT_SEED = 28_100_201
FOREST_SEED = 28_100_301
CONTROL_THETA_SEED = 28_100_401
CONTROL_SIMULATION_SEED = 28_100_501
DISTANCE_BANDS = (("short", 0.0, 0.5),
                  ("mid", 0.5, 1.5),
                  ("long", 1.5, float("inf")))
MAX_PAIRS_PER_EVENT_BAND = 256
EXPECTED_TRAIN_EVENTS = 113
EXPECTED_REDACTED_SHA256 = (
    "6a4de0175055ecefb3def3876121f6dc655ae92fb61acdc156b62b5986b898a8")
EXPECTED_REDACTED_RECORDS_SHA256 = (
    "6eca04b991991724ad55c3d889949446e6f4c85a2f85d3a07b520c8a8d0fbaa9")
EXPECTED_IMPACTS_JSON_SHA256 = (
    "c7b2f3be0308465822027f1e02c89c93c1760dcaca29e11a0ee2fbec84ed042a")
EXPECTED_TOTALS_SHA256 = (
    "0d9f37809fa5be3ca7696ae6874dc71e758e5fcb4a7f06c369234b50a4bd3582")
EXPECTED_BUILDINGS_SHA256 = (
    "81e073376b6c4e33503351d73a371f5fbaea068f7a8269d4b4eb2948db17a345")

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REDACTED = ROOT / "outputs/phase21_crosssplit_redacted_design_v2.pt"


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_sha(value) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(json.dumps(array.shape).encode("ascii"))
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _thin_pairs(left: torch.Tensor, right: torch.Tensor,
                maximum: int = MAX_PAIRS_PER_EVENT_BAND,
                ) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministically retain evenly spaced design pairs."""

    if len(left) != len(right):
        raise ValueError("pair axes differ")
    if len(left) <= maximum:
        return left, right
    keep = torch.linspace(0, len(left) - 1, maximum).round().long()
    if len(torch.unique(keep)) != maximum:
        raise AssertionError("deterministic pair thinning duplicated an index")
    return left[keep], right[keep]


def make_spatial_design(events, multi, joint_design: dict) -> dict:
    """Freeze centroid-distance pairs without consulting any outcome."""

    centroids = []
    for global_index in joint_design["selected"]:
        event, record = events[global_index], multi[global_index]
        row = (event.exposed_idx // event.ncol).to(torch.float64)
        column = (event.exposed_idx % event.ncol).to(torch.float64)
        for impact in IMPACT_TYPES:
            for observation in record.of(impact):
                cells = observation.cell_idx
                if len(cells):
                    centroids.append((float(row[cells].mean()) * CELL_RES,
                                      float(column[cells].mean()) * CELL_RES))
                else:
                    centroids.append((float("nan"), float("nan")))
    centroid = torch.tensor(centroids, dtype=torch.float64)
    event_index = joint_design["event_index"]
    impact_index = joint_design["impact_index"]
    usable = joint_design["usable"]
    if len(centroid) != len(event_index):
        raise RuntimeError("Phase28 centroid/polygon axes differ")
    if not bool(torch.isfinite(centroid[usable]).all()):
        raise RuntimeError("usable polygon has no finite centroid")

    event_columns: dict[str, list[torch.Tensor]] = {
        impact: [] for impact in IMPACT_TYPES}
    within: dict[str, dict[str, list[dict]]] = {
        impact: {band[0]: [] for band in DISTANCE_BANDS}
        for impact in IMPACT_TYPES}
    pair_count_before = {
        impact: {band[0]: 0 for band in DISTANCE_BANDS}
        for impact in IMPACT_TYPES}

    n_events = len(joint_design["selected"])
    for impact_number, impact in enumerate(IMPACT_TYPES):
        for event in range(n_events):
            columns = torch.where(
                usable & (impact_index == impact_number)
                & (event_index == event))[0]
            event_columns[impact].append(columns)
            if len(columns) < 2:
                continue
            local_left, local_right = torch.triu_indices(
                len(columns), len(columns), offset=1)
            left, right = columns[local_left], columns[local_right]
            distance = torch.linalg.vector_norm(
                centroid[left] - centroid[right], dim=1)
            for name, lower, upper in DISTANCE_BANDS:
                # Include coincident polygon centroids in the shortest band.
                choose = ((distance >= lower) & (distance <= upper)
                          if lower == 0 else
                          (distance > lower) & (distance <= upper))
                band_left, band_right = left[choose], right[choose]
                pair_count_before[impact][name] += len(band_left)
                band_left, band_right = _thin_pairs(band_left, band_right)
                if len(band_left):
                    within[impact][name].append({
                        "event": event, "left": band_left,
                        "right": band_right, "columns": columns})

    # Cross-impact, cross-location covariance is the genuinely joint range
    # signature: at distance h it is proportional to rho_cross*Cov_w(h).
    cross = {}
    for left_impact in range(len(IMPACT_TYPES)):
        for right_impact in range(left_impact + 1, len(IMPACT_TYPES)):
            label = f"{IMPACT_TYPES[left_impact]}_{IMPACT_TYPES[right_impact]}"
            cross[label] = {band[0]: [] for band in DISTANCE_BANDS}
            for event in range(n_events):
                left_columns = event_columns[IMPACT_TYPES[left_impact]][event]
                right_columns = event_columns[IMPACT_TYPES[right_impact]][event]
                if not len(left_columns) or not len(right_columns):
                    continue
                grid_left = left_columns.repeat_interleave(len(right_columns))
                grid_right = right_columns.repeat(len(left_columns))
                distance = torch.linalg.vector_norm(
                    centroid[grid_left] - centroid[grid_right], dim=1)
                for name, lower, upper in DISTANCE_BANDS:
                    choose = ((distance >= lower) & (distance <= upper)
                              if lower == 0 else
                              (distance > lower) & (distance <= upper))
                    pair_left, pair_right = _thin_pairs(
                        grid_left[choose], grid_right[choose])
                    if len(pair_left):
                        cross[label][name].append({
                            "event": event, "left": pair_left,
                            "right": pair_right,
                            "left_columns": left_columns,
                            "right_columns": right_columns})

    for impact in IMPACT_TYPES:
        for name, _, _ in DISTANCE_BANDS:
            if len(within[impact][name]) < 3:
                raise RuntimeError(
                    f"too few {impact}/{name} spatial events")
    # Cross summaries with fewer than three events are omitted deterministically.
    cross = {label: {name: records for name, records in bands.items()
                     if len(records) >= 3}
             for label, bands in cross.items()}

    pair_arrays = []
    for impact in IMPACT_TYPES:
        for name, _, _ in DISTANCE_BANDS:
            for record in within[impact][name]:
                pair_arrays.extend((record["left"].numpy(),
                                    record["right"].numpy()))
    pair_axis = (np.concatenate(pair_arrays).astype(np.int64, copy=False)
                 if pair_arrays else np.empty(0, dtype=np.int64))
    return {
        "centroid": centroid, "event_columns": event_columns,
        "within": within, "cross": cross,
        "pair_count_before_thinning": pair_count_before,
        "pair_axis_sha256": _array_sha(pair_axis),
    }


def make_summaries(total: torch.Tensor, polygon: torch.Tensor,
                   joint_design: dict, spatial_design: dict,
                   ) -> tuple[np.ndarray, list[str]]:
    """Reviewed joint summaries plus equal-event spatial signatures."""

    base, base_names = reviewed_joint.make_summaries(
        total, polygon, joint_design)
    polygon = polygon.float()
    values = [torch.from_numpy(base[:, column]).float()
              for column in range(base.shape[1])]
    names = list(base_names)

    def add(name: str, value: torch.Tensor) -> None:
        if name in names or value.ndim != 1 or len(value) != len(polygon):
            raise ValueError(f"invalid or duplicate Phase28 summary: {name}")
        if not bool(torch.isfinite(value).all()):
            raise RuntimeError(f"non-finite Phase28 summary: {name}")
        names.append(name)
        values.append(value.float())

    log_polygon = torch.log(polygon + 10.0)
    impact_normalized = {}
    for impact in IMPACT_TYPES:
        impact_normalized[impact] = {}
        for band_name, _, _ in DISTANCE_BANDS:
            raw_events, normalized_events = [], []
            for record in spatial_design["within"][impact][band_name]:
                columns = record["columns"]
                centered = (log_polygon[:, columns]
                            - log_polygon[:, columns].mean(1, keepdim=True))
                denominator = centered.square().mean(1).clamp_min(1e-4)
                difference = (log_polygon[:, record["left"]]
                              - log_polygon[:, record["right"]])
                semivariance = 0.5 * difference.square().mean(1)
                raw_events.append(semivariance)
                normalized_events.append(semivariance / denominator)
            raw_matrix = torch.stack(raw_events, 1)
            normalized_matrix = torch.stack(normalized_events, 1)
            add(f"{impact}_vario_{band_name}_mean", raw_matrix.mean(1))
            add(f"{impact}_vario_{band_name}_sd",
                raw_matrix.std(1, unbiased=False))
            add(f"{impact}_normvario_{band_name}_mean",
                normalized_matrix.mean(1))
            add(f"{impact}_normvario_{band_name}_sd",
                normalized_matrix.std(1, unbiased=False))
            impact_normalized[impact][band_name] = normalized_matrix.mean(1)
        add(f"{impact}_normvario_short_minus_long",
            impact_normalized[impact]["short"]
            - impact_normalized[impact]["long"])
        add(f"{impact}_normvario_mid_minus_long",
            impact_normalized[impact]["mid"]
            - impact_normalized[impact]["long"])

    add("joint_equal_impact_normvario_short_minus_long", torch.stack([
        impact_normalized[impact]["short"]
        - impact_normalized[impact]["long"]
        for impact in IMPACT_TYPES], 1).mean(1))
    add("joint_equal_impact_normvario_mid_minus_long", torch.stack([
        impact_normalized[impact]["mid"]
        - impact_normalized[impact]["long"]
        for impact in IMPACT_TYPES], 1).mean(1))

    for label, bands in spatial_design["cross"].items():
        for band_name, records in bands.items():
            event_correlations = []
            for record in records:
                left_columns = record["left_columns"]
                right_columns = record["right_columns"]
                left_all = log_polygon[:, left_columns]
                right_all = log_polygon[:, right_columns]
                left_mean = left_all.mean(1, keepdim=True)
                right_mean = right_all.mean(1, keepdim=True)
                left_sd = left_all.std(1, unbiased=False).clamp_min(1e-2)
                right_sd = right_all.std(1, unbiased=False).clamp_min(1e-2)
                product = ((log_polygon[:, record["left"]] - left_mean)
                           * (log_polygon[:, record["right"]] - right_mean))
                event_correlations.append(
                    product.mean(1) / (left_sd * right_sd))
            matrix = torch.stack(event_correlations, 1)
            add(f"{label}_crosscorr_{band_name}_mean", matrix.mean(1))
            add(f"{label}_crosscorr_{band_name}_sd",
                matrix.std(1, unbiased=False))

    result = torch.stack(values, 1)
    if not bool(torch.isfinite(result).all()):
        raise RuntimeError("non-finite Phase28 summaries")
    return result.numpy(), names


PARAMETER_NAMES = ("w_short", "sigma_mortality", "tau",
                   "sigma_displacement", "sigma_building",
                   "rho_cross_impact", "nu")
PARAMETER_COLUMNS = (W_INDEX, 0, 1, 12, 13, 14, 19)


def fit_screen(target: np.ndarray, summary: np.ndarray, split_seed: int,
               trees: int = 384):
    rng = np.random.default_rng(split_seed)
    permutation = rng.permutation(len(target))
    split = int(.75 * len(target))
    fit, validation = permutation[:split], permutation[split:]
    if len(validation) < 8:
        raise ValueError("Phase28 screen needs at least 32 simulation rows")
    forest = ExtraTreesRegressor(
        n_estimators=trees, min_samples_leaf=max(2, min(8, len(fit) // 24)),
        max_features=.8, n_jobs=-1, random_state=FOREST_SEED)
    forest.fit(summary[fit], target[fit])
    prediction = forest.predict(summary[validation])
    metrics = {}
    for column, name in enumerate(PARAMETER_NAMES):
        truth, estimate = target[validation, column], prediction[:, column]
        metrics[name] = {
            "correlation": float(np.corrcoef(truth, estimate)[0, 1]),
            "slope": float(np.polyfit(truth, estimate, 1)[0]),
        }
    return forest, {
        "parameters": metrics, "fit_rows": int(len(fit)),
        "validation_rows": int(len(validation)),
        "fit_index_sha256": _array_sha(fit),
        "validation_index_sha256": _array_sha(validation),
    }


def _assert_frozen_provenance(redacted: dict, multi: dict) -> None:
    checks = {
        "redacted_design": (redacted["sha256"], EXPECTED_REDACTED_SHA256),
        "redacted_records": (redacted["records_sha256"],
                             EXPECTED_REDACTED_RECORDS_SHA256),
        "impacts_json": (multi["impacts_json"]["sha256"],
                         EXPECTED_IMPACTS_JSON_SHA256),
        "impact_totals": (multi["impact_totals_projection"]["sha256"],
                          EXPECTED_TOTALS_SHA256),
        "buildings": (multi["building_design"]["sha256"],
                      EXPECTED_BUILDINGS_SHA256),
    }
    changed = [name for name, (actual, expected) in checks.items()
               if actual != expected]
    if changed:
        raise RuntimeError("frozen Phase28 design changed: " + ", ".join(changed))


def run(args) -> dict:
    started = time.time()
    production = not args.smoke
    if production:
        if (args.rows, args.control_rows, args.device) != (
                ROWS, CONTROL_ROWS, "cuda"):
            raise ValueError("production is frozen at 2048/256 rows on CUDA")
        if not torch.cuda.is_available():
            raise RuntimeError("Phase28 production requires CUDA")
    elif args.rows < 32 or args.control_rows < 4:
        raise ValueError("smoke needs at least 32/4 rows")

    events, redacted_provenance = reviewed_joint.load_redacted_events(
        args.redacted_design)
    multi, availability, multi_provenance = reviewed_joint.load_redacted_multi(
        events)
    _assert_frozen_provenance(redacted_provenance, multi_provenance)
    simulator = JointRangeMultiTSimulator(events, multi, device=args.device)
    joint_design = reviewed_joint.make_design(
        events, multi, availability, simulator)
    if len(joint_design["selected"]) != EXPECTED_TRAIN_EVENTS:
        raise RuntimeError("Phase28 train design is not frozen at 113 events")
    spatial_design = make_spatial_design(events, multi, joint_design)

    torch.manual_seed(THETA_SEED)
    theta = JointRangeMultiTPrior().sample(args.rows)
    # Uniform coverage is for identification; Beta(1,4) remains the proposed
    # scientific shrinkage prior if and only if this screen authorizes a bank.
    generator = torch.Generator().manual_seed(THETA_SEED + 1)
    theta[:, W_INDEX] = torch.rand(args.rows, generator=generator)
    simulated = simulator.simulate(
        theta, subset="Train", seed=SIMULATION_SEED, log_scale=False)
    summary, names = make_summaries(
        simulated["total"], simulated["poly"], joint_design, spatial_design)
    target = theta[:, PARAMETER_COLUMNS].numpy()
    trees = 384 if production else 64
    forest, recovery = fit_screen(
        target, summary, SPLIT_SEED, trees=trees)
    repeated = [fit_screen(
        target, summary, SPLIT_SEED + 10_003 * repeat, trees=trees)[1][
            "parameters"]
        for repeat in range(5 if production else 2)]

    torch.manual_seed(CONTROL_THETA_SEED)
    base_theta = MultiTPrior().sample(args.control_rows)
    null_theta = torch.cat((base_theta, torch.zeros(args.control_rows, 1)), 1)
    base_simulator = MultiStudentTSimulator(
        events, multi, device=args.device)
    base_null = base_simulator.simulate(
        base_theta, subset="Train", seed=CONTROL_SIMULATION_SEED,
        log_scale=False)
    candidate_null = simulator.simulate(
        null_theta, subset="Train", seed=CONTROL_SIMULATION_SEED,
        log_scale=False)
    exact_null = (torch.equal(base_null["total"], candidate_null["total"])
                  and torch.equal(base_null["poly"], candidate_null["poly"]))
    if not exact_null:
        raise AssertionError("Phase28 w=0 is not bit exact to joint Student-t")

    predictions, ladder_summaries, ladder_artifacts = [], [], []
    for weight in LADDER:
        control = torch.cat((base_theta, torch.full(
            (args.control_rows, 1), weight)), 1)
        draw = simulator.simulate(
            control, subset="Train", seed=CONTROL_SIMULATION_SEED,
            log_scale=False)
        features, check_names = make_summaries(
            draw["total"], draw["poly"], joint_design, spatial_design)
        if check_names != names:
            raise AssertionError("Phase28 ladder summary schema changed")
        ladder_summaries.append(features)
        predictions.append(float(forest.predict(features)[:, 0].mean()))
        ladder_artifacts.append({
            "w_short": weight,
            "total_sha256": _array_sha(draw["total"].numpy()),
            "polygon_sha256": _array_sha(draw["poly"].numpy()),
            "summary_sha256": _array_sha(features),
        })

    direct_name = "joint_equal_impact_normvario_short_minus_long"
    direct_column = names.index(direct_name)
    null = ladder_summaries[0][:, direct_column]
    half = ladder_summaries[3][:, direct_column]
    direct_effect = float(
        (half.mean() - null.mean()) / max(float(null.std()), 1e-6))
    parameters = recovery["parameters"]
    weight_repeats = [row["w_short"] for row in repeated]
    scale_names = ("sigma_mortality", "sigma_displacement", "sigma_building")
    gates = {
        "exact_joint_student_t_null": exact_null,
        "w_correlation_at_least_0.60": (
            parameters["w_short"]["correlation"] >= .60),
        "w_slope_at_least_0.30": parameters["w_short"]["slope"] >= .30,
        "five_split_w_correlation_min_0.55": (
            len(weight_repeats) == 5 and min(
                row["correlation"] for row in weight_repeats) >= .55),
        "five_split_w_slope_min_0.25": (
            len(weight_repeats) == 5 and min(
                row["slope"] for row in weight_repeats) >= .25),
        "tau_correlation_at_least_0.40": (
            parameters["tau"]["correlation"] >= .40),
        "rho_cross_impact_correlation_at_least_0.40": (
            parameters["rho_cross_impact"]["correlation"] >= .40),
        "all_three_scale_correlations_at_least_0.35": all(
            parameters[name]["correlation"] >= .35 for name in scale_names),
        "null_mean_at_most_0.15": predictions[0] <= .15,
        "w_half_minus_null_at_least_0.20": (
            predictions[3] - predictions[0] >= .20),
        "w_075_minus_null_at_least_0.20": (
            predictions[-1] - predictions[0] >= .20),
        "fixed_ladder_monotone_tolerance_0.02": bool(
            np.all(np.diff(predictions) >= -.02)),
        "predeclared_spatial_shift_abs_at_least_0.50_sd": (
            abs(direct_effect) >= .50),
    }
    passed = bool(production and all(gates.values()))
    sources = {
        "npe_oddrin/jointrange28.py": ROOT / "npe_oddrin/jointrange28.py",
        "scripts/phase28_joint_range_screen.py": Path(__file__).resolve(),
        "scripts/phase24_joint_nugget_screen.py": (
            ROOT / "scripts/phase24_joint_nugget_screen.py"),
        "npe_oddrin/multisim.py": ROOT / "npe_oddrin/multisim.py",
        "npe_oddrin/grf.py": ROOT / "npe_oddrin/grf.py",
        "npe_oddrin/twoscale.py": ROOT / "npe_oddrin/twoscale.py",
        "npe_oddrin/data.py": ROOT / "npe_oddrin/data.py",
        "npe_oddrin/priors.py": ROOT / "npe_oddrin/priors.py",
        "npe_oddrin/config.py": ROOT / "npe_oddrin/config.py",
    }
    report = {
        "schema": SCHEMA,
        "mode": "production" if production else "smoke",
        "decision": "GO" if passed else (
            "NO_GO" if production else "SMOKE_ONLY"),
        "production_bank_authorized": passed,
        "rows": args.rows,
        "control_rows_per_level": args.control_rows,
        "mechanism": (
            "one variance-preserving 0.15-versus-1-degree GRF mixture weight "
            "shared by mortality, displacement, and building damage"),
        "parameter": {
            "name": "w_short", "support": [0, 1],
            "prior_if_authorized": "Beta(1,4); sensitivity Beta(1,9)",
            "rho_short_degrees": RHO_SHORT,
            "rho_long_degrees": RHO_H,
            "exact_joint_student_t_null": 0.0,
        },
        "recovery": recovery,
        "repeated_split_recovery": repeated,
        "fixed_ladder_w_short": list(LADDER),
        "fixed_ladder_prediction_mean": predictions,
        "fixed_ladder_artifacts": ladder_artifacts,
        "predeclared_spatial_summary": direct_name,
        "w_half_minus_null_spatial_shift_in_null_sd": direct_effect,
        "summary_names": names,
        "gates": gates,
        "design": {
            "train_events": len(joint_design["selected"]),
            "distance_bands_degrees": [
                {"name": name, "lower": lower,
                 "upper": None if not np.isfinite(upper) else upper}
                for name, lower, upper in DISTANCE_BANDS],
            "pair_cap_per_event_band": MAX_PAIRS_PER_EVENT_BAND,
            "within_event_counts": {
                impact: {name: len(spatial_design["within"][impact][name])
                         for name, _, _ in DISTANCE_BANDS}
                for impact in IMPACT_TYPES},
            "within_pair_counts_before_thinning": spatial_design[
                "pair_count_before_thinning"],
            "cross_event_counts": {
                label: {name: len(records)
                        for name, records in bands.items()}
                for label, bands in spatial_design["cross"].items()},
            "pair_axis_sha256": spatial_design["pair_axis_sha256"],
            "train_total_availability": {
                impact: int(joint_design["total_available"][:, k].sum())
                for k, impact in enumerate(IMPACT_TYPES)},
            "train_usable_polygons": {
                impact: int((joint_design["usable"]
                             & (joint_design["impact_index"] == k)).sum())
                for k, impact in enumerate(IMPACT_TYPES)},
            "unaligned_event_polygons_excluded": True,
        },
        "exact_null_audit": {
            "bit_exact": exact_null,
            "base_total_sha256": _array_sha(base_null["total"].numpy()),
            "candidate_total_sha256": _array_sha(
                candidate_null["total"].numpy()),
            "base_polygon_sha256": _array_sha(base_null["poly"].numpy()),
            "candidate_polygon_sha256": _array_sha(
                candidate_null["poly"].numpy()),
        },
        "outcome_firewall": {
            "outcome_bearing_event_cache_deserialized": False,
            "redacted_event_design_only": redacted_provenance,
            "multivariate_design": multi_provenance,
            "numeric_train_outcomes_referenced": False,
            "numeric_test_outcomes_referenced": False,
            "simulation_summaries_use_only_fresh_counts": True,
        },
        "seeds": {
            "theta": THETA_SEED, "simulation": SIMULATION_SEED,
            "split": SPLIT_SEED, "forest": FOREST_SEED,
            "control_theta": CONTROL_THETA_SEED,
            "control_simulation": CONTROL_SIMULATION_SEED,
        },
        "environment": {
            "python": sys.version, "platform": platform.platform(),
            "torch": torch.__version__, "numpy": np.__version__,
            "sklearn": sklearn.__version__, "device": str(simulator.device),
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(simulator.device)
            if simulator.device.type == "cuda" else None,
        },
        "source_sha256": {name: _sha(path) for name, path in sources.items()},
        "elapsed_seconds": time.time() - started,
        "interpretation": (
            "Simulation-only identifiability screen. GO would authorize only "
            "a separately reviewed joint-impact bank/NPE. NO_GO means these "
            "aggregate/polygon count channels cannot support inference of the "
            "shared range extension; it does not prove the physical field has "
            "one-degree range. SMOKE_ONLY can never authorize production."),
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=ROWS)
    parser.add_argument("--control-rows", type=int, default=CONTROL_ROWS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--redacted-design", type=Path,
                        default=DEFAULT_REDACTED)
    parser.add_argument("--output", type=Path, default=(
        OUTPUT_DIR / "phase28_joint_range_identifiability.json"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    report = run(args)
    _atomic_json(args.output, report)
    print(json.dumps({
        "decision": report["decision"],
        "w_recovery": report["recovery"]["parameters"]["w_short"],
        "ladder": report["fixed_ladder_prediction_mean"],
        "direct_effect_sd": report[
            "w_half_minus_null_spatial_shift_in_null_sd"],
        "output": str(args.output.resolve()),
    }, indent=2))
    if not args.smoke and report["decision"] != "GO":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
