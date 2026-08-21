#!/usr/bin/env python3
"""Outcome-blind joint-impact screen for partial cross-hazard field sharing.

The screen uses only the frozen redacted Phase21 design and freshly simulated
mortality, displacement, and building-damage counts.  It never imports the
outcome-bearing event cache.  A fixed delta=1-phi ladder contains the exact
joint Student-t null at delta=0.  Production is fail-closed and CUDA-only;
``--smoke`` is non-authorizing and may run on CPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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

from npe_oddrin.config import MMI_THRESHOLD, OUTPUT_DIR
from npe_oddrin.data import IMPACT_TYPES
from npe_oddrin.jointhazardshare26 import (
    PHI_INDEX, JointHazardShareMultiTPrior,
    JointHazardShareMultiTSimulator,
)
from npe_oddrin.multisim import MultiStudentTSimulator
from npe_oddrin.priors import MultiTPrior
from scripts import phase24_joint_nugget_screen as reviewed_joint


SCHEMA = "phase26-joint-hazard-share-identifiability-v1"
ROWS = 2_048
CONTROL_ROWS = 256
LADDER_DELTA = (0.0, 0.10, 0.25, 0.50, 0.75)
THETA_SEED = 26_100_001
SIMULATION_SEED = 26_100_101
SPLIT_SEED = 26_100_201
FOREST_SEED = 26_100_301
CONTROL_THETA_SEED = 26_100_401
CONTROL_SIMULATION_SEED = 26_100_501
EXPECTED_TRAIN_EVENTS = 113
EXPECTED_MULTI_HAZARD_TRAIN_EVENTS = 36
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


def _overlap_score(event, cells: torch.Tensor | None = None) -> float:
    """Population-weighted fraction of hazard pairs co-exposing each cell."""

    if int(event.n_haz) < 2:
        return 0.0
    if cells is None:
        cells = torch.arange(event.n_cells, dtype=torch.long)
    else:
        cells = torch.as_tensor(cells, dtype=torch.long).reshape(-1)
    if len(cells) == 0:
        return 0.0
    hazard = event.haz_mmi[cells]
    above = torch.isfinite(hazard) & (hazard >= MMI_THRESHOLD)
    count = above.sum(1).to(torch.float64)
    pairs = count * (count - 1) / 2
    denominator = event.n_haz * (event.n_haz - 1) / 2
    fraction = pairs / denominator
    weight = event.pop[cells].round().clamp_min(0).to(torch.float64)
    if float(weight.sum()) <= 0:
        return float(fraction.mean())
    return float((fraction * weight).sum() / weight.sum())


def make_hazard_design(events, multi, joint_design: dict) -> dict:
    selected = joint_design["selected"]
    train_events = [events[index] for index in selected]
    event_hazards = torch.tensor(
        [event.n_haz for event in train_events], dtype=torch.long)
    event_overlap = torch.tensor(
        [_overlap_score(event) for event in train_events], dtype=torch.float64)
    multi_event = event_hazards >= 2
    if int(multi_event.sum()) < 6:
        raise RuntimeError("too few multi-hazard events for Phase26")
    cuts = torch.quantile(
        event_overlap[multi_event], torch.tensor([1 / 3, 2 / 3],
                                                  dtype=torch.float64))
    overlap_bin = torch.bucketize(event_overlap, cuts)

    # Building exposure is available for only a subset of events and is
    # strongly associated with geography.  A global overlap partition would
    # leave its low-overlap bin structurally empty.  Freeze quantile bins
    # separately inside each impact's available, polygon-usable design; this
    # is still entirely outcome blind and gives every channel support.
    impact_overlap_bin, impact_overlap_cuts = {}, {}
    for impact_number, impact in enumerate(IMPACT_TYPES):
        polygon_event_available = torch.zeros(
            len(train_events), dtype=torch.bool)
        use = (joint_design["usable"]
               & (joint_design["impact_index"] == impact_number))
        polygon_event_available[joint_design["event_index"][use]] = True
        eligible_event = (multi_event
                          & joint_design["total_available"][:, impact_number]
                          & polygon_event_available)
        if int(eligible_event.sum()) < 6:
            raise RuntimeError(
                f"too few available multi-hazard {impact} events")
        impact_cuts = torch.quantile(
            event_overlap[eligible_event], torch.tensor(
                [1 / 3, 2 / 3], dtype=torch.float64))
        impact_overlap_cuts[impact] = impact_cuts
        impact_overlap_bin[impact] = torch.bucketize(
            event_overlap, impact_cuts)

    polygon_overlap = []
    for global_index in selected:
        event, record = events[global_index], multi[global_index]
        for impact in IMPACT_TYPES:
            polygon_overlap.extend(
                _overlap_score(event, observation.cell_idx)
                for observation in record.of(impact))
    polygon_overlap = torch.tensor(polygon_overlap, dtype=torch.float64)
    if len(polygon_overlap) != len(joint_design["event_index"]):
        raise RuntimeError("Phase26 polygon overlap axis is misaligned")

    eligible = {impact: [] for impact in IMPACT_TYPES}
    for impact in IMPACT_TYPES:
        for columns in joint_design["eligible"][impact]:
            event_index = int(joint_design["event_index"][columns[0]])
            if bool(multi_event[event_index]):
                eligible[impact].append(columns)
    return {
        "event_hazards": event_hazards,
        "multi_event": multi_event,
        "event_overlap": event_overlap,
        "overlap_cuts": cuts,
        "overlap_bin": overlap_bin,
        "impact_overlap_cuts": impact_overlap_cuts,
        "impact_overlap_bin": impact_overlap_bin,
        "polygon_overlap": polygon_overlap,
        "eligible": eligible,
    }


def _row_correlation(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    left = left - left.mean(1, keepdim=True)
    right = right - right.mean(1, keepdim=True)
    numerator = (left * right).mean(1)
    denominator = torch.sqrt(
        left.square().mean(1) * right.square().mean(1)).clamp_min(1e-8)
    return numerator / denominator


def make_summaries(
        total: torch.Tensor, polygon: torch.Tensor,
        joint_design: dict, hazard_design: dict,
) -> tuple[np.ndarray, list[str], dict[str, list[int]]]:
    """General joint summaries plus predeclared hazard-stratified summaries."""

    base, base_names = reviewed_joint.make_summaries(
        total, polygon, joint_design)
    total, polygon = total.float(), polygon.float()
    values = [torch.from_numpy(base[:, column]).float()
              for column in range(base.shape[1])]
    names = list(base_names)

    def add(name: str, value: torch.Tensor) -> None:
        if name in names or value.ndim != 1 or len(value) != len(total):
            raise ValueError(f"invalid or duplicate Phase26 summary: {name}")
        if not bool(torch.isfinite(value).all()):
            raise RuntimeError(f"non-finite Phase26 summary: {name}")
        names.append(name)
        values.append(value.float())

    event_hazards = hazard_design["event_hazards"]
    event_index = joint_design["event_index"]
    impact_index = joint_design["impact_index"]
    usable = joint_design["usable"]
    channel_event_logvar = []
    hazard_groups = (
        ("h1", event_hazards == 1),
        ("h2", event_hazards == 2),
        ("h3plus", event_hazards >= 3),
    )

    for impact_number, impact in enumerate(IMPACT_TYPES):
        available = joint_design["total_available"][:, impact_number]
        impact_polygon = usable & (impact_index == impact_number)
        for group_name, event_group in hazard_groups:
            total_use = available & event_group
            polygon_use = impact_polygon & event_group[event_index]
            if int(total_use.sum()) < 2 or int(polygon_use.sum()) < 2:
                raise RuntimeError(
                    f"insufficient {impact}/{group_name} Phase26 design")
            for domain, data in (
                    ("total", total[:, total_use, impact_number]),
                    ("poly", polygon[:, polygon_use])):
                log_value = torch.log(data + 10)
                add(f"{impact}_{group_name}_{domain}_zero",
                    (data == 0).float().mean(1))
                add(f"{impact}_{group_name}_{domain}_le5",
                    (data <= 5).float().mean(1))
                add(f"{impact}_{group_name}_{domain}_logmean",
                    log_value.mean(1))
                add(f"{impact}_{group_name}_{domain}_logvar",
                    log_value.var(1, unbiased=False))

        event_zero, event_low, event_logvar, event_discord = [], [], [], []
        for columns in hazard_design["eligible"][impact]:
            data = polygon[:, columns]
            zero = data == 0
            event_zero.append(zero.float().mean(1))
            event_low.append((data <= 5).float().mean(1))
            event_logvar.append(
                torch.log(data + 10).var(1, unbiased=False))
            left, right = torch.triu_indices(
                len(columns), len(columns), offset=1)
            event_discord.append(
                (zero[:, left] ^ zero[:, right]).float().mean(1))
        if len(event_logvar) < 3:
            raise RuntimeError(f"too few multi-hazard {impact} polygon events")
        for label, rows in (
                ("zero", event_zero), ("le5", event_low),
                ("logvar", event_logvar),
                ("zero_discord", event_discord)):
            matrix = torch.stack(rows, 1)
            add(f"{impact}_multi_event_{label}_mean", matrix.mean(1))
            add(f"{impact}_multi_event_{label}_sd",
                matrix.std(1, unbiased=False))
        channel_event_logvar.append(torch.stack(event_logvar, 1).mean(1))

        for overlap_bin in range(3):
            event_group = (hazard_design["multi_event"]
                           & (hazard_design["impact_overlap_bin"][impact]
                              == overlap_bin))
            total_use = available & event_group
            polygon_use = impact_polygon & event_group[event_index]
            if int(total_use.sum()) < 2 or int(polygon_use.sum()) < 2:
                raise RuntimeError(
                    f"insufficient {impact}/overlap{overlap_bin} design")
            total_value = total[:, total_use, impact_number]
            polygon_value = polygon[:, polygon_use]
            add(f"{impact}_overlap{overlap_bin}_total_zero",
                (total_value == 0).float().mean(1))
            add(f"{impact}_overlap{overlap_bin}_total_logvar",
                torch.log(total_value + 10).var(1, unbiased=False))
            add(f"{impact}_overlap{overlap_bin}_poly_zero",
                (polygon_value == 0).float().mean(1))
            add(f"{impact}_overlap{overlap_bin}_poly_logvar",
                torch.log(polygon_value + 10).var(1, unbiased=False))

    add("impact_equal_multi_event_logvar_mean",
        torch.stack(channel_event_logvar, 1).mean(1))

    for left in range(len(IMPACT_TYPES)):
        for right in range(left + 1, len(IMPACT_TYPES)):
            for group_name, event_group in (
                    ("h1", event_hazards == 1),
                    ("multi", event_hazards >= 2)):
                available = (joint_design["total_available"][:, left]
                             & joint_design["total_available"][:, right]
                             & event_group)
                if int(available.sum()) < 3:
                    raise RuntimeError("too few paired Phase26 impact totals")
                first = total[:, available, left]
                second = total[:, available, right]
                log_first = torch.log(first + 10)
                log_second = torch.log(second + 10)
                label = (f"{IMPACT_TYPES[left]}_{IMPACT_TYPES[right]}_"
                         f"{group_name}")
                add(label + "_total_logcorr",
                    _row_correlation(log_first, log_second))
                add(label + "_total_bothzero",
                    ((first == 0) & (second == 0)).float().mean(1))
                add(label + "_total_zero_discord",
                    ((first == 0) ^ (second == 0)).float().mean(1))
                add(label + "_total_logdiff_sd",
                    (log_first - log_second).std(1, unbiased=False))

    result = torch.stack(values, 1).numpy()
    channel_columns = {}
    for impact in IMPACT_TYPES:
        other = [name for name in IMPACT_TYPES if name != impact]
        channel_columns[impact] = [
            index for index, name in enumerate(names)
            if name.startswith(impact + "_")
            and not any(value in name for value in other)]
        if len(channel_columns[impact]) < 12:
            raise RuntimeError(f"too few Phase26 {impact} channel summaries")
    if not np.isfinite(result).all():
        raise RuntimeError("non-finite Phase26 joint summaries")
    return result, names, channel_columns


def _split(n_rows: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    permutation = np.random.default_rng(int(seed)).permutation(int(n_rows))
    split = int(.75 * len(permutation))
    fit, validation = permutation[:split], permutation[split:]
    if len(validation) < 8:
        raise ValueError("Phase26 recovery needs at least 32 simulations")
    return fit, validation


def fit_screen(
        target: np.ndarray, summary: np.ndarray, split_seed: int, *,
        trees: int, feature_columns: list[int] | None = None,
        forest_seed: int = FOREST_SEED,
) -> tuple[ExtraTreesRegressor, dict]:
    fit, validation = _split(len(target), split_seed)
    feature = summary if feature_columns is None else summary[:, feature_columns]
    forest = ExtraTreesRegressor(
        n_estimators=int(trees),
        min_samples_leaf=max(2, min(8, len(fit) // 24)),
        max_features=.8, n_jobs=-1, random_state=int(forest_seed))
    fit_target = target[fit]
    if fit_target.ndim == 2 and fit_target.shape[1] == 1:
        fit_target = fit_target[:, 0]
    forest.fit(feature[fit], fit_target)
    prediction = forest.predict(feature[validation])
    if prediction.ndim == 1:
        prediction = prediction[:, None]
    if target.ndim == 1:
        target = target[:, None]
    parameter_names = (
        "delta", "sigma_mortality", "tau", "sigma_displacement",
        "sigma_building", "rho_cross_impact")[:target.shape[1]]
    metrics = {}
    for column, name in enumerate(parameter_names):
        truth, estimate = target[validation, column], prediction[:, column]
        correlation = float(np.corrcoef(truth, estimate)[0, 1])
        slope = float(np.polyfit(truth, estimate, 1)[0])
        if not math.isfinite(correlation) or not math.isfinite(slope):
            raise RuntimeError(f"non-finite Phase26 recovery for {name}")
        metrics[name] = {"correlation": correlation, "slope": slope}
    return forest, {
        "parameters": metrics, "fit_rows": int(len(fit)),
        "validation_rows": int(len(validation)),
        "fit_index_sha256": _array_sha(fit),
        "validation_index_sha256": _array_sha(validation),
        "feature_columns": int(feature.shape[1]),
    }


def _validate_raw_counts(result: dict) -> None:
    for name in ("total", "poly"):
        value = result[name]
        if not bool(torch.isfinite(value).all()) or bool((value < 0).any()) \
                or not torch.equal(value, value.round()):
            raise RuntimeError(f"Phase26 simulator returned invalid {name} counts")


def run(args) -> dict:
    started = time.time()
    production = not args.smoke
    if production:
        if (args.rows, args.control_rows, args.device) != (
                ROWS, CONTROL_ROWS, "cuda"):
            raise ValueError("production is frozen at 2048/256 rows on CUDA")
        if not torch.cuda.is_available():
            raise RuntimeError("Phase26 production requires CUDA")
    elif args.rows < 32 or args.control_rows < 4:
        raise ValueError("Phase26 smoke requires at least 32/4 rows")
    seeds = (
        THETA_SEED, SIMULATION_SEED, SPLIT_SEED, FOREST_SEED,
        CONTROL_THETA_SEED, CONTROL_SIMULATION_SEED)
    if len(set(seeds)) != len(seeds):
        raise AssertionError("Phase26 frozen RNG streams collide")

    events, event_provenance = reviewed_joint.load_redacted_events(
        args.redacted_design)
    multi, availability, impact_provenance = reviewed_joint.load_redacted_multi(
        events)
    input_locks = {
        "redacted_design_sha256": event_provenance["sha256"],
        "redacted_records_sha256": event_provenance["records_sha256"],
        "impacts_json_sha256": impact_provenance[
            "impacts_json"]["sha256"],
        "impact_totals_sha256": impact_provenance[
            "impact_totals_projection"]["sha256"],
        "building_design_sha256": impact_provenance[
            "building_design"]["sha256"],
    }
    expected_input_locks = {
        "redacted_design_sha256": EXPECTED_REDACTED_SHA256,
        "redacted_records_sha256": EXPECTED_REDACTED_RECORDS_SHA256,
        "impacts_json_sha256": EXPECTED_IMPACTS_JSON_SHA256,
        "impact_totals_sha256": EXPECTED_TOTALS_SHA256,
        "building_design_sha256": EXPECTED_BUILDINGS_SHA256,
    }
    if input_locks != expected_input_locks:
        raise RuntimeError("Phase26 frozen redacted/design input lock changed")
    simulator = JointHazardShareMultiTSimulator(
        events, multi, device=args.device)
    joint_design = reviewed_joint.make_design(
        events, multi, availability, simulator)
    hazard_design = make_hazard_design(events, multi, joint_design)
    if production and (len(joint_design["selected"]),
                       int(hazard_design["multi_event"].sum())) != (
            EXPECTED_TRAIN_EVENTS, EXPECTED_MULTI_HAZARD_TRAIN_EVENTS):
        raise RuntimeError("Phase26 frozen train/multi-hazard design changed")

    torch.manual_seed(THETA_SEED)
    theta = JointHazardShareMultiTPrior().sample(args.rows)
    delta_generator = torch.Generator().manual_seed(THETA_SEED + 1)
    delta = torch.rand(args.rows, generator=delta_generator)
    theta[:, PHI_INDEX] = 1.0 - delta
    simulated = simulator.simulate(
        theta, subset="Train", seed=SIMULATION_SEED, log_scale=False)
    _validate_raw_counts(simulated)
    summary, names, channel_columns = make_summaries(
        simulated["total"], simulated["poly"], joint_design, hazard_design)
    target = theta[:, [PHI_INDEX, 0, 1, 12, 13, 14]].numpy()
    target[:, 0] = delta.numpy()
    trees = 384 if production else 64
    forest, recovery = fit_screen(
        target, summary, SPLIT_SEED, trees=trees)
    repeats = [fit_screen(
        target, summary, SPLIT_SEED + 10_003 * repeat, trees=trees)[1]
        for repeat in range(5 if production else 2)]

    channel_forests, channel_recovery = {}, {}
    for number, impact in enumerate(IMPACT_TYPES):
        fitted, audit = fit_screen(
            target[:, :1], summary, SPLIT_SEED, trees=trees,
            feature_columns=channel_columns[impact],
            forest_seed=FOREST_SEED + 1_009 * (number + 1))
        channel_forests[impact] = fitted
        channel_recovery[impact] = audit

    torch.manual_seed(CONTROL_THETA_SEED)
    base_theta = MultiTPrior().sample(args.control_rows)
    ladder_summaries, ladder_predictions, channel_predictions = [], [], {
        impact: [] for impact in IMPACT_TYPES}
    ladder_hashes = []
    null_result = None
    for delta_value in LADDER_DELTA:
        control = torch.cat((
            base_theta,
            torch.full((args.control_rows, 1), 1.0 - delta_value)), dim=1)
        result = simulator.simulate(
            control, subset="Train", seed=CONTROL_SIMULATION_SEED,
            log_scale=False)
        _validate_raw_counts(result)
        if delta_value == 0.0:
            null_result = result
        features, check_names, check_columns = make_summaries(
            result["total"], result["poly"], joint_design, hazard_design)
        if check_names != names or check_columns != channel_columns:
            raise AssertionError("Phase26 ladder summary schema changed")
        ladder_summaries.append(features)
        ladder_predictions.append(float(
            forest.predict(features)[:, 0].mean()))
        for impact in IMPACT_TYPES:
            channel_predictions[impact].append(float(channel_forests[
                impact].predict(features[:, channel_columns[impact]]).mean()))
        ladder_hashes.append({
            "delta": float(delta_value), "phi": float(1.0 - delta_value),
            "total_sha256": _array_sha(result["total"].numpy()),
            "polygon_sha256": _array_sha(result["poly"].numpy()),
            "summary_sha256": _array_sha(features),
        })

    base_simulator = MultiStudentTSimulator(
        events, multi, device=args.device)
    base_null = base_simulator.simulate(
        base_theta, subset="Train", seed=CONTROL_SIMULATION_SEED,
        log_scale=False)
    exact_null = {
        "total_bit_exact": torch.equal(
            null_result["total"], base_null["total"]),
        "polygon_bit_exact": torch.equal(
            null_result["poly"], base_null["poly"]),
        "base_total_sha256": _array_sha(base_null["total"].numpy()),
        "base_polygon_sha256": _array_sha(base_null["poly"].numpy()),
    }

    primary_name = "impact_equal_multi_event_logvar_mean"
    primary_column = names.index(primary_name)
    null = ladder_summaries[0][:, primary_column]
    half = ladder_summaries[LADDER_DELTA.index(.50)][:, primary_column]
    primary_effect = float(
        (half.mean() - null.mean()) / max(null.std(), 1e-6))
    channel_effects = {}
    for impact in IMPACT_TYPES:
        name = f"{impact}_multi_event_logvar_mean"
        column = names.index(name)
        channel_null = ladder_summaries[0][:, column]
        channel_half = ladder_summaries[
            LADDER_DELTA.index(.50)][:, column]
        channel_effects[impact] = float(
            (channel_half.mean() - channel_null.mean())
            / max(channel_null.std(), 1e-6))

    parameters = recovery["parameters"]
    repeated_delta = [row["parameters"]["delta"] for row in repeats]
    channel_delta = {
        impact: channel_recovery[impact]["parameters"]["delta"]
        for impact in IMPACT_TYPES}
    gates = {
        "exact_phi_one_total_and_polygon_bit_equal": bool(
            exact_null["total_bit_exact"] and exact_null["polygon_bit_exact"]),
        "delta_correlation_at_least_0.60": (
            parameters["delta"]["correlation"] >= .60),
        "delta_slope_at_least_0.30": parameters["delta"]["slope"] >= .30,
        "five_split_delta_correlation_min_0.55": (
            len(repeated_delta) == 5 and min(
                row["correlation"] for row in repeated_delta) >= .55),
        "five_split_delta_slope_min_0.25": (
            len(repeated_delta) == 5 and min(
                row["slope"] for row in repeated_delta) >= .25),
        "each_channel_delta_correlation_at_least_0.20": all(
            row["correlation"] >= .20 for row in channel_delta.values()),
        "each_channel_delta_slope_at_least_0.08": all(
            row["slope"] >= .08 for row in channel_delta.values()),
        "joint_recovery_not_below_best_channel_minus_0.02": (
            parameters["delta"]["correlation"]
            >= max(row["correlation"] for row in channel_delta.values()) - .02),
        "tau_correlation_at_least_0.40": (
            parameters["tau"]["correlation"] >= .40),
        "rho_cross_impact_correlation_at_least_0.40": (
            parameters["rho_cross_impact"]["correlation"] >= .40),
        "each_impact_sigma_correlation_at_least_0.30": all(
            parameters[name]["correlation"] >= .30 for name in (
                "sigma_mortality", "sigma_displacement", "sigma_building")),
        "null_prediction_mean_at_most_0.15": ladder_predictions[0] <= .15,
        "delta_half_minus_null_at_least_0.20": (
            ladder_predictions[3] - ladder_predictions[0] >= .20),
        "delta_075_minus_null_at_least_0.25": (
            ladder_predictions[4] - ladder_predictions[0] >= .25),
        "fixed_ladder_monotone_tolerance_0.02": bool(
            np.all(np.diff(ladder_predictions) >= -.02)),
        "predeclared_joint_shift_abs_at_least_0.50_null_sd": (
            abs(primary_effect) >= .50),
        "each_channel_shift_abs_at_least_0.20_null_sd": all(
            abs(value) >= .20 for value in channel_effects.values()),
    }
    passed = bool(production and all(gates.values()))

    sources = {
        "npe_oddrin/jointhazardshare26.py": (
            ROOT / "npe_oddrin/jointhazardshare26.py"),
        "scripts/phase26_joint_hazardshare_screen.py": Path(__file__).resolve(),
        "scripts/phase24_joint_nugget_screen.py": (
            ROOT / "scripts/phase24_joint_nugget_screen.py"),
        "npe_oddrin/multisim.py": ROOT / "npe_oddrin/multisim.py",
        "npe_oddrin/simulator.py": ROOT / "npe_oddrin/simulator.py",
        "npe_oddrin/grf.py": ROOT / "npe_oddrin/grf.py",
        "npe_oddrin/data.py": ROOT / "npe_oddrin/data.py",
        "npe_oddrin/priors.py": ROOT / "npe_oddrin/priors.py",
        "npe_oddrin/config.py": ROOT / "npe_oddrin/config.py",
        "PHASE17_EXPERIMENT_REGISTRY.md": (
            ROOT / "PHASE17_EXPERIMENT_REGISTRY.md"),
    }
    source_sha256 = {name: _sha(path) for name, path in sources.items()}
    source_bundle_sha256 = hashlib.sha256(json.dumps(
        source_sha256, sort_keys=True,
        separators=(",", ":")).encode("ascii")).hexdigest()
    report = {
        "schema": SCHEMA,
        "mode": "production" if production else "smoke",
        "decision": "GO" if passed else (
            "NO_GO" if production else "SMOKE_ONLY"),
        "production_bank_authorized": passed,
        "rows": int(args.rows),
        "control_rows_per_level": int(args.control_rows),
        "mechanism": {
            "formula": (
                "Z_h=sqrt(phi)*L*Z_shared+sqrt(1-phi)*L*Z_specific_h"),
            "phi_controls": "conditional Gaussian local-field sharing only",
            "shared_channels_retained": [
                "event error", "event-local Student-t scale",
                "parameters and sequential population/building pools"],
            "same_hazard_marginal_spatial_covariance_preserved": True,
            "same_hazard_cross_impact_correlation_preserved": True,
            "cross_hazard_local_covariance_multiplier": "phi",
            "hazard_specific_fields_use_private_seeded_grf_streams": True,
            "private_fields_do_not_advance_base_count_rng": True,
        },
        "parameter": {
            "stored_name": "phi", "screen_target": "delta=1-phi",
            "support": [0, 1], "prior_if_authorized": "delta ~ Beta(1,4)",
            "exact_joint_student_t_null": {"phi": 1.0, "delta": 0.0},
        },
        "exact_null_control": exact_null,
        "recovery": recovery,
        "repeated_split_recovery": repeats,
        "channel_delta_recovery": channel_recovery,
        "fixed_ladder_delta": list(LADDER_DELTA),
        "fixed_ladder_phi": [1.0 - value for value in LADDER_DELTA],
        "fixed_ladder_prediction_mean": ladder_predictions,
        "fixed_ladder_channel_prediction_mean": channel_predictions,
        "fixed_ladder_artifacts": ladder_hashes,
        "predeclared_dependence_summary": primary_name,
        "delta_half_minus_null_dependence_shift_in_null_sd": primary_effect,
        "channel_dependence_shift_in_null_sd": channel_effects,
        "summary_names": names,
        "channel_summary_columns": {
            impact: {"count": len(columns),
                     "index_sha256": _array_sha(
                         np.asarray(columns, dtype=np.int64))}
            for impact, columns in channel_columns.items()},
        "gates": gates,
        "design": {
            "train_events": len(joint_design["selected"]),
            "multi_hazard_train_events": int(
                hazard_design["multi_event"].sum()),
            "hazard_count_distribution": {
                str(int(value)): int(count) for value, count in zip(
                    *torch.unique(
                        hazard_design["event_hazards"], return_counts=True))},
            "hazard_overlap_definition": (
                "population-weighted fraction of unordered hazard pairs both "
                "at or above the fixed MMI threshold in each cell"),
            "hazard_overlap_cuts": hazard_design["overlap_cuts"].tolist(),
            "impact_available_hazard_overlap_cuts": {
                impact: value.tolist() for impact, value in
                hazard_design["impact_overlap_cuts"].items()},
            "joint_design": {
                "train_cell_aligned_events": int(
                    joint_design["aligned_event"].sum()),
                "unaligned_event_polygons_excluded": True,
                "train_total_availability": {
                    impact: int(joint_design[
                        "total_available"][:, number].sum())
                    for number, impact in enumerate(IMPACT_TYPES)},
                "train_usable_polygons": {
                    impact: int((joint_design["usable"] & (
                        joint_design["impact_index"] == number)).sum())
                    for number, impact in enumerate(IMPACT_TYPES)},
                "train_multi_hazard_multi_polygon_events": {
                    impact: len(hazard_design["eligible"][impact])
                    for impact in IMPACT_TYPES},
            },
        },
        "outcome_firewall": {
            "outcome_bearing_event_cache_imported_or_deserialized": False,
            "redacted_event_design_only": event_provenance,
            "multivariate_design": impact_provenance,
            "numeric_train_outcomes_referenced": False,
            "numeric_test_outcomes_referenced": False,
            "simulation_summaries_use_only_fresh_raw_counts": True,
            "frozen_input_locks_verified": True,
            "input_locks": input_locks,
        },
        "seeds": {
            "theta": THETA_SEED, "simulation": SIMULATION_SEED,
            "split": SPLIT_SEED, "forest": FOREST_SEED,
            "control_theta": CONTROL_THETA_SEED,
            "control_simulation": CONTROL_SIMULATION_SEED,
            "uniform_delta": THETA_SEED + 1,
            "hazard_specific_field_rule": (
                "control_simulation + 26110019 + 1000003*event + "
                "10007*hazard"),
        },
        "environment": {
            "python": sys.version, "platform": platform.platform(),
            "torch": torch.__version__, "numpy": np.__version__,
            "sklearn": sklearn.__version__, "device": str(simulator.device),
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(simulator.device)
            if simulator.device.type == "cuda" else None,
        },
        "source_sha256": source_sha256,
        "source_bundle_sha256": source_bundle_sha256,
        "elapsed_seconds": time.time() - started,
        "interpretation": (
            "Simulation-only outcome-blind identifiability screen. GO would "
            "authorize only a separately reviewed bank/trainer; NO_GO would "
            "not establish that hazards are physically fully shared. A smoke "
            "run can never authorize production."),
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=ROWS)
    parser.add_argument("--control-rows", type=int, default=CONTROL_ROWS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--redacted-design", type=Path,
                        default=DEFAULT_REDACTED)
    parser.add_argument(
        "--output", type=Path,
        default=OUTPUT_DIR / "phase26_joint_hazardshare_identifiability.json")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    report = run(args)
    _atomic_json(args.output, report)
    print(json.dumps({
        "decision": report["decision"],
        "delta_recovery": report["recovery"]["parameters"]["delta"],
        "ladder": report["fixed_ladder_prediction_mean"],
        "exact_null": report["exact_null_control"],
        "output": str(args.output.resolve()),
    }, indent=2))
    if not args.smoke and report["decision"] != "GO":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
