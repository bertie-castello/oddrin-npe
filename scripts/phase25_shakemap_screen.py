#!/usr/bin/env python3
"""Outcome-blind recovery screen for archived ShakeMap MMI uncertainty.

The screen is deliberately upstream of any bank or real-outcome fit.  It uses
only a frozen redacted event design, the separately audited ``hazSD`` export,
and simulated mortality.  Production requires recovery under both the current
USGS/Loth--Baker MMI proxy and a fixed Jayaram--Baker sensitivity; smoke mode
can execute locally but can never authorize a bank.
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
import pandas as pd
import sklearn
import torch
from sklearn.ensemble import ExtraTreesRegressor

from npe_oddrin.config import OUTPUT_DIR
from npe_oddrin.robust_sim import StudentTPrior
from npe_oddrin.shakemap25 import (
    C_INDEX, ShakeMapUncertaintyStudentTSimulator)


SCHEMA = "phase25-shakemap-uncertainty-identifiability-v1"
ROWS = 2_048
CONTROL_ROWS = 256
FAMILIES = ("lb13", "jb09")
LADDER = (0.0, 0.1, 0.25, 0.5, 1.0)
THETA_SEED = 25_420_001
SIM_SEED = 25_420_101
SPLIT_SEED = 25_420_201
FOREST_SEED = 25_420_301
CONTROL_THETA_SEED = 25_420_401
CONTROL_SIM_SEED = 25_420_501

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
DEFAULT_REDACTED = ROOT / "outputs/phase21_crosssplit_redacted_design_v2.pt"
HAZSD = ROOT / "outputs/phase25_hazsd_aligned.feather"
HAZSD_META = HAZSD.with_suffix(HAZSD.suffix + ".json")
GRID_META = ROOT / "ODDobjects_feather/grid_metadata.feather"
IMPACT_ALL = ROOT / "ODDobjects_feather/impact_all"
AVAILABILITY_AUDIT = ROOT / "outputs/phase24_spatial_alternatives_availability.json"
EXPECTED_UNAVAILABLE = {"EQ20130409IRN_6", "EQ20160824ITA_43"}


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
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


def load_redacted_events(path: Path) -> tuple[list, dict]:
    artifact = torch.load(path, map_location="cpu", weights_only=False)
    if artifact.get("schema") != "phase21-redacted-design-v2" \
            or artifact.get("outcome_values_present") is not False:
        raise RuntimeError("Phase25 requires the frozen Phase21 v2 redacted design")
    events = artifact.get("events")
    if not isinstance(events, list) or len(events) != 170:
        raise RuntimeError("redacted design is not the frozen 170-event panel")
    if any(not torch.isnan(torch.as_tensor(event.total_mort)).all()
           or not torch.isnan(torch.as_tensor(event.poly_obs)).all()
           for event in events):
        raise RuntimeError("redacted design contains an outcome value")
    splits = {split: sum(event.flag == split for event in events)
              for split in ("Train", "Test")}
    if splits != {"Train": 113, "Test": 57}:
        raise RuntimeError("redacted event split is not 113/57")
    return events, {"path": str(path.resolve()), "sha256": _sha(path),
                    "schema": artifact["schema"], "split_count": splits,
                    "records_sha256": artifact.get("records_sha256")}


def load_hazard_sd(events: list) -> tuple[list, list[float], dict]:
    meta = json.loads(HAZSD_META.read_text())
    if meta.get("schema") != "phase25-hazsd-aligned-design-v1" \
            or meta.get("usable_event_count") != 168 \
            or set(meta.get("unusable_events_exact_nominal_path", [])) \
            != EXPECTED_UNAVAILABLE:
        raise RuntimeError("hazSD metadata is not the reviewed 168-event export")
    if meta["output"]["sha256"] != _sha(HAZSD):
        raise RuntimeError("hazSD Feather hash differs from its metadata")
    table = pd.read_feather(HAZSD)
    if list(table.columns) != meta["output"]["columns"] \
            or len(table) != meta["output"]["rows"]:
        raise RuntimeError("hazSD Feather schema/row count changed")

    event_id = pd.read_feather(IMPACT_ALL, columns=["event_i"])["event_i"].astype(int)
    grid = pd.read_feather(GRID_META)
    if len(event_id) != 170 or len(grid) != 170:
        raise RuntimeError("grid metadata is not the frozen 170-event panel")
    grid_by_event = {int(identifier): grid.iloc[position]
                     for position, identifier in enumerate(event_id)}

    grouped = {name: group for name, group in table.groupby("event", sort=False)}
    sd_values, latitude = [], []
    hashes = {}
    for event in events:
        geometry = grid_by_event.get(event.event_id)
        if geometry is None or int(geometry.nrow) != event.nrow \
                or int(geometry.ncol) != event.ncol:
            raise RuntimeError(f"{event.name}: grid geometry mismatch")
        latitude.append(float((geometry.ymin + geometry.ymax) / 2))
        if event.name in EXPECTED_UNAVAILABLE:
            if event.name in grouped:
                raise RuntimeError(f"{event.name}: unavailable event has SD rows")
            sd_values.append(None)
            hashes[event.name] = None
            continue
        group = grouped.get(event.name)
        if group is None or len(group) != event.n_cells * event.n_haz:
            raise RuntimeError(f"{event.name}: missing/incomplete hazSD rows")
        array = np.zeros((event.n_cells, event.n_haz), dtype=np.float32)
        seen = np.zeros_like(array, dtype=bool)
        cell = group["cell_index"].to_numpy(dtype=np.int64)
        hazard = group["hazard_index"].to_numpy(dtype=np.int64)
        if (cell.min() < 0 or cell.max() >= event.n_cells
                or hazard.min() < 0 or hazard.max() >= event.n_haz):
            raise RuntimeError(f"{event.name}: hazSD index outside event axes")
        array[cell, hazard] = group["haz_sd"].to_numpy(dtype=np.float32)
        seen[cell, hazard] = True
        if not seen.all() or not np.isfinite(array).all() or (array < 0).any():
            raise RuntimeError(f"{event.name}: invalid reconstructed hazSD")
        finite_mean = torch.isfinite(event.haz_mmi).numpy()
        if not np.array_equal(
                finite_mean,
                group.sort_values(["hazard_index", "cell_index"])[
                    "hazard_mean_finite"].to_numpy().reshape(
                        event.n_haz, event.n_cells).T):
            raise RuntimeError(f"{event.name}: hazSD mean mask mismatch")
        sd_values.append(torch.from_numpy(array))
        hashes[event.name] = _array_sha(array)
    return sd_values, latitude, {
        "feather": {"path": str(HAZSD.resolve()), "sha256": _sha(HAZSD)},
        "metadata": {"path": str(HAZSD_META.resolve()),
                     "sha256": _sha(HAZSD_META)},
        "grid_metadata": {"path": str(GRID_META.resolve()),
                          "sha256": _sha(GRID_META)},
        "impact_event_id_projection": {"path": str(IMPACT_ALL.resolve()),
                                       "sha256": _sha(IMPACT_ALL),
                                       "columns_loaded": ["event_i"]},
        "event_hazsd_array_sha256": hashes,
        "unavailable_exact_nominal": sorted(EXPECTED_UNAVAILABLE),
    }


def _weighted_mean(value: torch.Tensor, weight: torch.Tensor) -> float:
    use = torch.isfinite(value) & torch.isfinite(weight) & (weight > 0)
    if not bool(use.any()):
        return float("nan")
    return float((value[use] * weight[use]).sum() / weight[use].sum())


def make_design(events: list, hazard_sd: list, simulator) -> dict:
    selected = [event for event in events if event.flag == "Train"]
    selected_sd = [value for event, value in zip(events, hazard_sd)
                   if event.flag == "Train"]
    event_index = simulator.poly_event_index("Train")
    nonempty = ~simulator.poly_empty_mask("Train")
    event_uncertainty, polygon_uncertainty, polygon_mmi = [], [], []
    available_events = []
    for event, sd in zip(selected, selected_sd):
        available = sd is not None
        available_events.append(available)
        if not available:
            event_uncertainty.append(float("nan"))
            polygon_uncertainty.extend([float("nan")] * event.n_poly)
            polygon_mmi.extend([float("nan")] * event.n_poly)
            continue
        valid = torch.isfinite(event.haz_mmi)
        weights = event.pop[:, None].expand_as(event.haz_mmi)
        rms = torch.sqrt((sd.square() * weights * valid).sum()
                         / (weights * valid).sum().clamp_min(1e-8))
        event_uncertainty.append(float(rms))
        cell_sd = torch.sqrt((sd.square() * valid).sum(1)
                             / valid.sum(1).clamp_min(1))
        cell_mmi = torch.nan_to_num(event.haz_mmi, nan=-torch.inf).max(1).values
        for index in event.poly_cell_idx:
            if len(index) == 0:
                polygon_uncertainty.append(float("nan"))
                polygon_mmi.append(float("nan"))
            else:
                polygon_uncertainty.append(_weighted_mean(
                    cell_sd[index], event.pop[index]))
                polygon_mmi.append(_weighted_mean(
                    cell_mmi[index], event.pop[index]))

    event_uncertainty = torch.tensor(event_uncertainty)
    polygon_uncertainty = torch.tensor(polygon_uncertainty)
    polygon_mmi = torch.tensor(polygon_mmi)
    available_events = torch.tensor(available_events, dtype=torch.bool)
    usable_polygon = nonempty & torch.isfinite(polygon_uncertainty)
    if int(available_events.sum()) != 111 or int(usable_polygon.sum()) < 300:
        raise RuntimeError("unexpected Phase25 train availability")
    event_cuts = torch.quantile(event_uncertainty[available_events],
                                torch.tensor([.25, .5, .75]))
    polygon_cuts = torch.quantile(polygon_uncertainty[usable_polygon],
                                  torch.tensor([.25, .5, .75]))
    event_bin = torch.bucketize(
        torch.nan_to_num(event_uncertainty, nan=-torch.inf), event_cuts)
    polygon_bin = torch.bucketize(
        torch.nan_to_num(polygon_uncertainty, nan=-torch.inf), polygon_cuts)
    mmi_bin = torch.bucketize(
        torch.nan_to_num(polygon_mmi, nan=-torch.inf),
        torch.tensor([5.0, 6.0]))

    eligible = []
    for position in range(len(selected)):
        columns = torch.where((event_index == position) & usable_polygon)[0]
        if len(columns) >= 2:
            eligible.append(columns)
    return {
        "event_index": event_index, "nonempty": nonempty,
        "available_events": available_events,
        "event_uncertainty": event_uncertainty, "event_bin": event_bin,
        "usable_polygon": usable_polygon,
        "polygon_uncertainty": polygon_uncertainty,
        "polygon_bin": polygon_bin, "polygon_mmi": polygon_mmi,
        "mmi_bin": mmi_bin, "eligible": eligible,
        "event_cuts": event_cuts, "polygon_cuts": polygon_cuts,
    }


def make_summaries(total: torch.Tensor, polygon: torch.Tensor,
                   design: dict) -> tuple[np.ndarray, list[str]]:
    total, polygon = total.float(), polygon.float()
    values, names = [], []

    def add(name, value):
        if value.ndim != 1 or len(value) != len(total):
            raise ValueError(f"invalid Phase25 summary {name}")
        names.append(name)
        values.append(value.float())

    event_use = design["available_events"]
    polygon_use = design["usable_polygon"]
    for label, x in (("total", total[:, event_use]),
                     ("polygon", polygon[:, polygon_use])):
        add(label + "_zero", (x == 0).float().mean(1))
        add(label + "_one", (x == 1).float().mean(1))
        add(label + "_le5", (x <= 5).float().mean(1))
        add(label + "_ge100", (x >= 100).float().mean(1))
        add(label + "_ge1000", (x >= 1000).float().mean(1))
        add(label + "_logmean", torch.log(x + 10).mean(1))
        add(label + "_logvar", torch.log(x + 10).var(1, unbiased=False))

    for uncertainty_bin in range(4):
        use = event_use & (design["event_bin"] == uncertainty_bin)
        x = total[:, use]
        if x.shape[1] < 3:
            raise RuntimeError("empty event uncertainty stratum")
        add(f"event_sd{uncertainty_bin}_zero", (x == 0).float().mean(1))
        add(f"event_sd{uncertainty_bin}_logmean", torch.log(x + 10).mean(1))
        add(f"event_sd{uncertainty_bin}_logvar",
            torch.log(x + 10).var(1, unbiased=False))
        use = polygon_use & (design["polygon_bin"] == uncertainty_bin)
        x = polygon[:, use]
        if x.shape[1] < 3:
            raise RuntimeError("empty polygon uncertainty stratum")
        add(f"polygon_sd{uncertainty_bin}_zero", (x == 0).float().mean(1))
        add(f"polygon_sd{uncertainty_bin}_logmean", torch.log(x + 10).mean(1))
        add(f"polygon_sd{uncertainty_bin}_logvar",
            torch.log(x + 10).var(1, unbiased=False))

    for mmi_bin in range(3):
        use = polygon_use & (design["mmi_bin"] == mmi_bin)
        x = polygon[:, use]
        if x.shape[1] < 3:
            raise RuntimeError("empty polygon nominal-MMI stratum")
        add(f"polygon_mmi{mmi_bin}_zero", (x == 0).float().mean(1))
        add(f"polygon_mmi{mmi_bin}_le5", (x <= 5).float().mean(1))
        add(f"polygon_mmi{mmi_bin}_logmean", torch.log(x + 10).mean(1))

    event_zero, event_logvar, event_discord = [], [], []
    for columns in design["eligible"]:
        x = polygon[:, columns]
        zero = x == 0
        event_zero.append(zero.float().mean(1))
        event_logvar.append(torch.log(x + 10).var(1, unbiased=False))
        left, right = torch.triu_indices(len(columns), len(columns), offset=1)
        event_discord.append((zero[:, left] ^ zero[:, right]).float().mean(1))
    for label, rows in (("within_event_zero", event_zero),
                        ("within_event_logvar", event_logvar),
                        ("within_event_zero_discord", event_discord)):
        matrix = torch.stack(rows, 1)
        add(label + "_mean", matrix.mean(1))
        add(label + "_sd", matrix.std(1, unbiased=False))

    result = torch.stack(values, 1)
    if not torch.isfinite(result).all():
        raise RuntimeError("non-finite Phase25 summaries")
    return result.numpy(), names


def fit_recovery(target: np.ndarray, summary: np.ndarray,
                 split_seed: int):
    generator = np.random.default_rng(split_seed)
    permutation = generator.permutation(len(target))
    split = int(.75 * len(target))
    fit, validation = permutation[:split], permutation[split:]
    forest = ExtraTreesRegressor(
        n_estimators=384, min_samples_leaf=8, max_features=.8,
        n_jobs=-1, random_state=FOREST_SEED)
    forest.fit(summary[fit], target[fit])
    predicted = forest.predict(summary[validation])
    parameters = {}
    for column, name in enumerate(("c", "sigma", "tau")):
        truth, estimate = target[validation, column], predicted[:, column]
        if np.std(truth) <= 1e-12 or np.std(estimate) <= 1e-12:
            correlation = 0.0
        else:
            correlation = float(np.corrcoef(truth, estimate)[0, 1])
        slope = (0.0 if np.std(truth) <= 1e-12 else
                 float(np.polyfit(truth, estimate, 1)[0]))
        parameters[name] = {
            "correlation": correlation,
            "slope": slope,
            "rmse": float(np.sqrt(np.mean((truth - estimate) ** 2))),
        }
    return forest, {
        "fit_rows": int(len(fit)), "validation_rows": int(len(validation)),
        "parameters": parameters,
        "fit_index_sha256": hashlib.sha256(fit.tobytes()).hexdigest(),
        "validation_index_sha256": hashlib.sha256(
            validation.tobytes()).hexdigest(),
    }


def run_family(family: str, events, hazard_sd, latitude, design, *,
               rows: int, control_rows: int, device: str) -> dict:
    simulator = ShakeMapUncertaintyStudentTSimulator(
        events, hazard_sd, latitude, correlation_family=family, device=device)
    torch.manual_seed(THETA_SEED)
    theta = StudentTPrior().sample(rows)
    c_generator = torch.Generator().manual_seed(THETA_SEED + 1)
    theta = torch.cat([theta, torch.rand(rows, 1, generator=c_generator)], 1)
    simulated = simulator.simulate(
        theta, subset="Train", seed=SIM_SEED, log_scale=False)
    summary, names = make_summaries(
        simulated["total"], simulated["poly"], design)
    target = theta[:, [C_INDEX, 0, 1]].numpy()
    forest, recovery = fit_recovery(target, summary, SPLIT_SEED)
    repeated = []
    for repeat in range(5):
        _, result = fit_recovery(
            target, summary, SPLIT_SEED + 10_003 * repeat)
        repeated.append(result["parameters"])

    torch.manual_seed(CONTROL_THETA_SEED)
    base = StudentTPrior().sample(control_rows)
    predictions, control_summary = [], []
    for multiplier in LADDER:
        control_theta = torch.cat([
            base, torch.full((control_rows, 1), multiplier)], 1)
        control = simulator.simulate(
            control_theta, subset="Train", seed=CONTROL_SIM_SEED,
            log_scale=False)
        value, _ = make_summaries(control["total"], control["poly"], design)
        control_summary.append(value)
        predictions.append(float(forest.predict(value)[:, 0].mean()))
    null, full = control_summary[0], control_summary[-1]
    effect = ((full.mean(0) - null.mean(0))
              / np.maximum(null.std(0), 1e-6))
    c_repeats = [entry["c"] for entry in repeated]
    nuisance = recovery["parameters"]
    gates = {
        "c_correlation_at_least_0.55":
            nuisance["c"]["correlation"] >= .55,
        "c_slope_at_least_0.30": nuisance["c"]["slope"] >= .30,
        "five_split_c_correlation_min_0.50":
            min(row["correlation"] for row in c_repeats) >= .50,
        "five_split_c_slope_min_0.25":
            min(row["slope"] for row in c_repeats) >= .25,
        "sigma_correlation_at_least_0.35":
            nuisance["sigma"]["correlation"] >= .35,
        "tau_correlation_at_least_0.35":
            nuisance["tau"]["correlation"] >= .35,
        "null_prediction_at_most_0.15": predictions[0] <= .15,
        "full_minus_null_at_least_0.25":
            predictions[-1] - predictions[0] >= .25,
        "fixed_ladder_monotone_tolerance_0.03":
            bool(np.all(np.diff(predictions) >= -.03)),
    }
    return {
        "family": family, "recovery": recovery,
        "repeated_split_recovery": repeated,
        "control_ladder_c": list(LADDER),
        "control_ladder_prediction_mean": predictions,
        "full_minus_null_effect_in_null_sd": dict(zip(names, effect.tolist())),
        "gates": gates, "passed": bool(all(gates.values())),
        "theta_sha256": _array_sha(theta.numpy()),
        "summary_sha256": _array_sha(summary), "summary_names": names,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=ROWS)
    parser.add_argument("--control-rows", type=int, default=CONTROL_ROWS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--redacted-design", type=Path,
                        default=DEFAULT_REDACTED)
    parser.add_argument("--output", type=Path,
                        default=OUTPUT_DIR /
                        "phase25_shakemap_uncertainty_identifiability.json")
    args = parser.parse_args()
    if not args.smoke and (args.rows != ROWS
                           or args.control_rows != CONTROL_ROWS
                           or args.device != "cuda"):
        raise ValueError("production is frozen at 2,048/256 rows on CUDA")
    if not args.smoke and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the production screen")
    if args.rows < 16 or args.control_rows < 4:
        raise ValueError("screen needs at least 16 rows and 4 controls")

    started = time.time()
    events, redacted = load_redacted_events(args.redacted_design)
    hazard_sd, latitude, sd_provenance = load_hazard_sd(events)
    # Design strata do not depend on correlation family.
    design_simulator = ShakeMapUncertaintyStudentTSimulator(
        events, hazard_sd, latitude, correlation_family="lb13",
        device=args.device)
    design = make_design(events, hazard_sd, design_simulator)
    results = {
        family: run_family(
            family, events, hazard_sd, latitude, design,
            rows=args.rows, control_rows=args.control_rows,
            device=args.device)
        for family in FAMILIES
    }
    all_passed = all(result["passed"] for result in results.values())
    production_authorized = bool(all_passed and not args.smoke)
    decision = ("GO" if production_authorized else
                "SMOKE_ONLY" if args.smoke else "NO_GO")
    source = Path(__file__).resolve()
    module = ROOT / "npe_oddrin/shakemap25.py"
    export_source = ROOT / "scripts/phase25_hazsd_export.py"
    report = {
        "schema": SCHEMA, "decision": decision,
        "production_bank_authorized": production_authorized,
        "smoke": bool(args.smoke), "rows": args.rows,
        "control_rows_per_level": args.control_rows,
        "covariance_policy": {
            "primary": ("Loth-Baker 2013 at SA(1.0), the current USGS "
                        "ShakeMap proxy for MMI: normalized .33/.48/.20 "
                        "mixture at 20/70 km practical ranges plus nugget"),
            "fixed_sensitivity": ("Jayaram-Baker 2009 at SA(1.0): "
                                  "exp(-3h/25.7 km)"),
            "iid_or_perfect_correlation_used": False,
            "hazard_occurrences_independent": True,
            "shake_field_independent_of_oddrin_error_fields": True,
            "physical_distance_implementation": (
                "local equirectangular km grid with longitude spacing scaled "
                "by cos(event-midpoint latitude); published ranges are in km"),
            "missing_phi_tau_caveat": ("raw raster archive has only marginal "
                                       "conditional total SD; no event/within "
                                       "decomposition is inferred"),
            "bank_requires_both_families_to_pass": True,
        },
        "local_source_audit": {
            "GetUSGS.R": ("ExtractUSGS reads mmi_mean.flt and mmi_std.flt "
                          "from raster.zip; formUSGSobject stores only the "
                          "paired rasters"),
            "HAZARDobj.R": ("the HAZARD class has no covariance, range, phi, "
                            "tau, product-version, or correlation slot"),
            "ODDobj.R": ("AddHazSDF resamples/stores hazMean and hazSD; the "
                         "only old draw is disabled commented rnorm with an "
                         "arbitrary hazSD/10, while active code uses hazMean"),
            "inference": ("the archive establishes pointwise marginal SD but "
                          "does not identify an intended joint field law"),
        },
        "parameter": {
            "definition": "I*=clip(I + c*hazSD*Z, 1, 10)",
            "prior_if_authorized": "c ~ Beta(1,4), 0 <= c < 1",
            "interpretation": "c=1 is full archived pointwise SD",
            "exact_null": "c=0 calls the established Student-t event path",
        },
        "family_results": results,
        "design": {
            "train_events": 113,
            "usable_hazsd_train_events": int(
                design["available_events"].sum()),
            "usable_polygons": int(design["usable_polygon"].sum()),
            "multi_usable_polygon_events": len(design["eligible"]),
            "event_sd_quartile_cuts": design["event_cuts"].tolist(),
            "polygon_sd_quartile_cuts": design["polygon_cuts"].tolist(),
            "unavailable_exact_nominal": sorted(EXPECTED_UNAVAILABLE),
        },
        "seeds": {
            "theta": THETA_SEED, "simulation": SIM_SEED,
            "split": SPLIT_SEED, "forest": FOREST_SEED,
            "control_theta": CONTROL_THETA_SEED,
            "control_simulation": CONTROL_SIM_SEED,
            "correlation_families_reuse_frozen_seed_values": True,
        },
        "provenance": {
            "redacted_design": redacted, "hazsd": sd_provenance,
            "alignment_audit": {
                "path": str(AVAILABILITY_AUDIT.resolve()),
                "sha256": _sha(AVAILABILITY_AUDIT)},
            "source_sha256": {
                source.name: _sha(source), module.name: _sha(module),
                export_source.name: _sha(export_source),
                "GetUSGS.R": _sha(WORKSPACE / "ODDRIN/RCode/GetUSGS.R"),
                "ODDobj.R": _sha(WORKSPACE / "ODDRIN/RCode/ODDobj.R"),
            },
        },
        "outcome_firewall": {
            "event_objects_loaded": "Phase21 values-redacted design artifact",
            "legacy_outcome_objects_loaded_by_screen": False,
            "numeric_train_outcomes_referenced": False,
            "numeric_test_outcomes_referenced": False,
            "test_outcome_access": "FORBIDDEN",
        },
        "primary_sources": [
            {"title": "USGS ShakeMap 4 Data Processing",
             "url": ("https://ghsc.code-pages.usgs.gov/esi/shakemap/"
                     "docs2020/manual4_0/tg_processing.html")},
            {"title": "Loth and Baker (2013)",
             "doi": "https://doi.org/10.1002/eqe.2212"},
            {"title": "Jayaram and Baker (2009)",
             "doi": "https://doi.org/10.1002/eqe.922"},
        ],
        "environment": {
            "python": platform.python_version(), "torch": torch.__version__,
            "numpy": np.__version__, "pandas": pd.__version__,
            "sklearn": sklearn.__version__, "device": args.device,
            "cuda": torch.version.cuda,
            "elapsed_seconds": time.time() - started,
        },
    }
    _atomic_json(args.output, report)
    print(json.dumps({
        "decision": decision, "production_bank_authorized": production_authorized,
        "families": {key: {"passed": value["passed"],
                            "c": value["recovery"]["parameters"]["c"],
                            "ladder": value[
                                "control_ladder_prediction_mean"]}
                     for key, value in results.items()},
        "output": str(args.output.resolve()),
    }, indent=2))
    if not args.smoke and not production_authorized:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
