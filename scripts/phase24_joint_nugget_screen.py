#!/usr/bin/env python3
"""Outcome-blind joint-impact screen for the Phase-17 spatial nugget.

Mortality alone did not identify ``eta``.  This isolated Phase-24 screen asks
whether the established joint mortality/displacement/building simulator adds
enough information to identify it before any new bank or real-data fit.

Production is frozen at 2,048 simulations plus 256 common-random-number draws
per ladder point on CUDA.  ``--smoke`` is deliberately non-authorizing and
may run on CPU.  Neither path imports the outcome-bearing event cache.  The
multivariate JSON is byte-redacted at every ``observed`` value before JSON
decoding; the impact-total Feather is projected to identifier columns only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.ensemble import ExtraTreesRegressor

from npe_oddrin.config import OUTPUT_DIR
from npe_oddrin.data import ImpactObs, IMPACT_TYPES, MultiImpact
from npe_oddrin.jointnugget24 import (
    ETA_INDEX, JointNuggetMultiTPrior, JointNuggetMultiTSimulator)
from npe_oddrin.priors import MultiTPrior


SCHEMA = "phase24-joint-impact-nugget-identifiability-v1"
ROWS = 2_048
CONTROL_ROWS = 256
THETA_SEED = 24_100_001
SIM_SEED = 24_100_101
SPLIT_SEED = 24_100_201
FOREST_SEED = 24_100_301
CONTROL_THETA_SEED = 24_100_401
CONTROL_SIM_SEED = 24_100_501
LADDER = (0.0, 0.1, 0.25, 0.5, 0.75)
EXPECTED_EVENTS = 170
EXPECTED_TRAIN = 113
EXPECTED_TEST = 57
EXPECTED_IMPACT_RECORDS = 2_956

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
DEFAULT_REDACTED = ROOT / "outputs/phase21_crosssplit_redacted_design_v2.pt"
IMPACTS_JSON = ROOT / "ODDobjects_feather/impactsMV.json"
TOTALS_FEATHER = ROOT / "ODDobjects_feather/impact_totals_mv.feather"
BUILDINGS_FEATHER = ROOT / "ODDobjects_feather/nBuildings.feather"
EVENT_META = ROOT / "ODDobjects_feather/event_meta_mv.feather"

# JSON numbers are replaced as bytes before the decoder can materialize them.
_OBSERVED_TOKEN = re.compile(
    rb'("observed"\s*:\s*)(?:-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|null)')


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
        raise RuntimeError("Phase24 requires the frozen Phase21 v2 redacted design")
    events = artifact.get("events")
    if not isinstance(events, list) or len(events) != EXPECTED_EVENTS:
        raise RuntimeError("redacted design is not the frozen 170-event panel")
    if any(not torch.isnan(torch.as_tensor(event.total_mort)).all()
           or not torch.isnan(torch.as_tensor(event.poly_obs)).all()
           for event in events):
        raise RuntimeError("redacted design contains an outcome value")
    splits = {split: sum(event.flag == split for event in events)
              for split in ("Train", "Test")}
    if splits != {"Train": EXPECTED_TRAIN, "Test": EXPECTED_TEST}:
        raise RuntimeError("redacted split is not 113/57")
    return events, {"path": str(path.resolve()), "sha256": _sha(path),
                    "schema": artifact["schema"], "split_count": splits,
                    "records_sha256": artifact.get("records_sha256")}


def _redact_observed_json_bytes(raw: bytes) -> tuple[object, dict]:
    key_count = raw.count(b'"observed"')
    redacted, replacement_count = _OBSERVED_TOKEN.subn(
        lambda match: match.group(1) + b"null", raw)
    if replacement_count != key_count or replacement_count == 0:
        raise RuntimeError("not every multivariate observed token was redacted")
    payload = json.loads(redacted)
    return payload, {
        "raw_observed_key_count": key_count,
        "observed_values_replaced_before_json_decode": replacement_count,
        "decoded_numeric_observed_values": 0,
    }


def _redacted_impact_payload(path: Path) -> tuple[list, dict]:
    payload, provenance = _redact_observed_json_bytes(path.read_bytes())
    if not isinstance(payload, list) or len(payload) != 171:
        raise RuntimeError("multivariate design does not use 171 event-id slots")
    decoded_records = sum(
        len(entry.get("polygons", [])) for entry in payload if entry)
    if (decoded_records
            != provenance["observed_values_replaced_before_json_decode"]
            or decoded_records != EXPECTED_IMPACT_RECORDS):
        raise RuntimeError("redacted multivariate record count changed")
    if any(polygon.get("observed") is not None
           for entry in payload if entry for polygon in entry.get("polygons", [])):
        raise AssertionError("an observed numeric token survived redaction")
    return payload, {"path": str(path.resolve()), "sha256": _sha(path),
                     **provenance}


def load_redacted_multi(events: list) -> tuple[list[MultiImpact], torch.Tensor, dict]:
    payload, redaction = _redacted_impact_payload(IMPACTS_JSON)
    buildings = pd.read_feather(
        BUILDINGS_FEATHER, columns=["event_i", "cell", "nBuildings"])
    building_by_event = {
        int(event_id): torch.tensor(group["nBuildings"].to_numpy(),
                                    dtype=torch.float32)
        for event_id, group in buildings.groupby("event_i", sort=False)}

    records = []
    for event in events:
        entry = payload[event.event_id - 1]
        if not entry or int(entry["event_id"]) != event.event_id \
                or entry["name"] != event.name or entry["flag"] != event.flag:
            raise RuntimeError(f"{event.name}: redacted impact design mismatch")
        if int(entry["n_cells"]) != event.n_cells:
            raise RuntimeError(f"{event.name}: redacted impact cell mismatch")
        observations = []
        for impact in IMPACT_TYPES:
            for polygon in entry.get("polygons", []):
                if polygon["impact"] != impact:
                    continue
                raw_index = polygon.get("polygon_indexes", [])
                raw_index = [raw_index] if isinstance(raw_index, int) else raw_index
                index = torch.tensor(raw_index, dtype=torch.long) - 1
                if len(index) and (int(index.min()) < 0
                                   or int(index.max()) >= event.n_cells):
                    raise RuntimeError(f"{event.name}: polygon index out of range")
                observations.append(ImpactObs(
                    impact=impact, polygon_id=str(polygon["polygon_id"]),
                    observed=float("nan"), qualifier=polygon.get("qualifier"),
                    inferred=bool(polygon.get("inferred"))
                    if polygon.get("inferred") is not None else False,
                    build_type=polygon.get("build_type"), cell_idx=index))
        has_buildings = bool(entry["has_nBuildings"])
        building = building_by_event.get(event.event_id) if has_buildings else None
        if building is not None and len(building) != event.n_cells:
            raise RuntimeError(f"{event.name}: building exposure is misaligned")
        records.append(MultiImpact(
            event_id=event.event_id, name=event.name, flag=event.flag,
            n_cells=event.n_cells, aligned=bool(entry["aligned"]),
            has_buildings=has_buildings, obs=observations,
            n_buildings=building))

    # Project identifier columns only.  The numeric `observed` column is never
    # loaded or converted by Python.
    totals = pd.read_feather(TOTALS_FEATHER, columns=["event_i", "impact"])
    availability = torch.zeros(len(events), len(IMPACT_TYPES), dtype=torch.bool)
    position = {event.event_id: i for i, event in enumerate(events)}
    impact_position = {impact: i for i, impact in enumerate(IMPACT_TYPES)}
    for row in totals.itertuples(index=False):
        if int(row.event_i) in position and row.impact in impact_position:
            i, k = position[int(row.event_i)], impact_position[row.impact]
            availability[i, k] = records[i].has_buildings \
                if row.impact == "buildDam" else True

    if any(not torch.isnan(torch.tensor([observation.observed
                                         for observation in record.obs])).all()
           for record in records if record.obs):
        raise AssertionError("redacted MultiImpact contains numeric outcomes")
    provenance = {
        "impacts_json": redaction,
        "impact_totals_projection": {
            "path": str(TOTALS_FEATHER.resolve()), "sha256": _sha(TOTALS_FEATHER),
            "columns_loaded": ["event_i", "impact"],
            "numeric_outcome_column_loaded": False,
        },
        "building_design": {"path": str(BUILDINGS_FEATHER.resolve()),
                            "sha256": _sha(BUILDINGS_FEATHER),
                            "rows": int(len(buildings))},
    }
    return records, availability, provenance


def make_design(events, multi, availability, simulator) -> dict:
    selected = [i for i, event in enumerate(events) if event.flag == "Train"]
    event_index = simulator.poly_event_index("Train")
    impact_index = simulator.poly_impact_index("Train")
    usable = simulator.poly_usable_mask("Train")
    # ``MultiImpact.aligned=False`` means its archived polygon cell indices are
    # unusable (currently the stale EQ20130409IRN_6 design).  Event totals do
    # not depend on that mapping and remain available, but no polygon summary
    # may consume those columns.
    aligned_event = torch.tensor(
        [bool(multi[i].aligned) for i in selected], dtype=torch.bool)
    usable = usable & aligned_event[event_index]
    sizes = []
    for i in selected:
        for impact in IMPACT_TYPES:
            sizes.extend(len(observation.cell_idx)
                         for observation in multi[i].of(impact))
    sizes = torch.tensor(sizes, dtype=torch.float32)
    if not (len(event_index) == len(impact_index) == len(usable) == len(sizes)):
        raise RuntimeError("joint-impact polygon design axes differ")
    size_bin = torch.zeros_like(event_index)
    for k in range(len(IMPACT_TYPES)):
        use = usable & (impact_index == k)
        if int(use.sum()) < 4:
            raise RuntimeError(f"too few usable {IMPACT_TYPES[k]} polygons")
        cuts = torch.quantile(sizes[use], torch.tensor([.25, .5, .75]))
        size_bin[impact_index == k] = torch.bucketize(
            sizes[impact_index == k], cuts)

    eligible = {impact: [] for impact in IMPACT_TYPES}
    for event_position in range(len(selected)):
        for k, impact in enumerate(IMPACT_TYPES):
            columns = torch.where((event_index == event_position)
                                  & (impact_index == k) & usable)[0]
            if len(columns) >= 2:
                eligible[impact].append(columns)
    available = availability[selected]
    return {"selected": selected, "event_index": event_index,
            "impact_index": impact_index, "usable": usable, "sizes": sizes,
            "size_bin": size_bin, "eligible": eligible,
            "total_available": available, "aligned_event": aligned_event}


def _row_correlation(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    left = left - left.mean(1, keepdim=True)
    right = right - right.mean(1, keepdim=True)
    numerator = (left * right).mean(1)
    denominator = torch.sqrt(left.square().mean(1)
                             * right.square().mean(1)).clamp_min(1e-8)
    return numerator / denominator


def make_summaries(total: torch.Tensor, polygon: torch.Tensor,
                   design: dict) -> tuple[np.ndarray, list[str]]:
    """Outcome-independent summaries of raw simulated integer counts."""
    total, polygon = total.float(), polygon.float()
    values, names = [], []
    impact_event_logvar = []

    def add(name, value):
        if value.ndim != 1 or len(value) != len(total):
            raise ValueError(f"invalid Phase24 summary {name}")
        names.append(name)
        values.append(value.float())

    for k, impact in enumerate(IMPACT_TYPES):
        total_use = design["total_available"][:, k]
        polygon_use = design["usable"] & (design["impact_index"] == k)
        t = total[:, total_use, k]
        p = polygon[:, polygon_use]
        if t.shape[1] == 0 or p.shape[1] == 0:
            raise RuntimeError(f"empty Phase24 {impact} channel")
        for domain, x in (("total", t), ("poly", p)):
            add(f"{impact}_{domain}_zero", (x == 0).float().mean(1))
            add(f"{impact}_{domain}_one", (x == 1).float().mean(1))
            add(f"{impact}_{domain}_le5", (x <= 5).float().mean(1))
            add(f"{impact}_{domain}_logmean", torch.log(x + 10).mean(1))
            add(f"{impact}_{domain}_logvar",
                torch.log(x + 10).var(1, unbiased=False))

        event_zero, event_low, event_var, event_discord = [], [], [], []
        for columns in design["eligible"][impact]:
            x = polygon[:, columns]
            zero = x == 0
            event_zero.append(zero.float().mean(1))
            event_low.append((x <= 5).float().mean(1))
            event_var.append(torch.log(x + 10).var(1, unbiased=False))
            left, right = torch.triu_indices(len(columns), len(columns), offset=1)
            event_discord.append((zero[:, left] ^ zero[:, right]).float().mean(1))
        if not event_var:
            raise RuntimeError(f"no multi-polygon {impact} events")
        for label, rows in (("event_zero", event_zero),
                            ("event_le5", event_low),
                            ("event_logvar", event_var),
                            ("event_zero_discord", event_discord)):
            matrix = torch.stack(rows, 1)
            add(f"{impact}_{label}_mean", matrix.mean(1))
            add(f"{impact}_{label}_sd", matrix.std(1, unbiased=False))
            if label == "event_logvar":
                impact_event_logvar.append(matrix.mean(1))

        for size_bin in range(4):
            use = polygon_use & (design["size_bin"] == size_bin)
            x = polygon[:, use]
            if x.shape[1] == 0:
                raise RuntimeError(f"empty {impact} size bin {size_bin}")
            add(f"{impact}_size{size_bin}_zero", (x == 0).float().mean(1))
            add(f"{impact}_size{size_bin}_logvar",
                torch.log(x + 10).var(1, unbiased=False))

        summed = torch.zeros(len(total), total.shape[1], dtype=polygon.dtype)
        selected_polygon = torch.where(polygon_use)[0]
        summed.index_add_(1, design["event_index"][selected_polygon], p)
        gap = torch.log(total[:, total_use, k] + 10) \
            - torch.log(summed[:, total_use] + 10)
        add(f"{impact}_total_polygon_gap_mean", gap.mean(1))
        add(f"{impact}_total_polygon_gap_sd", gap.std(1, unbiased=False))

    add("impact_equal_event_logvar_mean",
        torch.stack(impact_event_logvar, 1).mean(1))

    for left in range(len(IMPACT_TYPES)):
        for right in range(left + 1, len(IMPACT_TYPES)):
            available = (design["total_available"][:, left]
                         & design["total_available"][:, right])
            if int(available.sum()) < 3:
                raise RuntimeError("too few paired impact totals")
            x, y = total[:, available, left], total[:, available, right]
            lx, ly = torch.log(x + 10), torch.log(y + 10)
            label = f"{IMPACT_TYPES[left]}_{IMPACT_TYPES[right]}"
            add(label + "_total_logcorr", _row_correlation(lx, ly))
            add(label + "_total_bothzero",
                ((x == 0) & (y == 0)).float().mean(1))
            add(label + "_total_zero_discord",
                ((x == 0) ^ (y == 0)).float().mean(1))
            add(label + "_total_logdiff_sd",
                (lx - ly).std(1, unbiased=False))

    result = torch.stack(values, 1)
    if not torch.isfinite(result).all():
        raise RuntimeError("non-finite Phase24 joint-impact summaries")
    return result.numpy(), names


def fit_screen(target: np.ndarray, summary: np.ndarray, split_seed: int,
               trees: int = 384):
    rng = np.random.default_rng(split_seed)
    permutation = rng.permutation(len(target))
    split = int(.75 * len(target))
    fit, validation = permutation[:split], permutation[split:]
    if len(validation) < 8:
        raise ValueError("Phase24 screen needs at least 32 simulation rows")
    forest = ExtraTreesRegressor(
        n_estimators=trees, min_samples_leaf=max(2, min(8, len(fit) // 24)),
        max_features=.8, n_jobs=-1, random_state=FOREST_SEED)
    forest.fit(summary[fit], target[fit])
    prediction = forest.predict(summary[validation])
    metrics = {}
    parameter_names = ("eta", "sigma_mort", "tau", "sigma_disp",
                       "sigma_build", "rho_cross_impact")
    for column, name in enumerate(parameter_names):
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


def external_score_audit() -> dict:
    event_files = []
    column_union = set()
    for split in ("Train", "Test"):
        for path in sorted((ROOT / "ODDobjects_feather" / split).iterdir()):
            if path.is_file() and not path.name.startswith("."):
                columns = list(pd.read_feather(path).columns)
                column_union.update(columns)
                event_files.append((split, path.name, columns))
    if len(event_files) != EXPECTED_EVENTS:
        raise RuntimeError("external-score audit does not cover 170 events")
    established = {"SHDI", "GNIc"}
    new_named = sorted(
        column for column in column_union
        if re.search(r"INFORM|vulner|coping|govern|regional.*(?:score|index)|HDI",
                     column, re.I) and column not in established)
    wdi = pd.read_csv(WORKSPACE / "ODDRIN/IIDIPUS_Input/"
                      "REDUCED_WB-WorldDevelopment_Indicators.csv", nrows=0)
    non_gdl = pd.read_csv(
        WORKSPACE / "ODDRIN/Demography_Data/SocioEconomic/"
        "NonGlobalDataLab/DemographyDat_nonGDL")
    kummu = WORKSPACE / "ODDRIN/Demography_Data/SocioEconomic/KUMMU"
    inform_files = [str(path.relative_to(WORKSPACE)) for path in
                    (WORKSPACE / "ODDRIN").rglob("*")
                    if path.is_file() and "inform" in path.name.lower()]
    return {
        "decision": "NO_GO_NEW_EXTERNAL_SCORE",
        "event_export_count": len(event_files),
        "event_column_union": sorted(column_union),
        "established_external_covariates": sorted(established),
        "established_covariates_already_parameterized_in_student_baseline": [
            "b_SHDI", "b_GNIc"],
        "new_named_score_columns": new_named,
        "reduced_wdi_columns": list(wdi.columns),
        "reduced_wdi_is_indicator_catalog_not_regional_values": True,
        "non_global_data_lab_rows": int(len(non_gdl)),
        "kummu_file_count": sum(path.is_file() for path in kummu.rglob("*")),
        "inform_named_files": inform_files,
        "inform_data_file_present": any(
            Path(path).suffix.lower() not in {".r", ".py", ".md"}
            for path in inform_files),
        "reason": ("SHDI and GNIc cover the panel but are already fitted by "
                   "the baseline; no additional frozen regional score/value "
                   "table is local, so an anchor must not be invented."),
    }


def run(args) -> dict:
    started = time.time()
    production = not args.smoke
    if production:
        if (args.rows, args.control_rows, args.device) != (
                ROWS, CONTROL_ROWS, "cuda"):
            raise ValueError("production is frozen at 2048/256 rows on CUDA")
        if not torch.cuda.is_available():
            raise RuntimeError("Phase24 production requires CUDA")
    else:
        if args.rows < 32 or args.control_rows < 4:
            raise ValueError("smoke needs at least 32/4 rows")

    events, redacted_provenance = load_redacted_events(args.redacted_design)
    multi, availability, multi_provenance = load_redacted_multi(events)
    simulator = JointNuggetMultiTSimulator(
        events, multi, device=args.device)
    design = make_design(events, multi, availability, simulator)

    torch.manual_seed(THETA_SEED)
    theta = JointNuggetMultiTPrior().sample(args.rows)
    # Uniform support coverage is a recovery diagnostic, not the shrink prior.
    eta_generator = torch.Generator().manual_seed(THETA_SEED + 1)
    theta[:, ETA_INDEX] = torch.rand(args.rows, generator=eta_generator)
    simulated = simulator.simulate(
        theta, subset="Train", seed=SIM_SEED, log_scale=False)
    summary, names = make_summaries(
        simulated["total"], simulated["poly"], design)
    target = theta[:, [ETA_INDEX, 0, 1, 12, 13, 14]].numpy()
    trees = 384 if production else 64
    forest, recovery = fit_screen(target, summary, SPLIT_SEED, trees=trees)
    repeated = []
    for repeat in range(5 if production else 2):
        _, result = fit_screen(
            target, summary, SPLIT_SEED + 10_003 * repeat, trees=trees)
        repeated.append(result["parameters"])

    torch.manual_seed(CONTROL_THETA_SEED)
    base = MultiTPrior().sample(args.control_rows)
    predictions, ladder_summaries, ladder_hashes = [], [], []
    for eta in LADDER:
        control = torch.cat(
            [base, torch.full((args.control_rows, 1), eta)], 1)
        draw = simulator.simulate(
            control, subset="Train", seed=CONTROL_SIM_SEED, log_scale=False)
        features, check_names = make_summaries(draw["total"], draw["poly"], design)
        if check_names != names:
            raise AssertionError("Phase24 ladder summary schema changed")
        ladder_summaries.append(features)
        predictions.append(float(forest.predict(features)[:, 0].mean()))
        ladder_hashes.append({
            "eta": eta, "total_sha256": _array_sha(draw["total"].numpy()),
            "polygon_sha256": _array_sha(draw["poly"].numpy()),
            "summary_sha256": _array_sha(features),
        })

    target_name = "impact_equal_event_logvar_mean"
    target_column = names.index(target_name)
    null = ladder_summaries[0][:, target_column]
    half = ladder_summaries[3][:, target_column]
    target_effect = float((half.mean() - null.mean()) / max(null.std(), 1e-6))
    parameters = recovery["parameters"]
    eta_repeats = [row["eta"] for row in repeated]
    gates = {
        "eta_correlation_at_least_0.60": parameters["eta"]["correlation"] >= .60,
        "eta_slope_at_least_0.30": parameters["eta"]["slope"] >= .30,
        "five_split_eta_correlation_min_0.55": len(eta_repeats) == 5 and min(
            row["correlation"] for row in eta_repeats) >= .55,
        "five_split_eta_slope_min_0.25": len(eta_repeats) == 5 and min(
            row["slope"] for row in eta_repeats) >= .25,
        "tau_correlation_at_least_0.40": parameters["tau"]["correlation"] >= .40,
        "cross_impact_rho_correlation_at_least_0.40": parameters[
            "rho_cross_impact"]["correlation"] >= .40,
        "null_mean_at_most_0.15": predictions[0] <= .15,
        "eta_half_minus_null_at_least_0.20": predictions[3] - predictions[0] >= .20,
        "eta_075_minus_null_at_least_0.20": predictions[-1] - predictions[0] >= .20,
        "fixed_ladder_monotone_tolerance_0.02": bool(
            np.all(np.diff(predictions) >= -.02)),
        "predeclared_dependence_shift_abs_at_least_0.50_sd": abs(target_effect) >= .50,
    }
    passed = bool(production and all(gates.values()))
    sources = {
        "npe_oddrin/jointnugget24.py": ROOT / "npe_oddrin/jointnugget24.py",
        "scripts/phase24_joint_nugget_screen.py": Path(__file__).resolve(),
        "npe_oddrin/multisim.py": ROOT / "npe_oddrin/multisim.py",
        "npe_oddrin/simulator.py": ROOT / "npe_oddrin/simulator.py",
        "npe_oddrin/grf.py": ROOT / "npe_oddrin/grf.py",
        "npe_oddrin/data.py": ROOT / "npe_oddrin/data.py",
        "npe_oddrin/priors.py": ROOT / "npe_oddrin/priors.py",
        "npe_oddrin/config.py": ROOT / "npe_oddrin/config.py",
        "PHASE17_EXPERIMENT_REGISTRY.md": ROOT / "PHASE17_EXPERIMENT_REGISTRY.md",
    }
    report = {
        "schema": SCHEMA, "mode": "production" if production else "smoke",
        "decision": "GO" if passed else ("NO_GO" if production else "SMOKE_ONLY"),
        "production_bank_authorized": passed,
        "rows": args.rows, "control_rows_per_level": args.control_rows,
        "mechanism": ("variance-preserving iid cell fraction in all three "
                      "cross-correlated local fields"),
        "parameter": {"name": "eta", "support": [0, 1],
                      "prior_if_authorized": "Beta(1,4); sensitivity Beta(1,9)",
                      "exact_joint_student_t_null": 0.0},
        "recovery": recovery, "repeated_split_recovery": repeated,
        "fixed_ladder_eta": list(LADDER),
        "fixed_ladder_prediction_mean": predictions,
        "fixed_ladder_artifacts": ladder_hashes,
        "predeclared_dependence_summary": target_name,
        "eta_half_minus_null_dependence_shift_in_null_sd": target_effect,
        "summary_names": names, "gates": gates,
        "design": {
            "train_events": EXPECTED_TRAIN,
            "train_cell_aligned_events": int(design["aligned_event"].sum()),
            "unaligned_event_polygons_excluded": True,
            "train_total_availability": {
                impact: int(design["total_available"][:, k].sum())
                for k, impact in enumerate(IMPACT_TYPES)},
            "train_usable_polygons": {
                impact: int((design["usable"]
                             & (design["impact_index"] == k)).sum())
                for k, impact in enumerate(IMPACT_TYPES)},
            "train_multi_polygon_events": {
                impact: len(design["eligible"][impact]) for impact in IMPACT_TYPES},
            "event_meta_path": str(EVENT_META.resolve()),
            "event_meta_sha256": _sha(EVENT_META),
        },
        "external_regional_score_audit": external_score_audit(),
        "outcome_firewall": {
            "outcome_bearing_event_cache_deserialized": False,
            "redacted_event_design_only": redacted_provenance,
            "multivariate_design": multi_provenance,
            "numeric_train_outcomes_referenced": False,
            "numeric_test_outcomes_referenced": False,
            "simulation_summaries_use_only_fresh_counts": True,
        },
        "seeds": {"theta": THETA_SEED, "simulation": SIM_SEED,
                  "split": SPLIT_SEED, "forest": FOREST_SEED,
                  "control_theta": CONTROL_THETA_SEED,
                  "control_simulation": CONTROL_SIM_SEED},
        "environment": {"python": sys.version, "platform": platform.platform(),
                        "torch": torch.__version__, "numpy": np.__version__,
                        "sklearn": sklearn.__version__, "device": str(simulator.device),
                        "cuda": torch.version.cuda,
                        "gpu": torch.cuda.get_device_name(simulator.device)
                        if simulator.device.type == "cuda" else None},
        "source_sha256": {name: _sha(path) for name, path in sources.items()},
        "elapsed_seconds": time.time() - started,
        "interpretation": (
            "Simulation-only identifiability screen. GO would authorize only a "
            "separately reviewed joint-impact bank/NPE; NO_GO does not establish "
            "that the physical field has no nugget. SMOKE_ONLY can never authorize "
            "production."),
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=ROWS)
    parser.add_argument("--control-rows", type=int, default=CONTROL_ROWS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--redacted-design", type=Path, default=DEFAULT_REDACTED)
    parser.add_argument("--output", type=Path,
                        default=OUTPUT_DIR / "phase24_joint_nugget_identifiability.json")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    report = run(args)
    _atomic_json(args.output, report)
    print(json.dumps({"decision": report["decision"],
                      "eta_recovery": report["recovery"]["parameters"]["eta"],
                      "ladder": report["fixed_ladder_prediction_mean"],
                      "output": str(args.output.resolve())}, indent=2))
    if not args.smoke and report["decision"] != "GO":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
