#!/usr/bin/env python3
"""Simulation-only identifiability screen for partial cross-hazard sharing."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import sklearn
import torch
from sklearn.ensemble import ExtraTreesRegressor

from npe_oddrin.config import MMI_THRESHOLD, OUTPUT_DIR
from npe_oddrin.data import load_events_cached
from npe_oddrin.hazardshare17 import (HazardSharePrior,
                                      HazardShareStudentTSimulator)
from npe_oddrin.robust_sim import StudentTPrior


ROWS = 2_048
CONTROLS = 256
THETA_SEED = 17_330_001
SIM_SEED = 17_330_101
SPLIT_SEED = 17_330_201
FOREST_SEED = 17_330_301
CONTROL_THETA_SEED = 17_330_401
CONTROL_SIM_SEED = 17_330_501


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _redact(events):
    result = copy.deepcopy(events)
    for event in result:
        event.total_mort = float("nan")
        event.poly_obs = torch.full_like(event.poly_obs, torch.nan)
    return result


def _design(events, simulator):
    selected = [e for e in events if e.flag == "Train"]
    event_hazards = torch.tensor([e.n_haz for e in selected])
    event_index = simulator.poly_event_index("Train")
    empty = simulator.poly_empty_mask("Train")
    footprint = []
    for event in selected:
        above = ((~torch.isnan(event.haz_mmi)) &
                 (torch.nan_to_num(event.haz_mmi) >= MMI_THRESHOLD)).sum(1)
        for cells in event.poly_cell_idx:
            footprint.append(float(above[cells].float().mean()) if len(cells) else 0.)
    footprint = torch.tensor(footprint)
    nonempty_multi = (~empty) & (event_hazards[event_index] >= 2)
    cuts = torch.quantile(footprint[nonempty_multi], torch.tensor([.33, .67]))
    return {"event_hazards": event_hazards, "event_index": event_index,
            "empty": empty, "footprint": footprint,
            "footprint_bin": torch.bucketize(footprint, cuts)}


def _summaries(total, polygon, design):
    total, polygon = total.float(), polygon.float()
    values, names = [], []

    def add(name, value):
        names.append(name); values.append(value.float())

    event_hazards = design["event_hazards"]
    polygon_hazards = event_hazards[design["event_index"]]
    nonempty = ~design["empty"]
    groups = (("h1", event_hazards == 1, polygon_hazards == 1),
              ("h2", event_hazards == 2, polygon_hazards == 2),
              ("h3plus", event_hazards >= 3, polygon_hazards >= 3))
    for name, event_use, polygon_use in groups:
        for domain, x in (("total", total[:, event_use]),
                          ("poly", polygon[:, polygon_use & nonempty])):
            add(f"{name}_{domain}_zero", (x == 0).float().mean(1))
            add(f"{name}_{domain}_le5", (x <= 5).float().mean(1))
            add(f"{name}_{domain}_logmean", torch.log(x + 10).mean(1))
            add(f"{name}_{domain}_logvar", torch.log(x + 10).var(1, unbiased=False))

    multi_event_zero, multi_event_low, multi_event_var = [], [], []
    for event in torch.where(event_hazards >= 2)[0]:
        use = (design["event_index"] == event) & nonempty
        if use.sum() < 2:
            continue
        x = polygon[:, use]
        multi_event_zero.append((x == 0).float().mean(1))
        multi_event_low.append((x <= 5).float().mean(1))
        multi_event_var.append(torch.log(x + 10).var(1, unbiased=False))
    for label, rows in (("multi_event_zero", multi_event_zero),
                        ("multi_event_le5", multi_event_low),
                        ("multi_event_logvar", multi_event_var)):
        matrix = torch.stack(rows, 1)
        add(label + "_mean", matrix.mean(1))
        add(label + "_sd", matrix.std(1, unbiased=False))

    multi = nonempty & (polygon_hazards >= 2)
    for footprint_bin in range(3):
        x = polygon[:, multi & (design["footprint_bin"] == footprint_bin)]
        add(f"footprint{footprint_bin}_zero", (x == 0).float().mean(1))
        add(f"footprint{footprint_bin}_le5", (x <= 5).float().mean(1))
        add(f"footprint{footprint_bin}_logvar",
            torch.log(x + 10).var(1, unbiased=False))

    summed = torch.zeros_like(total)
    summed.index_add_(1, design["event_index"], polygon)
    gap = torch.log(total + 10) - torch.log(summed + 10)
    multi_event = event_hazards >= 2
    add("multi_total_polygon_gap_mean", gap[:, multi_event].mean(1))
    add("multi_total_polygon_gap_sd",
        gap[:, multi_event].std(1, unbiased=False))
    result = torch.stack(values, 1)
    if not torch.isfinite(result).all():
        raise RuntimeError("non-finite hazard-share summaries")
    return result.numpy(), names


def _fit(target, summary, split_seed):
    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(len(target)); split = int(.75 * len(target))
    fit, validation = perm[:split], perm[split:]
    forest = ExtraTreesRegressor(n_estimators=384, min_samples_leaf=8,
                                 max_features=.8, n_jobs=-1,
                                 random_state=FOREST_SEED)
    forest.fit(summary[fit], target[fit])
    pred = forest.predict(summary[validation])
    metric = {}
    for column, name in enumerate(("delta", "sigma", "tau")):
        truth, estimate = target[validation, column], pred[:, column]
        metric[name] = {"correlation": float(np.corrcoef(truth, estimate)[0, 1]),
                        "slope": float(np.polyfit(truth, estimate, 1)[0])}
    return forest, {"parameters": metric, "fit_rows": len(fit),
                    "validation_rows": len(validation),
                    "fit_index_sha256": hashlib.sha256(fit.tobytes()).hexdigest(),
                    "validation_index_sha256": hashlib.sha256(
                        validation.tobytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=ROWS)
    parser.add_argument("--control-rows", type=int, default=CONTROLS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path,
                        default=OUTPUT_DIR / "phase17_hazardshare_identifiability.json")
    args = parser.parse_args()
    if (args.rows, args.control_rows, args.device) != (ROWS, CONTROLS, "cuda"):
        raise ValueError("frozen screen requires 2048/256 rows on CUDA")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    outcomes = load_events_cached(); events = _redact(outcomes)
    simulator = HazardShareStudentTSimulator(events, device="cuda")
    design = _design(events, simulator)
    if int((design["event_hazards"] >= 2).sum()) != 36:
        raise RuntimeError("multi-hazard design count changed")

    torch.manual_seed(THETA_SEED)
    theta = HazardSharePrior().sample(ROWS)
    delta_gen = torch.Generator().manual_seed(THETA_SEED + 1)
    delta = torch.rand(ROWS, generator=delta_gen)
    theta[:, 13] = 1 - delta
    sim = simulator.simulate(theta, subset="Train", seed=SIM_SEED,
                             log_scale=False)
    summary, names = _summaries(sim["total"], sim["poly"], design)
    target = torch.stack([delta, theta[:, 0], theta[:, 1]], 1).numpy()
    forest, recovery = _fit(target, summary, SPLIT_SEED)
    repeats = [_fit(target, summary, SPLIT_SEED + 10_003 * r)[1]["parameters"]
               for r in range(5)]

    torch.manual_seed(CONTROL_THETA_SEED)
    base = StudentTPrior().sample(CONTROLS)
    ladder_delta = [0., .25, .5, 1.]
    predictions, ladder_features = [], []
    for d in ladder_delta:
        control = torch.cat([base, torch.full((CONTROLS, 1), 1 - d)], 1)
        draw = simulator.simulate(control, subset="Train", seed=CONTROL_SIM_SEED,
                                  log_scale=False)
        features, _ = _summaries(draw["total"], draw["poly"], design)
        ladder_features.append(features)
        predictions.append(float(forest.predict(features)[:, 0].mean()))
    parameter = recovery["parameters"]
    delta_repeats = [row["delta"] for row in repeats]
    dependence_name = "multi_event_zero_mean"
    dependence_column = names.index(dependence_name)
    dependence_null_mean = float(
        ladder_features[0][:, dependence_column].mean())
    dependence_null_sd = float(
        ladder_features[0][:, dependence_column].std())
    dependence_half_mean = float(
        ladder_features[2][:, dependence_column].mean())
    dependence_effect = float(
        (dependence_half_mean - dependence_null_mean) /
        max(dependence_null_sd, 1e-6))
    gates = {
        "delta_correlation_at_least_0.60": parameter["delta"]["correlation"] >= .60,
        "delta_slope_at_least_0.30": parameter["delta"]["slope"] >= .30,
        "five_split_correlation_min_0.55": min(
            row["correlation"] for row in delta_repeats) >= .55,
        "five_split_slope_min_0.25": min(
            row["slope"] for row in delta_repeats) >= .25,
        "sigma_correlation_at_least_0.40": parameter["sigma"]["correlation"] >= .40,
        "tau_correlation_at_least_0.40": parameter["tau"]["correlation"] >= .40,
        "shared_null_mean_at_most_0.15": predictions[0] <= .15,
        "delta_half_minus_null_at_least_0.20": predictions[2] - predictions[0] >= .20,
        "ladder_monotone_tolerance_0.02": bool(np.all(np.diff(predictions) >= -.02)),
        "predeclared_dependence_shift_abs_at_least_0.50_sd": (
            abs(dependence_effect) >= .50),
    }
    passed = bool(all(gates.values()))
    root = Path(__file__).resolve().parents[1]
    report = {
        "schema": "phase17-hazardshare-identifiability-v1",
        "decision": "GO" if passed else "NO_GO",
        "production_bank_authorized": passed, "gates": gates,
        "recovery": recovery, "repeated_split_recovery": repeats,
        "fixed_ladder_delta": ladder_delta,
        "fixed_ladder_phi": [1 - x for x in ladder_delta],
        "fixed_ladder_prediction_mean": predictions,
        "predeclared_dependence_summary": dependence_name,
        "predeclared_dependence_null_mean": dependence_null_mean,
        "predeclared_dependence_null_sd": dependence_null_sd,
        "predeclared_dependence_delta_half_mean": dependence_half_mean,
        "delta_half_minus_null_dependence_shift_in_null_sd": dependence_effect,
        "summary_names": names,
        "design": {"train_events": 113, "multi_hazard_train_events": 36,
                   "multi_hazard_all_events": sum(e.n_haz >= 2 for e in events),
                   "hazard_count_distribution": {
                       str(int(k)): int(v) for k, v in zip(
                           *torch.unique(design["event_hazards"], return_counts=True))}},
        "seeds": {"theta": THETA_SEED, "simulation": SIM_SEED,
                  "split": SPLIT_SEED, "forest": FOREST_SEED,
                  "control_theta": CONTROL_THETA_SEED,
                  "control_simulation": CONTROL_SIM_SEED},
        "outcome_provenance": {"outcome_objects_deserialized": True,
                               "design_outcomes_redacted": True,
                               "numeric_train_outcomes_referenced": False,
                               "numeric_test_outcomes_referenced": False},
        "environment": {"torch": torch.__version__, "numpy": np.__version__,
                        "sklearn": sklearn.__version__, "cuda": torch.version.cuda,
                        "gpu": torch.cuda.get_device_name(simulator.device)},
        "source_sha256": {
            "hazardshare17.py": _sha(root / "npe_oddrin/hazardshare17.py"),
            "phase17_hazardshare_screen.py": _sha(Path(__file__)),
            "simulator.py": _sha(root / "npe_oddrin/simulator.py"),
            "robust_sim.py": _sha(root / "npe_oddrin/robust_sim.py"),
            "grf.py": _sha(root / "npe_oddrin/grf.py"),
            "priors.py": _sha(root / "npe_oddrin/priors.py"),
            "config.py": _sha(root / "npe_oddrin/config.py"),
            "data.py": _sha(root / "npe_oddrin/data.py"),
            "registry": _sha(root / "PHASE17_EXPERIMENT_REGISTRY.md")},
        "interpretation": ("Simulation-only mortality identifiability screen. "
                           "NO_GO forbids inference; it does not prove hazards "
                           "are physically fully shared.")}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(json.dumps({"decision": report["decision"],
                      "recovery": recovery["parameters"],
                      "ladder": predictions, "output": str(args.output)}, indent=2))
    raise SystemExit(0 if passed else 2)


if __name__ == "__main__":
    main()
