#!/usr/bin/env python3
"""Fail-closed identifiability screen for the variance-preserving GRF nugget.

This is deliberately cheaper than a 61,440-row bank and NPE.  It asks whether
eta can be recovered at all from train-design mortality totals/polygons using
engineered covariance/zero-discordance summaries.  No real outcome value is
read or scored.  A failed screen exits 2 and forbids production-bank training.
"""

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

from npe_oddrin.config import OUTPUT_DIR
from npe_oddrin.data import load_events_cached
from npe_oddrin.nugget17 import NuggetPrior, NuggetStudentTSimulator
from npe_oddrin.robust_sim import StudentTPrior


SCHEMA = "phase17-nugget-identifiability-v1"
THETA_SEED = 17_320_001
SIM_SEED = 17_320_101
SPLIT_SEED = 17_320_201
FOREST_SEED = 17_320_301
CONTROL_THETA_SEED = 17_320_401
CONTROL_SIM_SEED = 17_320_501


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _redact(events):
    design = copy.deepcopy(events)
    for event in design:
        event.total_mort = float("nan")
        event.poly_obs = torch.full_like(event.poly_obs, torch.nan)
    return design


def _design(events, simulator):
    selected = [event for event in events if event.flag == "Train"]
    event_index = simulator.poly_event_index("Train")
    empty = simulator.poly_empty_mask("Train")
    sizes = torch.cat([torch.tensor([len(idx) for idx in event.poly_cell_idx])
                       for event in selected])
    nonempty = ~empty
    positive_size = sizes[nonempty].to(torch.float32)
    q = torch.quantile(positive_size, torch.tensor([.25, .5, .75]))
    size_bin = torch.bucketize(sizes.to(torch.float32), q)

    eligible = []
    nested_child, nested_parent = [], []
    offset = 0
    for event_position, event in enumerate(selected):
        cols = torch.where((event_index == event_position) & nonempty)[0]
        if len(cols) >= 2:
            eligible.append((event_position, cols))
        cell_sets = [set(index.tolist()) for index in event.poly_cell_idx]
        for child in range(event.n_poly):
            if not cell_sets[child]:
                continue
            for parent in range(event.n_poly):
                if child != parent and cell_sets[child] < cell_sets[parent]:
                    nested_child.append(offset + child)
                    nested_parent.append(offset + parent)
        offset += event.n_poly
    return {"event_index": event_index, "empty": empty, "nonempty": nonempty,
            "sizes": sizes, "size_bin": size_bin, "eligible": eligible,
            "nested_child": torch.tensor(nested_child, dtype=torch.long),
            "nested_parent": torch.tensor(nested_parent, dtype=torch.long)}


def _summaries(total: torch.Tensor, poly: torch.Tensor, design: dict
               ) -> tuple[np.ndarray, list[str]]:
    """Covariance-shape summaries; inputs are raw integer-valued counts."""
    total = total.to(torch.float32)
    poly = poly.to(torch.float32)
    nonempty = design["nonempty"]
    p = poly[:, nonempty]
    values, names = [], []

    def add(name, value):
        names.append(name)
        values.append(value.to(torch.float32))

    for label, x in (("total", total), ("poly", p)):
        add(f"{label}_zero", (x == 0).float().mean(1))
        add(f"{label}_one", (x == 1).float().mean(1))
        add(f"{label}_le5", (x <= 5).float().mean(1))
        add(f"{label}_log_mean", torch.log(x + 10).mean(1))
        add(f"{label}_log_var", torch.log(x + 10).var(1, unbiased=False))

    event_zero, event_low, event_var, pair_both_zero, pair_discord = [], [], [], [], []
    for _, cols in design["eligible"]:
        x = poly[:, cols]
        z = x == 0
        event_zero.append(z.float().mean(1))
        event_low.append((x <= 5).float().mean(1))
        event_var.append(torch.log(x + 10).var(1, unbiased=False))
        left, right = torch.triu_indices(len(cols), len(cols), offset=1)
        pair_both_zero.append((z[:, left] & z[:, right]).float().mean(1))
        pair_discord.append((z[:, left] ^ z[:, right]).float().mean(1))
    for label, rows in (("event_zero", event_zero), ("event_le5", event_low),
                        ("event_logvar", event_var),
                        ("pair_both_zero", pair_both_zero),
                        ("pair_zero_discord", pair_discord)):
        matrix = torch.stack(rows, 1)
        add(f"{label}_mean", matrix.mean(1))
        add(f"{label}_sd", matrix.std(1, unbiased=False))

    for size_bin in range(4):
        use = design["nonempty"] & (design["size_bin"] == size_bin)
        x = poly[:, use]
        add(f"size{size_bin}_zero", (x == 0).float().mean(1))
        add(f"size{size_bin}_logvar", torch.log(x + 10).var(1, unbiased=False))

    child, parent = design["nested_child"], design["nested_parent"]
    if len(child):
        c, q = poly[:, child], poly[:, parent]
        add("nested_child_zero_parent_positive", ((c == 0) & (q > 0)).float().mean(1))
        add("nested_log_gap", (torch.log(q + 10) - torch.log(c + 10)).mean(1))

    # Polygon sums are reporting-layout summaries, not assumed physical totals;
    # their residual distribution can still carry information about clustering.
    summed = torch.zeros_like(total)
    summed.index_add_(1, design["event_index"], poly)
    gap = torch.log(total + 10) - torch.log(summed + 10)
    add("total_polygon_log_gap_mean", gap.mean(1))
    add("total_polygon_log_gap_sd", gap.std(1, unbiased=False))
    result = torch.stack(values, 1)
    if not torch.isfinite(result).all():
        raise RuntimeError("non-finite nugget screen summaries")
    return result.numpy(), names


def _fit_screen(target: np.ndarray, summary: np.ndarray, *, split_seed: int):
    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(len(target))
    split = int(.75 * len(target))
    fit, validation = perm[:split], perm[split:]
    forest = ExtraTreesRegressor(n_estimators=384, min_samples_leaf=8,
                                 max_features=.8, n_jobs=-1,
                                 random_state=FOREST_SEED)
    forest.fit(summary[fit], target[fit])
    pred = forest.predict(summary[validation])
    metrics = {}
    for column, name in enumerate(("eta", "sigma", "tau")):
        truth = target[validation, column]
        estimate = pred[:, column]
        metrics[name] = {
            "correlation": float(np.corrcoef(truth, estimate)[0, 1]),
            "slope": float(np.polyfit(truth, estimate, 1)[0])}
    return forest, {"fit_rows": len(fit), "validation_rows": len(validation),
                    "parameters": metrics,
                    "fit_index_sha256": hashlib.sha256(fit.tobytes()).hexdigest(),
                    "validation_index_sha256": hashlib.sha256(validation.tobytes()).hexdigest()}


def _design_hash(events) -> str:
    digest = hashlib.sha256()
    for event in events:
        digest.update(json.dumps({"id": int(event.event_id), "name": event.name,
                                  "flag": event.flag, "nrow": int(event.nrow),
                                  "ncol": int(event.ncol)}, sort_keys=True).encode())
        for value in (event.pop, event.covs, event.haz_mmi, event.night,
                      event.first_haz, event.first_haz_night,
                      event.exposed_idx, event.poly_empty):
            array = value.detach().cpu().contiguous().numpy()
            digest.update(array.dtype.str.encode())
            digest.update(json.dumps(array.shape).encode())
            digest.update(memoryview(array).cast("B"))
        for index in event.poly_cell_idx:
            array = index.detach().cpu().contiguous().numpy()
            digest.update(json.dumps(array.shape).encode())
            digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=2_048)
    parser.add_argument("--control-rows", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path,
                        default=OUTPUT_DIR / "phase17_nugget_identifiability.json")
    args = parser.parse_args()
    if args.rows != 2_048 or args.control_rows != 256 or args.device != "cuda":
        raise ValueError("production screen is frozen at 2,048/256 rows on CUDA")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    outcome_events = load_events_cached()
    events = _redact(outcome_events)
    simulator = NuggetStudentTSimulator(events, device=args.device)
    design = _design(events, simulator)
    torch.manual_seed(THETA_SEED)
    theta = NuggetPrior().sample(args.rows)
    # Cover the support uniformly for the diagnostic regression rather than
    # letting the shrink prior make high eta rare.
    eta_generator = torch.Generator().manual_seed(THETA_SEED + 1)
    theta[:, 13] = torch.rand(args.rows, generator=eta_generator)
    simulated = simulator.simulate(theta, subset="Train", seed=SIM_SEED,
                                   log_scale=False)
    summary, names = _summaries(simulated["total"], simulated["poly"], design)
    target = theta[:, [13, 0, 1]].numpy()
    forest, recovery = _fit_screen(target, summary, split_seed=SPLIT_SEED)
    repeated_recovery = []
    for repeat in range(5):
        _, check = _fit_screen(target, summary,
                               split_seed=SPLIT_SEED + 10_003 * repeat)
        repeated_recovery.append(check["parameters"])

    torch.manual_seed(CONTROL_THETA_SEED)
    base = StudentTPrior().sample(args.control_rows)
    ladder = [0.0, .1, .25, .5, .75]
    ladder_prediction, ladder_summary = [], []
    for eta in ladder:
        control_theta = torch.cat(
            [base, torch.full((args.control_rows, 1), eta)], 1)
        control_sim = simulator.simulate(
            control_theta, subset="Train", seed=CONTROL_SIM_SEED,
            log_scale=False)
        control_summary, _ = _summaries(
            control_sim["total"], control_sim["poly"], design)
        ladder_summary.append(control_summary)
        ladder_prediction.append(float(forest.predict(control_summary)[:, 0].mean()))
    null_summary, high_summary = ladder_summary[0], ladder_summary[3]
    null_mean = ladder_prediction[0]
    separation = ladder_prediction[3] - ladder_prediction[0]
    effect = ((high_summary.mean(0) - null_summary.mean(0)) /
              np.maximum(null_summary.std(0), 1e-6))

    eta_repeats = [row["eta"] for row in repeated_recovery]
    nuisance = recovery["parameters"]
    monotone = bool(np.all(np.diff(ladder_prediction) >= -0.02))
    gates = {
        "eta_correlation_at_least_0.60": nuisance["eta"]["correlation"] >= .60,
        "eta_slope_at_least_0.30": nuisance["eta"]["slope"] >= .30,
        "five_split_eta_correlation_min_0.55": min(
            row["correlation"] for row in eta_repeats) >= .55,
        "five_split_eta_slope_min_0.25": min(
            row["slope"] for row in eta_repeats) >= .25,
        "sigma_correlation_at_least_0.40": nuisance["sigma"]["correlation"] >= .40,
        "tau_correlation_at_least_0.40": nuisance["tau"]["correlation"] >= .40,
        "null_mean_at_most_0.15": null_mean <= .15,
        "eta_half_minus_null_at_least_0.20": separation >= .20,
        "fixed_ladder_prediction_monotone_tolerance_0.02": monotone,
        "eta_075_minus_null_at_least_0.20": (
            ladder_prediction[-1] - ladder_prediction[0]) >= .20,
    }
    passed = bool(all(gates.values()))
    root = Path(__file__).resolve().parents[1]
    report = {
        "schema": SCHEMA, "decision": "GO" if passed else "NO_GO",
        "production_bank_authorized": passed,
        "rows": args.rows, "control_rows_per_level": args.control_rows,
        "prior_if_authorized": "eta ~ Beta(1,4); sensitivity Beta(1,9)",
        "recovery": recovery, "repeated_split_recovery": repeated_recovery,
        "control_ladder_eta": ladder,
        "control_ladder_prediction_mean": ladder_prediction,
        "control_null_prediction_mean": null_mean,
        "control_eta_half_prediction_mean": ladder_prediction[3],
        "control_separation": separation, "gates": gates,
        "summary_names": names,
        "eta_half_minus_null_effect_in_null_sd": dict(zip(names, effect.tolist())),
        "design": {"train_events": sum(e.flag == "Train" for e in events),
                   "train_polygons": int(len(design["empty"])),
                   "nonempty_polygons": int(design["nonempty"].sum()),
                   "multi_nonempty_events": len(design["eligible"]),
                   "strict_nested_pairs": int(len(design["nested_child"])),
                   "outcome_excluded_design_sha256": _design_hash(events)},
        "seeds": {"theta": THETA_SEED, "simulation": SIM_SEED,
                  "split": SPLIT_SEED, "forest": FOREST_SEED,
                  "control_theta": CONTROL_THETA_SEED,
                  "control_simulation": CONTROL_SIM_SEED},
        "outcome_provenance": {
            "legacy_outcome_objects_deserialized": True,
            "design_outcomes_redacted_before_use": True,
            "numeric_train_outcomes_referenced": False,
            "numeric_test_outcomes_referenced": False},
        "environment": {"torch": torch.__version__, "cuda": torch.version.cuda,
                        "numpy": np.__version__, "sklearn": sklearn.__version__,
                        "device": str(simulator.device),
                        "gpu": torch.cuda.get_device_name(simulator.device)},
        "source_sha256": {
            "nugget17.py": _sha(root / "npe_oddrin/nugget17.py"),
            "phase17_nugget_screen.py": _sha(Path(__file__)),
            "robust_sim.py": _sha(root / "npe_oddrin/robust_sim.py"),
            "simulator.py": _sha(root / "npe_oddrin/simulator.py")},
        "interpretation": ("Simulation-only identifiability screen. A NO_GO "
                           "forbids a nugget bank/NPE; it is not evidence that "
                           "the real spatial process has eta=0.")}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(json.dumps({"decision": report["decision"], "recovery": recovery,
                      "null_mean": null_mean, "separation": separation,
                      "output": str(args.output)}, indent=2))
    raise SystemExit(0 if passed else 2)


if __name__ == "__main__":
    main()
