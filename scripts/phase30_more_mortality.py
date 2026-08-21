#!/usr/bin/env python3
"""Queue the remaining coherent mortality-only models stopped at recovery.

This is a thin extension of :mod:`scripts.phase30_eta_models`; it uses the
same CUDA bank/training/firewall/eval17 artifact contract for hazard sharing,
nonlinear MMI, ShakeMap uncertainty, separate tail indices, and the isolated
positive-count polygon reporting product.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import scripts.phase30_eta_models as base
from npe_oddrin.config import CACHE_DIR, UNIFORM_BOUNDS
from npe_oddrin.hazardshare17 import (
    HazardSharePrior, HazardShareStudentTSimulator, hazard_share_bounds)
from npe_oddrin.nonlinear19 import (
    GAMMA_PRIOR_SD, NonlinearMMIStudentTSimulator, truncated_gamma_log_prob)
from npe_oddrin.polyreport28 import (
    PositivePolygonReportingPrior, PositivePolygonReportingStudentSimulator)
from npe_oddrin.priors import Prior
from npe_oddrin.robust_sim import NU_MAX, NU_MIN, StudentTPrior
from npe_oddrin.separate_nu27 import SeparateNuPrior, SeparateNuStudentTSimulator
from npe_oddrin.shakemap25 import (
    ShakeMapUncertaintyPrior, ShakeMapUncertaintyStudentTSimulator,
    shakemap_bounds)
from scripts.phase25_shakemap_screen import load_hazard_sd


BASE_NAMES = [
    "sigma", "tau", "mu", "kappa", "b_PDens", "b_SHDI", "b_GNIc",
    "b_Vs30", "b_EQFreq", "b_night", "b_firsthaz",
    "b_night_x_firsthaz"]


def separate_nu_bounds():
    return {**UNIFORM_BOUNDS, 12: (NU_MIN, NU_MAX), 13: (NU_MIN, NU_MAX)}


def nonlinear_bounds():
    return {**UNIFORM_BOUNDS, 12: (NU_MIN, NU_MAX), 13: (-.5, .5)}


class NonlinearPrior:
    """Student-t prior plus the frozen truncated N(0,.25^2) gamma prior."""

    def __init__(self):
        self.base = StudentTPrior()

    def sample(self, n: int) -> torch.Tensor:
        accepted = []
        remaining = int(n)
        while remaining:
            proposal = torch.randn(max(remaining * 2, 16)) * GAMMA_PRIOR_SD
            chosen = proposal[proposal.abs() <= .5][:remaining]
            accepted.append(chosen)
            remaining -= len(chosen)
        gamma = torch.cat(accepted)[:, None]
        return torch.cat((self.base.sample(n), gamma), 1)

    def log_prob(self, theta: torch.Tensor) -> torch.Tensor:
        if theta.ndim == 1:
            theta = theta[None]
        # The current frozen train-design basis has gamma_max exactly .5.
        simulator_basis = type("Basis", (), {"gamma_max": .5})()
        return (self.base.log_prob(theta[:, :13]).to(theta.device)
                + truncated_gamma_log_prob(theta[:, 13], simulator_basis))


class PositiveReportingAdapter:
    """Give the count-safe Phase28 reporting model the standard sim API."""

    REPORT_OFFSET = 30_710_019

    def __init__(self, events, device="cuda"):
        self.inner = PositivePolygonReportingStudentSimulator(events, device=device)
        self.base = self.inner.base

    @property
    def device(self):
        return self.base.device

    def poly_event_index(self, subset="Train"):
        return self.base.poly_event_index(subset)

    def simulate(self, theta, subset="Train", seed=None, log_scale=True):
        outer = int(torch.initial_seed()) if seed is None else int(seed)
        value = self.inner.simulate_counts(
            theta, subset=subset, base_seed=outer,
            reporting_seed=outer + self.REPORT_OFFSET)
        total, polygon = value["total"], value["poly"]
        if log_scale:
            total = torch.log(total.to(torch.float32) + 10)
            polygon = torch.log(polygon.to(torch.float32) + 10)
        return {"total": total, "poly": polygon,
                "event_index": value["event_index"]}


def _shakemap_simulator(events, device="cuda"):
    hazard_sd, latitude, _provenance = load_hazard_sd(events)
    return ShakeMapUncertaintyStudentTSimulator(
        events, hazard_sd, latitude, correlation_family="lb13", device=device)


MORE = {
    "hazardshare": {
        "bank": CACHE_DIR / "simbank_phase30_hazardshare_t",
        "bank_seed": 30_300,
        "posterior_seed": 30_510_000,
        "predictive_seed": 30_520_000,
        "prior": HazardSharePrior, "simulator": HazardShareStudentTSimulator,
        "bounds": hazard_share_bounds,
        "parameter_names": BASE_NAMES + ["nu", "phi_hazard_share"],
    },
    "nonlinear": {
        "bank": CACHE_DIR / "simbank_phase30_nonlinear_t",
        "bank_seed": 30_400,
        "posterior_seed": 30_610_000,
        "predictive_seed": 30_620_000,
        "prior": NonlinearPrior, "simulator": NonlinearMMIStudentTSimulator,
        "bounds": nonlinear_bounds,
        "parameter_names": BASE_NAMES + ["nu", "gamma_mmi"],
    },
    "shakemap": {
        "bank": CACHE_DIR / "simbank_phase30_shakemap_t",
        "bank_seed": 30_500,
        "posterior_seed": 30_710_000,
        "predictive_seed": 30_720_000,
        "prior": ShakeMapUncertaintyPrior, "simulator": _shakemap_simulator,
        "bounds": shakemap_bounds,
        "parameter_names": BASE_NAMES + ["nu", "c_hazsd"],
    },
    "separate_nu": {
        "bank": CACHE_DIR / "simbank_phase30_separate_nu_t",
        "bank_seed": 30_600,
        "posterior_seed": 30_810_000,
        "predictive_seed": 30_820_000,
        "prior": SeparateNuPrior, "simulator": SeparateNuStudentTSimulator,
        "bounds": separate_nu_bounds,
        "parameter_names": BASE_NAMES + ["nu_event", "nu_local"],
    },
    "polyreport": {
        "bank": CACHE_DIR / "simbank_phase30_polyreport_t",
        "bank_seed": 30_700,
        "posterior_seed": 30_910_000,
        "predictive_seed": 30_920_000,
        "prior": PositivePolygonReportingPrior,
        "simulator": PositiveReportingAdapter,
        "bounds": lambda: {**UNIFORM_BOUNDS, 12: (NU_MIN, NU_MAX),
                           13: (0.0, 1.0)},
        "parameter_names": BASE_NAMES + ["nu", "s_polyreport"],
    },
}


def _source_record(variant: str) -> dict:
    root = Path(__file__).resolve().parents[1]
    module = {
        "hazardshare": "hazardshare17.py", "nonlinear": "nonlinear19.py",
        "shakemap": "shakemap25.py", "separate_nu": "separate_nu27.py",
        "polyreport": "polyreport28.py"}[variant]
    paths = [
        Path(__file__).resolve(), root / "scripts/phase30_eta_models.py",
        root / f"npe_oddrin/{module}", root / "npe_oddrin/npe.py",
        root / "npe_oddrin/embedding.py", root / "npe_oddrin/flows.py",
        root / "npe_oddrin/simbank.py", root / "npe_oddrin/simulator.py",
        root / "npe_oddrin/robust_sim.py", root / "npe_oddrin/grf.py",
        root / "npe_oddrin/data.py", root / "npe_oddrin/config.py",
    ]
    if variant == "shakemap":
        paths.append(root / "scripts/phase25_shakemap_screen.py")
        paths.extend([
            root / "outputs/phase25_hazsd_aligned.feather",
            root / "outputs/phase25_hazsd_aligned.feather.json"])
    return {str(path.relative_to(root)): base._sha(path) for path in paths}


def install() -> None:
    base.VARIANTS.update(MORE)
    base._source_record = _source_record


def self_test() -> None:
    install()
    for variant, spec in MORE.items():
        torch.manual_seed(300)
        theta = spec["prior"]().sample(32)
        assert theta.shape == (32, 14), variant
        assert torch.isfinite(spec["prior"]().log_prob(theta)).all(), variant
        assert len(spec["parameter_names"]) == 14
    print("phase30 more-mortality self-test: PASS")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    bank = sub.add_parser("bank")
    bank.add_argument("--variant", choices=tuple(MORE), required=True)
    train = sub.add_parser("train")
    train.add_argument("--variant", choices=tuple(MORE), required=True)
    train.add_argument("--seed", type=int, default=31)
    train.add_argument("--epochs", type=int, default=300)
    train.add_argument("--patience", type=int, default=20)
    sub.add_parser("self-test")
    args = parser.parse_args()
    install()
    if args.command == "bank":
        base.build(args.variant)
    elif args.command == "train":
        base.train(args.variant, args.seed, args.epochs, args.patience)
    else:
        self_test()


if __name__ == "__main__":
    main()
