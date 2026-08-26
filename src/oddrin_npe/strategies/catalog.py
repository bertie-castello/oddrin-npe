"""Stable names for inference strategies, independent of simulator choice."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module


@dataclass(frozen=True)
class Strategy:
    id: str
    label: str
    module: str
    robust_to_misspecification: bool = False

    def load(self):
        return import_module(self.module)


STRATEGIES = {
    item.id: item
    for item in (
        Strategy("npe", "Neural posterior estimation", "oddrin_npe.strategies.npe"),
        Strategy(
            "rnpe",
            "Robust NPE with summary denoising",
            "oddrin_npe.strategies.rnpe",
            robust_to_misspecification=True,
        ),
        Strategy(
            "gbi",
            "Generalised Bayesian inference",
            "oddrin_npe.strategies.gbi",
            robust_to_misspecification=True,
        ),
        Strategy(
            "scoring_rule",
            "Scoring-rule-trained posterior",
            "oddrin_npe.strategies.scoring_rule",
            robust_to_misspecification=True,
        ),
        Strategy(
            "mmd_gbi",
            "MMD generalised Bayes",
            "oddrin_npe.strategies.mmd",
            robust_to_misspecification=True,
        ),
        Strategy(
            "renyi_npe",
            "Renyi-divergence NPE",
            "oddrin_npe.strategies.renyi",
            robust_to_misspecification=True,
        ),
        Strategy(
            "preconditioned_npe",
            "Preconditioned NPE",
            "oddrin_npe.strategies.preconditioned",
            robust_to_misspecification=True,
        ),
    )
}


def get_strategy(strategy_id: str) -> Strategy:
    try:
        return STRATEGIES[strategy_id]
    except KeyError as exc:
        choices = ", ".join(sorted(STRATEGIES))
        raise KeyError(f"unknown strategy {strategy_id!r}; choose one of: {choices}") from exc
