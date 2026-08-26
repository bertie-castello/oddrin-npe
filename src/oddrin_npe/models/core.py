"""Composable definitions for the four core simulator/prior combinations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

from ..core.config import MULTI_PARAM_NAMES, MULTI_T_PARAM_NAMES, PARAM_NAMES
from ..core.priors import MultiPrior, MultiTPrior, Prior
from ..simulation.mortality import MortalitySimulator
from ..simulation.multivariate import MultiImpactSimulator, MultiStudentTSimulator
from ..simulation.robust import StudentTPrior, StudentTSimulator


@dataclass(frozen=True)
class CoreModel:
    """A stable model definition independent of training strategy."""

    id: str
    label: str
    scope: str
    error_distribution: str
    parameter_names: tuple[str, ...]
    prior_factory: Callable[[], Any]
    simulator_factory: Callable[..., Any]
    requires_multivariate_data: bool = False

    def build_prior(self):
        return self.prior_factory()

    def build_simulator(self, events: Sequence[Any], *, multi=None, **kwargs):
        if self.requires_multivariate_data:
            if multi is None:
                raise ValueError(f"{self.id} requires multi-impact observations")
            return self.simulator_factory(events, multi, **kwargs)
        return self.simulator_factory(events, **kwargs)


CORE_MODELS = {
    model.id: model
    for model in (
        CoreModel(
            id="univariate_gaussian",
            label="Univariate Gaussian NPE",
            scope="univariate",
            error_distribution="gaussian",
            parameter_names=tuple(PARAM_NAMES),
            prior_factory=Prior,
            simulator_factory=MortalitySimulator,
        ),
        CoreModel(
            id="univariate_student_t",
            label="Univariate Student-t NPE",
            scope="univariate",
            error_distribution="student_t",
            parameter_names=tuple((*PARAM_NAMES, "nu")),
            prior_factory=StudentTPrior,
            simulator_factory=StudentTSimulator,
        ),
        CoreModel(
            id="multivariate_gaussian",
            label="Multivariate Gaussian NPE",
            scope="multivariate",
            error_distribution="gaussian",
            parameter_names=tuple(MULTI_PARAM_NAMES),
            prior_factory=MultiPrior,
            simulator_factory=MultiImpactSimulator,
            requires_multivariate_data=True,
        ),
        CoreModel(
            id="multivariate_student_t",
            label="Multivariate Student-t NPE",
            scope="multivariate",
            error_distribution="student_t",
            parameter_names=tuple(MULTI_T_PARAM_NAMES),
            prior_factory=MultiTPrior,
            simulator_factory=MultiStudentTSimulator,
            requires_multivariate_data=True,
        ),
    )
}


ALIASES = {
    "gaussian_npe": "univariate_gaussian",
    "student_t_npe": "univariate_student_t",
    "multivariate_gaussian_245k": "multivariate_gaussian",
    "multivariate_student_t_245k": "multivariate_student_t",
}


def get_core_model(model_id: str) -> CoreModel:
    """Return a core model by semantic id or a retained historical alias."""
    canonical = ALIASES.get(model_id, model_id)
    try:
        return CORE_MODELS[canonical]
    except KeyError as exc:
        choices = ", ".join(sorted(CORE_MODELS))
        raise KeyError(f"unknown core model {model_id!r}; choose one of: {choices}") from exc
