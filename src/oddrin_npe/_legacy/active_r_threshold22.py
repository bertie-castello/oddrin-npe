"""Phase 22 active-R threshold-ordering alternative ablation.

This module implements one narrowly defined contrast between two source
formulations.  It is deliberately labelled an ``alternative_ablation`` and
must never be described as a correction to the dissertation simulator.

Active ``ODDobj.R`` / ``Model.R`` ordering (mortality channel)::

    h0(I) = I if I > I0 else 0
    D_R   = h0(I) + V_cell + V_hazard + eps_event + xi_local
    p     = Phi((D_R - mu) / kappa)

The thesis/Python ordering instead constructs the complete latent damage and
then replaces that complete quantity by zero for below-threshold shaking::

    D     = I + V_cell + V_hazard + eps_event + xi_local
    D_PY  = D if I >= I0 else 0

Consequently the active-R ordering permits vulnerability/error leakage below
the MMI threshold.  The simulator below changes only this ordering within the
existing Python Student-t base.  It retains Python's data alignment, rounded
WorldPop counts, GRF and Student-t prior; it is not a claim of bitwise identity
to the full R program.

Primary source locations frozen for the ablation:

* ``ODDRIN/RCode/Model.R``: ``h_0`` and ``fDamUnscaled`` (strict ``I > I0``);
* ``ODDRIN/RCode/ODDobj.R``: ``Damage <- fDamUnscaled(...) + loc_pop +
  event_lp`` followed by ``D_MortDisp_calc(..., eps_event + eps_local)``.
"""

from __future__ import annotations

import torch

from .config import MMI_THRESHOLD
from .robust_sim import StudentTPrior, StudentTSimulator


SCHEMA = "phase22-active-r-threshold-ordering-alternative-ablation-v1"
CANDIDATE_CLASSIFICATION = "alternative_ablation"


def active_r_h0(mmi: torch.Tensor,
                threshold: float = MMI_THRESHOLD) -> torch.Tensor:
    """Active ``Model.R::h_0``: retain I only under the strict ``I > I0``."""

    value = torch.as_tensor(mmi)
    return torch.where(value > threshold, value, torch.zeros_like(value))


def active_r_latent_damage(
        mmi: torch.Tensor, vulnerability_cell, vulnerability_hazard,
        event_error, local_error, threshold: float = MMI_THRESHOLD,
) -> torch.Tensor:
    """Pure formula helper used by audit tests and documentation."""

    mmi = torch.as_tensor(mmi)
    return (active_r_h0(mmi, threshold)
            + torch.as_tensor(vulnerability_cell, dtype=mmi.dtype,
                              device=mmi.device)
            + torch.as_tensor(vulnerability_hazard, dtype=mmi.dtype,
                              device=mmi.device)
            + torch.as_tensor(event_error, dtype=mmi.dtype, device=mmi.device)
            + torch.as_tensor(local_error, dtype=mmi.dtype, device=mmi.device))


def thesis_python_latent_damage(
        mmi: torch.Tensor, vulnerability_cell, vulnerability_hazard,
        event_error, local_error, threshold: float = MMI_THRESHOLD,
) -> torch.Tensor:
    """Current Python whole-damage threshold formula for an explicit contrast."""

    mmi = torch.as_tensor(mmi)
    complete = (mmi
                + torch.as_tensor(vulnerability_cell, dtype=mmi.dtype,
                                  device=mmi.device)
                + torch.as_tensor(vulnerability_hazard, dtype=mmi.dtype,
                                  device=mmi.device)
                + torch.as_tensor(event_error, dtype=mmi.dtype,
                                  device=mmi.device)
                + torch.as_tensor(local_error, dtype=mmi.dtype,
                                  device=mmi.device))
    # The current Python simulator's precomputed ``below`` mask is I < I0.
    return torch.where(mmi < threshold, torch.zeros_like(complete), complete)


def randomized_sbc_ranks(
        posterior: torch.Tensor, truth: torch.Tensor, *,
        tie_generator: torch.Generator,
) -> torch.Tensor:
    """Randomized normalized SBC ranks with an explicit private tie stream.

    ``posterior`` has shape ``(observations, draws, parameters)`` and ``truth``
    has shape ``(observations, parameters)``.  Treating the truth as one member
    of the exchangeable ensemble gives

    ``(n_less + U * (n_equal + 1)) / (draws + 1)``.

    Equality is rare for continuous flow draws but the randomized convention
    is frozen because bounded transforms and finite precision can create ties.
    No global RNG is read or mutated.
    """

    posterior = torch.as_tensor(posterior).detach().cpu()
    truth = torch.as_tensor(truth).detach().cpu()
    if posterior.ndim != 3 or truth.shape != (posterior.shape[0],
                                              posterior.shape[2]):
        raise ValueError("SBC posterior/truth shapes are incompatible")
    if posterior.shape[1] < 2 or not bool(torch.isfinite(posterior).all()) \
            or not bool(torch.isfinite(truth).all()):
        raise ValueError("SBC inputs must contain finite posterior ensembles")
    less = (posterior < truth[:, None, :]).sum(1).to(torch.float64)
    equal = (posterior == truth[:, None, :]).sum(1).to(torch.float64)
    uniform = torch.rand(less.shape, generator=tie_generator,
                         dtype=torch.float64)
    return (less + uniform * (equal + 1.0)) / (posterior.shape[1] + 1.0)


class ActiveRThresholdStudentTSimulator(StudentTSimulator):
    """Student-t simulator with active-R intensity-first threshold ordering.

    Theta is unchanged: the 12 mortality parameters plus ``nu`` at column 12.
    No new random variable or prior parameter is introduced.  Preprocessing
    replaces nominal MMI by ``h0(I)`` and disables the base class's later
    whole-damage threshold, so vulnerability and both error terms are added
    after ``h0`` exactly once.
    """

    candidate_classification = CANDIDATE_CLASSIFICATION
    formula_schema = SCHEMA

    def __init__(self, events, **kwargs):
        if "apply_mmi_threshold" in kwargs:
            raise ValueError(
                "Phase22 owns threshold ordering; do not pass "
                "apply_mmi_threshold")
        super().__init__(events, apply_mmi_threshold=False, **kwargs)
        for prep in self._prep:
            replaced = []
            for mmi_f, below in prep["haz_mmi"]:
                # With apply_mmi_threshold=False the inherited ``below`` mask
                # is all false.  Preserve its shape/device but never use it.
                if bool(below.any()):
                    raise RuntimeError("base preprocessing unexpectedly thresholded D")
                replaced.append((active_r_h0(mmi_f), below))
            prep["haz_mmi"] = replaced


class ActiveRThresholdStudentTPrior(StudentTPrior):
    """Named alias proving Phase22 uses the unchanged 13-D Student-t prior."""

    pass
