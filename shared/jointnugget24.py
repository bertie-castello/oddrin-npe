"""Phase 24: joint-impact identification of a variance-preserving nugget.

The mortality-only Phase-17 screen could not identify the fraction of the
local field that is independent between cells.  This module changes only the
information channel: mortality, displacement, and building damage are
simulated jointly with the established multivariate Student-t model.  For
``eta`` in ``[0, 1]`` its local field is

    U_eta = sqrt(1-eta) L Z_rho + sqrt(eta) L E,

where rows of ``Z_rho`` are independent spatial GRFs, entries of ``E`` are
iid standard Normal, and ``L L'`` is the established cross-impact correlation
matrix.  Thus each impact retains unit marginal field variance and the same
same-cell cross-impact correlation, while distinct-cell covariance is
multiplied by ``1-eta``.  The common event-specific Student-t scale multiplies
the complete field.  ``eta=0`` is special-cased to the exact 20-parameter
``MultiStudentTSimulator`` implementation and RNG path.

No real outcome is needed by this module.  The companion screen constructs a
redacted multivariate design before instantiating this simulator.
"""

from __future__ import annotations

import math

import torch

from .config import MULTI_T_UNIFORM_BOUNDS
from .multisim import MultiStudentTSimulator, N_IMPACTS
from .priors import MultiTPrior


ETA_ALPHA = 1.0
ETA_BETA = 4.0
ETA_INDEX = 20
N_PARAMS = 21
JOINT_NUGGET_SEED_OFFSET = 24_110_019


def joint_nugget_bounds() -> dict[int, tuple[float, float]]:
    return {**MULTI_T_UNIFORM_BOUNDS, ETA_INDEX: (0.0, 1.0)}


class JointNuggetMultiTPrior:
    """Established joint Student-t prior plus ``eta ~ Beta(1, 4)``."""

    n_params = N_PARAMS
    bounds = joint_nugget_bounds()

    def __init__(self):
        self.base = MultiTPrior()
        self.beta = torch.distributions.Beta(ETA_ALPHA, ETA_BETA)

    def sample(self, n: int) -> torch.Tensor:
        eta = self.beta.sample((n, 1)).reshape(n, 1)
        return torch.cat([self.base.sample(n), eta], dim=1)

    def log_prob(self, theta: torch.Tensor) -> torch.Tensor:
        if theta.ndim == 1:
            theta = theta[None, :]
        if theta.ndim != 2 or theta.shape[1] != N_PARAMS:
            raise ValueError("joint-nugget theta must have 21 columns")
        lp = self.base.log_prob(theta[:, :ETA_INDEX]).to(theta.device)
        eta = theta[:, ETA_INDEX]
        valid = (eta >= 0) & (eta < 1)
        safe = eta.clamp(torch.finfo(theta.dtype).eps,
                         1 - torch.finfo(theta.dtype).eps)
        beta_lp = (math.lgamma(ETA_ALPHA + ETA_BETA)
                   - math.lgamma(ETA_ALPHA) - math.lgamma(ETA_BETA)
                   + (ETA_ALPHA - 1) * torch.log(safe)
                   + (ETA_BETA - 1) * torch.log1p(-safe))
        return lp + torch.where(valid, beta_lp,
                                torch.full_like(beta_lp, -torch.inf))

    def within_support(self, theta: torch.Tensor) -> torch.Tensor:
        if theta.ndim == 1:
            theta = theta[None, :]
        if theta.ndim != 2 or theta.shape[1] != N_PARAMS:
            raise ValueError("joint-nugget theta must have 21 columns")
        eta = theta[:, ETA_INDEX]
        return (self.base.within_support(theta[:, :ETA_INDEX]).to(theta.device)
                & (eta >= 0) & (eta < 1))


class JointNuggetMultiTSimulator(MultiStudentTSimulator):
    """Multivariate Student-t simulator with one spatial nugget fraction."""

    def simulate(self, theta, subset="Train", seed=None, log_scale=True):
        outer_seed = int(torch.initial_seed()) if seed is None else int(seed)
        if (seed is not None or getattr(self, "_joint_nugget_outer_seed", None)
                != outer_seed):
            self._joint_nugget_outer_seed = outer_seed
            self._joint_nugget_generators = {}
        return super().simulate(theta, subset=subset, seed=seed,
                                log_scale=log_scale)

    def _iid_field(self, event_index: int, shape: torch.Size) -> torch.Tensor:
        generators = getattr(self, "_joint_nugget_generators", None)
        if generators is None:
            self._joint_nugget_outer_seed = int(torch.initial_seed())
            self._joint_nugget_generators = {}
            generators = self._joint_nugget_generators
        if event_index not in generators:
            generator = torch.Generator(device=self.device)
            generator.manual_seed(
                self._joint_nugget_outer_seed + JOINT_NUGGET_SEED_OFFSET
                + 1_000_003 * int(event_index))
            generators[event_index] = generator
        return torch.randn(shape, dtype=self.dtype, device=self.device,
                           generator=generators[event_index])

    def _draw_errors_multi(self, i, theta, scales, tau):
        eta = theta[:, ETA_INDEX].clamp(0.0, 1.0)
        # Exact base-model boundary, including global RNG consumption/order.
        if bool(torch.all(eta == 0).item()):
            return super()._draw_errors_multi(
                i, theta[:, :ETA_INDEX], scales, tau)

        batch = theta.shape[0]
        nu = theta[:, 19].clamp(2.0, 200.0)
        L = self._corr_chol(theta[:, 14], self.dtype, self.device)

        chi2 = torch.distributions.Chi2(df=nu)
        event_scale = torch.sqrt(
            nu / chi2.sample().clamp_min(1e-6)).to(self.dtype)
        local_scale = torch.sqrt(
            nu / chi2.sample().clamp_min(1e-6)).to(self.dtype)

        z = torch.randn(batch, N_IMPACTS, 1, dtype=self.dtype,
                        device=self.device)
        eps_event = scales[:, :, None] * (L @ z) * event_scale[:, None, None]

        structured = self._grf_for(i).draw(batch * N_IMPACTS).view(
            batch, N_IMPACTS, -1)
        independent = self._iid_field(i, structured.shape)
        structured = torch.einsum("bkl,blj->bkj", L, structured)
        independent = torch.einsum("bkl,blj->bkj", L, independent)
        field = (torch.sqrt(1.0 - eta)[:, None, None] * structured
                 + torch.sqrt(eta)[:, None, None] * independent)
        xi = ((tau[:, None] * scales)[:, :, None]
              * local_scale[:, None, None] * field)
        return eps_event, xi
