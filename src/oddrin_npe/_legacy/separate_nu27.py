"""Phase 27-only Student errors with separate event and local tail indices.

The existing :class:`~npe_oddrin.robust_sim.StudentTSimulator` uses one
degrees-of-freedom parameter for two *independent* scale mixtures: an
event-wide Student-t draw and a chi-square scale multiplying the local GRF.
There is no mathematical requirement for those distinct latent mechanisms to
have the same tail index.  This isolated extension uses

``theta = [base_12, nu_event, nu_local]``.

It is deliberately not described as a multivariate Student-t model: the two
blocks use independent mixing variables.  When every row is on the exact
``nu_event == nu_local`` diagonal, the implementation delegates to the frozen
Student-t error path.  Consequently an explicitly seeded public simulation is
bit-for-bit identical to the existing simulator, including random-number
consumption.
"""

from __future__ import annotations

import math

import torch

from .priors import Prior
from .robust_sim import NU_MAX, NU_MIN, StudentTSimulator


N_PARAMS_SEPARATE_NU = 14
PARAMETER_NAMES = ("nu_event", "nu_local")


class SeparateNuPrior:
    """The frozen 12-dimensional base prior plus two independent U(2, 30)s."""

    def __init__(self):
        self.base = Prior()

    def sample(self, n: int) -> torch.Tensor:
        if n < 0:
            raise ValueError("n must be non-negative")
        nu = NU_MIN + torch.rand(n, 2) * (NU_MAX - NU_MIN)
        return torch.cat((self.base.sample(n), nu), dim=1)

    def within_support(self, theta: torch.Tensor) -> torch.Tensor:
        if theta.ndim == 1:
            theta = theta[None, :]
        if theta.ndim != 2 or theta.shape[1] != N_PARAMS_SEPARATE_NU:
            raise ValueError("separate-nu theta must have 14 columns")
        return (self.base.within_support(theta[:, :12])
                & (theta[:, 12] >= NU_MIN) & (theta[:, 12] <= NU_MAX)
                & (theta[:, 13] >= NU_MIN) & (theta[:, 13] <= NU_MAX))

    def log_prob(self, theta: torch.Tensor) -> torch.Tensor:
        if theta.ndim == 1:
            theta = theta[None, :]
        ok = self.within_support(theta)
        normalizer = 2.0 * math.log(NU_MAX - NU_MIN)
        value = self.base.log_prob(theta[:, :12]) - normalizer
        return torch.where(ok, value, torch.full_like(value, -torch.inf))


class SeparateNuStudentTSimulator(StudentTSimulator):
    """Independent event and local Student scale mixtures with separate dfs.

    ``nu_event`` controls ``sigma * t_nu_event``.  ``nu_local`` controls the
    per-event multiplier ``sqrt(nu_local / chi2_nu_local)`` on the correlated
    Gaussian field.  The mixing variables remain independent, just as in the
    current simulator.
    """

    def _draw_errors(self, i, theta, sigma, tau):
        if theta.ndim != 2 or theta.shape[1] != N_PARAMS_SEPARATE_NU:
            raise ValueError("SeparateNuStudentTSimulator requires 14 columns")
        nu_event = theta[:, 12].clamp(2.0, 200.0)
        nu_local = theta[:, 13].clamp(2.0, 200.0)

        # This whole-batch special case is essential, rather than merely an
        # algebraically equivalent rewrite: it preserves the precise PyTorch
        # distribution calls and RNG order of the frozen implementation.
        if torch.equal(nu_event, nu_local):
            return super()._draw_errors(i, theta, sigma, tau)

        batch = theta.shape[0]
        event_t = torch.distributions.StudentT(df=nu_event).sample()
        eps_event = sigma[:, None] * event_t.to(self.dtype)[:, None]
        gaussian_field = self._grf_for(i).draw(batch)
        local_chi2 = torch.distributions.Chi2(df=nu_local).sample().clamp_min(1e-6)
        local_scale = torch.sqrt(nu_local / local_chi2).to(self.dtype)[:, None]
        xi = (tau * sigma)[:, None] * gaussian_field * local_scale
        return eps_event, xi

