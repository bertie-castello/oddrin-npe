"""Variance-preserving independent nugget for the Student-t local field.

For eta in [0,1],

    Z_eta = sqrt(1-eta) Z_rho + sqrt(eta) epsilon,

where both components have unit marginal variance.  The same event-specific
Student-t scale mixture multiplies the complete field.  Eta=0 is special-cased
to the established Student-t implementation, including its RNG path.
"""

from __future__ import annotations

import math

import torch

from ..core.config import UNIFORM_BOUNDS
from ..core.priors import Prior
from ..simulation.robust import NU_MAX, NU_MIN, StudentTSimulator


ETA_ALPHA = 1.0
ETA_BETA = 4.0
NUGGET_SEED_OFFSET = 17_310_019


def nugget_bounds() -> dict[int, tuple[float, float]]:
    return {**UNIFORM_BOUNDS, 12: (NU_MIN, NU_MAX), 13: (0.0, 1.0)}


class NuggetPrior:
    """Student-t prior plus eta~Beta(1,4), weakly shrinking to eta=0."""

    n_params = 14
    bounds = nugget_bounds()

    def __init__(self):
        self.base = Prior()
        self.beta = torch.distributions.Beta(ETA_ALPHA, ETA_BETA)

    def sample(self, n: int) -> torch.Tensor:
        nu = NU_MIN + (NU_MAX - NU_MIN) * torch.rand(n, 1)
        eta = self.beta.sample((n, 1)).reshape(n, 1)
        return torch.cat([self.base.sample(n), nu, eta], dim=1)

    def log_prob(self, theta: torch.Tensor) -> torch.Tensor:
        if theta.ndim == 1:
            theta = theta[None, :]
        if theta.shape[1] != 14:
            raise ValueError("nugget theta must have 14 columns")
        lp = self.base.log_prob(theta[:, :12]).to(theta.device)
        nu = theta[:, 12]
        ok_nu = (nu >= NU_MIN) & (nu <= NU_MAX)
        lp = lp + torch.where(ok_nu,
                              torch.full_like(lp, -math.log(NU_MAX - NU_MIN)),
                              torch.full_like(lp, -torch.inf))
        eta = theta[:, 13]
        # Beta(1,4) has finite density 4 at the exact null boundary.
        ok_eta = (eta >= 0) & (eta < 1)
        safe = eta.clamp(torch.finfo(theta.dtype).eps,
                         1 - torch.finfo(theta.dtype).eps)
        beta_lp = (math.lgamma(ETA_ALPHA + ETA_BETA)
                   - math.lgamma(ETA_ALPHA) - math.lgamma(ETA_BETA)
                   + (ETA_ALPHA - 1) * torch.log(safe)
                   + (ETA_BETA - 1) * torch.log1p(-safe))
        return lp + torch.where(ok_eta, beta_lp, torch.full_like(lp, -torch.inf))

    def within_support(self, theta: torch.Tensor) -> torch.Tensor:
        if theta.ndim == 1:
            theta = theta[None, :]
        ok = self.base.within_support(theta[:, :12]).to(theta.device)
        return (ok & (theta[:, 12] >= NU_MIN) & (theta[:, 12] <= NU_MAX)
                & (theta[:, 13] >= 0) & (theta[:, 13] < 1))


class NuggetStudentTSimulator(StudentTSimulator):
    """Student-t simulator with one variance-preserving nugget parameter."""

    def simulate(self, theta, subset="Train", seed=None, log_scale=True):
        outer_seed = int(torch.initial_seed()) if seed is None else int(seed)
        # simbank.build sets the global seed once, then makes several seedless
        # minibatch calls.  Keep per-event generators advancing within that
        # pass; reset only for an explicit reproducibility seed or when the
        # outer manual seed changes for the next bank chunk/pass.
        if (seed is not None or getattr(self, "_nugget_outer_seed", None)
                != outer_seed):
            self._nugget_outer_seed = outer_seed
            self._nugget_generators = {}
        return super().simulate(theta, subset=subset, seed=seed,
                                log_scale=log_scale)

    def _iid_nugget(self, i: int, shape: torch.Size) -> torch.Tensor:
        generators = getattr(self, "_nugget_generators", None)
        if generators is None:
            # Direct internal calls in diagnostics follow the current outer
            # torch seed, just as a seedless public simulate call would.
            self._nugget_outer_seed = int(torch.initial_seed())
            self._nugget_generators = {}
            generators = self._nugget_generators
        if i not in generators:
            generator = torch.Generator(device=self.device)
            generator.manual_seed(self._nugget_outer_seed + NUGGET_SEED_OFFSET
                                  + 1_000_003 * int(i))
            generators[i] = generator
        return torch.randn(shape, dtype=self.dtype, device=self.device,
                           generator=generators[i])

    def _draw_errors(self, i, theta, sigma, tau):
        eta = theta[:, 13].clamp(0.0, 1.0)
        # Exact baseline boundary, including global RNG consumption/order.
        if bool(torch.all(eta == 0).item()):
            return super()._draw_errors(i, theta[:, :13], sigma, tau)

        batch = theta.shape[0]
        nu = theta[:, 12].clamp(2.0, 200.0)
        event_t = torch.distributions.StudentT(df=nu).sample()[:, None]
        eps_event = sigma[:, None] * event_t.to(self.dtype)
        structured = self._grf_for(i).draw(batch)
        chi = torch.distributions.Chi2(df=nu).sample().clamp_min(1e-6)
        scale = torch.sqrt(nu / chi).to(self.dtype)[:, None]

        # A private per-event generator makes the nugget independent of the
        # structured-field/binomial stream and leaves eta=0 reproducibility
        # untouched.  Event index is part of the seed, so simulator batching
        # does not couple event fields.
        independent = self._iid_nugget(i, structured.shape)
        mixed = (torch.sqrt(1.0 - eta)[:, None] * structured
                 + torch.sqrt(eta)[:, None] * independent)
        xi = (tau * sigma)[:, None] * mixed * scale
        return eps_event, xi
