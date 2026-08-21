"""Partly shared Student-t local fields across hazards of one event.

For multi-hazard events,

    Z_h = sqrt(phi) Z_shared + sqrt(1-phi) Z_ind,h.

Each field has the established exponential covariance and the complete mixture
is multiplied by one shared event-level Student-t scale.  Single-hazard events
and the phi=1 boundary follow the established simulator exactly.
"""

from __future__ import annotations

import math

import torch

from .config import UNIFORM_BOUNDS
from .priors import Prior
from .robust_sim import NU_MAX, NU_MIN, StudentTSimulator


DELTA_ALPHA = 1.0
DELTA_BETA = 4.0


def hazard_share_bounds() -> dict[int, tuple[float, float]]:
    return {**UNIFORM_BOUNDS, 12: (NU_MIN, NU_MAX), 13: (0.0, 1.0)}


class HazardSharePrior:
    """Student-t prior plus delta=1-phi~Beta(1,4), shrinking to sharing."""

    n_params = 14
    bounds = hazard_share_bounds()

    def __init__(self):
        self.base = Prior()
        self.delta = torch.distributions.Beta(DELTA_ALPHA, DELTA_BETA)

    def sample(self, n):
        nu = NU_MIN + (NU_MAX - NU_MIN) * torch.rand(n, 1)
        phi = 1.0 - self.delta.sample((n, 1)).reshape(n, 1)
        return torch.cat([self.base.sample(n), nu, phi], 1)

    def log_prob(self, theta):
        if theta.ndim == 1:
            theta = theta[None, :]
        lp = self.base.log_prob(theta[:, :12]).to(theta.device)
        nu, phi = theta[:, 12], theta[:, 13]
        lp += torch.where((nu >= NU_MIN) & (nu <= NU_MAX),
                          torch.full_like(lp, -math.log(NU_MAX - NU_MIN)),
                          torch.full_like(lp, -torch.inf))
        delta = 1.0 - phi
        ok = (delta >= 0) & (delta < 1)
        safe = delta.clamp(torch.finfo(theta.dtype).eps,
                           1 - torch.finfo(theta.dtype).eps)
        value = (math.lgamma(DELTA_ALPHA + DELTA_BETA)
                 - math.lgamma(DELTA_ALPHA) - math.lgamma(DELTA_BETA)
                 + (DELTA_ALPHA - 1) * torch.log(safe)
                 + (DELTA_BETA - 1) * torch.log1p(-safe))
        return lp + torch.where(ok, value, torch.full_like(lp, -torch.inf))

    def within_support(self, theta):
        if theta.ndim == 1:
            theta = theta[None, :]
        return (self.base.within_support(theta[:, :12]).to(theta.device)
                & (theta[:, 12] >= NU_MIN) & (theta[:, 12] <= NU_MAX)
                & (theta[:, 13] > 0) & (theta[:, 13] <= 1))


class HazardShareStudentTSimulator(StudentTSimulator):
    """Mortality simulator with a one-factor local field across hazards."""

    def _simulate_event(self, i: int, theta: torch.Tensor):
        event = self.events[i]
        phi = theta[:, 13].clamp(0.0, 1.0)
        if event.n_haz == 1 or bool(torch.all(phi == 1).item()):
            return super()._simulate_event(i, theta[:, :13])

        prep = self._prep[i]
        batch = theta.shape[0]
        sigma, tau, mu, kappa = theta[:, 0], theta[:, 1], theta[:, 2], theta[:, 3]
        beta_cov = theta[:, 4:9]
        b_night, b_first, b_nf = theta[:, 9], theta[:, 10], theta[:, 11]
        nu = theta[:, 12].clamp(2.0, 200.0)

        event_t = torch.distributions.StudentT(df=nu).sample()[:, None]
        eps_event = sigma[:, None] * event_t.to(self.dtype)
        shared = self._grf_for(i).draw(batch)
        specific = [self._grf_for(i).draw(batch) for _ in range(event.n_haz)]
        chi = torch.distributions.Chi2(df=nu).sample().clamp_min(1e-6)
        scale = torch.sqrt(nu / chi).to(self.dtype)[:, None]
        local_scale = (tau * sigma)[:, None] * scale

        vulnerability = beta_cov @ prep["covs"].T
        night, first = prep["night"], prep["first_haz"]
        interaction = (night * first if self.use_legacy_interaction
                       else prep["first_haz_night"])
        hazard_vulnerability = (
            b_night[:, None] * night[None, :]
            + b_first[:, None] * first[None, :]
            + b_nf[:, None] * interaction[None, :]
            + self._extra_vuln_haz(i, theta))

        remaining = prep["pop_rounded"].expand(batch, -1).clone()
        deaths = torch.zeros(batch, event.n_cells, dtype=self.dtype,
                             device=self.device)
        for hazard in range(event.n_haz):
            field = (torch.sqrt(phi)[:, None] * shared
                     + torch.sqrt(1.0 - phi)[:, None] * specific[hazard])
            base = vulnerability + eps_event + local_scale * field
            mmi, below = prep["haz_mmi"][hazard]
            valid = prep["haz_masks"][hazard]
            damage = (mmi[None, :] + base
                      + hazard_vulnerability[:, hazard:hazard + 1]
                      + self._extra_vuln_cell(i, theta, hazard, mmi))
            if self.apply_mmi_threshold:
                damage = torch.where(below[None, :], torch.zeros_like(damage),
                                     damage)
            probability = self._link_cdf(
                (damage - mu[:, None]) / kappa[:, None], theta)
            probability = torch.where(valid[None, :], probability,
                                      torch.zeros_like(probability)).clamp(0, 1)
            draw = torch.distributions.Binomial(
                total_count=remaining, probs=probability,
                validate_args=False).sample()
            deaths += draw
            remaining = (remaining - draw).clamp_min(0)

        total = deaths.sum(1)
        polygon = (deaths @ prep["poly_mat"].T if prep["poly_mat"] is not None
                   else torch.zeros(batch, 0, dtype=self.dtype,
                                    device=self.device))
        return total, polygon
