"""Gaussian event errors with a Student-t scale mixture on the local GRF."""

import torch

from .mortality import MortalitySimulator


class LocalStudentTSimulator(MortalitySimulator):
    """Theta is the 12 base parameters followed by nu_local.

    The event standard deviation is sigma. The local *scale* is tau*sigma,
    without variance standardisation. One independent chi-square draw per
    event/parameter draw scales the entire local field. For nu_local > 2,
    local/event marginal variance is tau**2 * nu_local/(nu_local - 2).
    Positive infinity is supported solely for Gaussian-limit validation.
    """

    def _draw_errors(self, i, theta, sigma, tau):
        if theta.ndim != 2 or theta.shape[1] != 13:
            raise ValueError("LocalStudentTSimulator requires 13 parameters")
        nu = theta[:, 12]
        if bool((torch.isnan(nu) | (nu < 2)).any()):
            raise ValueError("nu_local must be at least 2")
        # Preserve the Gaussian RNG path exactly at the limiting model.
        event_error, local = super()._draw_errors(i, theta, sigma, tau)
        finite = torch.isfinite(nu)
        if bool(finite.any()):
            w = torch.distributions.Chi2(nu[finite]).sample().clamp_min(1e-6)
            scale = torch.ones_like(nu)
            scale[finite] = torch.sqrt(nu[finite] / w)
            local = local * scale[:, None]
        return event_error, local
