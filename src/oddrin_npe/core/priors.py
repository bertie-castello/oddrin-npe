"""Prior over theta = (sigma, tau, mu, kappa, beta1..beta8).

sigma ~ U(0.2, 1.5), tau ~ U(0, 2), mu ~ U(9.5, 13.5), kappa ~ U(0.25, 2),
beta_k ~ Laplace(0, 0.2)  -- matching the existing scripts and the thesis.
"""
import torch
from torch.distributions import Laplace, Uniform

from .config import (LAPLACE_SCALE, MULTI_IMPACT_T_UNIFORM_BOUNDS,
                     MULTI_T_UNIFORM_BOUNDS, MULTI_UNIFORM_BOUNDS, N_PARAMS,
                     N_PARAMS_MULTI, N_PARAMS_MULTI_IMPACT_T,
                     N_PARAMS_MULTI_T, UNIFORM_BOUNDS)


class Prior:
    """Uniform on the dims listed in `bounds`, Laplace(0, 0.2) on the rest.

    Defaults reproduce the 12-parameter mortality prior exactly; MultiPrior
    below reuses the same machinery for the 19-parameter joint model."""

    def __init__(self, n_params: int = N_PARAMS, bounds: dict = UNIFORM_BOUNDS):
        self.n_params = n_params
        self.bounds = bounds
        self.uniforms = {i: Uniform(torch.tensor(lo), torch.tensor(hi))
                         for i, (lo, hi) in bounds.items()}
        self.laplace = Laplace(torch.tensor(0.0), torch.tensor(LAPLACE_SCALE))
        self.n_uniform = len(self.uniforms)

    def sample(self, n: int) -> torch.Tensor:
        cols = []
        for i in range(self.n_params):
            if i in self.uniforms:
                cols.append(self.uniforms[i].sample((n,)))
            else:
                cols.append(self.laplace.sample((n,)))
        return torch.stack(cols, dim=1)

    def log_prob(self, theta: torch.Tensor) -> torch.Tensor:
        if theta.ndim == 1:
            theta = theta[None, :]
        lp = torch.zeros(theta.shape[0])
        for i in range(self.n_params):
            if i in self.uniforms:
                lo, hi = self.uniforms[i].low, self.uniforms[i].high
                inside = (theta[:, i] >= lo) & (theta[:, i] <= hi)
                lp = lp + torch.where(inside, -torch.log(hi - lo),
                                      torch.tensor(-torch.inf))
            else:
                lp = lp + self.laplace.log_prob(theta[:, i])
        return lp

    def within_support(self, theta: torch.Tensor) -> torch.Tensor:
        if theta.ndim == 1:
            theta = theta[None, :]
        ok = torch.ones(theta.shape[0], dtype=torch.bool)
        for i, (lo, hi) in self.bounds.items():
            ok &= (theta[:, i] >= lo) & (theta[:, i] <= hi)
        return ok


class MultiPrior(Prior):
    """19-parameter joint prior: the 12 mortality parameters unchanged, plus
    sigma_disp, sigma_bd ~ U(0.2, 1.5), rho ~ U(0, 1), mu_disp ~ U(6.5, 10.5),
    kappa_disp ~ U(0.25, 2), mu_bd ~ U(6.5, 10), kappa_bd ~ U(0.25, 3)
    -- exactly ODDRIN's Model$Priors (Model.R:72-95)."""

    def __init__(self):
        super().__init__(N_PARAMS_MULTI, MULTI_UNIFORM_BOUNDS)


class MultiTPrior(Prior):
    """The 19 joint parameters + nu ~ U(2, 30), matching the univariate
    StudentTPrior so npe_multi_t stays comparable to npe_student."""

    def __init__(self):
        super().__init__(N_PARAMS_MULTI_T, MULTI_T_UNIFORM_BOUNDS)


class MultiImpactTPrior(Prior):
    """The 19 joint parameters plus one U(2, 30) tail index per impact."""

    def __init__(self):
        super().__init__(N_PARAMS_MULTI_IMPACT_T, MULTI_IMPACT_T_UNIFORM_BOUNDS)
