"""Phase-31 multivariate Student-t simulator candidates.

The four candidates in this module are isolated extensions of the established
20-parameter :class:`~npe_oddrin.multisim.MultiStudentTSimulator`.  Each has an
explicit submanifold that dispatches directly to the base implementation, so
the null is bit exact rather than merely distributionally nested.

Layouts (the first 20 columns always retain the Phase-4/30 meaning):

``separate_corr`` (21 columns)
    base ``rho`` at column 14 is renamed ``rho_event``; column 20 is
    ``rho_local``.  Event and local equicorrelation matrices are separate.

``impact_tau`` (22 columns)
    base ``tau`` at column 1 is ``tau_mort``; columns 20--21 are
    ``tau_disp`` and ``tau_bd``.  They are direct local/event scale ratios.

``vulnerability_scale`` (22 columns)
    columns 20--21 are ``a_disp`` and ``a_bd``.  Intensity is unchanged while
    the displacement/building vulnerability predictor is multiplied by its
    impact-specific coefficient; mortality's multiplier is fixed at one.

``twofactor_lmc`` (23 columns)
    columns 20--22 are variance fractions ``w_mort,w_disp,w_bd``.  Each local
    field combines the established correlated long-range component and an
    independent impact-specific fixed-short-range component.

No data loader, outcome, NPE, or scoring code is present here.
"""

from __future__ import annotations

import math

import torch

from .config import MULTI_T_PARAM_NAMES, MULTI_T_UNIFORM_BOUNDS, RHO_H
from .data import IMPACT_TYPES
from .grf import make_grf_sampler
from .multisim import MultiStudentTSimulator, N_IMPACTS
from .priors import MultiTPrior
from .twoscale import RHO_SHORT


BASE_DIM = 20
BASE_PARAMETER_NAMES = tuple(MULTI_T_PARAM_NAMES)
CORR_LOCAL_INDEX = 20
TAU_DISP_INDEX = 20
TAU_BD_INDEX = 21
A_DISP_INDEX = 20
A_BD_INDEX = 21
LMC_WEIGHT_SLICE = slice(20, 23)

CORR_SHRINK_SD = 0.20
TAU_SHRINK_SD = 0.35
VULNERABILITY_SHRINK_SD = 0.20
VULNERABILITY_BOUNDS = (0.50, 1.50)
LMC_ALPHA = 1.0
LMC_BETA = 4.0
LMC_SHORT_FIELD_SEED_OFFSET = 31_810_019


def _as_matrix(theta: torch.Tensor, dimension: int, label: str) -> torch.Tensor:
    if theta.ndim == 1:
        theta = theta[None, :]
    if theta.ndim != 2 or theta.shape[1] != dimension:
        raise ValueError(f"{label} theta must have {dimension} columns")
    return theta


def _truncated_normal_sample(center: torch.Tensor, sd: float, lo: float,
                             hi: float) -> torch.Tensor:
    standard = torch.distributions.Normal(
        torch.tensor(0.0, dtype=center.dtype, device=center.device),
        torch.tensor(1.0, dtype=center.dtype, device=center.device))
    lower = standard.cdf((float(lo) - center) / float(sd))
    upper = standard.cdf((float(hi) - center) / float(sd))
    u = lower + (upper - lower) * torch.rand_like(center)
    eps = torch.finfo(center.dtype).eps
    return center + float(sd) * standard.icdf(u.clamp(eps, 1.0 - eps))


def _truncated_normal_log_prob(value: torch.Tensor, center: torch.Tensor,
                               sd: float, lo: float, hi: float) -> torch.Tensor:
    standard = torch.distributions.Normal(
        torch.tensor(0.0, dtype=value.dtype, device=value.device),
        torch.tensor(1.0, dtype=value.dtype, device=value.device))
    z = (value - center) / float(sd)
    lower = standard.cdf((float(lo) - center) / float(sd))
    upper = standard.cdf((float(hi) - center) / float(sd))
    normalizer = (upper - lower).clamp_min(torch.finfo(value.dtype).tiny)
    density = standard.log_prob(z) - math.log(float(sd)) - torch.log(normalizer)
    valid = (value >= float(lo)) & (value <= float(hi))
    return torch.where(valid, density, torch.full_like(density, -torch.inf))


def _beta14_log_prob(value: torch.Tensor) -> torch.Tensor:
    valid = (value >= 0) & (value < 1)
    safe = value.clamp(torch.finfo(value.dtype).eps,
                       1.0 - torch.finfo(value.dtype).eps)
    density = (math.lgamma(LMC_ALPHA + LMC_BETA)
               - math.lgamma(LMC_ALPHA) - math.lgamma(LMC_BETA)
               + (LMC_ALPHA - 1.0) * torch.log(safe)
               + (LMC_BETA - 1.0) * torch.log1p(-safe))
    return torch.where(valid, density, torch.full_like(density, -torch.inf))


def separate_corr_bounds() -> dict[int, tuple[float, float]]:
    return {**MULTI_T_UNIFORM_BOUNDS, CORR_LOCAL_INDEX: (0.0, 1.0)}


def impact_tau_bounds() -> dict[int, tuple[float, float]]:
    return {**MULTI_T_UNIFORM_BOUNDS,
            TAU_DISP_INDEX: (0.0, 2.0), TAU_BD_INDEX: (0.0, 2.0)}


def vulnerability_scale_bounds() -> dict[int, tuple[float, float]]:
    return {**MULTI_T_UNIFORM_BOUNDS,
            A_DISP_INDEX: VULNERABILITY_BOUNDS,
            A_BD_INDEX: VULNERABILITY_BOUNDS}


def twofactor_lmc_bounds() -> dict[int, tuple[float, float]]:
    return {**MULTI_T_UNIFORM_BOUNDS,
            20: (0.0, 1.0), 21: (0.0, 1.0), 22: (0.0, 1.0)}


class SeparateCorrelationPrior:
    """Base prior with ``rho_local|rho_event`` shrunk around equality."""

    n_params = 21
    bounds = separate_corr_bounds()

    def __init__(self) -> None:
        self.base = MultiTPrior()

    def sample(self, n: int) -> torch.Tensor:
        base = self.base.sample(int(n))
        local = _truncated_normal_sample(
            base[:, 14], CORR_SHRINK_SD, 0.0, 1.0)
        return torch.cat((base, local[:, None]), dim=1)

    def log_prob(self, theta: torch.Tensor) -> torch.Tensor:
        theta = _as_matrix(theta, self.n_params, "separate-correlation")
        return (self.base.log_prob(theta[:, :BASE_DIM]).to(theta.device)
                + _truncated_normal_log_prob(
                    theta[:, CORR_LOCAL_INDEX], theta[:, 14],
                    CORR_SHRINK_SD, 0.0, 1.0))

    def within_support(self, theta: torch.Tensor) -> torch.Tensor:
        theta = _as_matrix(theta, self.n_params, "separate-correlation")
        local = theta[:, CORR_LOCAL_INDEX]
        return (self.base.within_support(theta[:, :BASE_DIM]).to(theta.device)
                & (local >= 0) & (local <= 1))


class ImpactTauPrior:
    """Direct impact-specific tau values, conditionally shrunk to tau_mort."""

    n_params = 22
    bounds = impact_tau_bounds()

    def __init__(self) -> None:
        self.base = MultiTPrior()

    def sample(self, n: int) -> torch.Tensor:
        base = self.base.sample(int(n))
        center = base[:, 1]
        extra = torch.stack((
            _truncated_normal_sample(center, TAU_SHRINK_SD, 0.0, 2.0),
            _truncated_normal_sample(center, TAU_SHRINK_SD, 0.0, 2.0)), dim=1)
        return torch.cat((base, extra), dim=1)

    def log_prob(self, theta: torch.Tensor) -> torch.Tensor:
        theta = _as_matrix(theta, self.n_params, "impact-tau")
        result = self.base.log_prob(theta[:, :BASE_DIM]).to(theta.device)
        for index in (TAU_DISP_INDEX, TAU_BD_INDEX):
            result = result + _truncated_normal_log_prob(
                theta[:, index], theta[:, 1], TAU_SHRINK_SD, 0.0, 2.0)
        return result

    def within_support(self, theta: torch.Tensor) -> torch.Tensor:
        theta = _as_matrix(theta, self.n_params, "impact-tau")
        extra = theta[:, TAU_DISP_INDEX:TAU_BD_INDEX + 1]
        return (self.base.within_support(theta[:, :BASE_DIM]).to(theta.device)
                & ((extra >= 0) & (extra <= 2)).all(1))


class VulnerabilityScalePrior:
    """Two parsimonious direct multipliers, shrunk around the base value one."""

    n_params = 22
    bounds = vulnerability_scale_bounds()

    def __init__(self) -> None:
        self.base = MultiTPrior()

    def sample(self, n: int) -> torch.Tensor:
        base = self.base.sample(int(n))
        center = torch.ones(int(n), dtype=base.dtype, device=base.device)
        extra = torch.stack((
            _truncated_normal_sample(center, VULNERABILITY_SHRINK_SD,
                                     *VULNERABILITY_BOUNDS),
            _truncated_normal_sample(center, VULNERABILITY_SHRINK_SD,
                                     *VULNERABILITY_BOUNDS)), dim=1)
        return torch.cat((base, extra), dim=1)

    def log_prob(self, theta: torch.Tensor) -> torch.Tensor:
        theta = _as_matrix(theta, self.n_params, "vulnerability-scale")
        result = self.base.log_prob(theta[:, :BASE_DIM]).to(theta.device)
        center = torch.ones(len(theta), dtype=theta.dtype, device=theta.device)
        for index in (A_DISP_INDEX, A_BD_INDEX):
            result = result + _truncated_normal_log_prob(
                theta[:, index], center, VULNERABILITY_SHRINK_SD,
                *VULNERABILITY_BOUNDS)
        return result

    def within_support(self, theta: torch.Tensor) -> torch.Tensor:
        theta = _as_matrix(theta, self.n_params, "vulnerability-scale")
        extra = theta[:, A_DISP_INDEX:A_BD_INDEX + 1]
        lo, hi = VULNERABILITY_BOUNDS
        return (self.base.within_support(theta[:, :BASE_DIM]).to(theta.device)
                & ((extra >= lo) & (extra <= hi)).all(1))


class TwoFactorLMCPrior:
    """Three independent ``Beta(1,4)`` short-range variance fractions."""

    n_params = 23
    bounds = twofactor_lmc_bounds()

    def __init__(self) -> None:
        self.base = MultiTPrior()
        self.weight = torch.distributions.Beta(LMC_ALPHA, LMC_BETA)

    def sample(self, n: int) -> torch.Tensor:
        weight = self.weight.sample((int(n), N_IMPACTS))
        return torch.cat((self.base.sample(int(n)), weight), dim=1)

    def log_prob(self, theta: torch.Tensor) -> torch.Tensor:
        theta = _as_matrix(theta, self.n_params, "two-factor-LMC")
        return (self.base.log_prob(theta[:, :BASE_DIM]).to(theta.device)
                + _beta14_log_prob(theta[:, LMC_WEIGHT_SLICE]).sum(1))

    def within_support(self, theta: torch.Tensor) -> torch.Tensor:
        theta = _as_matrix(theta, self.n_params, "two-factor-LMC")
        weight = theta[:, LMC_WEIGHT_SLICE]
        return (self.base.within_support(theta[:, :BASE_DIM]).to(theta.device)
                & ((weight >= 0) & (weight < 1)).all(1))


class SeparateCorrelationMultiTSimulator(MultiStudentTSimulator):
    """Separate equicorrelations for event and local Student-t blocks."""

    def _draw_errors_multi(self, i, theta, scales, tau):
        rho_event = theta[:, 14]
        rho_local = theta[:, CORR_LOCAL_INDEX]
        if bool(torch.all(rho_event == rho_local).item()):
            return super()._draw_errors_multi(i, theta[:, :BASE_DIM], scales, tau)
        batch = len(theta)
        nu = theta[:, 19].clamp(2.0, 200.0)
        event_chol = self._corr_chol(rho_event, self.dtype, self.device)
        local_chol = self._corr_chol(rho_local, self.dtype, self.device)
        chi2 = torch.distributions.Chi2(df=nu)
        event_scale = torch.sqrt(nu / chi2.sample().clamp_min(1e-6)).to(self.dtype)
        local_scale = torch.sqrt(nu / chi2.sample().clamp_min(1e-6)).to(self.dtype)
        normal = torch.randn(batch, N_IMPACTS, 1, dtype=self.dtype,
                             device=self.device)
        event_error = (scales[:, :, None] * (event_chol @ normal)
                       * event_scale[:, None, None])
        field = self._grf_for(i).draw(batch * N_IMPACTS).view(
            batch, N_IMPACTS, -1)
        local_error = ((tau[:, None] * scales)[:, :, None]
                       * torch.einsum("bkl,blj->bkj", local_chol, field)
                       * local_scale[:, None, None])
        return event_error, local_error


class ImpactTauMultiTSimulator(MultiStudentTSimulator):
    """Impact-specific local/event scale ratios with shared t mixtures."""

    @staticmethod
    def tau_vector(theta: torch.Tensor) -> torch.Tensor:
        return torch.stack((theta[:, 1], theta[:, TAU_DISP_INDEX],
                            theta[:, TAU_BD_INDEX]), dim=1)

    def _draw_errors_multi(self, i, theta, scales, tau):
        ratios = self.tau_vector(theta)
        if bool(torch.all(ratios == theta[:, 1:2]).item()):
            return super()._draw_errors_multi(i, theta[:, :BASE_DIM], scales, tau)
        batch = len(theta)
        nu = theta[:, 19].clamp(2.0, 200.0)
        chol = self._corr_chol(theta[:, 14], self.dtype, self.device)
        chi2 = torch.distributions.Chi2(df=nu)
        event_scale = torch.sqrt(nu / chi2.sample().clamp_min(1e-6)).to(self.dtype)
        local_scale = torch.sqrt(nu / chi2.sample().clamp_min(1e-6)).to(self.dtype)
        normal = torch.randn(batch, N_IMPACTS, 1, dtype=self.dtype,
                             device=self.device)
        event_error = (scales[:, :, None] * (chol @ normal)
                       * event_scale[:, None, None])
        field = self._grf_for(i).draw(batch * N_IMPACTS).view(
            batch, N_IMPACTS, -1)
        local_error = ((ratios * scales)[:, :, None]
                       * torch.einsum("bkl,blj->bkj", chol, field)
                       * local_scale[:, None, None])
        return event_error, local_error


class VulnerabilityScaleMultiTSimulator(MultiStudentTSimulator):
    """Mortality-fixed, impact-specific vulnerability-response multipliers."""

    @staticmethod
    def impact_damage(intensity: torch.Tensor, vulnerability: torch.Tensor,
                      multiplier: torch.Tensor) -> torch.Tensor:
        """``I + a_k V`` with shapes broadcastable to ``(B,K,J)``."""
        return intensity + multiplier * vulnerability

    def _simulate_event(self, i: int, theta: torch.Tensor):
        multiplier = torch.stack((torch.ones_like(theta[:, 0]),
                                  theta[:, A_DISP_INDEX],
                                  theta[:, A_BD_INDEX]), dim=1)
        if bool(torch.all(multiplier == 1).item()):
            return super()._simulate_event(i, theta[:, :BASE_DIM])

        event = self.events[i]
        prep, mprep = self._prep[i], self._mprep[i]
        batch = len(theta)
        sigma, tau, mu, kappa = theta[:, 0], theta[:, 1], theta[:, 2], theta[:, 3]
        beta_cov = theta[:, 4:9]
        b_night, b_first, b_nf = theta[:, 9], theta[:, 10], theta[:, 11]
        scales = torch.stack((sigma, theta[:, 12], theta[:, 13]), dim=1)
        mus = torch.stack((mu, theta[:, 15], theta[:, 17]), dim=1)
        kappas = torch.stack((kappa, theta[:, 16], theta[:, 18]), dim=1)
        event_error, local_error = self._draw_errors_multi(
            i, theta[:, :BASE_DIM], scales, tau)
        error = local_error.add_(event_error)

        vulnerability_cells = beta_cov @ prep["covs"].T
        night, first = prep["night"], prep["first_haz"]
        interaction = (night * first if self.use_legacy_interaction
                       else prep["first_haz_night"])
        vulnerability_hazard = (
            b_night[:, None] * night[None, :]
            + b_first[:, None] * first[None, :]
            + b_nf[:, None] * interaction[None, :]
            + self._extra_vuln_haz(i, theta[:, :BASE_DIM]))

        remaining = prep["pop_rounded"].expand(batch, -1).clone()
        deaths = torch.zeros(batch, event.n_cells, dtype=self.dtype,
                             device=self.device)
        displaced = torch.zeros_like(deaths)
        buildings = mprep["buildings"]
        has_buildings = buildings is not None
        if has_buildings:
            building_remaining = buildings.expand(batch, -1).clone()
            building_damaged = torch.zeros_like(deaths)

        for hazard in range(event.n_haz):
            intensity, below = prep["haz_mmi"][hazard]
            valid = prep["haz_masks"][hazard]
            vulnerability = (
                vulnerability_cells + vulnerability_hazard[:, hazard:hazard + 1]
                + self._extra_vuln_cell(
                    i, theta[:, :BASE_DIM], hazard, intensity))
            damage = self.impact_damage(
                intensity[None, None, :], vulnerability[:, None, :],
                multiplier[:, :, None])
            if self.apply_mmi_threshold:
                damage = torch.where(
                    below[None, None, :], torch.zeros_like(damage), damage)

            def probability(impact: int) -> torch.Tensor:
                z = ((damage[:, impact] + error[:, impact]
                      - mus[:, impact, None]) / kappas[:, impact, None])
                result = self._link_cdf(z, theta[:, :BASE_DIM])
                return torch.where(valid[None, :], result,
                                   torch.zeros_like(result)).clamp(0.0, 1.0)

            mortality_probability = probability(0)
            affected_probability = probability(1)
            displaced_probability = (
                affected_probability - mortality_probability).clamp_min(0.0)
            normalizer = (mortality_probability
                          + displaced_probability).clamp_min(1.0)
            q_mortality = mortality_probability / normalizer
            q_displaced = displaced_probability / normalizer
            new_deaths = torch.distributions.Binomial(
                total_count=remaining, probs=q_mortality,
                validate_args=False).sample()
            left = (remaining - new_deaths).clamp_min(0.0)
            q_conditional = (
                q_displaced / (1.0 - q_mortality).clamp_min(1e-12)
                ).clamp(0.0, 1.0)
            new_displaced = torch.distributions.Binomial(
                total_count=left, probs=q_conditional,
                validate_args=False).sample()
            deaths += new_deaths
            displaced += new_displaced
            remaining = (left - new_displaced).clamp_min(0.0)
            if has_buildings:
                new_damaged = torch.distributions.Binomial(
                    total_count=building_remaining, probs=probability(2),
                    validate_args=False).sample()
                building_damaged += new_damaged
                building_remaining = (building_remaining
                                      - new_damaged).clamp_min(0.0)

        cells = (deaths, displaced,
                 building_damaged if has_buildings else torch.zeros_like(deaths))
        totals = torch.stack([value.sum(1) for value in cells], dim=1)
        polygons = []
        for impact, name in enumerate(IMPACT_TYPES):
            matrix = mprep["mats"][name]
            if matrix is not None:
                polygons.append(cells[impact] @ matrix.T)
        polygon = (torch.cat(polygons, 1) if polygons else torch.zeros(
            batch, 0, dtype=self.dtype, device=self.device))
        return totals, polygon


class TwoFactorLMCMultiTSimulator(MultiStudentTSimulator):
    """Impact-loaded long/short local linear model of coregionalization."""

    def __init__(self, events, multi, *, rho_short: float = RHO_SHORT,
                 rho_long: float = RHO_H, **kwargs) -> None:
        if not (0 < float(rho_short) < float(rho_long)):
            raise ValueError("rho_short must be positive and below rho_long")
        super().__init__(events, multi, rho=float(rho_long), **kwargs)
        self.rho_short = float(rho_short)
        self.rho_long = float(rho_long)
        self._lmc_short_grf = {}
        self._lmc_outer_seed = int(torch.initial_seed())
        self._lmc_seedless_calls = 0

    def simulate(self, theta, subset="Train", seed=None, log_scale=True):
        if seed is None:
            self._lmc_seedless_calls += 1
            self._lmc_outer_seed = (int(torch.initial_seed())
                                    + 10_000_019 * self._lmc_seedless_calls)
        else:
            self._lmc_outer_seed = int(seed)
        return super().simulate(theta, subset=subset, seed=seed,
                                log_scale=log_scale)

    def reset_rng_buffers(self) -> None:
        super().reset_rng_buffers()
        for sampler in self._lmc_short_grf.values():
            sampler.reset()

    def _short_grf_for(self, event_index: int):
        if event_index not in self._lmc_short_grf:
            event = self.events[event_index]
            self._lmc_short_grf[event_index] = make_grf_sampler(
                event.nrow, event.ncol, event.exposed_idx,
                dtype=self.dtype, device=self.device, rho=self.rho_short)
        return self._lmc_short_grf[event_index]

    def _short_field(self, event_index: int, batch: int) -> torch.Tensor:
        sampler = self._short_grf_for(int(event_index))
        sampler.reset()
        seed = (self._lmc_outer_seed + LMC_SHORT_FIELD_SEED_OFFSET
                + 1_000_003 * int(event_index))
        if self.device.type == "cuda":
            index = (self.device.index if self.device.index is not None
                     else torch.cuda.current_device())
            devices = [index]
        else:
            index, devices = None, []
        with torch.random.fork_rng(devices=devices, enabled=True):
            if index is None:
                torch.manual_seed(int(seed))
            else:
                torch.cuda.default_generators[index].manual_seed(int(seed))
            return sampler.draw(batch * N_IMPACTS).view(
                batch, N_IMPACTS, -1)

    @staticmethod
    def mix_fields(weight: torch.Tensor, long: torch.Tensor,
                   short: torch.Tensor) -> torch.Tensor:
        if long.shape != short.shape or long.ndim != 3:
            raise ValueError("long/short fields require equal (B,K,J) shapes")
        weight = torch.as_tensor(weight, dtype=long.dtype,
                                 device=long.device)
        if weight.shape != long.shape[:2] or not bool(torch.isfinite(weight).all()) \
                or bool(((weight < 0) | (weight > 1)).any()):
            raise ValueError("LMC weights require one finite [0,1] value per row/impact")
        return (torch.sqrt(1.0 - weight)[:, :, None] * long
                + torch.sqrt(weight)[:, :, None] * short)

    @staticmethod
    def covariance(rho_cross: torch.Tensor, weight: torch.Tensor,
                   correlation_long: float = 1.0,
                   correlation_short: float = 1.0) -> torch.Tensor:
        """Analytic local covariance at a chosen spatial separation."""
        rho = torch.as_tensor(rho_cross, dtype=weight.dtype,
                              device=weight.device).reshape(-1)
        if weight.ndim != 2 or weight.shape != (len(rho), N_IMPACTS):
            raise ValueError("rho/weight batch mismatch")
        eye = torch.eye(N_IMPACTS, dtype=weight.dtype, device=weight.device)
        ones = torch.ones_like(eye)
        cross = ((1.0 - rho)[:, None, None] * eye
                 + rho[:, None, None] * ones)
        loading = torch.sqrt(1.0 - weight)
        long_cov = (loading[:, :, None] * loading[:, None, :] * cross
                    * float(correlation_long))
        short_cov = (torch.diag_embed(weight) * float(correlation_short))
        return long_cov + short_cov

    def _draw_errors_multi(self, i, theta, scales, tau):
        weight = theta[:, LMC_WEIGHT_SLICE]
        if bool(torch.all(weight == 0).item()):
            return super()._draw_errors_multi(i, theta[:, :BASE_DIM], scales, tau)
        batch = len(theta)
        nu = theta[:, 19].clamp(2.0, 200.0)
        chol = self._corr_chol(theta[:, 14], self.dtype, self.device)
        chi2 = torch.distributions.Chi2(df=nu)
        event_scale = torch.sqrt(nu / chi2.sample().clamp_min(1e-6)).to(self.dtype)
        local_scale = torch.sqrt(nu / chi2.sample().clamp_min(1e-6)).to(self.dtype)
        normal = torch.randn(batch, N_IMPACTS, 1, dtype=self.dtype,
                             device=self.device)
        event_error = (scales[:, :, None] * (chol @ normal)
                       * event_scale[:, None, None])
        long = self._grf_for(i).draw(batch * N_IMPACTS).view(
            batch, N_IMPACTS, -1)
        long = torch.einsum("bkl,blj->bkj", chol, long)
        short = self._short_field(i, batch)
        field = self.mix_fields(weight, long, short)
        local_error = ((tau[:, None] * scales)[:, :, None]
                       * local_scale[:, None, None] * field)
        return event_error, local_error


SEPARATE_CORR_NAMES = list(BASE_PARAMETER_NAMES)
SEPARATE_CORR_NAMES[14] = "rho_event"
SEPARATE_CORR_NAMES += ["rho_local"]

IMPACT_TAU_NAMES = list(BASE_PARAMETER_NAMES)
IMPACT_TAU_NAMES[1] = "tau_mort"
IMPACT_TAU_NAMES += ["tau_disp", "tau_bd"]

VULNERABILITY_SCALE_NAMES = list(BASE_PARAMETER_NAMES) + ["a_disp", "a_bd"]
TWOFACTOR_LMC_NAMES = list(BASE_PARAMETER_NAMES) + [
    "w_short_mort", "w_short_disp", "w_short_bd"]


__all__ = [
    "A_BD_INDEX", "A_DISP_INDEX", "BASE_DIM", "CORR_LOCAL_INDEX",
    "IMPACT_TAU_NAMES", "ImpactTauMultiTSimulator", "ImpactTauPrior",
    "LMC_WEIGHT_SLICE", "SEPARATE_CORR_NAMES",
    "SeparateCorrelationMultiTSimulator", "SeparateCorrelationPrior",
    "TAU_BD_INDEX", "TAU_DISP_INDEX", "TWOFACTOR_LMC_NAMES",
    "TwoFactorLMCMultiTSimulator", "TwoFactorLMCPrior",
    "VULNERABILITY_SCALE_NAMES", "VulnerabilityScaleMultiTSimulator",
    "VulnerabilityScalePrior", "impact_tau_bounds", "separate_corr_bounds",
    "twofactor_lmc_bounds", "vulnerability_scale_bounds",
]
