"""Phase 26 partial local-field sharing across hazards and joint impacts.

The established multivariate Student-t simulator uses one spatial local field
for every hazard of an event.  This isolated variant replaces that field, only
for multi-hazard events, by

    Z_h = sqrt(phi) L Z_shared + sqrt(1-phi) L Z_specific,h,

where ``L L'`` is the established mortality/displacement/building correlation
matrix.  Conditional on the common event-level Student-t scale, every hazard
therefore retains unit marginal spatial variance and the same cross-impact
correlation, while cross-hazard local covariance is multiplied by ``phi``.
The event error and Student-t scale remain shared across hazards, as in the
base scientific model; ``phi`` does not claim to remove those dependence
channels.

``phi=1`` and every single-hazard event dispatch to ``MultiStudentTSimulator``
without entering the new RNG path.  The base model is consequently bit exact
at the homogeneous null used by the fixed-ladder screen.
"""

from __future__ import annotations

import math

import torch

from .config import MULTI_T_UNIFORM_BOUNDS
from .data import IMPACT_TYPES
from .grf import make_grf_sampler
from .multisim import MultiStudentTSimulator, N_IMPACTS
from .priors import MultiTPrior


PHI_INDEX = 20
N_PARAMS = 21
DELTA_ALPHA = 1.0
DELTA_BETA = 4.0
SPECIFIC_FIELD_SEED_OFFSET = 26_110_019


def joint_hazard_share_bounds() -> dict[int, tuple[float, float]]:
    """Established 20-D support plus the sharing fraction ``phi``."""

    return {**MULTI_T_UNIFORM_BOUNDS, PHI_INDEX: (0.0, 1.0)}


class JointHazardShareMultiTPrior:
    """Joint Student-t prior plus ``delta=1-phi ~ Beta(1,4)``."""

    n_params = N_PARAMS
    bounds = joint_hazard_share_bounds()

    def __init__(self) -> None:
        self.base = MultiTPrior()
        self.delta = torch.distributions.Beta(DELTA_ALPHA, DELTA_BETA)

    def sample(self, n: int) -> torch.Tensor:
        if int(n) < 1:
            raise ValueError("prior sample size must be positive")
        delta = self.delta.sample((int(n), 1)).reshape(int(n), 1)
        return torch.cat((self.base.sample(int(n)), 1.0 - delta), dim=1)

    def log_prob(self, theta: torch.Tensor) -> torch.Tensor:
        if theta.ndim == 1:
            theta = theta[None, :]
        if theta.ndim != 2 or theta.shape[1] != N_PARAMS:
            raise ValueError("joint hazard-share theta must have 21 columns")
        base = self.base.log_prob(theta[:, :PHI_INDEX]).to(theta.device)
        delta = 1.0 - theta[:, PHI_INDEX]
        valid = (delta >= 0) & (delta < 1)
        safe = delta.clamp(
            torch.finfo(theta.dtype).eps,
            1 - torch.finfo(theta.dtype).eps)
        density = (
            math.lgamma(DELTA_ALPHA + DELTA_BETA)
            - math.lgamma(DELTA_ALPHA) - math.lgamma(DELTA_BETA)
            + (DELTA_ALPHA - 1) * torch.log(safe)
            + (DELTA_BETA - 1) * torch.log1p(-safe))
        return base + torch.where(
            valid, density, torch.full_like(density, -torch.inf))

    def within_support(self, theta: torch.Tensor) -> torch.Tensor:
        if theta.ndim == 1:
            theta = theta[None, :]
        if theta.ndim != 2 or theta.shape[1] != N_PARAMS:
            raise ValueError("joint hazard-share theta must have 21 columns")
        phi = theta[:, PHI_INDEX]
        return (self.base.within_support(theta[:, :PHI_INDEX]).to(theta.device)
                & (phi > 0) & (phi <= 1))


class JointHazardShareMultiTSimulator(MultiStudentTSimulator):
    """Joint Student-t simulator with partially shared local hazard fields."""

    def __init__(self, events, multi, **kwargs) -> None:
        super().__init__(events, multi, **kwargs)
        self._hazard_specific_grf = {}
        self._hazard_share_outer_seed = int(torch.initial_seed())
        self._hazard_share_seedless_calls = 0

    def simulate(self, theta, subset="Train", seed=None, log_scale=True):
        if seed is None:
            self._hazard_share_seedless_calls += 1
            self._hazard_share_outer_seed = (
                int(torch.initial_seed())
                + 10_000_019 * self._hazard_share_seedless_calls)
        else:
            self._hazard_share_outer_seed = int(seed)
        return super().simulate(
            theta, subset=subset, seed=seed, log_scale=log_scale)

    def reset_rng_buffers(self) -> None:
        super().reset_rng_buffers()
        for sampler in self._hazard_specific_grf.values():
            sampler.reset()

    def _specific_grf_for(self, event_index: int):
        if event_index not in self._hazard_specific_grf:
            event = self.events[event_index]
            self._hazard_specific_grf[event_index] = make_grf_sampler(
                event.nrow, event.ncol, event.exposed_idx,
                dtype=self.dtype, device=self.device, rho=self.rho)
        return self._hazard_specific_grf[event_index]

    def _specific_field(
            self, event_index: int, hazard_index: int, batch: int,
    ) -> torch.Tensor:
        """Draw a private spatial field without advancing the base RNG.

        Distinct event/hazard seeds and a distinct GRF sampler make the fields
        independent.  ``fork_rng`` restores the base CPU/device RNG state on
        exit, so adding this mechanism does not shift the shared-field or
        count-sampling stream used by the fixed ladder.
        """

        sampler = self._specific_grf_for(int(event_index))
        sampler.reset()
        seed = (self._hazard_share_outer_seed + SPECIFIC_FIELD_SEED_OFFSET
                + 1_000_003 * int(event_index)
                + 10_007 * int(hazard_index))
        if self.device.type == "cuda":
            device_index = (self.device.index if self.device.index is not None
                            else torch.cuda.current_device())
            devices = [device_index]
        else:
            device_index, devices = None, []
        with torch.random.fork_rng(devices=devices, enabled=True):
            if device_index is None:
                torch.manual_seed(int(seed))
            else:
                torch.cuda.default_generators[device_index].manual_seed(
                    int(seed))
            return sampler.draw(batch * N_IMPACTS).view(
                batch, N_IMPACTS, -1)

    @staticmethod
    def mix_local_fields(
            phi: torch.Tensor, shared: torch.Tensor,
            specific: torch.Tensor,
    ) -> torch.Tensor:
        """Variance-preserving field mixture, exposed for algebra tests."""

        if shared.shape != specific.shape or shared.ndim != 3:
            raise ValueError("shared/specific fields must have equal (B,K,J) shape")
        value = torch.as_tensor(
            phi, dtype=shared.dtype, device=shared.device).reshape(-1)
        if value.shape != (len(shared),) or not bool(torch.isfinite(value).all()) \
                or bool(((value < 0) | (value > 1)).any()):
            raise ValueError("phi must provide one finite [0,1] value per row")
        return (torch.sqrt(value)[:, None, None] * shared
                + torch.sqrt(1.0 - value)[:, None, None] * specific)

    def _simulate_event(self, i: int, theta: torch.Tensor):
        event = self.events[i]
        phi = theta[:, PHI_INDEX].clamp(0.0, 1.0)
        # This boundary is the deployment null.  It intentionally preserves
        # both arithmetic and the complete base RNG-consumption order.
        if event.n_haz == 1 or bool(torch.all(phi == 1).item()):
            return super()._simulate_event(i, theta[:, :PHI_INDEX])

        prep, mprep = self._prep[i], self._mprep[i]
        batch = theta.shape[0]
        sigma, tau = theta[:, 0], theta[:, 1]
        mu, kappa = theta[:, 2], theta[:, 3]
        beta_cov = theta[:, 4:9]
        b_night, b_first, b_nf = theta[:, 9], theta[:, 10], theta[:, 11]
        scales = torch.stack(
            (sigma, theta[:, 12], theta[:, 13]), dim=1)
        mus = torch.stack((mu, theta[:, 15], theta[:, 17]), dim=1)
        kappas = torch.stack(
            (kappa, theta[:, 16], theta[:, 18]), dim=1)
        nu = theta[:, 19].clamp(2.0, 200.0)
        chol = self._corr_chol(theta[:, 14], self.dtype, self.device)

        chi2 = torch.distributions.Chi2(df=nu)
        event_scale = torch.sqrt(
            nu / chi2.sample().clamp_min(1e-6)).to(self.dtype)
        local_scale = torch.sqrt(
            nu / chi2.sample().clamp_min(1e-6)).to(self.dtype)
        event_normal = torch.randn(
            batch, N_IMPACTS, 1, dtype=self.dtype, device=self.device)
        event_error = (scales[:, :, None] * (chol @ event_normal)
                       * event_scale[:, None, None])

        shared = self._grf_for(i).draw(batch * N_IMPACTS).view(
            batch, N_IMPACTS, -1)
        shared = torch.einsum("bkl,blj->bkj", chol, shared)
        local_multiplier = ((tau[:, None] * scales)[:, :, None]
                            * local_scale[:, None, None])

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
        deaths = torch.zeros(
            batch, event.n_cells, dtype=self.dtype, device=self.device)
        displaced = torch.zeros_like(deaths)
        buildings = mprep["buildings"]
        has_buildings = buildings is not None
        if has_buildings:
            building_remaining = buildings.expand(batch, -1).clone()
            building_damaged = torch.zeros_like(deaths)

        for hazard in range(event.n_haz):
            # Generate and consume only one hazard-specific field at a time;
            # this bounds peak memory for the 9--11 hazard events.
            specific = self._specific_field(i, hazard, batch)
            specific = torch.einsum("bkl,blj->bkj", chol, specific)
            field = self.mix_local_fields(phi, shared, specific)
            error = event_error + local_multiplier * field

            mmi, below = prep["haz_mmi"][hazard]
            valid = prep["haz_masks"][hazard]
            damage = (mmi[None, :] + vulnerability
                      + hazard_vulnerability[:, hazard:hazard + 1]
                      + self._extra_vuln_cell(i, theta, hazard, mmi))
            if self.apply_mmi_threshold:
                damage = torch.where(
                    below[None, :], torch.zeros_like(damage), damage)

            def probability(impact: int) -> torch.Tensor:
                z = ((damage + error[:, impact] - mus[:, impact, None])
                     / kappas[:, impact, None])
                result = self._link_cdf(z, theta)
                return torch.where(
                    valid[None, :], result,
                    torch.zeros_like(result)).clamp(0.0, 1.0)

            mortality_probability = probability(0)
            affected_probability = probability(1)
            displaced_probability = (
                affected_probability - mortality_probability).clamp_min(0.0)
            normalizer = (
                mortality_probability + displaced_probability).clamp_min(1.0)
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
                building_remaining = (
                    building_remaining - new_damaged).clamp_min(0.0)

        cells = [deaths, displaced,
                 building_damaged if has_buildings else torch.zeros_like(deaths)]
        totals = torch.stack([value.sum(1) for value in cells], dim=1)
        polygons = []
        for impact, impact_name in enumerate(IMPACT_TYPES):
            matrix = mprep["mats"][impact_name]
            if matrix is not None:
                polygons.append(cells[impact] @ matrix.T)
        polygon = (torch.cat(polygons, dim=1) if polygons else torch.zeros(
            batch, 0, dtype=self.dtype, device=self.device))
        return totals, polygon
