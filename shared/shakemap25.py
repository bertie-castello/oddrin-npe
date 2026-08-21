"""Bounded propagation of the archived cellwise ShakeMap MMI uncertainty.

The Sept25 raw ODD archive supplies a conditional MMI mean and a pointwise
standard deviation, but it does not retain a covariance matrix (nor separate
``phi`` and ``tau`` grids).  This module therefore makes the covariance
assumption explicit and fixed:

``lb13`` (primary)
    ShakeMap's current documented proxy for MMI: treat it as SA(1.0) in the
    Loth--Baker (2013) spatial cross-correlation function.  At a common period
    of 1 s its rounded coefficients are

        .33 exp(-3 h / 20 km) + .48 exp(-3 h / 70 km)
        + .20 1[h = 0].

    The three rounded coefficients are normalised by 1.01 so that multiplying
    by the archived ``hazSD`` preserves its marginal variance exactly.

``jb09`` (fixed sensitivity)
    Jayaram--Baker (2009) at 1 s:

        exp(-3 h / 25.7 km).

The fields are independent between distinct hazard occurrences and independent
of ODDRIN's vulnerability-error fields.  These are transparent working
assumptions, not covariance information inferred from ``hazSD``.  A bounded
parameter ``c`` scales the published SD (``c=1`` is the full value), and
``c=0`` is special-cased to the exact established Student-t simulator and RNG
path.  MMI is clipped to ShakeMap's documented GMICE range [1, 10] before the
existing whole-damage threshold is applied.
"""

from __future__ import annotations

import math

import torch

from .config import CELL_RES, LOG_OFFSET, MMI_THRESHOLD, UNIFORM_BOUNDS
from .grf import _next_fast_size
from .priors import Prior
from .robust_sim import NU_MAX, NU_MIN, StudentTSimulator


C_ALPHA = 1.0
C_BETA = 4.0
C_INDEX = 13
N_PARAMS = 14

LB13_WEIGHTS_RAW = (0.33, 0.48, 0.20)
LB13_WEIGHTS = tuple(value / sum(LB13_WEIGHTS_RAW)
                     for value in LB13_WEIGHTS_RAW)
LB13_DECAY_KM = (20.0 / 3.0, 70.0 / 3.0)
JB09_DECAY_KM = 25.7 / 3.0
EARTH_KM_PER_DEGREE = 111.195
MMI_MIN = 1.0
MMI_MAX = 10.0
FIELD_SEED_OFFSET = 25_410_019


def shakemap_bounds() -> dict[int, tuple[float, float]]:
    return {**UNIFORM_BOUNDS, 12: (NU_MIN, NU_MAX), C_INDEX: (0.0, 1.0)}


def correlation_at_distance(distance_km: torch.Tensor | float,
                            family: str = "lb13") -> torch.Tensor:
    """The fixed, unit-diagonal correlation used by a screen family."""
    distance = torch.as_tensor(distance_km, dtype=torch.float64)
    if bool((distance < 0).any()):
        raise ValueError("separation distances must be nonnegative")
    if family == "lb13":
        short, long, nugget = LB13_WEIGHTS
        result = (short * torch.exp(-distance / LB13_DECAY_KM[0])
                  + long * torch.exp(-distance / LB13_DECAY_KM[1]))
        result = result + nugget * (distance == 0).to(result.dtype)
        return result
    if family == "jb09":
        return torch.exp(-distance / JB09_DECAY_KM)
    raise ValueError("correlation family must be 'lb13' or 'jb09'")


def perturb_mmi(nominal: torch.Tensor, hazard_sd: torch.Tensor,
                standard_field: torch.Tensor,
                multiplier: torch.Tensor) -> torch.Tensor:
    """Apply the bounded SD multiplier on MMI's continuous [1,10] scale."""
    return (nominal[None, :] + multiplier[:, None]
            * hazard_sd[None, :] * standard_field).clamp(MMI_MIN, MMI_MAX)


class ShakeMapUncertaintyPrior:
    """Student-t prior plus ``c ~ Beta(1,4)`` on the SD multiplier."""

    n_params = N_PARAMS
    bounds = shakemap_bounds()

    def __init__(self):
        self.base = Prior()
        self.beta = torch.distributions.Beta(C_ALPHA, C_BETA)

    def sample(self, n: int) -> torch.Tensor:
        nu = NU_MIN + (NU_MAX - NU_MIN) * torch.rand(n, 1)
        multiplier = self.beta.sample((n, 1)).reshape(n, 1)
        return torch.cat([self.base.sample(n), nu, multiplier], dim=1)

    def log_prob(self, theta: torch.Tensor) -> torch.Tensor:
        if theta.ndim == 1:
            theta = theta[None, :]
        if theta.ndim != 2 or theta.shape[1] != N_PARAMS:
            raise ValueError("ShakeMap-uncertainty theta must have 14 columns")
        lp = self.base.log_prob(theta[:, :12]).to(theta.device)
        nu = theta[:, 12]
        ok_nu = (nu >= NU_MIN) & (nu <= NU_MAX)
        lp = lp + torch.where(
            ok_nu, torch.full_like(lp, -math.log(NU_MAX - NU_MIN)),
            torch.full_like(lp, -torch.inf))
        multiplier = theta[:, C_INDEX]
        ok_c = (multiplier >= 0) & (multiplier < 1)
        safe = multiplier.clamp(torch.finfo(theta.dtype).eps,
                                1 - torch.finfo(theta.dtype).eps)
        beta_lp = (math.lgamma(C_ALPHA + C_BETA)
                   - math.lgamma(C_ALPHA) - math.lgamma(C_BETA)
                   + (C_ALPHA - 1) * torch.log(safe)
                   + (C_BETA - 1) * torch.log1p(-safe))
        return lp + torch.where(ok_c, beta_lp,
                                torch.full_like(beta_lp, -torch.inf))

    def within_support(self, theta: torch.Tensor) -> torch.Tensor:
        if theta.ndim == 1:
            theta = theta[None, :]
        if theta.ndim != 2 or theta.shape[1] != N_PARAMS:
            raise ValueError("ShakeMap-uncertainty theta must have 14 columns")
        c = theta[:, C_INDEX]
        return (self.base.within_support(theta[:, :12]).to(theta.device)
                & (theta[:, 12] >= NU_MIN) & (theta[:, 12] <= NU_MAX)
                & (c >= 0) & (c < 1))


class _PhysicalExponentialSampler:
    """Exponential GRF on a lon/lat grid using local physical-km spacings."""

    def __init__(self, nrow: int, ncol: int, flat_idx: torch.Tensor,
                 latitude: float, decay_km: float, *, dtype, device,
                 cholesky_max_cells: int = 1_500):
        self.nrow, self.ncol = int(nrow), int(ncol)
        self.flat_idx = flat_idx.to(torch.long)
        self.dtype, self.device = dtype, torch.device(device)
        self.decay_km = float(decay_km)
        self.dy = EARTH_KM_PER_DEGREE * CELL_RES
        self.dx = self.dy * max(math.cos(math.radians(float(latitude))), 0.10)
        self._pending = None
        self._cholesky = len(flat_idx) <= cholesky_max_cells
        if self._cholesky:
            row = (self.flat_idx // self.ncol).to(torch.float64) * self.dy
            col = (self.flat_idx % self.ncol).to(torch.float64) * self.dx
            distance = torch.sqrt(
                (row[:, None] - row[None, :]).square()
                + (col[:, None] - col[None, :]).square())
            covariance = torch.exp(-distance / self.decay_km)
            covariance += 1e-10 * torch.eye(len(flat_idx), dtype=torch.float64)
            self.factor = torch.linalg.cholesky(covariance).to(
                dtype=dtype, device=self.device)
        else:
            pad_y = int(math.ceil(5.0 * self.decay_km / self.dy))
            pad_x = int(math.ceil(5.0 * self.decay_km / self.dx))
            min_y = int(math.ceil(10.0 * self.decay_km / self.dy))
            min_x = int(math.ceil(10.0 * self.decay_km / self.dx))
            rows = _next_fast_size(max(self.nrow + pad_y, min_y))
            cols = _next_fast_size(max(self.ncol + pad_x, min_x))
            for _ in range(4):
                eigenvalues = self._eigenvalues(rows, cols)
                tolerance = -1e-9 * eigenvalues.max().item()
                if eigenvalues.min().item() >= tolerance:
                    break
                rows = _next_fast_size(int(rows * 1.5))
                cols = _next_fast_size(int(cols * 1.5))
            else:
                negative = (-eigenvalues).clamp_min(0).sum()
                positive = eigenvalues.clamp_min(0).sum().clamp_min(1e-15)
                if float(negative / positive) > 1e-3:
                    raise ValueError("physical-km circulant embedding is not PSD")
            self.rows, self.cols = rows, cols
            self.sqrt_eigenvalues = torch.sqrt(
                eigenvalues.clamp_min(0) / (rows * cols)).to(
                    dtype=dtype, device=self.device)
            self.flat_idx_device = self.flat_idx.to(self.device)

    def _eigenvalues(self, rows: int, cols: int) -> torch.Tensor:
        y = torch.arange(rows, dtype=torch.float64)
        x = torch.arange(cols, dtype=torch.float64)
        y = torch.minimum(y, rows - y) * self.dy
        x = torch.minimum(x, cols - x) * self.dx
        distance = torch.sqrt(y[:, None].square() + x[None, :].square())
        covariance = torch.exp(-distance / self.decay_km)
        return torch.fft.fft2(covariance).real

    def reset(self) -> None:
        self._pending = None

    def draw(self, n: int, generator: torch.Generator) -> torch.Tensor:
        if self._cholesky:
            normal = torch.randn(n, len(self.flat_idx), dtype=self.dtype,
                                 device=self.device, generator=generator)
            return normal @ self.factor.T
        pieces = []
        remaining = n
        if self._pending is not None:
            take = min(remaining, self._pending.shape[0])
            pieces.append(self._pending[:take])
            self._pending = (self._pending[take:]
                             if take < self._pending.shape[0] else None)
            remaining -= take
        if remaining:
            pairs = (remaining + 1) // 2
            noise = torch.randn(pairs, self.rows, self.cols, 2,
                                dtype=self.dtype, device=self.device,
                                generator=generator)
            fields = torch.fft.fft2(
                self.sqrt_eigenvalues * torch.view_as_complex(noise))
            fields = torch.cat([fields.real, fields.imag], dim=0)
            fields = fields[:, :self.nrow, :self.ncol].reshape(
                2 * pairs, -1)[:, self.flat_idx_device]
            if len(fields) > remaining:
                self._pending = fields[remaining:]
            pieces.append(fields[:remaining])
        return torch.cat(pieces, dim=0) if len(pieces) > 1 else pieces[0]


class FixedMMIFieldSampler:
    """Draw the fixed LB13 or JB09 standardised field at exposed cells."""

    def __init__(self, nrow: int, ncol: int, flat_idx: torch.Tensor,
                 latitude: float, family: str, *, dtype=torch.float32,
                 device=None):
        self.family = family
        self.dtype = dtype
        self.device = torch.device(device or "cpu")
        if family == "lb13":
            self.components = [
                _PhysicalExponentialSampler(
                    nrow, ncol, flat_idx, latitude, decay,
                    dtype=dtype, device=self.device)
                for decay in LB13_DECAY_KM]
            self.weights = LB13_WEIGHTS
        elif family == "jb09":
            self.components = [_PhysicalExponentialSampler(
                nrow, ncol, flat_idx, latitude, JB09_DECAY_KM,
                dtype=dtype, device=self.device)]
            self.weights = (1.0, 0.0)
        else:
            raise ValueError("correlation family must be 'lb13' or 'jb09'")
        self.generator = torch.Generator(device=self.device)

    def seed(self, seed: int) -> None:
        self.generator.manual_seed(int(seed))
        for component in self.components:
            component.reset()

    def draw(self, n: int) -> torch.Tensor:
        if self.family == "lb13":
            short, long, nugget = self.weights
            result = math.sqrt(short) * self.components[0].draw(
                n, self.generator)
            result = result + math.sqrt(long) * self.components[1].draw(
                n, self.generator)
            independent = torch.randn(
                result.shape, dtype=self.dtype, device=self.device,
                generator=self.generator)
            return result + math.sqrt(nugget) * independent
        return self.components[0].draw(n, self.generator)


class ShakeMapUncertaintyStudentTSimulator(StudentTSimulator):
    """Student-t simulator with a fixed-correlated ``c * hazSD`` MMI field."""

    def __init__(self, events, hazard_sd: list[torch.Tensor | None],
                 latitude: list[float], correlation_family: str = "lb13",
                 **kwargs):
        if len(hazard_sd) != len(events) or len(latitude) != len(events):
            raise ValueError("hazard SD/latitude lists must align with events")
        if correlation_family not in {"lb13", "jb09"}:
            raise ValueError("correlation family must be 'lb13' or 'jb09'")
        super().__init__(events, **kwargs)
        self.correlation_family = correlation_family
        self.latitude = [float(value) for value in latitude]
        self.hazard_sd = []
        self.hazard_sd_available = []
        for event, value in zip(events, hazard_sd):
            if value is None:
                self.hazard_sd.append(torch.zeros_like(event.haz_mmi,
                                                        device=self.device))
                self.hazard_sd_available.append(False)
                continue
            value = torch.as_tensor(value, dtype=self.dtype)
            if value.shape != event.haz_mmi.shape:
                raise ValueError(f"{event.name}: hazSD shape mismatch")
            relevant = torch.isfinite(event.haz_mmi)
            if not torch.isfinite(value[relevant]).all() \
                    or bool((value[relevant] < 0).any()):
                raise ValueError(f"{event.name}: invalid relevant hazSD")
            value = torch.where(relevant, value, torch.zeros_like(value))
            self.hazard_sd.append(value.to(self.device))
            self.hazard_sd_available.append(True)
        self._mmi_fields = {}
        self._mmi_outer_seed = int(torch.initial_seed())

    def reset_rng_buffers(self):
        super().reset_rng_buffers()
        for field in self._mmi_fields.values():
            for component in field.components:
                component.reset()

    def _field_seed(self, event_index: int, hazard_index: int) -> int:
        return (self._mmi_outer_seed + FIELD_SEED_OFFSET
                + 1_000_003 * int(event_index) + 10_007 * int(hazard_index))

    def _field_for(self, event_index: int, hazard_index: int
                   ) -> FixedMMIFieldSampler:
        key = (int(event_index), int(hazard_index))
        if key not in self._mmi_fields:
            event = self.events[event_index]
            field = FixedMMIFieldSampler(
                event.nrow, event.ncol, event.exposed_idx,
                self.latitude[event_index], self.correlation_family,
                dtype=self.dtype, device=self.device)
            field.seed(self._field_seed(*key))
            self._mmi_fields[key] = field
        return self._mmi_fields[key]

    def simulate(self, theta, subset="Train", seed=None, log_scale=True):
        outer_seed = int(torch.initial_seed()) if seed is None else int(seed)
        if seed is not None or outer_seed != self._mmi_outer_seed:
            self._mmi_outer_seed = outer_seed
            for (event_index, hazard_index), field in self._mmi_fields.items():
                field.seed(self._field_seed(event_index, hazard_index))
        return super().simulate(theta, subset=subset, seed=seed,
                                log_scale=log_scale)

    def _simulate_event(self, i: int, theta: torch.Tensor):
        multiplier = theta[:, C_INDEX]
        # Exact Student-t null.  Unusable archived SD events are kept on this
        # nominal path for every multiplier; no interpolation is invented.
        if (not self.hazard_sd_available[i]
                or bool(torch.all(multiplier == 0).item())):
            return super()._simulate_event(i, theta[:, :C_INDEX])

        event = self.events[i]
        prep = self._prep[i]
        batch = theta.shape[0]
        base_theta = theta[:, :C_INDEX]
        sigma, tau = theta[:, 0], theta[:, 1]
        mu, kappa = theta[:, 2], theta[:, 3]
        beta_cov = theta[:, 4:9]
        b_night, b_first, b_nf = theta[:, 9], theta[:, 10], theta[:, 11]

        eps_event, xi = self._draw_errors(i, base_theta, sigma, tau)
        vulnerability = beta_cov @ prep["covs"].T + eps_event + xi
        night, first = prep["night"], prep["first_haz"]
        interaction = (night * first if self.use_legacy_interaction
                       else prep["first_haz_night"])
        hazard_vulnerability = (
            b_night[:, None] * night[None, :]
            + b_first[:, None] * first[None, :]
            + b_nf[:, None] * interaction[None, :])
        hazard_vulnerability = (hazard_vulnerability
                                + self._extra_vuln_haz(i, base_theta))

        remaining = prep["pop_rounded"].expand(batch, -1).clone()
        deaths = torch.zeros(batch, event.n_cells, dtype=self.dtype,
                             device=self.device)
        for hazard_index in range(event.n_haz):
            nominal, _ = prep["haz_mmi"][hazard_index]
            valid = prep["haz_masks"][hazard_index]
            standard_field = self._field_for(i, hazard_index).draw(batch)
            mmi = perturb_mmi(
                nominal, self.hazard_sd[i][:, hazard_index],
                standard_field, multiplier)
            latent = (mmi + vulnerability
                      + hazard_vulnerability[:, hazard_index:hazard_index + 1])
            if self.apply_mmi_threshold:
                latent = torch.where(
                    valid[None, :] & (mmi < MMI_THRESHOLD),
                    torch.zeros_like(latent), latent)
            probability = self._link_cdf(
                (latent - mu[:, None]) / kappa[:, None], base_theta)
            probability = torch.where(valid[None, :], probability,
                                      torch.zeros_like(probability)).clamp(0, 1)
            sampled = torch.distributions.Binomial(
                total_count=remaining, probs=probability,
                validate_args=False).sample()
            deaths += sampled
            remaining = (remaining - sampled).clamp_min(0)

        total = deaths.sum(1)
        if prep["poly_mat"] is None:
            polygon = torch.zeros(batch, 0, dtype=self.dtype,
                                  device=self.device)
        else:
            polygon = deaths @ prep["poly_mat"].T
        return total, polygon
