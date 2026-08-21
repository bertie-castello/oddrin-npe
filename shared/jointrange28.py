"""Phase 28: a shared two-scale spatial range for all three impacts.

This is the joint-impact analogue of the earlier mortality-only two-scale
screen.  The established multivariate Student-t model fixes the local GRF
range at one degree.  Here its local field is

    Z_w = sqrt(1-w) Z_long + sqrt(w) Z_short,

where both fields have unit marginal variance, ``rho_long=1`` degree and
``rho_short=0.15`` degree.  The same ``w`` applies to mortality,
displacement, and building damage, while the established cross-impact
Cholesky factor is applied after mixing.  Thus ``w`` changes spatial shape,
not marginal variance or same-cell cross-impact correlation.

``w=0`` dispatches to :class:`MultiStudentTSimulator` and is bit exact.  For
nonzero ``w`` the long field and every base RNG draw keep the base stream;
the independent short field is generated inside a forked private stream.
This gives a common-random-number fixed ladder without shifting the nested
base process.

No outcome is loaded here.  The companion script builds only the reviewed
redacted joint design before instantiating this simulator.
"""

from __future__ import annotations

import math

import torch

from .config import MULTI_T_UNIFORM_BOUNDS, RHO_H
from .grf import make_grf_sampler
from .multisim import MultiStudentTSimulator, N_IMPACTS
from .priors import MultiTPrior
from .twoscale import RHO_SHORT


W_INDEX = 20
N_PARAMS = 21
W_ALPHA = 1.0
W_BETA = 4.0
SHORT_FIELD_SEED_OFFSET = 28_110_019


def joint_range_bounds() -> dict[int, tuple[float, float]]:
    """Established joint Student-t support plus ``w in [0,1]``."""

    return {**MULTI_T_UNIFORM_BOUNDS, W_INDEX: (0.0, 1.0)}


class JointRangeMultiTPrior:
    """Established 20-D prior plus ``w ~ Beta(1,4)``."""

    n_params = N_PARAMS
    bounds = joint_range_bounds()

    def __init__(self) -> None:
        self.base = MultiTPrior()
        self.weight = torch.distributions.Beta(W_ALPHA, W_BETA)

    def sample(self, n: int) -> torch.Tensor:
        if int(n) < 1:
            raise ValueError("prior sample size must be positive")
        weight = self.weight.sample((int(n), 1)).reshape(int(n), 1)
        return torch.cat((self.base.sample(int(n)), weight), dim=1)

    def log_prob(self, theta: torch.Tensor) -> torch.Tensor:
        if theta.ndim == 1:
            theta = theta[None, :]
        if theta.ndim != 2 or theta.shape[1] != N_PARAMS:
            raise ValueError("joint-range theta must have 21 columns")
        base = self.base.log_prob(theta[:, :W_INDEX]).to(theta.device)
        weight = theta[:, W_INDEX]
        valid = (weight >= 0) & (weight < 1)
        safe = weight.clamp(
            torch.finfo(theta.dtype).eps,
            1 - torch.finfo(theta.dtype).eps)
        density = (
            math.lgamma(W_ALPHA + W_BETA)
            - math.lgamma(W_ALPHA) - math.lgamma(W_BETA)
            + (W_ALPHA - 1) * torch.log(safe)
            + (W_BETA - 1) * torch.log1p(-safe))
        return base + torch.where(
            valid, density, torch.full_like(density, -torch.inf))

    def within_support(self, theta: torch.Tensor) -> torch.Tensor:
        if theta.ndim == 1:
            theta = theta[None, :]
        if theta.ndim != 2 or theta.shape[1] != N_PARAMS:
            raise ValueError("joint-range theta must have 21 columns")
        weight = theta[:, W_INDEX]
        return (self.base.within_support(theta[:, :W_INDEX]).to(theta.device)
                & (weight >= 0) & (weight < 1))


class JointRangeMultiTSimulator(MultiStudentTSimulator):
    """Joint Student-t simulator with one shared short-range weight."""

    def __init__(self, events, multi, rho_short: float = RHO_SHORT,
                 rho_long: float = RHO_H, **kwargs) -> None:
        if not (0 < float(rho_short) < float(rho_long)):
            raise ValueError("rho_short must be positive and below rho_long")
        super().__init__(events, multi, rho=float(rho_long), **kwargs)
        self.rho_short = float(rho_short)
        self.rho_long = float(rho_long)
        self._short_grf = {}
        self._joint_range_outer_seed = int(torch.initial_seed())
        self._joint_range_seedless_calls = 0

    def simulate(self, theta, subset="Train", seed=None, log_scale=True):
        if seed is None:
            self._joint_range_seedless_calls += 1
            self._joint_range_outer_seed = (
                int(torch.initial_seed())
                + 10_000_019 * self._joint_range_seedless_calls)
        else:
            self._joint_range_outer_seed = int(seed)
        return super().simulate(
            theta, subset=subset, seed=seed, log_scale=log_scale)

    def reset_rng_buffers(self) -> None:
        super().reset_rng_buffers()
        for sampler in self._short_grf.values():
            sampler.reset()

    def _short_grf_for(self, event_index: int):
        if event_index not in self._short_grf:
            event = self.events[event_index]
            self._short_grf[event_index] = make_grf_sampler(
                event.nrow, event.ncol, event.exposed_idx,
                dtype=self.dtype, device=self.device, rho=self.rho_short)
        return self._short_grf[event_index]

    def _short_field(self, event_index: int, batch: int) -> torch.Tensor:
        """Private short field that does not advance the base RNG stream."""

        sampler = self._short_grf_for(int(event_index))
        sampler.reset()
        seed = (self._joint_range_outer_seed + SHORT_FIELD_SEED_OFFSET
                + 1_000_003 * int(event_index))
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
    def mix_fields(weight: torch.Tensor, long: torch.Tensor,
                   short: torch.Tensor) -> torch.Tensor:
        """Variance-preserving two-range mixture, exposed for tests."""

        if long.shape != short.shape or long.ndim != 3:
            raise ValueError("long/short fields must have equal (B,K,J) shape")
        value = torch.as_tensor(
            weight, dtype=long.dtype, device=long.device).reshape(-1)
        if value.shape != (len(long),) or not bool(torch.isfinite(value).all()) \
                or bool(((value < 0) | (value > 1)).any()):
            raise ValueError("weight must provide one finite [0,1] value per row")
        return (torch.sqrt(1.0 - value)[:, None, None] * long
                + torch.sqrt(value)[:, None, None] * short)

    def _draw_errors_multi(self, i, theta, scales, tau):
        weight = theta[:, W_INDEX].clamp(0.0, 1.0)
        # Preserve arithmetic and the complete base RNG path at the nested null.
        if bool(torch.all(weight == 0).item()):
            return super()._draw_errors_multi(
                i, theta[:, :W_INDEX], scales, tau)

        batch = theta.shape[0]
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

        # Long is drawn from the established sampler and base RNG stream.
        long = self._grf_for(i).draw(batch * N_IMPACTS).view(
            batch, N_IMPACTS, -1)
        short = self._short_field(i, batch)
        field = self.mix_fields(weight, long, short)
        field = torch.einsum("bkl,blj->bkj", chol, field)
        local_error = ((tau[:, None] * scales)[:, :, None]
                       * local_scale[:, None, None] * field)
        return event_error, local_error
