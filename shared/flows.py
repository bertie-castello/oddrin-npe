"""Conditional Neural Spline Flow (Durkan et al. 2019), implemented from scratch.

Design choices for this project:
  - theta is first mapped to an unconstrained space: logit for the 4
    uniformly-distributed parameters (sigma, tau, mu, kappa), identity for the
    8 Laplace betas. The flow models the transformed variable, so the
    posterior has *zero* mass outside the prior box by construction -- no
    leakage correction / MCMC workaround needed (the failure mode of the
    SNPE-C baseline).
  - Rational-quadratic spline coupling layers with alternating masks,
    conditioned on a context vector (the embedding network output).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import N_PARAMS, UNIFORM_BOUNDS

# ---------------------------------------------------------------------------
# theta <-> unconstrained space
# ---------------------------------------------------------------------------

class ParamTransform:
    """logit((theta-lo)/(hi-lo)) on bounded (uniform-prior) dims, identity
    elsewhere. `bounds`: dict {dim_index: (lo, hi)}."""

    def __init__(self, dim: int, bounds: dict):
        self.dim = dim
        self.lo = torch.zeros(dim)
        self.hi = torch.ones(dim)
        self.is_unif = torch.zeros(dim, dtype=torch.bool)
        for i, (lo, hi) in bounds.items():
            self.lo[i], self.hi[i], self.is_unif[i] = lo, hi, True

    def _b(self, device):
        # index with a mask on the SAME device: CUDA rejects a CPU boolean mask
        # applied to a device tensor (MPS happens to tolerate it).
        is_unif = self.is_unif.to(device)
        return (self.lo.to(device)[is_unif],
                self.hi.to(device)[is_unif],
                is_unif)

    def forward(self, theta):
        """Returns (z, log_abs_det_jacobian (B,))."""
        lo, hi, is_unif = self._b(theta.device)
        z = theta.clone()
        u = (theta[:, is_unif] - lo) / (hi - lo)
        u = u.clamp(1e-6, 1 - 1e-6)
        z[:, is_unif] = torch.logit(u)
        # d logit(u)/d theta = 1/(u(1-u)(hi-lo))
        ladj = (-torch.log(u) - torch.log1p(-u) - torch.log(hi - lo)).sum(dim=1)
        return z, ladj

    def inverse(self, z):
        lo, hi, is_unif = self._b(z.device)
        theta = z.clone()
        theta[:, is_unif] = torch.sigmoid(z[:, is_unif]) * (hi - lo) + lo
        return theta


DEFAULT_TRANSFORM = ParamTransform(N_PARAMS, UNIFORM_BOUNDS)


def theta_to_unconstrained(theta):
    return DEFAULT_TRANSFORM.forward(theta)


def unconstrained_to_theta(z):
    return DEFAULT_TRANSFORM.inverse(z)


# ---------------------------------------------------------------------------
# Rational-quadratic spline (monotonic, with linear tails)
# ---------------------------------------------------------------------------

def rq_spline(x, widths, heights, derivs, tail_bound=4.0, inverse=False,
              min_bin_width=0.0, min_bin_height=0.0,
              linear_tail_derivatives=False, parameter_bound=None):
    """Element-wise monotonic RQ spline transform.

    x:       (...,) input values
    widths:  (..., K) unnormalised bin widths
    heights: (..., K) unnormalised bin heights
    derivs:  (..., K+1) unnormalised knot derivatives
    Returns (y, log_abs_det) with identity + zero ladj outside [-B, B].
    """
    K = widths.shape[-1]
    inside = (x > -tail_bound) & (x < tail_bound)

    if parameter_bound is not None:
        if parameter_bound <= 0:
            raise ValueError("parameter_bound must be positive")
        # Unconstrained spline logits can collapse bins and make the analytic
        # inverse numerically non-invertible in float32.  A smooth bound keeps
        # gradients alive (unlike clamp) while imposing a finite condition
        # number on widths, heights and knot derivatives.
        widths = parameter_bound * torch.tanh(widths / parameter_bound)
        heights = parameter_bound * torch.tanh(heights / parameter_bound)
        derivs = parameter_bound * torch.tanh(derivs / parameter_bound)

    span = 2 * tail_bound
    if min_bin_width < 0 or min_bin_width * K >= span:
        raise ValueError("min_bin_width must be non-negative and leave room for bins")
    if min_bin_height < 0 or min_bin_height * K >= span:
        raise ValueError("min_bin_height must be non-negative and leave room for bins")
    w = min_bin_width + F.softmax(widths, dim=-1) * (span - min_bin_width * K)
    h = min_bin_height + F.softmax(heights, dim=-1) * (span - min_bin_height * K)
    # +0.5413 makes softplus = 1 at zero init => spline ~ identity initially
    d = F.softplus(derivs + 0.5413) + 1e-3                   # knot derivatives
    if linear_tail_derivatives:
        # The transform is identity immediately outside [-B, B].  Matching the
        # endpoint derivative to one makes both the map and its log-Jacobian
        # continuous at the join, which HMC requires for stable energy errors.
        d = d.clone()
        d[..., 0] = 1.0
        d[..., -1] = 1.0

    ends = torch.full_like(w[..., :1], tail_bound)
    cw = torch.cat([-ends, -tail_bound + torch.cumsum(w, dim=-1)[..., :-1], ends],
                   dim=-1)                                   # knot x-positions
    ch = torch.cat([-ends, -tail_bound + torch.cumsum(h, dim=-1)[..., :-1], ends],
                   dim=-1)                                   # knot y-positions

    xin = x.clamp(-tail_bound, tail_bound)
    ref = ch if inverse else cw
    k = (torch.searchsorted(ref, xin.unsqueeze(-1).contiguous()) - 1).clamp(0, K - 1)

    def g(t, idx):
        return t.gather(-1, idx).squeeze(-1)

    xk, xk1 = g(cw, k), g(cw, k + 1)
    yk, yk1 = g(ch, k), g(ch, k + 1)
    dk, dk1 = g(d, k), g(d, k + 1)
    wk = (xk1 - xk).clamp_min(1e-8)
    hk = (yk1 - yk).clamp_min(1e-8)
    s = hk / wk

    if not inverse:
        t = ((xin - xk) / wk).clamp(0.0, 1.0)
        num = hk * (s * t ** 2 + dk * t * (1 - t))
        den = s + (dk1 + dk - 2 * s) * t * (1 - t)
        y = yk + num / den
        deriv = (s ** 2 * (dk1 * t ** 2 + 2 * s * t * (1 - t)
                           + dk * (1 - t) ** 2)) / den ** 2
        ladj = torch.log(deriv.clamp_min(1e-12))
    else:
        yv = xin
        a = hk * (s - dk) + (yv - yk) * (dk1 + dk - 2 * s)
        b = hk * dk - (yv - yk) * (dk1 + dk - 2 * s)
        c = -s * (yv - yk)
        disc = (b ** 2 - 4 * a * c).clamp_min(0.0)
        t = (2 * c) / (-b - torch.sqrt(disc) - 1e-12)
        t = t.clamp(0.0, 1.0)
        y = xk + t * wk
        den = s + (dk1 + dk - 2 * s) * t * (1 - t)
        deriv = (s ** 2 * (dk1 * t ** 2 + 2 * s * t * (1 - t)
                           + dk * (1 - t) ** 2)) / den ** 2
        ladj = -torch.log(deriv.clamp_min(1e-12))

    y = torch.where(inside, y, x)
    ladj = torch.where(inside, ladj, torch.zeros_like(ladj))
    return y, ladj


# ---------------------------------------------------------------------------
# Coupling layers + flow
# ---------------------------------------------------------------------------

class ConditionerMLP(nn.Module):
    def __init__(self, n_in, n_ctx, n_out, hidden=128, depth=2):
        super().__init__()
        layers, d = [], n_in + n_ctx
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.ReLU()]
            d = hidden
        layers += [nn.Linear(d, n_out)]
        self.net = nn.Sequential(*layers)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, ctx):
        return self.net(torch.cat([x, ctx], dim=-1))


class SplineCoupling(nn.Module):
    def __init__(self, dim, ctx_dim, mask, n_bins=8, hidden=128,
                 tail_bound=4.0, min_bin_width=0.0, min_bin_height=0.0,
                 linear_tail_derivatives=False, spline_parameter_bound=None):
        super().__init__()
        self.register_buffer("mask", mask)          # bool (dim,), True = identity part
        self.n_bins = n_bins
        self.tail_bound = tail_bound
        self.min_bin_width = float(min_bin_width)
        self.min_bin_height = float(min_bin_height)
        self.linear_tail_derivatives = bool(linear_tail_derivatives)
        self.spline_parameter_bound = (None if spline_parameter_bound is None
                                       else float(spline_parameter_bound))
        n_id = int(mask.sum())
        n_tr = dim - n_id
        self.n_tr = n_tr
        self.cond = ConditionerMLP(n_id, ctx_dim, n_tr * (3 * n_bins + 1), hidden)

    def _params(self, x_id, ctx):
        p = self.cond(x_id, ctx).view(*x_id.shape[:-1], self.n_tr, 3 * self.n_bins + 1)
        return (p[..., : self.n_bins],
                p[..., self.n_bins: 2 * self.n_bins],
                p[..., 2 * self.n_bins:])

    def forward(self, x, ctx, inverse=False):
        x_id = x[:, self.mask]
        x_tr = x[:, ~self.mask]
        w, h, d = self._params(x_id, ctx)
        y_tr, ladj = rq_spline(
            x_tr, w, h, d, self.tail_bound, inverse=inverse,
            min_bin_width=self.min_bin_width,
            min_bin_height=self.min_bin_height,
            linear_tail_derivatives=self.linear_tail_derivatives,
            parameter_bound=self.spline_parameter_bound)
        y = x.clone()
        y[:, ~self.mask] = y_tr
        return y, ladj.sum(dim=-1)


class NSF(nn.Module):
    """Conditional NSF over the unconstrained parameter space."""

    def __init__(self, dim=N_PARAMS, ctx_dim=128, n_layers=8, n_bins=8,
                 hidden=128, tail_bound=4.0, transform: ParamTransform | None = None,
                 min_bin_width=0.0, min_bin_height=0.0,
                 linear_tail_derivatives=False, spline_parameter_bound=None):
        super().__init__()
        self.dim = dim
        self.transform = transform if transform is not None \
            else (DEFAULT_TRANSFORM if dim == N_PARAMS else ParamTransform(dim, {}))
        masks = []
        base = torch.arange(dim) % 2 == 0
        for l in range(n_layers):
            m = base if l % 2 == 0 else ~base
            # extra variety: rotate mask by l positions
            masks.append(torch.roll(m, shifts=l // 2))
        self.layers = nn.ModuleList([
            SplineCoupling(dim, ctx_dim, m, n_bins, hidden, tail_bound,
                           min_bin_width, min_bin_height,
                           linear_tail_derivatives, spline_parameter_bound)
            for m in masks
        ])
        # standardisation of z (set from data before training)
        self.register_buffer("z_mean", torch.zeros(dim))
        self.register_buffer("z_std", torch.ones(dim))

    def set_standardisation(self, z):
        self.z_mean.copy_(z.mean(dim=0))
        self.z_std.copy_(z.std(dim=0).clamp_min(1e-6))

    def log_prob(self, theta, ctx):
        z, ladj_t = self.transform.forward(theta)
        z = (z - self.z_mean) / self.z_std
        ladj = ladj_t - torch.log(self.z_std).sum()
        for layer in self.layers:
            z, ld = layer(z, ctx)
            ladj = ladj + ld
        base = -0.5 * (z ** 2 + math.log(2 * math.pi)).sum(dim=1)
        return base + ladj

    @torch.no_grad()
    def to_base(self, theta, ctx):
        """Inverse of `push_base`: theta (n, dim) -> base-space u (n, dim).

        Exact (the rational-quadratic spline inverts analytically), so a sampler
        may propose in theta-space and hand the result back to a base-space
        kernel without accumulating error.
        """
        z, _ = self.transform.forward(theta)
        z = (z - self.z_mean) / self.z_std
        for layer in self.layers:
            z, _ = layer(z, ctx)
        return z

    @torch.no_grad()
    def sample(self, n, ctx_single):
        """ctx_single: (ctx_dim,) context for one observation -> (n, dim) thetas."""
        dev = next(self.parameters()).device
        return self.push_base(torch.randn(n, self.dim, device=dev), ctx_single)

    @torch.no_grad()
    def push_base(self, u, ctx_single):
        """Deterministically map base-space points u (n, dim) through the flow
        (the sampling direction). u ~ N(0,I) gives exact flow samples."""
        return self.push_base_grad(u, ctx_single)

    def push_base_grad(self, u, ctx):
        """Differentiable sampling map: u (n, dim) -> theta (n, dim). ctx is
        (n, ctx_dim) or a single (ctx_dim,). Used for reparameterised
        variational training (scoring-rule / generalized-Bayes flows)."""
        if ctx.ndim == 1:
            ctx = ctx[None, :].expand(u.shape[0], -1)
        z = u
        for layer in reversed(self.layers):
            z, _ = layer(z, ctx, inverse=True)
        z = z * self.z_std + self.z_mean
        return self.transform.inverse(z)
