"""Conditional Rosenbrock flow: rational-quadratic spline and affine couplings.

Same conditional banana as rung2_conditional.py:
    theta ~ N(0, I_2),   x = theta1 + theta2^2 + 0.5 * eps
so the average conditional entropy -- the floor the NLL converges to -- is

    E_x H(theta|x) = H(theta) + H(x|theta) - H(x) = 1.65077 nats

The spline maths is Durkan et al. (2019), "Neural Spline Flows", which uses
the Gregory-Delbourgo monotone rational-quadratic interpolant.
"""

import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

FLOOR = 1.65077                      # E_x H(theta|x), computed by quadrature

DEFAULT_MIN_BIN = 1e-3               # keeps bins from collapsing to zero width
DEFAULT_MIN_DERIV = 1e-3             # keeps the map strictly increasing


# ----------------------------------------------------------------------
# the transform itself
# ----------------------------------------------------------------------
def _bin_index(cum, inputs):
    """Which bin does each input fall in? cum is (..., K+1) increasing knots."""
    idx = torch.sum(inputs[..., None] >= cum, dim=-1) - 1
    return idx.clamp(0, cum.shape[-1] - 2)[..., None]


def rq_spline(inputs, unnorm_w, unnorm_h, unnorm_d, inverse=False, B=5.0,
              min_bin=DEFAULT_MIN_BIN, min_deriv=DEFAULT_MIN_DERIV):
    """Monotone rational-quadratic spline on [-B, B], identity outside.

    inputs   (...,)      the values to transform
    unnorm_w (..., K)    unconstrained bin widths
    unnorm_h (..., K)    unconstrained bin heights
    unnorm_d (..., K-1)  unconstrained derivatives at the INTERIOR knots
                         (the two boundary derivatives are pinned to 1 so the
                         map glues continuously onto the identity tails)

    returns (outputs, logabsdet), both the shape of inputs.
    """
    K = unnorm_w.shape[-1]
    if min_bin * K > 1.0:
        raise ValueError("min_bin too large for this many bins")

    inside = (inputs >= -B) & (inputs <= B)
    outputs = inputs.clone()                      # tails: identity
    logabsdet = torch.zeros_like(inputs)          # tails: log|1| = 0
    if not inside.any():
        return outputs, logabsdet

    # keep only the rows that actually land in the box
    x = inputs[inside]
    uw, uh, ud = unnorm_w[inside], unnorm_h[inside], unnorm_d[inside]

    # widths -> a partition of [-B, B]; the softmax is what makes the knots
    # monotone, the affine squeeze is what stops any bin vanishing
    widths = F.softmax(uw, dim=-1)
    widths = min_bin + (1 - min_bin * K) * widths
    cumw = torch.cumsum(widths, dim=-1)
    cumw = F.pad(cumw, (1, 0), value=0.0)
    cumw = 2 * B * cumw - B
    cumw[..., 0], cumw[..., -1] = -B, B           # exact, not 'up to rounding'
    widths = cumw[..., 1:] - cumw[..., :-1]

    heights = F.softmax(uh, dim=-1)
    heights = min_bin + (1 - min_bin * K) * heights
    cumh = torch.cumsum(heights, dim=-1)
    cumh = F.pad(cumh, (1, 0), value=0.0)
    cumh = 2 * B * cumh - B
    cumh[..., 0], cumh[..., -1] = -B, B
    heights = cumh[..., 1:] - cumh[..., :-1]

    # derivatives: softplus keeps them positive (=> monotone), and the pad
    # value is chosen so softplus(pad) == 1, matching the identity tails
    pad = math.log(math.exp(1 - min_deriv) - 1)
    derivs = min_deriv + F.softplus(F.pad(ud, (1, 1), value=pad))

    # locate the bin: by x-knot going forwards, by y-knot going backwards
    idx = _bin_index(cumh if inverse else cumw, x)

    x_k = cumw.gather(-1, idx)[..., 0]
    w_k = widths.gather(-1, idx)[..., 0]
    y_k = cumh.gather(-1, idx)[..., 0]
    h_k = heights.gather(-1, idx)[..., 0]
    d_k = derivs.gather(-1, idx)[..., 0]
    d_k1 = derivs.gather(-1, idx + 1)[..., 0]
    s_k = h_k / w_k                                # average slope in the bin

    if inverse:
        # g(xi) = y  clears to a quadratic a*xi^2 + b*xi + c = 0.
        # Solved in double: in float32 the -b - sqrt(disc) cancellation costs
        # ~4 digits on a few percent of inputs. Only the root needs the extra
        # precision, so this is nearly free.
        dt = x.dtype
        dy = (x - y_k).double()
        s_d, h_d = s_k.double(), h_k.double()
        common = dy * (d_k1.double() + d_k.double() - 2 * s_d)
        a = h_d * (s_d - d_k.double()) + common
        b = h_d * d_k.double() - common
        c = -s_d * dy
        disc = b.pow(2) - 4 * a * c
        # disc >= 0 whenever the map is monotone
        xi = (2 * c / (-b - torch.sqrt(disc.clamp_min(0.0)))).clamp(0.0, 1.0)
        xi = xi.to(dt)
        out = xi * w_k + x_k
    else:
        xi = ((x - x_k) / w_k).clamp(0.0, 1.0)

    om = xi * (1 - xi)
    denom = s_k + (d_k1 + d_k - 2 * s_k) * om
    if not inverse:
        num = h_k * (s_k * xi.pow(2) + d_k * om)
        out = y_k + num / denom

    # derivative of the forward map, same expression either way
    dnum = s_k.pow(2) * (d_k1 * xi.pow(2) + 2 * s_k * om + d_k * (1 - xi).pow(2))
    ld = torch.log(dnum) - 2 * torch.log(denom)

    outputs[inside] = out
    logabsdet[inside] = -ld if inverse else ld
    return outputs, logabsdet


# ----------------------------------------------------------------------
# couplings
# ----------------------------------------------------------------------
class _Coupling(nn.Module):
    """Shared split/join plumbing; subclasses supply the elementwise map."""

    def __init__(self, d, dx, hidden_dim, flip, n_out_per_dim):
        super().__init__()
        self.flip = flip
        self.na = d // 2
        self.nb = d - self.na
        self.n_out_per_dim = n_out_per_dim
        self.net = nn.Sequential(
            nn.Linear(self.na + dx, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, self.nb * n_out_per_dim),
        )
        nn.init.zeros_(self.net[-1].weight)       # start at the identity
        nn.init.zeros_(self.net[-1].bias)

    def _split(self, u):
        a, b = u[..., :self.na], u[..., self.na:]
        return (b, a) if self.flip else (a, b)

    def _join(self, a, b):
        return torch.cat([b, a], -1) if self.flip else torch.cat([a, b], -1)

    def _params(self, a, x):
        out = self.net(torch.cat([a, x], dim=-1))
        return out.view(*a.shape[:-1], self.nb, self.n_out_per_dim)


class AffineCoupling(_Coupling):
    def __init__(self, d=2, dx=1, hidden_dim=64, flip=False):
        super().__init__(d, dx, hidden_dim, flip, n_out_per_dim=2)

    def forward(self, theta, x):
        a, b = self._split(theta)
        s, t = self._params(a, x).unbind(-1)
        s = torch.tanh(s)
        return self._join(a, (b - t) * torch.exp(-s)), -s.sum(-1)

    def inverse(self, z, x):
        a, z_b = self._split(z)
        s, t = self._params(a, x).unbind(-1)
        s = torch.tanh(s)
        return self._join(a, z_b * torch.exp(s) + t)


class SplineCoupling(_Coupling):
    def __init__(self, d=2, dx=1, hidden_dim=64, flip=False, K=8, B=5.0):
        # K widths + K heights + (K-1) interior derivatives
        super().__init__(d, dx, hidden_dim, flip, n_out_per_dim=3 * K - 1)
        self.K, self.B = K, B

    def _apply_spline(self, u, a, x, inverse):
        p = self._params(a, x)
        w, h, dv = p.split([self.K, self.K, self.K - 1], dim=-1)
        return rq_spline(u, w, h, dv, inverse=inverse, B=self.B)

    def forward(self, theta, x):
        a, b = self._split(theta)
        z_b, ld = self._apply_spline(b, a, x, inverse=False)
        return self._join(a, z_b), ld.sum(-1)

    def inverse(self, z, x):
        a, z_b = self._split(z)
        b, _ = self._apply_spline(z_b, a, x, inverse=True)
        return self._join(a, b)


class Flow(nn.Module):
    def __init__(self, d=2, dx=1, hidden_dim=64, n_layers=6, coupling="spline",
                 **kw):
        super().__init__()
        self.d, self.dx = d, dx
        cls = SplineCoupling if coupling == "spline" else AffineCoupling
        self.layers = nn.ModuleList(
            [cls(d, dx, hidden_dim, flip=(i % 2 == 1), **kw)
             for i in range(n_layers)]
        )

    def forward(self, theta, x):
        logdet = theta.new_zeros(theta.shape[:-1])
        for layer in self.layers:
            theta, ld = layer(theta, x)
            logdet = logdet + ld
        return theta, logdet

    def inverse(self, z, x):
        for layer in reversed(self.layers):
            z = layer.inverse(z, x)
        return z

    def log_prob(self, theta, x):
        z, logdet = self(theta, x)
        return torch.distributions.Normal(0., 1.).log_prob(z).sum(-1) + logdet

    def sample(self, n, x):
        return self.inverse(torch.randn(n, self.d), x.expand(n, -1))


# ----------------------------------------------------------------------
# the toy problem
# ----------------------------------------------------------------------
def simulate(n):
    theta = torch.randn(n, 2)
    x = theta[:, :1] + theta[:, 1:] ** 2 + 0.5 * torch.randn(n, 1)
    return theta, x


def train(flow, theta, x_n, epochs=200, batch=512, lr=1e-3):
    opt = torch.optim.Adam(flow.parameters(), lr=lr)
    N = len(theta)
    for epoch in range(epochs):
        perm = torch.randperm(N)
        running = 0.0
        for i in range(0, N, batch):
            idx = perm[i:i + batch]
            loss = -flow.log_prob(theta[idx], x_n[idx]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            running += loss.item() * len(idx)
        if epoch % 50 == 0:
            print(f"    epoch {epoch:4d}  train NLL {running / N:.4f}")
    return flow


def grid_kl(flow, x_os, x_m, x_s, lim=4.0, n=300):
    """Exact per-x_o KL(true || flow) by quadrature. Only possible in 2-D."""
    g = torch.linspace(-lim, lim, n)
    T1, T2 = torch.meshgrid(g, g, indexing="ij")
    th = torch.stack([T1.ravel(), T2.ravel()], -1)
    dg = (g[1] - g[0]).item()
    N01 = torch.distributions.Normal(0., 1.)

    out = []
    for xo in x_os:
        lp = (N01.log_prob(th).sum(-1)
              + torch.distributions.Normal(th[:, 0] + th[:, 1] ** 2, 0.5)
                     .log_prob(torch.tensor(xo)))
        lp = lp - torch.logsumexp(lp, 0) - 2 * math.log(dg)
        xo_n = (torch.tensor([[float(xo)]]) - x_m) / x_s
        with torch.no_grad():
            lq = flow.log_prob(th, xo_n.expand(len(th), -1))
        out.append(((lp.exp() * dg ** 2) * (lp - lq)).sum().item())
    return out
