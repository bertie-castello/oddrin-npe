"""Gaussian random field simulation with exponential covariance.

Replaces the buggy `simulate_exponential_grf_fft` from the original scripts,
which (i) used the 1D exponential spectral density applied radially instead of
the 2D isotropic spectrum, (ii) re-standardised every realisation to empirical
mean 0 / sd 1 (destroying field-level variability and the marginal law),
(iii) used length_scale=0.5 instead of the thesis's rho_h = 1, and (iv) had
periodic wraparound from an unpadded FFT.

Here we use *circulant embedding* (Dietrich & Newsam 1997): exact sampling of
a stationary GRF on a regular grid. The target covariance C(h) = exp(-h/rho)
is evaluated on a padded torus; its 2D FFT gives the eigenvalues of the block-
circulant embedding, and each pair of independent fields costs one complex FFT.

Distances are measured in degrees on the lon/lat grid (matching the thesis's
convention of rho_h = 1 degree), ignoring the cos(latitude) metric distortion
exactly as the R implementation does.
"""
import math

import torch

from ..core.config import CELL_RES, RHO_H

_FAST_SIZES = None


def _next_fast_size(n: int) -> int:
    """Smallest 5-smooth number >= n (fast FFT size)."""
    global _FAST_SIZES
    if _FAST_SIZES is None:
        sizes = set()
        p2 = 1
        while p2 <= 1 << 20:
            p3 = p2
            while p3 <= 1 << 20:
                p5 = p3
                while p5 <= 1 << 20:
                    sizes.add(p5)
                    p5 *= 5
                p3 *= 3
            p2 *= 2
        _FAST_SIZES = sorted(sizes)
    import bisect
    return _FAST_SIZES[bisect.bisect_left(_FAST_SIZES, n)]


class CirculantEmbeddingGRF:
    """Exact sampler for a unit-variance exponential GRF on an (nrow, ncol) grid.

    Precomputes sqrt of the embedding eigenvalues once; each call to
    `sample(n)` returns n independent fields of shape (n, nrow, ncol).
    """

    def __init__(self, nrow: int, ncol: int, rho: float = RHO_H,
                 res: float = CELL_RES, pad_factor: float = 5.0,
                 dtype=torch.float32, device=None):
        self.nrow, self.ncol = nrow, ncol
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        # pad by pad_factor*rho to kill wraparound, and never embed on a torus
        # smaller than 10*rho per dimension (empirically the exponential kernel's
        # minimal PSD embedding at this resolution).
        pad = int(math.ceil(pad_factor * rho / res))
        min_embed = int(math.ceil(10.0 * rho / res))
        M = _next_fast_size(max(nrow + pad, min_embed))
        N = _next_fast_size(max(ncol + pad, min_embed))

        for _attempt in range(4):
            lam = self._eigenvalues(M, N, rho, res)
            if lam.min().item() >= -1e-9 * lam.max().item():
                break
            M, N = _next_fast_size(int(M * 1.5)), _next_fast_size(int(N * 1.5))
        else:
            neg_frac = ((-lam).clamp_min(0).sum() / lam.clamp_min(0).sum()).item()
            if neg_frac > 1e-3:
                raise ValueError(
                    f"Circulant embedding not PSD (neg mass {neg_frac:.2e}) "
                    f"for grid {nrow}x{ncol} even at {M}x{N}")
        self.M, self.N = M, N
        # eigenvalues are computed once, on CPU in float64 (the PSD check needs
        # the precision); only the float32 result is moved to the device.
        self.sqrt_lam = torch.sqrt(
            lam.clamp_min(0.0) / (self.M * self.N)).to(dtype).to(self.device)
        self._pending = None  # buffered second field from the complex draw

    @staticmethod
    def _eigenvalues(M, N, rho, res):
        di = torch.arange(M)
        dj = torch.arange(N)
        di = torch.minimum(di, M - di) * res
        dj = torch.minimum(dj, N - dj) * res
        h = torch.sqrt(di[:, None] ** 2 + dj[None, :] ** 2)
        return torch.fft.fft2(torch.exp(-h / rho).to(torch.float64)).real

    def sample(self, n: int) -> torch.Tensor:
        """Draw n independent unit-variance fields, shape (n, nrow, ncol)."""
        out = []
        remaining = n
        if self._pending is not None:
            take = min(remaining, self._pending.shape[0])
            out.append(self._pending[:take])
            self._pending = self._pending[take:] if take < self._pending.shape[0] else None
            remaining -= take
        if remaining > 0:
            pairs = (remaining + 1) // 2
            eps = torch.randn(pairs, self.M, self.N, 2,
                              dtype=self.sqrt_lam.dtype, device=self.device)
            eps = torch.view_as_complex(eps)
            # X = F^H (sqrt(lam) eps) / sqrt(MN); real & imag parts are two
            # independent N(0, C) fields.
            X = torch.fft.fft2(self.sqrt_lam * eps)
            fields = torch.cat([X.real, X.imag], dim=0)[: 2 * pairs]
            fields = fields[:, : self.nrow, : self.ncol]
            if fields.shape[0] > remaining:
                self._pending = fields[remaining:]
            out.append(fields[:remaining])
        return torch.cat(out, dim=0) if len(out) > 1 else out[0]

    def sample_at(self, flat_idx: torch.Tensor, n: int) -> torch.Tensor:
        """Draw n fields and evaluate at row-major flat indices -> (n, J)."""
        fields = self.sample(n)
        return fields.reshape(n, -1)[:, flat_idx]

    def reset(self):
        """Drop the buffered half-pair.

        `sample()` produces fields two at a time (the real and imaginary parts
        of one complex FFT) and carries an unused one over in `_pending`. That
        makes the sampler STATEFUL across calls, so `torch.manual_seed(k)`
        alone does not pin its output: whether a call starts from the buffer or
        from a fresh FFT depends on how many odd-sized draws came before it.
        Nothing is biased -- a buffered field is a perfectly good independent
        draw -- but "same seed => same numbers" silently fails, which is why
        anything reproducibility-critical must reset first.
        """
        self._pending = None


class CholeskyGRF:
    """Exact sampler at a fixed set of cells via a precomputed Cholesky factor.

    Preferred for small events (J <= ~1500): exact, and a J x J matmul per
    draw is cheaper than a padded 2D FFT.
    """

    def __init__(self, nrow: int, ncol: int, flat_idx: torch.Tensor,
                 rho: float = RHO_H, res: float = CELL_RES, dtype=torch.float32,
                 device=None):
        # factorised once on CPU in float64, then cast/moved
        self.L = exact_cov_cholesky(nrow, ncol, flat_idx, rho, res).to(dtype).to(device)
        self.J = len(flat_idx)

    def draw(self, n: int) -> torch.Tensor:
        return torch.randn(n, self.J, dtype=self.L.dtype,
                           device=self.L.device) @ self.L.T

    def reset(self):
        """Stateless sampler -- nothing to reset (kept for a uniform API)."""


class FFTGRF:
    """Circulant-embedding sampler evaluated at a fixed set of cells."""

    def __init__(self, nrow: int, ncol: int, flat_idx: torch.Tensor,
                 rho: float = RHO_H, res: float = CELL_RES, dtype=torch.float32,
                 device=None):
        self.grf = CirculantEmbeddingGRF(nrow, ncol, rho, res, dtype=dtype,
                                         device=device)
        # gather index must live alongside the fields it indexes
        self.flat_idx = flat_idx.to(self.grf.device)

    def draw(self, n: int) -> torch.Tensor:
        return self.grf.sample_at(self.flat_idx, n)

    def reset(self):
        self.grf.reset()


def make_grf_sampler(nrow: int, ncol: int, flat_idx: torch.Tensor,
                     cholesky_max_cells: int = 1500, dtype=torch.float32,
                     device=None, rho: float = RHO_H):
    """Exact unit-variance exponential-GRF sampler at the given cells.

    `rho` was previously accepted by both sampler classes but never forwarded
    here, so every caller silently got RHO_H. Forwarding it is what makes the
    two-scale field (twoscale.py) possible; the default is unchanged, so every
    existing bank and checkpoint is unaffected.
    """
    if len(flat_idx) <= cholesky_max_cells:
        return CholeskyGRF(nrow, ncol, flat_idx, rho=rho, dtype=dtype,
                           device=device)
    return FFTGRF(nrow, ncol, flat_idx, rho=rho, dtype=dtype, device=device)


class TwoScaleGRF:
    """Two independent unit-variance exponential fields at different ranges.

    Holds a short-range and a long-range sampler over the SAME cells and hands
    both back per draw, so the caller can mix them with a per-theta weight:

        Z = sqrt(w) * Z_short + sqrt(1-w) * Z_long

    Because the two fields are independent and each has unit variance, the
    mixture is unit-variance for every w and has covariance

        C(h) = w exp(-h/rho_short) + (1-w) exp(-h/rho_long),

    a valid (convex combination of PSD) stationary covariance. Mixing FIELDS
    rather than covariances is what keeps this cheap: both samplers are built
    once per event, and w enters as a scalar per simulation, so a whole batch of
    thetas with different w costs the same two draws.

    Cost note: the short-range sampler is *cheaper* than the long one on the FFT
    path -- the circulant embedding pads by 5*rho and floors the torus at
    10*rho, both of which shrink with rho -- so a two-scale draw runs at roughly
    1.6x a single rho=1 draw rather than 2x.
    """

    def __init__(self, nrow: int, ncol: int, flat_idx: torch.Tensor,
                 rho_short: float, rho_long: float = RHO_H,
                 cholesky_max_cells: int = 1500, dtype=torch.float32,
                 device=None):
        self.rho_short, self.rho_long = rho_short, rho_long
        self.short = make_grf_sampler(nrow, ncol, flat_idx, cholesky_max_cells,
                                      dtype=dtype, device=device, rho=rho_short)
        self.long = make_grf_sampler(nrow, ncol, flat_idx, cholesky_max_cells,
                                     dtype=dtype, device=device, rho=rho_long)

    def draw_pair(self, n: int):
        """-> (Z_short (n, J), Z_long (n, J)), independent, each unit variance."""
        return self.short.draw(n), self.long.draw(n)

    def draw(self, n: int) -> torch.Tensor:
        """Long-range field alone -- so a TwoScaleGRF is a drop-in for the
        single-scale samplers in any code path that has not been told about w."""
        return self.long.draw(n)

    def reset(self):
        """BOTH sub-samplers buffer a spare field from their complex FFT, so a
        partial reset would leave the run irreproducible in exactly the way
        MortalitySimulator.reset_rng_buffers exists to prevent."""
        self.short.reset()
        self.long.reset()


def exact_cov_cholesky(nrow: int, ncol: int, flat_idx: torch.Tensor,
                       rho: float = RHO_H, res: float = CELL_RES) -> torch.Tensor:
    """Reference: Cholesky factor of the exact covariance at the given cells.

    Only for validation / small events (O(J^3)).
    """
    r = (flat_idx // ncol).to(torch.float64) * res
    c = (flat_idx % ncol).to(torch.float64) * res
    d = torch.sqrt((r[:, None] - r[None, :]) ** 2 + (c[:, None] - c[None, :]) ** 2)
    C = torch.exp(-d / rho)
    C += 1e-10 * torch.eye(len(flat_idx), dtype=torch.float64)
    return torch.linalg.cholesky(C)


def legacy_grf(grid_shape, length_scale=0.5, variance=1.0):
    """Faithful copy of the original buggy simulator (for comparison plots)."""
    import numpy as np
    n_rows, n_cols = grid_shape
    lx = ly = 2.5 / 60
    fx = torch.fft.fftfreq(n_cols, d=lx)
    fy = torch.fft.fftfreq(n_rows, d=ly)
    fx, fy = torch.meshgrid(fx, fy, indexing="xy")
    freq_radius = torch.sqrt(fx ** 2 + fy ** 2)
    spectrum = variance * (2 * length_scale) / (1 + (2 * np.pi * length_scale * freq_radius) ** 2)
    noise = torch.randn(grid_shape) + 1j * torch.randn(grid_shape)
    field = torch.fft.ifft2(noise * torch.sqrt(spectrum)).real
    field = (field - field.mean()) / field.std() * np.sqrt(variance)
    return field
