"""Phase 0 -- validate the fixed GRF sampler.

Checks, on a test grid:
  1. empirical marginal variance ~= 1 and mean ~= 0 (no re-standardisation);
  2. empirical covariance vs distance matches exp(-h/rho) with rho = 1 degree;
  3. agreement with the exact Cholesky reference on a small event;
  4. the legacy sampler's covariance, for contrast (wrong spectrum, wrong
     length scale, re-standardised, wraparound).

Outputs: outputs/phase0_grf_validation.png + console PASS/FAIL summary.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from npe_oddrin.config import CELL_RES, OUTPUT_DIR, RHO_H
from npe_oddrin.grf import CirculantEmbeddingGRF, exact_cov_cholesky, legacy_grf

torch.manual_seed(0)

NROW, NCOL = 120, 150     # representative grid (5 x 6.25 degrees)
N_SAMPLES = 4000


def empirical_cov_by_distance(fields, max_lag_cells=60):
    """fields (n, R, C) -> (lags_in_degrees, empirical covariance) along rows/cols."""
    n = fields.shape[0]
    f = fields - fields.mean(dim=0, keepdim=True)
    lags, covs = [], []
    for lag in range(0, max_lag_cells + 1, 2):
        a = f[:, :, : NCOL - lag].reshape(n, -1)
        b = f[:, :, lag:].reshape(n, -1)
        covs.append((a * b).mean().item())
        lags.append(lag * CELL_RES)
    return np.array(lags), np.array(covs)


def main():
    t0 = time.time()
    grf = CirculantEmbeddingGRF(NROW, NCOL)
    print(f"embedding size {grf.M}x{grf.N}, setup {time.time()-t0:.2f}s")
    t0 = time.time()
    fields = grf.sample(N_SAMPLES)
    print(f"{N_SAMPLES} fields of {NROW}x{NCOL} in {time.time()-t0:.2f}s")

    mean = fields.mean().item()
    var = fields.var(dim=0).mean().item()
    print(f"empirical mean {mean:+.4f} (target 0), variance {var:.4f} (target 1)")

    lags, covs = empirical_cov_by_distance(fields)
    target = np.exp(-lags / RHO_H)

    # legacy sampler for contrast
    t0 = time.time()
    legacy = torch.stack([legacy_grf((NROW, NCOL)) for _ in range(800)])
    print(f"800 legacy fields in {time.time()-t0:.2f}s")
    lags_l, covs_l = empirical_cov_by_distance(legacy)

    # Cholesky cross-check on a small subgrid (20x20 top-left corner)
    sub_idx = torch.tensor([r * NCOL + c for r in range(20) for c in range(20)])
    L = exact_cov_cholesky(NROW, NCOL, sub_idx)
    z = torch.randn(4000, 400, dtype=torch.float64) @ L.T
    emp_chol = (z[:, 0:1] * z).mean(dim=0)         # cov(cell0, all cells)
    emp_fft = fields.reshape(N_SAMPLES, -1)[:, sub_idx]
    emp_fft = (emp_fft[:, 0:1] * emp_fft).mean(dim=0)
    r = (sub_idx // NCOL).double() * CELL_RES
    c = (sub_idx % NCOL).double() * CELL_RES
    d0 = torch.sqrt(r ** 2 + c ** 2)
    exact = torch.exp(-d0 / RHO_H)

    err_fft = (emp_fft - exact).abs().max().item()
    err_chol = (emp_chol - exact).abs().max().item()
    print(f"max |emp cov - exact| vs cell0: FFT sampler {err_fft:.4f}, "
          f"Cholesky reference {err_chol:.4f} (both are MC error ~ 1/sqrt(n))")

    ok = abs(var - 1) < 0.05 and np.abs(covs - target).max() < 0.05 and err_fft < 3 * max(err_chol, 0.02)
    print("VALIDATION:", "PASS" if ok else "FAIL")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    ax = axes[0]
    ax.plot(lags, target, "k-", lw=2, label=r"target $e^{-h/1}$")
    ax.plot(lags, covs, "o", ms=4, color="tab:blue", label="fixed sampler (empirical)")
    ax.plot(lags_l, covs_l, "s", ms=4, color="tab:red", alpha=0.7, label="legacy sampler (empirical)")
    ax.plot(lags, np.exp(-lags / 0.5), "k:", lw=1, label=r"$e^{-h/0.5}$ (legacy target)")
    ax.set_xlabel("lag h (degrees)"); ax.set_ylabel("covariance")
    ax.set_title("Covariance vs distance"); ax.legend(fontsize=8)

    ax = axes[1]
    order = torch.argsort(d0)
    ax.plot(d0[order], exact[order], "k-", lw=2, label="exact")
    ax.plot(d0, emp_fft, ".", ms=3, alpha=0.5, label="FFT sampler")
    ax.plot(d0, emp_chol, ".", ms=3, alpha=0.5, label="Cholesky ref")
    ax.set_xlabel("distance from cell 0 (degrees)"); ax.set_ylabel("cov(cell0, .)")
    ax.set_title("2D covariance cross-check (20x20 subgrid)"); ax.legend(fontsize=8)

    ax = axes[2]
    fv = fields.var(dim=0).numpy().ravel()
    lv = legacy.var(dim=0).numpy().ravel()
    ax.hist(fv, bins=60, alpha=0.6, density=True, label=f"fixed (mean {fv.mean():.3f})")
    ax.hist(lv, bins=60, alpha=0.6, density=True, label=f"legacy (mean {lv.mean():.3f})")
    ax.axvline(1.0, color="k", ls="--", lw=1)
    ax.set_xlabel("per-cell empirical variance"); ax.set_title("Marginal variance by cell")
    ax.legend(fontsize=8)

    fig.suptitle("Phase 0: GRF validation -- circulant embedding vs legacy FFT sampler")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "phase0_grf_validation.png", dpi=150)
    print("saved", OUTPUT_DIR / "phase0_grf_validation.png")


if __name__ == "__main__":
    main()
