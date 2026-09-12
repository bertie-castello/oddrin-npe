"""Two-scale local error field: is tau railing because the GRF is too smooth?

## The observation this exists to explain

Every NPE that conditions on polygon-level mortality drives tau to its prior
bound while pulling sigma DOWN, and ABC-SMC does not:

    model                    sigma    tau    sigma*sqrt(1+tau^2)   local var share
    ABC-SMC                  0.772   0.921         1.041                0.43
    npe_subnat               0.492   1.758         0.990                0.75
    npe_student              0.468   1.676         0.904                0.73
    npe_multi_t_245k         0.499   1.925         1.081                0.79
    npe_total (totals only)  0.642   0.911         0.868                0.41
    rnpe (summaries only)    0.696   0.866         0.920                0.39

The TOTAL latent standard deviation sigma*sqrt(1+tau^2) is the same everywhere
(~1.0). What changes is the SPLIT: the polygon-conditioned models move ~75% of
the latent variance into the local field, against ABC-SMC's ~43%. And the two
models that never see within-event polygon structure sit exactly at ABC-SMC's
split. So the data is not asking for more noise; it is asking for the same
noise at a smaller spatial scale.

## Why a fixed range makes that impossible to grant

`config.RHO_H = 1.0` degrees is fixed, never inferred (in the ABC-SMC run too --
its archive is named `..._range1`). Measured on the real polygons, the
area-equivalent polygon scale has median 0.24 deg and the bounding-box scale
median 0.69 deg, so at rho = 1 deg two neighbouring polygons of the same event
share a field correlation of 0.7-0.8. The field simply cannot produce
polygon-to-polygon contrast, and the only remaining knob for the within-event
heterogeneity the data shows (Phase 1: 67% of nonzero-mortality polygons with
max MMI < 5 sit above the theta_ref predictive) is the AMPLITUDE, tau. That is
textbook amplitude-range confounding for an exponential kernel: pin the range
too long and the amplitude absorbs the misfit and runs to its bound.

## The model

Give the field a second, short-range component and let the data choose the mix:

    xi_j = tau * sigma * ( sqrt(w) Z_short,j + sqrt(1-w) Z_long,j )

with Z_short, Z_long independent unit-variance exponential GRFs at ranges
rho_short (default 0.15 deg) and rho_long = RHO_H = 1 deg, and w ~ U(0, 1).
The mixture is unit-variance for every w -- so w is a pure SHAPE parameter,
orthogonal by construction to the (sigma, tau) amplitude that is currently
railing -- with covariance

    C(h) = w exp(-h/rho_short) + (1-w) exp(-h/rho_long).

w = 0 recovers the current model exactly, which makes the comparison against
npe_subnat / npe_student a clean nested test rather than a change of model.

## What the result means

  w -> 1 and tau off its bound  =>  the misspecification is SPATIAL SCALE. The
      thesis's fixed rho_h = 1 deg is the binding constraint, and the NPE's
      sharpness is what exposed it (ABC-SMC's energy score is too blunt to
      notice -- it barely learns tau at all: posterior sd 0.431 against a prior
      sd of 0.577).
  w mixed and tau still railed  =>  genuine excess dispersion at polygon level;
      the fix is a polygon-level random effect (RNPE's error model moved into
      the simulator, where the polygon data can identify it), not a range.
  w ~ prior (sd ~ 0.289)        =>  w is not identified and NEITHER reading is
      supported. `scripts/phase7_twoscale.py` runs a control at known w for
      exactly this reason -- read it before reading the real-data posterior.

Parameter layouts:
    TwoScaleSimulator          13 cols: 12 base + w                 (index 12)
    TwoScaleStudentTSimulator  14 cols: 12 base + nu + w    (nu 12, w index 13)
"""
import math

import torch

from ..core.config import (CACHE_DIR, CELL_RES, N_PARAMS, PARAM_NAMES, RHO_H,
                     UNIFORM_BOUNDS)
from ..simulation.grf import TwoScaleGRF, make_grf_sampler
from ..core.priors import Prior
from ..simulation.robust import NU_MAX, NU_MIN, ExtraParamPrior, StudentTSimulator
from ..simulation.mortality import MortalitySimulator

# Default short range, in degrees. Chosen from the data rather than by taste:
# the area-equivalent polygon scale sqrt(n_cells)*CELL_RES has median 0.241 deg
# over the 1078 non-empty polygons, so 0.15 deg is ~0.6 of a typical polygon --
# small enough to decorrelate neighbouring polygons (corr 0.19 at 0.25 deg
# separation, against 0.78 at rho = 1) but large enough that the field does not
# average away WITHIN a polygon, which is what would make w unidentifiable.
# It is also 3.6 grid cells, comfortably resolved by the 2.5-arcmin grid.
RHO_SHORT = 0.15

W_MIN, W_MAX = 0.0, 1.0

TWOSCALE_PARAM_NAMES = PARAM_NAMES + ["w_short"]
TWOSCALE_T_PARAM_NAMES = PARAM_NAMES + ["nu", "w_short"]

TWOSCALE_BOUNDS = {**UNIFORM_BOUNDS, N_PARAMS: (W_MIN, W_MAX)}
TWOSCALE_T_BOUNDS = {**UNIFORM_BOUNDS, N_PARAMS: (NU_MIN, NU_MAX),
                     N_PARAMS + 1: (W_MIN, W_MAX)}


def bank_dir(rho_short: float = RHO_SHORT, student_t: bool = False):
    """Bank directory for a two-scale variant.

    A bank is only valid for the rho_short it was simulated at, so a non-default
    range gets its own directory rather than silently contaminating the default
    one. The seed is deliberately NOT varied with rho_short: the thetas are then
    identical across ranges, which makes a rho_short sensitivity sweep a
    controlled comparison.
    """
    stem = "simbank_twoscale_t" if student_t else "simbank_twoscale"
    if abs(rho_short - RHO_SHORT) > 1e-9:
        stem += f"_r{int(round(rho_short * 1000)):04d}"
    return CACHE_DIR / stem


# --- simulators --------------------------------------------------------------

class TwoScaleSimulator(MortalitySimulator):
    """Gaussian errors, two-scale local field. theta: 12 base + w (13 cols).

    Nested in MortalitySimulator at w = 0, so npe_subnat is the exact null
    model for the posterior this produces.
    """

    W_INDEX = N_PARAMS          # 12

    def __init__(self, events, rho_short: float = RHO_SHORT,
                 rho_long: float = RHO_H, **kw):
        # base `rho` is the LONG range: _grf_for is overridden below, so
        # self.rho is unused here, but keeping the two in step stops a reader
        # (or a future subclass) from seeing a stale 1.0 on a rho_long != 1 run
        super().__init__(events, rho=rho_long, **kw)
        self.rho_short, self.rho_long = rho_short, rho_long

    def _grf_for(self, i: int):
        """Two samplers per event instead of one, cached in the same dict so
        `reset_rng_buffers` (which iterates it) keeps working unchanged."""
        if i not in self._grf:
            e = self.events[i]
            self._grf[i] = TwoScaleGRF(e.nrow, e.ncol, e.exposed_idx,
                                       rho_short=self.rho_short,
                                       rho_long=self.rho_long,
                                       dtype=self.dtype, device=self.device)
        return self._grf[i]

    def _mixed_field(self, i: int, theta: torch.Tensor) -> torch.Tensor:
        """(B, J) unit-variance field at the per-theta mixing weight."""
        w = theta[:, self.W_INDEX].clamp(W_MIN, W_MAX)
        z_s, z_l = self._grf_for(i).draw_pair(theta.shape[0])
        return (torch.sqrt(w)[:, None] * z_s
                + torch.sqrt(1.0 - w)[:, None] * z_l)

    def _draw_errors(self, i, theta, sigma, tau):
        B = theta.shape[0]
        eps_event = torch.randn(B, 1, dtype=self.dtype,
                                device=self.device) * sigma[:, None]
        xi = (tau * sigma)[:, None] * self._mixed_field(i, theta)
        return eps_event, xi


class TwoScaleStudentTSimulator(TwoScaleSimulator, StudentTSimulator):
    """Student-t errors AND the two-scale field. theta: 12 base + nu + w (14).

    The controlled comparison for npe_student (the project champion), which is
    this model at w = 0. Keeping nu at index 12 matches every other 14-column
    variant, so `ExtraParamPrior('uniform', 0, 1)` is already the right prior.
    """

    W_INDEX = N_PARAMS + 1      # 13; nu stays at 12

    def _draw_errors(self, i, theta, sigma, tau):
        B = theta.shape[0]
        nu = theta[:, N_PARAMS].clamp(2.0, 200.0)
        t = torch.distributions.StudentT(df=nu).sample()[:, None]
        eps_event = sigma[:, None] * t.to(self.dtype)
        # one chi^2 mixing variable per event, shared by the whole field --
        # identical to StudentTSimulator, so w is the ONLY difference
        w_chi = torch.distributions.Chi2(df=nu).sample().clamp_min(1e-6)
        scale = torch.sqrt(nu / w_chi).to(self.dtype)[:, None]
        xi = (tau * sigma)[:, None] * self._mixed_field(i, theta) * scale
        return eps_event, xi
