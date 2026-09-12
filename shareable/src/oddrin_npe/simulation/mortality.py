"""Fixed, batched ODDRIN mortality simulator.

Fixes relative to the original scripts (sbi_subnational_approx.py etc.):
  1. GRF: exact circulant embedding of the 2D exponential covariance with
     rho_h = 1 degree, padded (no wraparound), no per-realisation
     re-standardisation.  (grf.py)
  2. Grid lookup: uses the *verified* grid_metadata alignment (impact_all row
     order) instead of `grids[event_id - 1]`, which mismatches ~80 events with
     the local data export.
  3. Binomial counts: WorldPop populations are fractional; they are rounded
     once per event before sampling (torch.Binomial otherwise silently
     truncates/misbehaves on non-integer counts).
  4. Damage indicator: D_ij = (I + V + eps + xi) * 1[I >= 4.3] per the thesis;
     cells below threshold get D = 0 (p ~ Phi((0-mu)/kappa) ~ 0).
  5. Night x FirstHaz interaction: uses the pre-standardised
     `first_haz_night` column from hazinfo instead of multiplying the two
     standardised main effects (which is not the standardised interaction).
  6. Empty polygons (no grid cells): always yield 0 deaths; audit showed all
     147 such polygons also have observed = 0, so they are retained but can be
     masked out downstream via `poly_empty_mask`.

Everything is vectorised over a batch of parameter vectors theta (B, 12).

theta layout (see config.PARAM_NAMES):
    [sigma, tau, mu, kappa, b_PDens, b_SHDI, b_GNIc, b_Vs30, b_EQFreq,
     b_night, b_firsthaz, b_night_x_firsthaz]

Device: pass device='cuda' to run the whole simulation on the GPU (the hot
path is torch.randn + fft2 + binomial, ~83% of runtime). Per-event constants
are moved once in __init__; nothing crosses the PCIe bus per draw. Defaults to
CPU so previously generated banks stay bit-reproducible. MPS is rejected --
see config.resolve_sim_device.
"""
import torch

from ..core.config import LOG_OFFSET, MMI_THRESHOLD, RHO_H, resolve_sim_device
from ..core.data import Event
from .grf import make_grf_sampler


def covariate_linear_predictor(beta: torch.Tensor,
                               covariates: torch.Tensor) -> torch.Tensor:
    """Return ``beta @ covariates.T`` with a defined ``0 * +/-inf`` limit.

    The exported PDens covariate is ``-inf`` in zero-population cells.  That is
    meaningful for non-zero coefficients, but a reference coefficient of
    exactly zero should remove PDens from the predictor rather than create a
    floating-point NaN.  The ordinary fast matrix multiplication is retained
    for every row that is already well-defined; only rows containing NaNs are
    recomputed after dropping their exactly-zero coefficients.
    """
    if beta.ndim != 2 or covariates.ndim != 2:
        raise ValueError("beta and covariates must both be two-dimensional")
    if beta.shape[1] != covariates.shape[1]:
        raise ValueError("beta and covariate columns do not align")

    predictor = beta @ covariates.T
    bad_rows = torch.isnan(predictor).any(dim=1)
    if not bool(bad_rows.any().item()):
        return predictor

    predictor = predictor.clone()
    for row in torch.where(bad_rows)[0].tolist():
        active = beta[row] != 0
        if bool(active.any().item()):
            predictor[row] = beta[row, active] @ covariates[:, active].T
        else:
            predictor[row].zero_()
    if bool(torch.isnan(predictor).any().item()):
        raise ValueError(
            "covariate predictor remains undefined after removing exact-zero "
            "coefficients"
        )
    return predictor


class MortalitySimulator:
    def __init__(self, events: list[Event], use_legacy_interaction: bool = False,
                 apply_mmi_threshold: bool = True, dtype=torch.float32,
                 device=None, rho: float = RHO_H):
        """`rho` is the GRF range in degrees. It defaults to the thesis value
        RHO_H = 1.0, so every existing bank, checkpoint and script is
        unaffected; scripts/phase7_rhoprofile.py sweeps it to ask which range
        predicts held-out events best. (Phase 7 showed the range cannot be
        inferred WITHIN a posterior from mortality counts -- binomial noise at
        ~2 deaths per event destroys the field's spatial signature -- but
        separately-fitted models at different fixed rho are still comparable
        out of sample.)"""
        self.events = events
        self.dtype = dtype
        self.rho = rho
        self.device = resolve_sim_device(device)
        self.use_legacy_interaction = use_legacy_interaction
        self.apply_mmi_threshold = apply_mmi_threshold
        self._grf = {}     # event index -> CirculantEmbeddingGRF (lazy)
        self._prep = []
        dev = self.device
        for e in events:
            prep = {
                "pop_rounded": e.pop.round().clamp_min(0.0).to(dev),
                "poly_mat": (e.polygon_matrix().to_dense().to(dev)
                             if e.n_poly else None),
                # hazard-invariant event constants, resident on the device
                "covs": e.covs.to(dev),
                "night": e.night.to(dev),
                "first_haz": e.first_haz.to(dev),
                "first_haz_night": e.first_haz_night.to(dev),
                # per-hazard valid-cell masks and thresholded MMI
                "haz_masks": [],
                "haz_mmi": [],
            }
            for h in range(e.n_haz):
                mmi = e.haz_mmi[:, h]
                valid = ~torch.isnan(mmi)
                prep["haz_masks"].append(valid.to(dev))
                mmi_f = torch.nan_to_num(mmi, nan=0.0)
                if apply_mmi_threshold:
                    below = valid & (mmi_f < MMI_THRESHOLD)
                    prep["haz_mmi"].append((mmi_f.to(dev), below.to(dev)))
                else:
                    prep["haz_mmi"].append((mmi_f.to(dev),
                                            torch.zeros_like(valid).to(dev)))
            self._prep.append(prep)

    # -- internals ------------------------------------------------------------

    def _grf_for(self, i: int):
        if i not in self._grf:
            e = self.events[i]
            self._grf[i] = make_grf_sampler(e.nrow, e.ncol, e.exposed_idx,
                                            dtype=self.dtype, device=self.device,
                                            rho=self.rho)
        return self._grf[i]

    def reset_rng_buffers(self):
        """Clear the GRF samplers' buffered half-pairs.

        The circulant-embedding sampler draws fields two at a time and carries
        the spare over to the next call, so it holds state that survives
        `torch.manual_seed`. Without clearing it, two `simulate()` calls with
        the same seed and the same theta can differ, purely because a different
        number of odd-sized draws happened earlier in the process. Pass
        `seed=` to `simulate()` (which calls this) whenever a run has to be
        reproducible.
        """
        for g in self._grf.values():
            reset = getattr(g, "reset", None)
            if reset is not None:
                reset()

    def _extra_vuln_haz(self, i: int, theta):
        """Hook for additional hazard-level vulnerability terms (override in
        variants; returns (B, H) or a broadcastable scalar)."""
        return 0.0

    def _extra_vuln_cell(self, i: int, theta, h: int, mmi_f):
        """Hook for cell-level per-hazard vulnerability terms (override in
        variants; returns (B, J) or a broadcastable scalar)."""
        return 0.0

    def _link_cdf(self, z, theta):
        """Fragility link: standardised latent damage -> probability.
        Default probit (normal tolerance distribution); override for
        heavier-tailed links."""
        # ``torch.special.ndtr`` has the same standard-normal CDF but accepts
        # the +/-inf limits produced by zero-density PDens cells.  Constructing
        # a validated Normal distribution rejects those scientifically valid
        # limiting predictors on recent PyTorch releases.
        return torch.special.ndtr(z)

    def _draw_errors(self, i: int, theta, sigma, tau):
        """Gaussian event-wide error and GRF local error (override for
        alternative error laws). Returns (eps_event (B,1), xi (B,J))."""
        B = theta.shape[0]
        eps_event = torch.randn(B, 1, dtype=self.dtype,
                                device=self.device) * sigma[:, None]
        Z = self._grf_for(i).draw(B)
        xi = (tau * sigma)[:, None] * Z
        return eps_event, xi

    def _simulate_event(self, i: int, theta: torch.Tensor):
        """Simulate deaths for event i under a batch of thetas.

        Returns (deaths_total (B,), deaths_poly (B, P))."""
        e = self.events[i]
        prep = self._prep[i]
        B = theta.shape[0]
        sigma, tau, mu, kappa = theta[:, 0], theta[:, 1], theta[:, 2], theta[:, 3]
        beta_cov = theta[:, 4:9]                     # (B, 5)
        b_night, b_first, b_nf = theta[:, 9], theta[:, 10], theta[:, 11]

        eps_event, xi = self._draw_errors(i, theta, sigma, tau)            # (B,1),(B,J)

        vuln_cells = covariate_linear_predictor(beta_cov, prep["covs"])   # (B, J)
        base = vuln_cells + eps_event + xi                                 # (B, J)

        night, first_haz = prep["night"], prep["first_haz"]
        if self.use_legacy_interaction:
            inter = night * first_haz                                      # (H,)
        else:
            inter = prep["first_haz_night"]
        vuln_haz = (b_night[:, None] * night[None, :]
                    + b_first[:, None] * first_haz[None, :]
                    + b_nf[:, None] * inter[None, :])                      # (B, H)
        vuln_haz = vuln_haz + self._extra_vuln_haz(i, theta)               # (B, H)

        remaining = prep["pop_rounded"].expand(B, -1).clone()              # (B, J)
        deaths = torch.zeros(B, e.n_cells, dtype=self.dtype, device=self.device)

        for h in range(e.n_haz):
            mmi_f, below = prep["haz_mmi"][h]
            valid = prep["haz_masks"][h]
            D = (mmi_f[None, :] + base + vuln_haz[:, h:h + 1]
                 + self._extra_vuln_cell(i, theta, h, mmi_f))              # (B, J)
            if self.apply_mmi_threshold:
                D = torch.where(below[None, :], torch.zeros_like(D), D)
            p = self._link_cdf((D - mu[:, None]) / kappa[:, None], theta)
            p = torch.where(valid[None, :], p, torch.zeros_like(p))
            p = p.clamp(0.0, 1.0)
            # Binomial with integer counts
            d = torch.distributions.Binomial(
                total_count=remaining, probs=p, validate_args=False).sample()
            deaths += d
            remaining = (remaining - d).clamp_min(0.0)

        deaths_total = deaths.sum(dim=1)                                   # (B,)
        if prep["poly_mat"] is not None:
            deaths_poly = deaths @ prep["poly_mat"].T                      # (B, P)
        else:
            deaths_poly = torch.zeros(B, 0, dtype=self.dtype, device=self.device)
        return deaths_total, deaths_poly

    # -- public API -------------------------------------------------------------

    def simulate(self, theta: torch.Tensor, subset: str = "Train",
                 seed: int | None = None, log_scale: bool = True):
        """Simulate all events in `subset` ('Train' | 'Test' | 'All') for a batch
        of thetas (B, 12) [or a single (12,) vector].

        Returns dict with:
            'total': (B, E) per-event death totals
            'poly':  (B, sum_P) per-polygon deaths (event order, polygons
                     concatenated exactly like the original scripts)
            'event_index': (E,) indices into self.events
        (on log(y+10) scale if log_scale).

        Results are ALWAYS returned on CPU, whatever device ran the simulation:
        every consumer (simbank, the phase scripts' .numpy() plotting) wants
        them on the host, and at ~5 KB per sim the transfer is free next to the
        348k-cell inner loop. This is what makes ODDRIN_SIM_DEVICE=cuda a
        drop-in switch for scripts that never mention a device."""
        if theta.ndim == 1:
            theta = theta[None, :]
        theta = theta.to(device=self.device, dtype=self.dtype)
        if seed is not None:
            torch.manual_seed(seed)   # seeds CPU and all CUDA devices
            self.reset_rng_buffers()  # ...and the GRF samplers' own state

        if subset == "All":
            idx = range(len(self.events))
        else:
            idx = [i for i, e in enumerate(self.events) if e.flag == subset]

        totals, polys = [], []
        for i in idx:
            t, p = self._simulate_event(i, theta)
            totals.append(t)
            polys.append(p)
        total = torch.stack(totals, dim=1)
        poly = torch.cat(polys, dim=1)
        if log_scale:
            total = torch.log(total + LOG_OFFSET)
            poly = torch.log(poly + LOG_OFFSET)
        return {"total": total.cpu(), "poly": poly.cpu(),
                "event_index": torch.tensor(list(idx))}

    def poly_empty_mask(self, subset: str = "Train") -> torch.Tensor:
        masks = [e.poly_empty for e in self.events
                 if subset == "All" or e.flag == subset]
        return torch.cat(masks)

    def poly_event_index(self, subset: str = "Train") -> torch.Tensor:
        """For each polygon column, the index (within subset) of its event."""
        out = []
        k = 0
        for e in self.events:
            if subset != "All" and e.flag != subset:
                continue
            out.append(torch.full((e.n_poly,), k, dtype=torch.long))
            k += 1
        return torch.cat(out)
