"""Multivariate ODDRIN simulator: mortality + displacement + building damage.

Extends the mortality simulator to ODDRIN's full joint model (Model.R,
ODDobj.R::DispX). One shared latent damage drives three *nested* thresholds:

    D_ij   = I_ij + Vuln_ij + Vuln_haz            (as in MortalitySimulator)
    p_mort = Phi((D + eps_1 - mu)      / kappa)       Lambda2
    p_aff  = Phi((D + eps_2 - mu_disp) / kappa_disp)  Lambda1 = MORT+DISP
    p_disp = max(p_aff - p_mort, 0)
    (deaths, displaced, remaining) ~ Multinomial(pop_remaining, p_*)
    p_bd   = Phi((D + eps_3 - mu_bd)   / kappa_bd)    Lambda3
    damaged ~ Binomial(buildings_remaining, p_bd)

so displacement is the GAP between two fragility curves, not a separate curve,
and mortality/displacement compete for the same population -- which the
population pool then loses to BOTH before the next hazard.

Error structure (the part the joint model exists to capture):
    eps_ev  ~ MVN_3(0, diag(s) R diag(s))                    one draw per event
    xi_k(.) = tau * s_k * (L Z)_k(.),  Z = 3 iid exponential GRFs, L L' = R
with R the equicorrelation matrix with a single rho = ODDRIN's
`eps$hazard_cor`. ODDobj.R:440-442 writes the field mixing out by hand; that
expression is a (non-triangular) square root of the same R, so a Cholesky is
distributionally identical.

Mortality's marginal law is UNCHANGED by all this (same p_mort, and the
multinomial's mortality margin is Binomial(n, p_mort) whenever
p_mort + p_disp <= 1). The only difference is that the pool now also loses
displaced people between hazards -- an effect Phase 0's R cross-validation
already found immaterial at aggregate level. scripts/phase4_sim_validation.py
tests exactly this.

theta layout (19 columns, config.MULTI_PARAM_NAMES): the 12 mortality
parameters unchanged, then
    [12] sigma_disp  [13] sigma_bd  [14] rho
    [15] mu_disp     [16] kappa_disp  [17] mu_bd  [18] kappa_bd

Device: same contract as MortalitySimulator -- everything runs on
`device` (CUDA-ready; no scipy anywhere on the hot path) and simulate()
always returns CPU tensors.
"""
import torch

from ..core.config import LOG_OFFSET
from ..core.data import IMPACT_TYPES
from .mortality import MortalitySimulator

N_IMPACTS = len(IMPACT_TYPES)          # (mortality, displacement, buildDam)


class MultiImpactSimulator(MortalitySimulator):
    """Joint simulator over the three impact types.

    `multi` is the list of MultiImpact records from
    data.load_multi_impacts_cached(events), in the same order as `events`."""

    def __init__(self, events, multi, **kw):
        super().__init__(events, **kw)
        assert len(multi) == len(events), "multi/events length mismatch"
        self.multi = multi
        dev = self.device
        self._mprep = []
        for e, m in zip(events, multi):
            assert m.event_id == e.event_id, f"{e.name}: multi/events misaligned"
            mats = {}
            for ty in IMPACT_TYPES:
                mats[ty] = (m.polygon_matrix(ty).to_dense().to(dev)
                            if m.n_poly(ty) else None)
            nb = None
            if m.has_buildings:
                # integer-valued already (checked at export); round defensively,
                # exactly as the population is rounded in the base simulator
                nb = m.n_buildings.round().clamp_min(0.0).to(dev)
            self._mprep.append({"mats": mats, "buildings": nb})

    # -- internals ------------------------------------------------------------

    @staticmethod
    def _corr_chol(rho, dtype, device):
        """Cholesky factor of the 3x3 equicorrelation matrix, per batch element.
        rho (B,) -> (B, 3, 3). rho is clamped off 1 to stay positive definite."""
        r = rho.clamp(0.0, 1.0 - 1e-6).to(dtype)
        eye = torch.eye(N_IMPACTS, dtype=dtype, device=device)
        ones = torch.ones(N_IMPACTS, N_IMPACTS, dtype=dtype, device=device)
        R = (1 - r)[:, None, None] * eye + r[:, None, None] * ones
        return torch.linalg.cholesky(R)

    def _draw_errors_multi(self, i, theta, scales, tau):
        """Gaussian event errors and correlated local fields.

        scales (B, 3) = [sigma, sigma_disp, sigma_bd]; tau (B,).
        Returns eps_event (B, 3, 1) and xi (B, 3, J).

        Override in variants for heavier-tailed laws -- a shared per-event
        scale mixture applied here keeps the construction elliptical, i.e. a
        t-copula with the same correlation matrix R.
        """
        B = theta.shape[0]
        L = self._corr_chol(theta[:, 14], self.dtype, self.device)   # (B,3,3)

        z = torch.randn(B, N_IMPACTS, 1, dtype=self.dtype, device=self.device)
        eps_event = scales[:, :, None] * (L @ z)                     # (B,3,1)

        Z = self._grf_for(i).draw(B * N_IMPACTS)                     # (B*3, J)
        Z = Z.view(B, N_IMPACTS, -1)
        xi = (tau[:, None] * scales)[:, :, None] * torch.einsum("bkl,blj->bkj", L, Z)
        return eps_event, xi

    def _simulate_event(self, i, theta):
        """Returns (totals (B, 3), polys (B, P_mort + P_disp + P_bd))."""
        e = self.events[i]
        prep, mprep = self._prep[i], self._mprep[i]
        B = theta.shape[0]

        sigma, tau, mu, kappa = theta[:, 0], theta[:, 1], theta[:, 2], theta[:, 3]
        beta_cov = theta[:, 4:9]
        b_night, b_first, b_nf = theta[:, 9], theta[:, 10], theta[:, 11]
        scales = torch.stack([sigma, theta[:, 12], theta[:, 13]], dim=1)   # (B,3)
        mus = torch.stack([mu, theta[:, 15], theta[:, 17]], dim=1)         # (B,3)
        kappas = torch.stack([kappa, theta[:, 16], theta[:, 18]], dim=1)   # (B,3)

        eps_event, xi = self._draw_errors_multi(i, theta, scales, tau)
        # in-place: xi is freshly allocated by _draw_errors_multi, and a
        # (B, 3, J) tensor is the memory high-water mark for the big events
        err = xi.add_(eps_event)                            # (B, 3, J)

        vuln_cells = beta_cov @ prep["covs"].T              # (B, J)
        night, first_haz = prep["night"], prep["first_haz"]
        inter = night * first_haz if self.use_legacy_interaction else prep["first_haz_night"]
        vuln_haz = (b_night[:, None] * night[None, :]
                    + b_first[:, None] * first_haz[None, :]
                    + b_nf[:, None] * inter[None, :])
        vuln_haz = vuln_haz + self._extra_vuln_haz(i, theta)              # (B, H)

        remaining = prep["pop_rounded"].expand(B, -1).clone()              # (B, J)
        deaths = torch.zeros(B, e.n_cells, dtype=self.dtype, device=self.device)
        displaced = torch.zeros_like(deaths)

        buildings = mprep["buildings"]
        has_b = buildings is not None
        if has_b:
            b_remaining = buildings.expand(B, -1).clone()
            b_damaged = torch.zeros_like(deaths)

        for h in range(e.n_haz):
            mmi_f, below = prep["haz_mmi"][h]
            valid = prep["haz_masks"][h]
            D = (mmi_f[None, :] + vuln_cells + vuln_haz[:, h:h + 1]
                 + self._extra_vuln_cell(i, theta, h, mmi_f))              # (B, J)
            if self.apply_mmi_threshold:
                D = torch.where(below[None, :], torch.zeros_like(D), D)

            # one (B, J) channel at a time -- stacking all three would triple
            # the peak footprint on the 28k-cell events at GPU batch sizes
            def prob(k):
                z = (D + err[:, k] - mus[:, k, None]) / kappas[:, k, None]
                p = self._link_cdf(z, theta)
                return torch.where(valid[None, :], p, torch.zeros_like(p)).clamp(0.0, 1.0)

            p_mort, p_aff = prob(0), prob(1)
            p_disp = (p_aff - p_mort).clamp_min(0.0)

            # Multinomial(pop; disp, mort, rem) as two conditional binomials.
            # R's rmultinom renormalises when p_mort + p_disp > 1, so do the
            # same rather than truncating (ODDobj.R via Model.R::Fbdam).
            s = (p_mort + p_disp).clamp_min(1.0)
            q_mort, q_disp = p_mort / s, p_disp / s
            d = torch.distributions.Binomial(
                total_count=remaining, probs=q_mort, validate_args=False).sample()
            left = (remaining - d).clamp_min(0.0)
            q_cond = (q_disp / (1.0 - q_mort).clamp_min(1e-12)).clamp(0.0, 1.0)
            dp = torch.distributions.Binomial(
                total_count=left, probs=q_cond, validate_args=False).sample()
            deaths += d
            displaced += dp
            remaining = (left - dp).clamp_min(0.0)

            if has_b:
                nd = torch.distributions.Binomial(
                    total_count=b_remaining, probs=prob(2),
                    validate_args=False).sample()
                b_damaged += nd
                b_remaining = (b_remaining - nd).clamp_min(0.0)

        cells = [deaths, displaced,
                 b_damaged if has_b else torch.zeros_like(deaths)]
        totals = torch.stack([c.sum(dim=1) for c in cells], dim=1)         # (B,3)

        polys = []
        for k, ty in enumerate(IMPACT_TYPES):
            M = mprep["mats"][ty]
            if M is not None:
                polys.append(cells[k] @ M.T)
        polys = (torch.cat(polys, dim=1) if polys
                 else torch.zeros(B, 0, dtype=self.dtype, device=self.device))
        return totals, polys

    # -- public API -----------------------------------------------------------

    def simulate(self, theta, subset="Train", seed=None, log_scale=True):
        """Simulate `subset` for a batch of thetas (B, 19).

        Returns, on CPU:
          'total': (B, E, 3) per-event totals, impact order = IMPACT_TYPES
          'poly':  (B, D)    polygon observations in the SAME column order as
                             data.multi_observed_vectors(): event -> impact
                             type -> polygon
          'event_index': (E,)
        Events without a building-exposure layer emit 0 damaged buildings
        (log(10) on the log scale); mask them with the loader's `usable` flag.
        """
        if theta.ndim == 1:
            theta = theta[None, :]
        theta = theta.to(device=self.device, dtype=self.dtype)
        if seed is not None:
            torch.manual_seed(seed)
            self.reset_rng_buffers()   # see MortalitySimulator.reset_rng_buffers

        idx = (range(len(self.events)) if subset == "All"
               else [i for i, e in enumerate(self.events) if e.flag == subset])

        totals, polys = [], []
        for i in idx:
            t, p = self._simulate_event(i, theta)
            totals.append(t)
            polys.append(p)
        total = torch.stack(totals, dim=1)                    # (B, E, 3)
        poly = torch.cat(polys, dim=1)                        # (B, D)
        if log_scale:
            total = torch.log(total + LOG_OFFSET)
            poly = torch.log(poly + LOG_OFFSET)
        return {"total": total.cpu(), "poly": poly.cpu(),
                "event_index": torch.tensor(list(idx))}

    # -- column bookkeeping ---------------------------------------------------

    def poly_event_index(self, subset="Train"):
        out, k = [], 0
        for e, m in zip(self.events, self.multi):
            if subset != "All" and e.flag != subset:
                continue
            n = sum(m.n_poly(ty) for ty in IMPACT_TYPES)
            out.append(torch.full((n,), k, dtype=torch.long))
            k += 1
        return torch.cat(out)

    def poly_impact_index(self, subset="Train"):
        """Impact type (index into IMPACT_TYPES) of each polygon column."""
        out = []
        for e, m in zip(self.events, self.multi):
            if subset != "All" and e.flag != subset:
                continue
            for k, ty in enumerate(IMPACT_TYPES):
                out.append(torch.full((m.n_poly(ty),), k, dtype=torch.long))
        return torch.cat(out)

    def poly_empty_mask(self, subset="Train"):
        out = []
        for e, m in zip(self.events, self.multi):
            if subset != "All" and e.flag != subset:
                continue
            for ty in IMPACT_TYPES:
                out.append(torch.tensor([len(o.cell_idx) == 0 for o in m.of(ty)],
                                        dtype=torch.bool))
        return torch.cat(out)

    def poly_usable_mask(self, subset="Train"):
        """Columns the simulator can produce a nonzero value for: non-empty,
        and (for buildDam) on an event that has a building-exposure layer."""
        out = []
        for e, m in zip(self.events, self.multi):
            if subset != "All" and e.flag != subset:
                continue
            for ty in IMPACT_TYPES:
                ok = m.has_buildings or ty != "buildDam"
                out.append(torch.tensor([ok and len(o.cell_idx) > 0
                                         for o in m.of(ty)], dtype=torch.bool))
        return torch.cat(out)


class MultiStudentTSimulator(MultiImpactSimulator):
    """Heavy-tailed multivariate errors -- the t-copula construction.

    theta gains one column: nu (index 19), so 20 in total.

    Both error blocks become multivariate-t by a per-event scale mixture that
    is SHARED ACROSS THE THREE IMPACTS:

        eps_ev = sqrt(nu/W_ev)  * L z,          W_ev  ~ chi^2_nu
        xi     = sqrt(nu/W_loc) * L Z * tau*s,  W_loc ~ chi^2_nu

    Sharing one W across impacts is the whole point: the result is elliptical,
    so the marginals are t_nu with scale s_k and the dependence is exactly the
    **t-copula with correlation matrix R** -- Pearson correlation preserved at
    rho for nu > 2, plus upper-tail dependence (an event far worse than
    modelled is worse for all three impacts at once).

    Drawing an INDEPENDENT W per impact would instead attenuate the
    correlation to rho * r, with r = 0.85 at nu=5, 0.94 at nu=10, 0.97 at
    nu=18.6 -- and destroy the tail dependence. That is the trap this class
    exists to avoid.

    W_ev and W_loc are separate draws (the event error and the local field mix
    independently), matching the univariate StudentTSimulator so npe_multi_t
    stays comparable to npe_student.
    """

    def _draw_errors_multi(self, i, theta, scales, tau):
        B = theta.shape[0]
        nu = theta[:, 19].clamp(2.0, 200.0)
        L = self._corr_chol(theta[:, 14], self.dtype, self.device)

        chi2 = torch.distributions.Chi2(df=nu)
        s_ev = torch.sqrt(nu / chi2.sample().clamp_min(1e-6)).to(self.dtype)
        s_loc = torch.sqrt(nu / chi2.sample().clamp_min(1e-6)).to(self.dtype)

        z = torch.randn(B, N_IMPACTS, 1, dtype=self.dtype, device=self.device)
        eps_event = scales[:, :, None] * (L @ z) * s_ev[:, None, None]

        Z = self._grf_for(i).draw(B * N_IMPACTS).view(B, N_IMPACTS, -1)
        xi = ((tau[:, None] * scales)[:, :, None]
              * torch.einsum("bkl,blj->bkj", L, Z) * s_loc[:, None, None])
        return eps_event, xi


class MultiImpactTailStudentTSimulator(MultiImpactSimulator):
    """Joint simulator with a distinct Student-t marginal for each impact.

    Theta gains ``[nu_mortality, nu_displacement, nu_building_damage]`` at
    indices 19:22.  Correlated Gaussian innovations are drawn through the
    established equicorrelation Cholesky, then each impact receives an
    independent chi-square scale with its own degrees of freedom.  Therefore
    every marginal is exactly Student-t with the declared tail index, while
    the common-tail-shock assumption of :class:`MultiStudentTSimulator` is
    removed.  ``rho`` describes the latent Gaussian correlation and is not the
    exact marginal Pearson correlation after independent scale mixing.
    """

    def _draw_errors_multi(self, i, theta, scales, tau):
        B = theta.shape[0]
        if theta.shape[1] != 22:
            raise ValueError("impact-specific Student-t theta must have 22 columns")
        nu = theta[:, 19:22].clamp(2.0, 200.0)
        L = self._corr_chol(theta[:, 14], self.dtype, self.device)

        chi2 = torch.distributions.Chi2(df=nu)
        s_ev = torch.sqrt(nu / chi2.sample().clamp_min(1e-6)).to(self.dtype)
        s_loc = torch.sqrt(nu / chi2.sample().clamp_min(1e-6)).to(self.dtype)

        z = torch.randn(B, N_IMPACTS, 1, dtype=self.dtype, device=self.device)
        eps_event = scales[:, :, None] * (L @ z) * s_ev[:, :, None]

        Z = self._grf_for(i).draw(B * N_IMPACTS).view(B, N_IMPACTS, -1)
        xi = ((tau[:, None] * scales)[:, :, None]
              * torch.einsum("bkl,blj->bkj", L, Z) * s_loc[:, :, None])
        return eps_event, xi
