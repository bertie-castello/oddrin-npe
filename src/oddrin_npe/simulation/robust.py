"""Model-level misspecification fix: reporting-error observation model.

Phase 1 diagnosis: the real data contain small nonzero death counts in
polygons whose shaking intensity is too low for the simulator to produce any
deaths (67% of nonzero-observed polygons with max MMI < 5 sit above the
theta_ref predictive's 99.5% quantile). Mechanism: deaths misattributed to
the earthquake / recorded against low-exposure polygons.

Fix: augment the simulator with a contamination channel applied to the
*reported* polygon counts:

    with prob pi_c (per polygon, independently):
        reported_p = simulated_p + N_p,  N_p ~ 1 + Poisson(lambda_c)

i.e. a small spurious count is added to a random subset of polygons
(including zero-mortality ones). Event totals get the same added counts
(reports aggregate). Two new parameters with priors:

    pi_c     ~ U(0, 0.15)      (fraction of polygons contaminated)
    lambda_c ~ U(0, 20)        (mean size of spurious counts)

theta_aug = [theta_12, pi_c, lambda_c]  (14 dims).

This is deliberately the *cheap test* from the project brief: if NPE trained
on the augmented simulator no longer underpredicts large polygons (because it
no longer needs sigma to explain the contaminated dims), the misspecification
diagnosis is confirmed and the fix stands.
"""
import torch

from ..core.config import LOG_OFFSET
from ..core.priors import Prior
from .mortality import MortalitySimulator

N_PARAMS_AUG = 14
PI_C_MAX = 0.15
LAMBDA_C_MAX = 20.0


class ContaminatedSimulator:
    """Adds the reporting-error channel to any base simulator.

    theta = [base params (n_base cols), pi_c, lambda_c]. Default base is the
    Gaussian MortalitySimulator (n_base=12); pass e.g. base=SkewTSimulator(...)
    with n_base=14 for combined variants."""

    def __init__(self, events, base=None, n_base=12, **kw):
        self.base = base if base is not None else MortalitySimulator(events, **kw)
        self.n_base = n_base
        self.events = events

    @property
    def device(self):
        """Device of the wrapped base simulator. The contamination channel
        itself stays on CPU: base.simulate() returns CPU tensors, and a
        (B, P) rand/poisson is negligible next to the base simulation."""
        return self.base.device

    def simulate(self, theta, subset="Train", seed=None, log_scale=True):
        if theta.ndim == 1:
            theta = theta[None, :]
        theta = theta.cpu()
        out = self.base.simulate(theta[:, :self.n_base], subset=subset,
                                 seed=seed, log_scale=False)
        deaths_poly = out["poly"]                        # (B, P) counts
        deaths_tot = out["total"]                        # (B, E) counts
        pi_c = theta[:, self.n_base].clamp(0.0, 1.0)
        lam = theta[:, self.n_base + 1].clamp_min(1e-6)

        B, P = deaths_poly.shape
        flag = torch.rand(B, P) < pi_c[:, None]
        spurious = (1.0 + torch.poisson(lam[:, None].expand(B, P))) * flag
        deaths_poly = deaths_poly + spurious

        # aggregate the same spurious counts into the event totals
        ev_idx = self.base.poly_event_index(subset)      # (P,) -> event col
        add_tot = torch.zeros_like(deaths_tot)
        add_tot.index_add_(1, ev_idx, spurious)
        deaths_tot = deaths_tot + add_tot

        if log_scale:
            deaths_poly = torch.log(deaths_poly + LOG_OFFSET)
            deaths_tot = torch.log(deaths_tot + LOG_OFFSET)
        return {"total": deaths_tot, "poly": deaths_poly,
                "event_index": out["event_index"]}

    def poly_empty_mask(self, subset="Train"):
        return self.base.poly_empty_mask(subset)

    def poly_event_index(self, subset="Train"):
        return self.base.poly_event_index(subset)


# ---------------------------------------------------------------------------
# Phase 6: covariate-dependent contamination
# ---------------------------------------------------------------------------
#
# The channel above uses ONE pi_c for every polygon. Phase 1 diagnosed the
# contamination as concentrated at low intensity and low exposure (67% of
# nonzero-observed polygons with max MMI < 5 sit above the theta_ref
# predictive's 99.5% quantile, against 0% above MMI 7), so a constant rate is
# the wrong shape: it has to spend probability uniformly to cover a handful of
# specific polygons. Make it structured instead,
#
#     logit(pi_c,j) = a0 + sum_k a_k * z_kj
#
# with z the standardised polygon covariates. The scientific test is then a
# statement about the posterior rather than about a diagnostic plot: if a1 (the
# max-MMI coefficient) concentrates below zero, the inference itself has
# recovered the Phase 1 diagnosis.
#
# Priors: a0 ~ U(-6, -1.5), i.e. pi_c in (0.0025, 0.18) at mean covariates,
# which brackets the constant channel's fitted pi_c ~ 0.02; a_k ~ U(-2, 2), so
# a 2-sd covariate move can shift the odds by e^{+-4}; lambda_c ~ U(0, 20) as
# before. All four are bounded, hence logit-transformed by ParamTransform and
# free of the leakage that bounded priors cause in SNPE-C.

CONTAMX_FEATURES = ("max_mmi", "log_pop_total")
A0_MIN, A0_MAX = -6.0, -1.5
A_MIN, A_MAX = -2.0, 2.0


def contamination_features(events, subset="All", names=CONTAMX_FEATURES):
    """(P, K) standardised polygon covariates for the contamination model.

    Standardised with statistics over ALL non-empty polygons of ALL events, not
    per subset, so a coefficient means the same thing on the training bank and
    on the held-out events.

    Empty polygons (no cells) get z = 0, so their contamination probability is
    the intercept alone. That is deliberate: their raw features are structural
    zeros, which standardise to a large negative max_mmi and log_pop, and with
    a1 < 0 they would then attract almost all the contamination mass. The
    scientific question is whether the REAL low-intensity polygons carry it, so
    the empty ones must not be allowed to answer it. (No empty polygon carries a
    nonzero observation -- verified: 0 of 147 -- so nothing is lost.)
    """
    from ..core.summaries import POLY_FEATURE_NAMES, all_polygon_features
    F = all_polygon_features(events, "All")
    cols = [POLY_FEATURE_NAMES.index(n) for n in names]
    empty = F[:, POLY_FEATURE_NAMES.index("is_empty")] > 0.5
    sub = F[:, cols]
    mu = sub[~empty].mean(0)
    sd = sub[~empty].std(0).clamp_min(1e-6)
    Z = (sub - mu) / sd
    Z[empty] = 0.0
    if subset != "All":
        rows = torch.cat([torch.full((e.n_poly,), e.flag == subset,
                                     dtype=torch.bool) for e in events])
        Z = Z[rows]
    return Z


def contamx_bounds(n_features=len(CONTAMX_FEATURES)):
    """Uniform bounds dict for theta = [12 base, a0, a_1..a_K, lambda_c]."""
    from ..core.config import N_PARAMS, UNIFORM_BOUNDS
    b = dict(UNIFORM_BOUNDS)
    b[N_PARAMS] = (A0_MIN, A0_MAX)
    for k in range(n_features):
        b[N_PARAMS + 1 + k] = (A_MIN, A_MAX)
    b[N_PARAMS + 1 + n_features] = (0.0, LAMBDA_C_MAX)
    return b


def contamx_names(features=CONTAMX_FEATURES):
    from ..core.config import PARAM_NAMES
    return list(PARAM_NAMES) + ["a0"] + [f"a_{f}" for f in features] + ["lambda_c"]


class CovContamPrior(Prior):
    """12 base params + a0 + one coefficient per covariate + lambda_c."""

    def __init__(self, n_features=len(CONTAMX_FEATURES)):
        from ..core.config import N_PARAMS
        super().__init__(N_PARAMS + 2 + n_features, contamx_bounds(n_features))


def contamination_prob(theta, Z, n_base=12):
    """(B, P) per-polygon contamination probability from theta and covariates."""
    a0 = theta[:, n_base: n_base + 1]
    a = theta[:, n_base + 1: n_base + 1 + Z.shape[1]]
    return torch.sigmoid(a0 + a @ Z.T)


def contaminate_bank_cov(poly_log, total_log, poly_event_idx, Z, *,
                         theta_extra=None, seed=5, chunk=16384):
    """Covariate-dependent contamination applied POST HOC to bank simulations.

    Same trick as `phase2_contaminated.contaminate_bank` and the reason the
    channel is cheap: contamination acts on the *reported* counts, downstream of
    everything the simulator does, so (a0, a, lambda_c) can be drawn and applied
    to an existing bank with no re-simulation. Chunked over simulations because
    (N, P) intermediates at N = 245,760 would otherwise be ~0.5 GB apiece.

    Returns (theta_extra (N, 2+K), poly_log', total_log') on the log scale.
    """
    from ..core.config import LOG_OFFSET, N_PARAMS
    torch.manual_seed(seed)
    N, P = poly_log.shape
    K = Z.shape[1]
    if theta_extra is None:
        bounds = contamx_bounds(K)
        cols = [bounds[N_PARAMS + i] for i in range(2 + K)]
        theta_extra = torch.stack(
            [lo + torch.rand(N) * (hi - lo) for lo, hi in cols], dim=1)
    out_poly = torch.empty_like(poly_log)
    out_tot = torch.empty_like(total_log)
    for k0 in range(0, N, chunk):
        sl = slice(k0, min(k0 + chunk, N))
        te = theta_extra[sl]
        p = torch.sigmoid(te[:, :1] + te[:, 1:1 + K] @ Z.T)       # (n, P)
        lam = te[:, 1 + K: 2 + K].clamp_min(1e-6)
        counts = (torch.exp(poly_log[sl]) - LOG_OFFSET).clamp_min(0.0)
        flag = torch.rand_like(p) < p
        spurious = (1.0 + torch.poisson(lam.expand(-1, P))) * flag
        tot = (torch.exp(total_log[sl]) - LOG_OFFSET).clamp_min(0.0)
        add = torch.zeros_like(tot)
        add.index_add_(1, poly_event_idx, spurious)
        out_poly[sl] = torch.log(counts + spurious + LOG_OFFSET)
        out_tot[sl] = torch.log(tot + add + LOG_OFFSET)
    return theta_extra, out_poly, out_tot


class CovariateContaminatedSimulator:
    """`ContaminatedSimulator` with a per-polygon, covariate-driven rate.

    theta = [base params (n_base), a0, a_1..a_K, lambda_c]. Deliberately a new
    class rather than a generalisation: `npe_contam`'s published row depends on
    ContaminatedSimulator behaving exactly as it did.
    """

    def __init__(self, events, base=None, n_base=12,
                 features=CONTAMX_FEATURES, **kw):
        self.base = base if base is not None else MortalitySimulator(events, **kw)
        self.n_base = n_base
        self.events = events
        self.features = tuple(features)
        self.n_features = len(self.features)
        self._Z = {}

    @property
    def device(self):
        return self.base.device

    def covariates(self, subset):
        if subset not in self._Z:
            self._Z[subset] = contamination_features(self.events, subset,
                                                     self.features)
        return self._Z[subset]

    def simulate(self, theta, subset="Train", seed=None, log_scale=True):
        from ..core.config import LOG_OFFSET
        if theta.ndim == 1:
            theta = theta[None, :]
        theta = theta.cpu()
        out = self.base.simulate(theta[:, :self.n_base], subset=subset,
                                 seed=seed, log_scale=False)
        deaths_poly, deaths_tot = out["poly"], out["total"]
        Z = self.covariates(subset)
        p = contamination_prob(theta, Z, self.n_base)             # (B, P)
        lam = theta[:, self.n_base + 1 + self.n_features].clamp_min(1e-6)
        B, P = deaths_poly.shape
        flag = torch.rand(B, P) < p
        spurious = (1.0 + torch.poisson(lam[:, None].expand(B, P))) * flag
        deaths_poly = deaths_poly + spurious
        ev_idx = self.base.poly_event_index(subset)
        add_tot = torch.zeros_like(deaths_tot)
        add_tot.index_add_(1, ev_idx, spurious)
        deaths_tot = deaths_tot + add_tot
        if log_scale:
            deaths_poly = torch.log(deaths_poly + LOG_OFFSET)
            deaths_tot = torch.log(deaths_tot + LOG_OFFSET)
        return {"total": deaths_tot, "poly": deaths_poly,
                "event_index": out["event_index"]}

    def poly_empty_mask(self, subset="Train"):
        return self.base.poly_empty_mask(subset)

    def poly_event_index(self, subset="Train"):
        return self.base.poly_event_index(subset)


class StudentTSimulator(MortalitySimulator):
    """Heavy-tailed latent errors (the other half of model-level fix iii).

    theta has 13 columns: the 12 base parameters + nu (degrees of freedom).
      eps_event = sigma * t_nu                       (event-wide)
      xi        = tau * sigma * Z * sqrt(nu / W),  W ~ chi^2_nu per event
    i.e. the GRF is given a per-event scale mixture: spatial correlation is
    preserved but marginal amplitudes are Student-t with the same nu.
    nu ~ U(2, 30): nu -> 30 recovers ~Gaussian, so the data chooses the
    tail weight. sigma/tau remain scale (not sd) parameters.
    """

    def _draw_errors(self, i, theta, sigma, tau):
        B = theta.shape[0]
        nu = theta[:, 12].clamp(2.0, 200.0)
        t = torch.distributions.StudentT(df=nu).sample()[:, None]        # (B,1)
        eps_event = sigma[:, None] * t.to(self.dtype)
        Z = self._grf_for(i).draw(B)                                      # (B,J)
        w = torch.distributions.Chi2(df=nu).sample().clamp_min(1e-6)      # (B,)
        scale = torch.sqrt(nu / w).to(self.dtype)[:, None]
        xi = (tau * sigma)[:, None] * Z * scale
        return eps_event, xi


class SkewTSimulator(StudentTSimulator):
    """Fat RIGHT tail: two-piece Student-t event error.

    theta has 14 columns: 12 base + nu + skew s in [-1.1, 1.1]:
        t ~ t_nu;  eps_event = sigma * t * exp(s * sign(t))
    s > 0 stretches positive event errors by e^s (up to ~3x) and compresses
    negative ones -- an asymmetric error that can lift predictive MEDIANS for
    large events, which symmetric tails cannot. s = 0 recovers the Student-t
    model. The local field keeps the symmetric per-event chi^2_nu scale
    mixture (skewing it would fatten small-polygon right tails, which the
    many zero-count polygons disfavour).
    """

    def _draw_errors(self, i, theta, sigma, tau):
        B = theta.shape[0]
        nu = theta[:, 12].clamp(2.0, 200.0)
        s = theta[:, 13].clamp(-2.0, 2.0)
        t = torch.distributions.StudentT(df=nu).sample()                 # (B,)
        t = t * torch.exp(s * torch.sign(t))
        eps_event = sigma[:, None] * t[:, None].to(self.dtype)
        Z = self._grf_for(i).draw(B)                                      # (B,J)
        w = torch.distributions.Chi2(df=nu).sample().clamp_min(1e-6)      # (B,)
        scale = torch.sqrt(nu / w).to(self.dtype)[:, None]
        xi = (tau * sigma)[:, None] * Z * scale
        return eps_event, xi


NU_MIN, NU_MAX = 2.0, 30.0
SKEW_MIN, SKEW_MAX = -1.1, 1.1


class StudentTPrior:
    """12 base params + nu ~ U(2, 30)."""

    def __init__(self):
        self.base = Prior()

    def sample(self, n):
        nu = NU_MIN + torch.rand(n, 1) * (NU_MAX - NU_MIN)
        return torch.cat([self.base.sample(n), nu], dim=1)

    def log_prob(self, theta):
        import math
        lp = self.base.log_prob(theta[:, :12])
        ok = (theta[:, 12] >= NU_MIN) & (theta[:, 12] <= NU_MAX)
        return lp + torch.where(
            ok, torch.tensor(-math.log(NU_MAX - NU_MIN)),
            torch.tensor(-torch.inf))


M_R_MIN, M_R_MAX = -0.5, 0.5
S_R_MIN, S_R_MAX = 0.0, 1.0

# thesis standardisation for magnitude (ODDRIN IIDIPUS_Input/centerings)
MAG_MEAN, MAG_SD = 6.187425, 0.7543592


def load_magnitudes(events):
    """Per-hazard moment magnitudes extracted from the ODD objects
    (cache/magnitudes.csv, written by an R one-off) -> list of (H,) tensors
    standardised with the thesis centering, aligned with events order."""
    import csv

    from ..core.config import CACHE_DIR
    by_name = {}
    with open(CACHE_DIR / "magnitudes.csv") as f:
        for row in csv.DictReader(f):
            by_name.setdefault(row["name"], []).append(
                (int(row["haz"]), float(row["mag"])))
    out = []
    for e in events:
        rows = sorted(by_name[e.name])
        m = [v for _, v in rows]
        if len(m) != e.n_haz:
            # EventObjects RDS can be a slightly older version than the
            # feather export (verified: EQ20130409IRN_6 has 1 vs 2 hazards);
            # pad with the event's last known magnitude / truncate.
            print(f"warning: {e.name} has {len(m)} magnitudes for "
                  f"{e.n_haz} hazards; padding/truncating")
            m = (m + [m[-1]] * e.n_haz)[: e.n_haz]
        m = torch.tensor(m, dtype=torch.float32)
        out.append((m - MAG_MEAN) / MAG_SD)
    return out


class MagStudentTSimulator(StudentTSimulator):
    """Student-t latent errors + hazard-level magnitude covariate.

    theta has 14 columns: 12 base + nu + b_Mag. The vulnerability of hazard h
    gains b_Mag * standardised(Mw_h) -- the mean-function term the thesis
    commented out of GetLP, reinstated. Motivation (see PHASE_LOG): MMI
    saturation, shaking duration and systemic overwhelm make magnitude
    informative for the death rate even conditional on local intensity.
    """

    def __init__(self, events, **kw):
        super().__init__(events, **kw)
        # list of (H,) standardised, resident on the simulator's device
        self.mags = [m.to(self.device) for m in load_magnitudes(events)]

    def _extra_vuln_haz(self, i, theta):
        b_mag = theta[:, 13]
        return b_mag[:, None] * self.mags[i][None, :]      # (B, H)


class MagXSimulator(MagStudentTSimulator):
    """Magnitude x intensity interaction (structural fix 1).

    theta: 12 base + nu + b_MagX. Latent damage gains
        b_MagX * std(Mw_h) * max(I_ij - 7, 0)
    -- zero below MMI 7, so unlike the uniform Mag term (posterior negative,
    see PHASE_LOG) it can lift the high-intensity cores of large events
    without inflating their moderate far-field footprints.
    """

    def _extra_vuln_haz(self, i, theta):
        return 0.0                       # no uniform Mag main effect

    def _extra_vuln_cell(self, i, theta, h, mmi_f):
        b = theta[:, 13]
        core = (mmi_f - 7.0).clamp_min(0.0)              # (J,)
        return b[:, None] * (self.mags[i][h] * core)[None, :]


class RobitSimulator(StudentTSimulator):
    """Heavier-tailed fragility link (structural fix 2).

    theta: 12 base + nu + nu_link. The tolerance distribution becomes
    Student-t with df nu_link ~ U(2, 30): p = T_{nu_link}((D - mu)/kappa).
    nu_link -> 30 recovers ~probit. Evaluated with scipy (no autograd needed
    inside the simulator).
    """

    def _link_cdf(self, z, theta):
        # NOTE: the scipy round-trip forces a device sync per hazard, so this
        # variant gets little benefit from --device cuda.
        from scipy.stats import t as t_dist
        df = theta[:, 13].clamp(2.0, 200.0).cpu().numpy()
        p = t_dist.cdf(z.cpu().numpy(), df[:, None])
        return torch.from_numpy(p).to(device=z.device, dtype=z.dtype)


class PooledScaleSimulator(MagStudentTSimulator):
    """Magnitude-indexed event-effect scale (structural fix 3; the practical
    form of event-level partial pooling in SBI -- the realised effects are
    already marginalised by simulation, so what remains is to let their
    SCALE depend on event covariates).

    theta: 12 base + nu + gamma_mag:
        eps_event = sigma * exp(gamma_mag * std(max Mw_e)) * t_nu
    Counts are convex in eps, so widening big events' error raises their
    predictive distribution without touching small events.
    """

    def __init__(self, events, **kw):
        super().__init__(events, **kw)
        self.mag_ev = torch.tensor([m.max().item() for m in self.mags],
                                   device=self.device)

    def _extra_vuln_haz(self, i, theta):
        return 0.0                       # no Mag main effect

    def _draw_errors(self, i, theta, sigma, tau):
        B = theta.shape[0]
        nu = theta[:, 12].clamp(2.0, 200.0)
        gam = theta[:, 13]
        scale_e = torch.exp(gam * self.mag_ev[i])                         # (B,)
        t = torch.distributions.StudentT(df=nu).sample()
        eps_event = (sigma * scale_e)[:, None] * t[:, None].to(self.dtype)
        Z = self._grf_for(i).draw(B)
        w = torch.distributions.Chi2(df=nu).sample().clamp_min(1e-6)
        xi = (tau * sigma)[:, None] * Z * torch.sqrt(nu / w).to(self.dtype)[:, None]
        return eps_event, xi


class ExtraParamPrior:
    """StudentT base (13 params) + one extra parameter, either
    Laplace(0, scale) or U(lo, hi)."""

    def __init__(self, kind="laplace", a=0.0, b=0.2):
        self.base = Prior()
        self.kind = kind
        self.a, self.b = a, b

    def sample(self, n):
        nu = NU_MIN + torch.rand(n, 1) * (NU_MAX - NU_MIN)
        if self.kind == "laplace":
            x = torch.distributions.Laplace(self.a, self.b).sample((n, 1))
        else:
            x = self.a + torch.rand(n, 1) * (self.b - self.a)
        return torch.cat([self.base.sample(n), nu, x], dim=1)

    def log_prob(self, theta):
        import math
        lp = self.base.log_prob(theta[:, :12])
        ok = (theta[:, 12] >= NU_MIN) & (theta[:, 12] <= NU_MAX)
        lp = lp + torch.where(ok, torch.tensor(-math.log(NU_MAX - NU_MIN)),
                              torch.tensor(-torch.inf))
        if self.kind == "laplace":
            return lp + torch.distributions.Laplace(self.a, self.b).log_prob(
                theta[:, 13])
        ok2 = (theta[:, 13] >= self.a) & (theta[:, 13] <= self.b)
        return lp + torch.where(ok2, torch.tensor(-math.log(self.b - self.a)),
                                torch.tensor(-torch.inf))


class MagStudentTPrior:
    """12 base params + nu ~ U(2,30) + b_Mag ~ Laplace(0, 0.2)."""

    def __init__(self):
        self.base = Prior()
        self.laplace = torch.distributions.Laplace(0.0, 0.2)

    def sample(self, n):
        nu = NU_MIN + torch.rand(n, 1) * (NU_MAX - NU_MIN)
        bm = self.laplace.sample((n, 1))
        return torch.cat([self.base.sample(n), nu, bm], dim=1)

    def log_prob(self, theta):
        import math
        lp = self.base.log_prob(theta[:, :12])
        ok = (theta[:, 12] >= NU_MIN) & (theta[:, 12] <= NU_MAX)
        lp = lp + torch.where(ok, torch.tensor(-math.log(NU_MAX - NU_MIN)),
                              torch.tensor(-torch.inf))
        return lp + self.laplace.log_prob(theta[:, 13])


class ReportingErrorSimulator:
    """Multiplicative (lognormal) reporting error on counts, per EVENT.

    theta = [base params (n_base), m_r, s_r]:
        eta_e ~ N(m_r, s_r^2)  (one per event: 'the official toll scaling')
        reported = round(true * exp(eta_e))   for every polygon and the total
    Zeros are structurally unaffected (0 * anything = 0), so unlike a latent
    right-skew this channel acts only on nonzero -- effectively large --
    counts and evades the small-event veto. m_r > 0 means reports inflate.
    """

    def __init__(self, events, base=None, n_base=13, **kw):
        self.base = base if base is not None else StudentTSimulator(events, **kw)
        self.n_base = n_base
        self.events = events

    @property
    def device(self):
        """Device of the wrapped base simulator; the reporting channel is CPU
        (see ContaminatedSimulator.device)."""
        return self.base.device

    def simulate(self, theta, subset="Train", seed=None, log_scale=True):
        if theta.ndim == 1:
            theta = theta[None, :]
        theta = theta.cpu()
        out = self.base.simulate(theta[:, :self.n_base], subset=subset,
                                 seed=seed, log_scale=False)
        poly, tot = out["poly"], out["total"]            # counts
        m_r = theta[:, self.n_base]
        s_r = theta[:, self.n_base + 1].clamp_min(0.0)
        B, E = tot.shape
        eta = m_r[:, None] + s_r[:, None] * torch.randn(B, E)
        fac = torch.exp(eta)
        ev_idx = self.base.poly_event_index(subset)
        poly = torch.round(poly * fac[:, ev_idx])
        tot = torch.round(tot * fac)
        if log_scale:
            poly = torch.log(poly + LOG_OFFSET)
            tot = torch.log(tot + LOG_OFFSET)
        return {"total": tot, "poly": poly, "event_index": out["event_index"]}

    def poly_empty_mask(self, subset="Train"):
        return self.base.poly_empty_mask(subset)

    def poly_event_index(self, subset="Train"):
        return self.base.poly_event_index(subset)


def apply_reporting_error(poly_log, total_log, poly_event_idx, seed=6):
    """Post-hoc reporting corruption of bank sims (log scale in/out).
    Returns (theta_extra (N,2) = [m_r, s_r], poly_log', total_log')."""
    torch.manual_seed(seed)
    N, E = total_log.shape
    m_r = M_R_MIN + torch.rand(N, 1) * (M_R_MAX - M_R_MIN)
    s_r = S_R_MIN + torch.rand(N, 1) * (S_R_MAX - S_R_MIN)
    eta = m_r + s_r * torch.randn(N, E)
    fac = torch.exp(eta)
    poly = torch.round((torch.exp(poly_log) - LOG_OFFSET).clamp_min(0.0)
                       * fac[:, poly_event_idx])
    tot = torch.round((torch.exp(total_log) - LOG_OFFSET).clamp_min(0.0) * fac)
    return (torch.cat([m_r, s_r], dim=1),
            torch.log(poly + LOG_OFFSET),
            torch.log(tot + LOG_OFFSET))


class SkewTPrior:
    """12 base params + nu ~ U(2, 30) + skew ~ U(-1.1, 1.1)."""

    def __init__(self):
        self.base = Prior()

    def sample(self, n):
        nu = NU_MIN + torch.rand(n, 1) * (NU_MAX - NU_MIN)
        s = SKEW_MIN + torch.rand(n, 1) * (SKEW_MAX - SKEW_MIN)
        return torch.cat([self.base.sample(n), nu, s], dim=1)

    def log_prob(self, theta):
        import math
        lp = self.base.log_prob(theta[:, :12])
        ok = ((theta[:, 12] >= NU_MIN) & (theta[:, 12] <= NU_MAX)
              & (theta[:, 13] >= SKEW_MIN) & (theta[:, 13] <= SKEW_MAX))
        norm = math.log((NU_MAX - NU_MIN) * (SKEW_MAX - SKEW_MIN))
        return lp + torch.where(ok, torch.tensor(-norm), torch.tensor(-torch.inf))


class AugmentedPrior:
    """12 base params + pi_c ~ U(0, .15), lambda_c ~ U(0, 20)."""

    def __init__(self):
        self.base = Prior()

    def sample(self, n):
        extra = torch.rand(n, 2) * torch.tensor([PI_C_MAX, LAMBDA_C_MAX])
        return torch.cat([self.base.sample(n), extra], dim=1)

    def log_prob(self, theta):
        lp = self.base.log_prob(theta[:, :12])
        ok = ((theta[:, 12] >= 0) & (theta[:, 12] <= PI_C_MAX)
              & (theta[:, 13] >= 0) & (theta[:, 13] <= LAMBDA_C_MAX))
        import math
        return lp + torch.where(
            ok, torch.tensor(-math.log(PI_C_MAX * LAMBDA_C_MAX)),
            torch.tensor(-torch.inf))
