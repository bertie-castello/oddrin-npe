"""Phase 9 -- per-POLYGON multiplicative reporting error.

## What gap this fills

Phase 8 established that tau is a sponge: freeing its prior to U(0, 4) sent the
posterior to mode 4.0 (mean 3.148, P(tau > 1.8) = 0.95, contraction 0.41, so
the flow genuinely learned it), pulled mu into ITS bound as well
(P(mu > 13.3): 0.043 -> 0.224), and bought nothing predictively (poly CRPS
0.0594 -> 0.0588, poly resid_big +1.62 -> +1.93). Extra local-field amplitude is
absorbing misspecification, not describing the data.

tau's job is *within-event, between-polygon* heterogeneity. Look at what the two
existing count-level channels can actually do:

- `npe_mrep` (`robust_sim.ReportingErrorSimulator`) draws `randn(B, E)` -- ONE
  lognormal factor per EVENT, applied identically to every polygon in it. It
  cannot produce between-polygon heterogeneity at all, so it was never a
  competitor for tau. Its tau stayed at 1.660.
- `npe_contam` (`robust_sim.ContaminatedSimulator`) is per-polygon but ADDITIVE
  and one-sided: a Poisson(lambda)+1 spike with probability pi_c. It can only
  add deaths. It is the only genuine per-polygon competitor tried, and it moved
  tau furthest of the count-level models: 1.758 -> 1.508.

Missing, and what this module adds: a per-polygon, TWO-SIDED, MULTIPLICATIVE
term. It is the non-spatial overdispersion competitor for exactly the variance
tau is soaking up, identified by between-polygon contrasts rather than by field
geometry, and nested (s_p -> 0 recovers `npe_subnat` exactly).

## The limitation, stated up front

Multiplicative means `0 * anything = 0`: this channel rescales polygons that
already have deaths and can NEVER create deaths where the simulator produced
none. Phase 1 found the incompatible observations are concentrated exactly
there -- 66.7% of nonzero-mortality polygons with max MMI < 5 sit above the
conditional predictive, against 0% above MMI 7 -- and only 172 of 1078 usable
polygons are nonzero in the data.

So tau is doing two jobs and this tests one of them:
  (a) creating counts where the mean model gives ~0  -- NOT reachable here
      (that is `npe_contam`'s additive channel, and the latent-scale variant
      below);
  (b) scaling counts up/down where deaths already occur -- reachable here.

A null result is therefore still informative: if s_p is large but tau does not
fall, the excess is not multiplicative rescaling of existing counts, which
combined with npe_contam's partial success points at the latent scale. The
follow-up that does BOTH jobs is a polygon random effect on the LATENT damage
D (before the probit link), which raises p from ~0 and rescales existing
counts. That one cannot be applied post hoc and needs its own bank.

## Cost: none

The channel acts on reported counts downstream of everything the simulator
does, so the augmented bank is produced post hoc from the existing 61,440-sim
base bank -- same trick, and same reason, as `npe_contam` and `npe_contamx`.
Training only.

## Parameterisation

    eta_pj ~ N(-s_p^2/2, s_p^2)   independently per (simulation, polygon)
    reported_j = round(true_j * exp(eta_pj))

s_p ~ U(0, 1.5). The -s_p^2/2 offset makes E[exp(eta)] = 1, so s_p is a pure
DISPERSION parameter that does not shift the level. That matters here: mu is
already railing against its own bound in Phase 8, and a channel with
E[factor] = exp(s^2/2) > 1 would be partly confounded with it.

The event TOTAL is left uncorrupted by default (`corrupt_total=False`): the
hypothesis under test is specifically between-polygon dispersion, and leaving
the total clean isolates it from a global dispersion effect. Passing
corrupt_total=True gives the total its own independent draw from the same law
-- appropriate if you read the national toll as a separate reporting chain. It
cannot be derived by aggregation, because polygons do not tile an event.
"""
import torch

from .config import LOG_OFFSET, N_PARAMS, PARAM_NAMES, UNIFORM_BOUNDS

S_P_MAX = 1.5          # prior U(0, S_P_MAX) on the log-scale dispersion
BANK_SEED = 9100       # for the post-hoc augmentation draws


def polyerr_bounds(n_base: int = N_PARAMS, base_bounds: dict | None = None):
    b = dict(base_bounds if base_bounds is not None else UNIFORM_BOUNDS)
    b[n_base] = (0.0, S_P_MAX)
    return b


def polyerr_names(base_names=None):
    return list(base_names if base_names is not None else PARAM_NAMES) + ["s_p"]


def PolyErrPrior():
    from .priors import Prior
    return Prior(n_params=N_PARAMS + 1, bounds=polyerr_bounds())


def _factors(s_p, shape, generator=None):
    """Mean-one lognormal factors: exp(N(-s^2/2, s^2)). `s_p` is (n, 1)."""
    z = torch.randn(shape, generator=generator)
    return torch.exp(-0.5 * s_p ** 2 + s_p * z)


def polyerr_bank(poly_log, total_log, *, theta_extra=None, seed=BANK_SEED,
                 chunk=16384, corrupt_total=False):
    """Apply the channel POST HOC to bank simulations on the log(y+10) scale.

    Returns (theta_extra (N, 1), poly_log', total_log'). Chunked over
    simulations because an (N, P) intermediate at N = 61,440 is otherwise large
    enough to matter on a laptop.
    """
    g = torch.Generator().manual_seed(seed)
    N, P = poly_log.shape
    if theta_extra is None:
        theta_extra = torch.rand(N, 1, generator=g) * S_P_MAX
    out_poly = torch.empty_like(poly_log)
    out_tot = total_log.clone()
    for k0 in range(0, N, chunk):
        sl = slice(k0, min(k0 + chunk, N))
        s_p = theta_extra[sl]                                  # (n, 1)
        counts = (torch.exp(poly_log[sl]) - LOG_OFFSET).clamp_min(0.0)
        rep = torch.round(counts * _factors(s_p, (s_p.shape[0], P), g))
        out_poly[sl] = torch.log(rep + LOG_OFFSET)
        if corrupt_total:
            tot = (torch.exp(total_log[sl]) - LOG_OFFSET).clamp_min(0.0)
            E = total_log.shape[1]
            rep_t = torch.round(tot * _factors(s_p, (s_p.shape[0], E), g))
            out_tot[sl] = torch.log(rep_t + LOG_OFFSET)
    return theta_extra, out_poly, out_tot


class PolygonReportingErrorSimulator:
    """Per-polygon mean-one lognormal reporting error on any base simulator.

    theta = [base params (n_base), s_p]. Deliberately a separate class rather
    than a generalisation of ReportingErrorSimulator: that one's published
    `npe_mrep` row depends on it drawing per EVENT, which is precisely the
    behaviour this does not want.
    """

    def __init__(self, events, base=None, n_base: int = N_PARAMS,
                 corrupt_total: bool = False, **kw):
        from .simulator import MortalitySimulator
        self.base = base if base is not None else MortalitySimulator(events, **kw)
        self.n_base = n_base
        self.events = events
        self.corrupt_total = corrupt_total

    @property
    def device(self):
        """Device of the wrapped base simulator; the reporting channel is CPU
        (a (B, P) randn is negligible next to the base simulation)."""
        return self.base.device

    def poly_event_index(self, subset="Train"):
        return self.base.poly_event_index(subset)

    def reset_rng_buffers(self):
        self.base.reset_rng_buffers()

    def simulate(self, theta, subset="Train", seed=None, log_scale=True):
        if theta.ndim == 1:
            theta = theta[None, :]
        theta = theta.cpu()
        out = self.base.simulate(theta[:, :self.n_base], subset=subset,
                                 seed=seed, log_scale=False)
        poly, tot = out["poly"], out["total"]                  # counts
        s_p = theta[:, self.n_base: self.n_base + 1].clamp_min(0.0)
        poly = torch.round(poly * _factors(s_p, poly.shape))
        if self.corrupt_total:
            tot = torch.round(tot * _factors(s_p, tot.shape))
        if log_scale:
            poly = torch.log(poly + LOG_OFFSET)
            tot = torch.log(tot + LOG_OFFSET)
        return {"total": tot, "poly": poly, "event_index": out["event_index"]}
