"""Phase 10 -- additive polygon random effect on the LATENT damage.

    D_ehj = D^base_ehj + u_ep(j),      u_ep ~ N(0, s_p^2)  or  s_p * t_nu

where p(j) is the observation polygon containing cell j. One draw per
(simulation, event, polygon), shared across hazards and across the cells of a
polygon, entering *before* the fragility link.

## Why this and not another count-level channel

This is the follow-up `polyerr.py` names in its own docstring, promoted to a
model after Phase 8. The state of the argument:

- **Phase 8** freed tau to U(0, 4). The posterior went to mode 4.000
  (mean 3.148, P(tau > 1.8) = 0.954), pushed the local variance share to 0.892,
  inflated sd_total off its conserved ~1.0 to 1.163, and made prediction
  *worse* (poly resid_big 1.616 -> 1.930). tau is a sponge: it absorbs
  misspecification rather than describing the field.
- Every competitor offered so far acts on **reported counts**, downstream of
  the link, and each is structurally incapable of the one thing the data asks
  for. `npe_mrep` draws one factor per EVENT (no between-polygon contrast at
  all). `npe_polyerr` is per-polygon but MULTIPLICATIVE, so `0 * anything = 0`
  -- it can rescale polygons that already have deaths and can never create
  them. `npe_contam` is per-polygon and additive but ONE-SIDED (a Poisson spike
  that only adds), and it is the only one that moved tau at all (1.758 ->
  1.508), which is the hint this module follows.
- Phase 1 located the incompatibility precisely: **66.7% of nonzero-mortality
  polygons with max MMI < 5 sit above the conditional predictive, against 0%
  above MMI 7**. The model gives p ~ 0 there, so the deaths have to be *created*.

Acting on the latent scale does both of tau's jobs at once. u > 0 lifts D
bodily through the probit, raising p from ~0 (creating deaths where the mean
model gives none) *and* rescaling polygons that already have some. At s_p = 0
the effect is identically zero, so the model reduces to `npe_subnat` (Gaussian)
/ `npe_student` (Student-t) -- an exactly nested null, and the reference the
posterior is read against.

Nesting is in DISTRIBUTION, not bit-for-bit: the polygon draw consumes from the
torch RNG stream even when it is multiplied by zero, so a seeded s_p = 0 run
does not reproduce a seeded `npe_subnat` run realisation-by-realisation. That is
irrelevant to any comparison made here (the banks carry different seeds anyway)
but it is what `scripts/phase10_check.py` tests -- a two-sample KS, not an
equality.

## Two facts about the polygon data that constrain the design

**1. 103 of 170 events have exactly one polygon** (Train: 68 of 113). For those
u is a uniform shift of the whole event, i.e. *perfectly confounded with the
event error* eps ~ N(0, sigma^2): only sigma^2 + s_p^2 is identified there.
s_p is therefore identified from the **45 multi-polygon training events**
(508 of 576 training polygons; 117 of the 172 nonzero-mortality polygons are in
multi-polygon events). That is the same thin slice tau's between-polygon signal
comes from, which is what makes this a genuine head-to-head competitor -- and
also why `scripts/phase10_latentpoly.py` runs a recovery check and a negative
control *before* the real observation. Expect sigma to fall as s_p rises; read
`sd_event_eff = sqrt(sigma^2 + s_p^2)` (see `latent_shares`), not sigma alone.

**2. Polygons do not partition an event.** Measured over all 170 events:
99.3% of cells lie in at least one polygon, but 3.4% lie in *two or more*
(nested admin levels; 19 events affected), and one event (EQ20110222NZL_2) has
only 19% of its cells covered. A cell cannot hold two different u's, so an
assignment rule is needed:

- **overlaps**: the cell takes the effect of the SMALLEST polygon containing it
  (`rule="finest"`, the default) -- the finest admin unit is the most local, and
  it is the unit whose observation the cell's deaths are actually compared
  against. `rule="first"` keeps the JSON order instead.
- **uncovered cells**: u = 0 by default. They enter the event TOTAL but no
  polygon, so giving them an effect would move the total channel without any
  polygon-level counterpart. `rest_effect=True` instead gives all of an event's
  uncovered cells one shared draw from the same law -- the right choice if u is
  read as real unmodelled vulnerability at admin-unit scale rather than as a
  property of the observation unit. It costs one extra per-event term that is
  again confounded with sigma, so it is off by default.

## Parameter layouts

    LatentPolySimulator          13 cols: 12 base + s_p          (s_p index 12)
    LatentPolyStudentTSimulator  14 cols: 12 base + nu + s_p     (nu 12, s_p 13)

The Student-t variant reuses the event error's nu for the polygon effect rather
than adding nu_p. That keeps it a one-parameter extension of the champion
(npe_student) and keeps the tail-weight question single-headed; a separate nu_p
is the refinement to make only if the shared-nu model shows s_p > 0 with a nu
that the two channels visibly disagree about.

The polygon effects are drawn INDEPENDENTLY per polygon -- unlike the local
field, whose Student-t version shares one chi^2 per event. Independence is the
point: the mechanism under test is one polygon taking a large shift while its
neighbours do not, which a per-event scale mixture cannot produce.

## Cost

Unlike `polyerr` this cannot be applied post hoc -- it changes the latent damage
before the link, so it needs its own bank. On a 4090 that is ~25-40 s per
61,440-sim bank (REMOTE_GPU.md), i.e. the cost is a training run, not a study.
"""
import math

import torch

from .config import N_PARAMS, PARAM_NAMES, UNIFORM_BOUNDS
from .priors import Prior
from .robust_sim import NU_MAX, NU_MIN, ExtraParamPrior, StudentTSimulator
from .simulator import MortalitySimulator

# Prior upper bound on s_p. The effect is on the latent damage scale, the same
# units as MMI and mu: sd_total = sigma*sqrt(1+tau^2) is conserved at ~1.0
# across every model in the study, and kappa (the fragility scale) is ~1.4. So
# s_p = 2 is already a very large per-polygon shift -- two fragility scales,
# enough to take a polygon from p ~ 0 to p ~ 0.5 -- and U(0, 2) covers the
# hypothesis with room to spare while matching sigma's own U(0.2, 1.5) span.
S_P_MAX = 2.0

LATENTPOLY_PARAM_NAMES = PARAM_NAMES + ["s_p"]
LATENTPOLY_T_PARAM_NAMES = PARAM_NAMES + ["nu", "s_p"]

LATENTPOLY_BOUNDS = {**UNIFORM_BOUNDS, N_PARAMS: (0.0, S_P_MAX)}
LATENTPOLY_T_BOUNDS = {**UNIFORM_BOUNDS, N_PARAMS: (NU_MIN, NU_MAX),
                       N_PARAMS + 1: (0.0, S_P_MAX)}


# --- cell -> polygon assignment ----------------------------------------------

def cell_polygon_index(event, rule: str = "finest") -> torch.Tensor:
    """(J,) long tensor: the polygon each cell takes its effect from.

    Cells in no polygon get `event.n_poly` (a sentinel "rest of event" slot, so
    the result is always a valid index into an effect array of width n_poly+1).

    `rule`:
      "finest" -- smallest containing polygon wins (assign largest first, let
                  smaller ones overwrite). 3.4% of cells are multiply covered.
      "first"  -- first containing polygon in subnatImpacts.json order.
    """
    idx = torch.full((event.n_cells,), event.n_poly, dtype=torch.long)
    order = range(event.n_poly)
    if rule == "finest":
        # descending size, so the smallest polygon writes last and wins
        order = sorted(order, key=lambda p: -len(event.poly_cell_idx[p]))
    elif rule != "first":
        raise ValueError(f"unknown assignment rule {rule!r}")
    for p in order:
        cells = event.poly_cell_idx[p]
        if len(cells):
            idx[torch.as_tensor(cells, dtype=torch.long)] = p
    return idx


def assignment_summary(events, rule: str = "finest") -> dict:
    """How much of the grid the polygon effect actually reaches, and how much
    of the design rests on multi-polygon events. Reported by the phase script
    so a run records the structure it was identified from."""
    n_cells = n_cov = n_multi = 0
    n_single = n_multi_ev = 0
    for e in events:
        cover = torch.zeros(e.n_cells)
        for cells in e.poly_cell_idx:
            if len(cells):
                cover[torch.as_tensor(cells, dtype=torch.long)] += 1
        n_cells += e.n_cells
        n_cov += int((cover > 0).sum())
        n_multi += int((cover > 1).sum())
        n_single += e.n_poly <= 1
        n_multi_ev += e.n_poly > 1
    return {"rule": rule, "n_cells": n_cells,
            "frac_covered": n_cov / max(n_cells, 1),
            "frac_multi_covered": n_multi / max(n_cells, 1),
            "n_events_single_polygon": n_single,
            "n_events_multi_polygon": n_multi_ev}


# --- simulators ---------------------------------------------------------------

class LatentPolySimulator(MortalitySimulator):
    """Gaussian polygon random effect on latent damage. theta: 12 base + s_p.

    Nested in MortalitySimulator at s_p = 0, so npe_subnat is the exact null
    model for the posterior this produces.
    """

    S_P_INDEX = N_PARAMS            # 12

    def __init__(self, events, rule: str = "finest",
                 rest_effect: bool = False, **kw):
        super().__init__(events, **kw)
        self.rule = rule
        self.rest_effect = rest_effect
        # one (J,) index per event, built once; values in [0, n_poly] with
        # n_poly meaning "in no polygon"
        for prep, e in zip(self._prep, events):
            prep["cell_poly"] = cell_polygon_index(e, rule).to(self.device)

    def _poly_noise(self, i: int, theta: torch.Tensor,
                    shape: tuple) -> torch.Tensor:
        """(B, P+1) standardised polygon effects, before scaling by s_p."""
        return torch.randn(shape, dtype=self.dtype, device=self.device)

    def _poly_effect(self, i: int, theta: torch.Tensor) -> torch.Tensor:
        """(B, J) additive latent-damage effect, constant within each polygon."""
        e = self.events[i]
        B = theta.shape[0]
        s_p = theta[:, self.S_P_INDEX].clamp_min(0.0)
        u = s_p[:, None] * self._poly_noise(i, theta, (B, e.n_poly + 1))
        if not self.rest_effect:
            u[:, e.n_poly] = 0.0        # cells in no polygon get no effect
        return u[:, self._prep[i]["cell_poly"]]        # (B, J) gather

    def _draw_errors(self, i, theta, sigma, tau):
        eps_event, xi = super()._draw_errors(i, theta, sigma, tau)
        return eps_event, xi + self._poly_effect(i, theta)


class LatentPolyStudentTSimulator(LatentPolySimulator, StudentTSimulator):
    """Student-t event/local errors AND a Student-t polygon effect.

    theta: 12 base + nu (12) + s_p (13). The controlled comparison for
    npe_student (the project champion), which is this model at s_p = 0.

    MRO puts `_draw_errors` on LatentPolySimulator, whose `super()` call lands
    on StudentTSimulator -- so the event error and local field are drawn by
    exactly npe_student's code and the polygon effect is the ONLY difference.
    Same composition trick as TwoScaleStudentTSimulator.

    The polygon effects are independent draws from t_nu (NOT a shared per-event
    scale mixture like the field): the mechanism under test is one polygon
    taking a large shift while its neighbours do not.
    """

    S_P_INDEX = N_PARAMS + 1        # 13; nu stays at 12

    def _poly_noise(self, i, theta, shape):
        nu = theta[:, N_PARAMS].clamp(2.0, 200.0)
        df = nu[:, None].expand(shape)
        return torch.distributions.StudentT(df=df).sample().to(self.dtype)


# --- priors -------------------------------------------------------------------

class LatentPolyPrior:
    """12 base params + s_p ~ U(0, S_P_MAX)."""

    def __init__(self):
        self.base = Prior()

    def sample(self, n):
        s_p = torch.rand(n, 1) * S_P_MAX
        return torch.cat([self.base.sample(n), s_p], dim=1)

    def log_prob(self, theta):
        lp = self.base.log_prob(theta[:, :N_PARAMS])
        ok = (theta[:, N_PARAMS] >= 0.0) & (theta[:, N_PARAMS] <= S_P_MAX)
        return lp + torch.where(ok, torch.tensor(-math.log(S_P_MAX)),
                                torch.tensor(-torch.inf))


def LatentPolyTPrior():
    """12 base + nu ~ U(2, 30) + s_p ~ U(0, S_P_MAX) -- ExtraParamPrior already."""
    return ExtraParamPrior("uniform", 0.0, S_P_MAX)


# --- diagnostics ---------------------------------------------------------------

def latent_shares(theta: torch.Tensor, s_p_index: int) -> dict:
    """Variance decomposition of the latent damage, as sampled columns.

    The three-way split this model creates, and the numbers the tau question is
    actually about:

      sd_event     = sigma                    between events
      sd_poly      = s_p                      between polygons WITHIN an event
      sd_local     = sigma*tau                between cells within a polygon
      sd_total     = sqrt(sigma^2(1+tau^2) + s_p^2)

    `sd_event_eff = sqrt(sigma^2 + s_p^2)` is what a single-polygon event sees:
    103 of 170 events have one polygon, where sigma and s_p are perfectly
    confounded, so sigma alone is NOT comparable across models here -- compare
    sd_event_eff against other models' sigma.

    Reference points (PHASE_LOG): ABC-SMC local_share 0.43, npe_subnat 0.75,
    npe_student 0.73, npe_tauhi40 0.89. The result this model is looking for is
    poly_share clearly > 0 with local_share falling toward ABC-SMC's 0.43.
    """
    sigma, tau = theta[:, 0], theta[:, 1]
    s_p = (theta[:, s_p_index].clamp_min(0.0) if theta.shape[1] > s_p_index
           else torch.zeros_like(sigma))
    v_event, v_local, v_poly = sigma ** 2, (sigma * tau) ** 2, s_p ** 2
    v_tot = v_event + v_local + v_poly
    return {"sigma": sigma, "tau": tau, "s_p": s_p,
            "sd_event": sigma, "sd_local": sigma * tau, "sd_poly": s_p,
            "sd_event_eff": torch.sqrt(v_event + v_poly),
            "sd_total": torch.sqrt(v_tot),
            "sd_total_nopoly": sigma * torch.sqrt(1 + tau ** 2),
            "event_share": v_event / v_tot,
            "local_share": v_local / v_tot,
            "poly_share": v_poly / v_tot}
