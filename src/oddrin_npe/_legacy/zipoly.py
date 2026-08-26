"""Zero-inflated polygon reporting: a MODEL-level fix for too few zeros.

## !! INVALID AS WRITTEN -- DO NOT CITE ITS SCORES !!

`propagate_total=True` (the default below) is WRONG and every event-level
number produced with it is void, including the `npe_zipoly_lam642` event CRPS
of 0.2983 that was briefly reported as the best in the study. Those rows have
been removed from outputs/phase5_comparison.csv.

The error: this module subtracts each dropped polygon's count from its event
total via `index_add_`. That is only valid if the total equals the sum over
polygons and the polygons partition the event. Neither holds.

  * Polygons OVERLAP: 2,124 overlapping pairs across the 170 events, 65 of
    them fully nested, with the polygon union covering ~99% of exposed cells.
    Deaths in a cell shared by two dropped polygons are therefore subtracted
    TWICE.
  * The simulator's `total` is the sum over all exposed CELLS, not over
    polygons. Even the base simulator has total != sum(polygons) in ~7.4% of
    rows (gaps to +-4.5e6 deaths). The justification originally written here --
    "ODDRIN defines the total as the polygon sum" -- is true of the OBSERVED
    vectors and false of the simulator.
  * `clamp_min(0.0)` then hides the resulting negative totals.

Because the bug reduces simulated totals, and the base model was already
over-predicting the bulk, it flatters exactly the event score that was
headlined.

A correct version must either (a) apply the channel to cell-level deaths and
re-aggregate both totals and polygons from the same cells, so conservation and
nesting hold by construction, or (b) leave totals untouched and treat the
channel as polygon-reporting only. Any future version must assert
count conservation over the simulated bank before being scored.

Also unresolved for this experiment: `lam_fixed` provenance is not serialized
into the checkpoint; predictive draws were not saved for independent
rescoring; and the shared registry in phase3_eval/phase5_compare prefix-matches
on name, so a 13-parameter `npe_zipoly*` posterior falls through to the
catch-all `("", base, 12)` entry and is silently scored with the plain
12-parameter simulator, dropping the channel entirely. Register the simulator
before adding any such row to the comparison table.

## The defect

Phase 11e measured, on test polygons, that the predicted probability of zero is
systematically too low wherever it is not already near 1:

    model says P(zero)   0.2-0.4   0.4-0.6   0.6-0.8
    observed zero frac      0.48      0.71      0.92

In aggregate the fitted model puts deaths in ~104 polygons where 62 are
observed. Phase 12 showed a post-hoc size-dependent zero channel repairs this
and improves CRPS ~10%, but as a correction applied after inference, with the
posterior left unchanged. This module puts the same channel INSIDE the
simulator so its two parameters are inferred jointly with the rest, which lets
sigma/tau re-allocate rather than absorbing the defect.

## Why the channel is at the polygon level, not the cell level

The obvious "zero-inflated binomial" would zero a CELL's deaths. That does
almost nothing here: a polygon aggregates many cells, so independent cell-level
zeroing averages out and only shifts the polygon total slightly -- the same
central-limit argument that made a skewed cell-level error useless for polygon
concentration (phase 11 mechanism test, where skew moved the target by 0.5% of
the required amount). The defect is measured at the polygon level, so the
channel acts there. It is a REPORTING model: deaths occurred, but a small
subnational toll was not recorded.

## The channel

For a polygon with simulated count y,

    P(reported 0) = pi / (1 + y / lam)

so suppression is concentrated on small counts: pi at y = 0, pi/2 at y = lam,
vanishing for large y. This is the `zi_size` form that won the phase 12
comparison. A constant zero-inflation was tested there too and is worse: it has
to spend probability on large polygons to fix the small ones.

theta = [12 base params, pi, lam]. Priors: pi ~ U(0, 1), lam ~ U(0.5, 30) --
lam is a death count, and the defect lives in polygons with a handful of deaths.

## Event totals

Suppressed deaths are also removed from the event total. This is not free
choice: ODDRIN's `retrieveTotalImpact` defines the event total as the sum over
its polygons when no separate 'total' polygon exists, and the observed
total-minus-polygon-sum gap is 0 to machine precision. A channel that hid
polygon deaths but left the total untouched would break that identity. The
`propagate_total=False` option exists for the alternative reading (totals
reported independently through a national channel) but is not the default.
"""
import torch

from .config import LOG_OFFSET
from .priors import Prior
from .simulator import MortalitySimulator

PI_LO, PI_HI = 0.0, 1.0
LAM_LO, LAM_HI = 0.5, 30.0


class ZeroInflatedPolySimulator:
    """Adds size-dependent polygon zero-inflation to any base simulator.

    theta = [base params (n_base cols), pi, lam]. Mirrors
    robust_sim.ContaminatedSimulator so it drops into the same registries.
    """

    def __init__(self, events, base=None, n_base=12, propagate_total=False,
                 lam_fixed=None, **kw):
        """`lam_fixed` pins the suppression scale instead of inferring it.

        The joint 14-parameter fit left lam essentially unidentified (prior sd
        8.51 -> posterior sd 8.30, contraction 0.02) while pi and the fragility
        parameters traded against each other, so the channel cost CRPS without
        repairing the zeros. Pinning lam removes that flat direction and leaves
        one interpretable parameter to infer.
        """
        self.base = base if base is not None else MortalitySimulator(events, **kw)
        self.n_base = n_base
        self.events = events
        self.propagate_total = bool(propagate_total)
        self.lam_fixed = None if lam_fixed is None else float(lam_fixed)

    @property
    def device(self):
        """Device of the wrapped base simulator; the reporting channel itself
        is CPU, matching ContaminatedSimulator -- base.simulate() returns CPU
        tensors and a (B, P) uniform is negligible next to the base cost."""
        return self.base.device

    def simulate(self, theta, subset="Train", seed=None, log_scale=True):
        if theta.ndim == 1:
            theta = theta[None, :]
        theta = theta.cpu()
        out = self.base.simulate(theta[:, :self.n_base], subset=subset,
                                 seed=seed, log_scale=False)
        deaths_poly = out["poly"]                        # (B, P) counts
        deaths_tot = out["total"]                        # (B, E) counts

        pi = theta[:, self.n_base].clamp(0.0, 1.0)[:, None]
        if self.lam_fixed is not None:
            lam = torch.full_like(pi, self.lam_fixed)
        else:
            lam = theta[:, self.n_base + 1].clamp_min(1e-6)[:, None]

        p0 = pi / (1.0 + deaths_poly / lam)
        drop = torch.rand_like(deaths_poly) < p0
        removed = torch.where(drop, deaths_poly, torch.zeros_like(deaths_poly))
        deaths_poly = deaths_poly - removed

        if self.propagate_total:
            raise NotImplementedError(
                "propagate_total double-subtracts overlapping/nested polygons "
                "from a total that is a sum over CELLS, not over polygons "
                "(2124 overlapping pairs; base simulator already has "
                "total != sum(poly) in ~7.4% of rows). It produced the void "
                "npe_zipoly_lam642 event scores. Re-implement by applying the "
                "channel at cell level and re-aggregating both outputs, then "
                "assert count conservation over the bank before scoring.")

        if log_scale:
            deaths_poly = torch.log(deaths_poly + LOG_OFFSET)
            deaths_tot = torch.log(deaths_tot + LOG_OFFSET)
        return {"total": deaths_tot, "poly": deaths_poly,
                "event_index": out["event_index"]}

    def poly_empty_mask(self, subset="Train"):
        return self.base.poly_empty_mask(subset)

    def poly_event_index(self, subset="Train"):
        return self.base.poly_event_index(subset)


class ZeroInflatedPolyPrior:
    """12 base params + pi ~ U(0, 1), and lam ~ U(0.5, 30) unless pinned.

    With `fixed_lam` set the prior emits 13 columns and the suppression scale
    is a hyperparameter rather than an inferred quantity.
    """

    def __init__(self, fixed_lam=None):
        self.base = Prior()
        self.fixed_lam = None if fixed_lam is None else float(fixed_lam)

    def sample(self, n):
        pi = PI_LO + torch.rand(n, 1) * (PI_HI - PI_LO)
        if self.fixed_lam is not None:
            return torch.cat([self.base.sample(n), pi], dim=1)
        lam = LAM_LO + torch.rand(n, 1) * (LAM_HI - LAM_LO)
        return torch.cat([self.base.sample(n), pi, lam], dim=1)

    def log_prob(self, theta):
        import math
        lp = self.base.log_prob(theta[:, :12])
        cols = [(12, (PI_LO, PI_HI))]
        if self.fixed_lam is None:
            cols.append((13, (LAM_LO, LAM_HI)))
        for col, (lo, hi) in cols:
            ok = (theta[:, col] >= lo) & (theta[:, col] <= hi)
            lp = lp + torch.where(ok,
                                  torch.tensor(-math.log(hi - lo)),
                                  torch.tensor(-torch.inf))
        return lp
