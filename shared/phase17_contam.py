"""Student-t reporting-contamination candidates for Phase 17.

This module deliberately does not alter :mod:`robust_sim`: historical Phase 2
and Phase 6 artifacts depend on its original behaviour.  The Phase 17 channel
differs in one important scientific detail: structurally empty polygons can
never be contaminated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .config import LOG_OFFSET, UNIFORM_BOUNDS
from .robust_sim import (A0_MAX, A0_MIN, A_MAX, A_MIN, CONTAMX_FEATURES,
                         LAMBDA_C_MAX, NU_MAX, NU_MIN, PI_C_MAX,
                         StudentTSimulator, contamination_features)


REPORT_SEED_OFFSET = 17_000_019
REPORT_POISSON_SEED_OFFSET = 1_000_033


def _generator(seed: int | None) -> torch.Generator | None:
    if seed is None:
        return None
    return torch.Generator(device="cpu").manual_seed(int(seed))


def phase17_bounds(variant: str) -> dict[int, tuple[float, float]]:
    """Bounds for the 13 Student-t parameters followed by report parameters."""
    bounds = dict(UNIFORM_BOUNDS)
    bounds[12] = (NU_MIN, NU_MAX)
    if variant == "constant":
        bounds.update({13: (0.0, PI_C_MAX), 14: (0.0, LAMBDA_C_MAX)})
    elif variant == "covariate":
        bounds.update({13: (A0_MIN, A0_MAX), 14: (A_MIN, A_MAX),
                       15: (A_MIN, A_MAX), 16: (0.0, LAMBDA_C_MAX)})
    else:
        raise ValueError("variant must be 'constant' or 'covariate'")
    return bounds


def phase17_names(variant: str) -> list[str]:
    from .config import PARAM_NAMES
    base = list(PARAM_NAMES) + ["nu"]
    if variant == "constant":
        return base + ["pi_c", "lambda_c"]
    if variant == "covariate":
        return base + ["a0", "a_max_mmi", "a_log_pop_total", "lambda_c"]
    raise ValueError("variant must be 'constant' or 'covariate'")


def sample_report_parameters(n: int, variant: str, *, seed: int) -> torch.Tensor:
    """Draw only the reporting parameters with a private, recorded RNG."""
    if n <= 0:
        raise ValueError("n must be positive")
    gen = _generator(seed)
    bounds = phase17_bounds(variant)
    start = 13
    cols = []
    for j in range(start, max(bounds) + 1):
        lo, hi = bounds[j]
        cols.append(lo + (hi - lo) * torch.rand(n, generator=gen))
    return torch.stack(cols, dim=1)


def contamination_probability(extra: torch.Tensor, variant: str,
                              covariates: torch.Tensor | None,
                              n_poly: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-polygon contamination probability and Poisson mean."""
    if variant == "constant":
        if extra.shape[1] != 2:
            raise ValueError("constant reporting parameters must have 2 columns")
        probability = extra[:, :1].expand(-1, n_poly)
        lam = extra[:, 1:2]
    elif variant == "covariate":
        if extra.shape[1] != 4 or covariates is None:
            raise ValueError("covariate reporting parameters/covariates missing")
        if covariates.shape != (n_poly, 2):
            raise ValueError("expected two covariates for every polygon")
        probability = torch.sigmoid(
            extra[:, :1] + extra[:, 1:3] @ covariates.to(extra).T)
        lam = extra[:, 3:4]
    else:
        raise ValueError("variant must be 'constant' or 'covariate'")
    return probability.clamp(0.0, 1.0), lam.clamp_min(0.0)


def augment_log_counts(poly_log: torch.Tensor, total_log: torch.Tensor,
                       extra: torch.Tensor, poly_event_index: torch.Tensor,
                       empty_mask: torch.Tensor, *, variant: str,
                       covariates: torch.Tensor | None = None,
                       flag_seed: int, poisson_seed: int, chunk: int = 4096
                       ) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the Phase 17 channel to a bank using one private RNG stream.

    Polygon and event tensors remain row-paired.  Additions from every reported
    polygon are also added to its event total; this is a reporting-error model,
    not the later common-cell/conservation candidate.
    """
    if poly_log.ndim != 2 or total_log.ndim != 2:
        raise ValueError("poly_log and total_log must be matrices")
    n, p = poly_log.shape
    if extra.shape[0] != n or poly_event_index.shape != (p,):
        raise ValueError("row or polygon layout mismatch")
    empty_mask = empty_mask.to(torch.bool).cpu()
    if empty_mask.shape != (p,):
        raise ValueError("empty mask has the wrong shape")
    if poly_event_index.min() < 0 or poly_event_index.max() >= total_log.shape[1]:
        raise ValueError("polygon-to-event index is out of range")
    if chunk <= 0:
        raise ValueError("chunk must be positive")

    flag_gen = _generator(flag_seed)
    poisson_gen = _generator(poisson_seed)
    # Clone, then overwrite only coordinates that actually changed.  Recomputing
    # log(exp(x)) for every coordinate can alter untouched float32 values at high
    # counts and broke provenance in older post-hoc augmentation code.
    out_poly = poly_log.clone()
    out_total = total_log.clone()
    if (not torch.isfinite(poly_log).all() or
            not torch.isfinite(total_log).all() or
            (poly_log < math.log(LOG_OFFSET)).any() or
            (total_log < math.log(LOG_OFFSET)).any()):
        raise ValueError("bank contains invalid log-count values")
    nonempty = (~empty_mask)[None, :]
    for first in range(0, n, chunk):
        sl = slice(first, min(first + chunk, n))
        prob, lam = contamination_probability(extra[sl], variant, covariates, p)
        flag = (torch.rand(prob.shape, generator=flag_gen) < prob) & nonempty
        pois = torch.poisson(lam.expand(-1, p), generator=poisson_gen)
        add_poly = (1.0 + pois) * flag
        add_total = torch.zeros((len(add_poly), total_log.shape[1]),
                                dtype=add_poly.dtype)
        add_total.index_add_(1, poly_event_index.cpu(), add_poly)
        changed_poly = add_poly > 0
        changed_total = add_total > 0
        # Stored float32 log counts cannot always be inverted to the exact
        # integer at multi-million counts.  In stored space the correct update
        # is log((y+10)+d) = logaddexp(log(y+10), log(d)); no inversion occurs.
        new_poly = torch.logaddexp(
            poly_log[sl].to(torch.float64), add_poly.to(torch.float64).log()
        ).to(poly_log.dtype)
        new_total = torch.logaddexp(
            total_log[sl].to(torch.float64), add_total.to(torch.float64).log()
        ).to(total_log.dtype)
        target_poly = out_poly[sl]
        target_total = out_total[sl]
        target_poly[changed_poly] = new_poly[changed_poly]
        target_total[changed_total] = new_total[changed_total]

    # The scientific null is exact and structural empties never change.
    zero = ((extra[:, 0] == 0) if variant == "constant" else
            torch.isneginf(extra[:, 0]))
    if zero.any():
        if not torch.equal(out_poly[zero], poly_log[zero]):
            raise RuntimeError("zero-contamination rows are not bit exact")
        if not torch.equal(out_total[zero], total_log[zero]):
            raise RuntimeError("zero-contamination totals are not bit exact")
    if not torch.equal(out_poly[:, empty_mask], poly_log[:, empty_mask]):
        raise RuntimeError("structurally empty polygons were contaminated")
    return out_poly, out_total


def augment_counts(poly_count: torch.Tensor, total_count: torch.Tensor,
                   extra: torch.Tensor, poly_event_index: torch.Tensor,
                   empty_mask: torch.Tensor, *, variant: str,
                   covariates: torch.Tensor | None = None,
                   flag_seed: int, poisson_seed: int, chunk: int = 4096
                   ) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply reporting additions to fresh simulator counts without log inversion."""
    if poly_count.ndim != 2 or total_count.ndim != 2:
        raise ValueError("counts must be matrices")
    n, p = poly_count.shape
    if (extra.shape[0] != n or poly_event_index.shape != (p,)
            or empty_mask.shape != (p,)):
        raise ValueError("count/reporting layout mismatch")
    if (not torch.isfinite(poly_count).all() or
            not torch.isfinite(total_count).all() or
            (poly_count < 0).any() or (total_count < 0).any() or
            not torch.equal(poly_count, poly_count.round()) or
            not torch.equal(total_count, total_count.round())):
        raise ValueError("fresh simulator output is not non-negative integer counts")
    flag_gen = _generator(flag_seed)
    poisson_gen = _generator(poisson_seed)
    # Binomial simulation is represented as float32 for matrix aggregation,
    # but reporting arithmetic is integer arithmetic.  Cast before adding so
    # +1 remains representable even above float32's 2^24 exact-integer limit.
    out_poly = poly_count.to(torch.int64)
    out_total = total_count.to(torch.int64)
    nonempty = (~empty_mask.to(torch.bool).cpu())[None, :]
    for first in range(0, n, chunk):
        sl = slice(first, min(first + chunk, n))
        probability, lam = contamination_probability(
            extra[sl], variant, covariates, p)
        flag = ((torch.rand(probability.shape, generator=flag_gen) < probability)
                & nonempty)
        add_poly = ((1.0 + torch.poisson(
            lam.expand(-1, p), generator=poisson_gen)) * flag).to(torch.int64)
        add_total = torch.zeros((len(add_poly), total_count.shape[1]),
                                dtype=torch.int64)
        add_total.index_add_(1, poly_event_index.cpu(), add_poly)
        out_poly[sl] += add_poly
        out_total[sl] += add_total
    if not torch.equal(out_poly[:, empty_mask],
                       poly_count[:, empty_mask].to(torch.int64)):
        raise RuntimeError("structurally empty polygons were contaminated")
    return out_poly, out_total


@dataclass
class StudentTContaminationPrior:
    """Project prior for either Phase 17 reporting candidate."""

    variant: str

    def __post_init__(self) -> None:
        self.bounds = phase17_bounds(self.variant)
        self.n_params = max(self.bounds) + 1

    def sample(self, n: int) -> torch.Tensor:
        # Sampling uses the caller's stream, like every existing project prior.
        from .priors import Prior
        base = Prior().sample(n)
        nu = NU_MIN + (NU_MAX - NU_MIN) * torch.rand(n, 1)
        cols = [base, nu]
        for j in range(13, self.n_params):
            lo, hi = self.bounds[j]
            cols.append(lo + (hi - lo) * torch.rand(n, 1))
        return torch.cat(cols, dim=1)

    def log_prob(self, theta: torch.Tensor) -> torch.Tensor:
        from .priors import Prior
        if theta.ndim == 1:
            theta = theta[None, :]
        if theta.shape[1] != self.n_params:
            raise ValueError("theta dimension does not match contamination prior")
        lp = Prior().log_prob(theta[:, :12]).to(theta.device)
        for j in range(12, self.n_params):
            lo, hi = self.bounds[j]
            ok = (theta[:, j] >= lo) & (theta[:, j] <= hi)
            const = torch.full_like(lp, -math.log(hi - lo))
            lp = lp + torch.where(ok, const, torch.full_like(lp, -torch.inf))
        return lp

    def within_support(self, theta: torch.Tensor) -> torch.Tensor:
        if theta.ndim == 1:
            theta = theta[None, :]
        ok = torch.ones(theta.shape[0], dtype=torch.bool, device=theta.device)
        for j, (lo, hi) in self.bounds.items():
            ok &= (theta[:, j] >= lo) & (theta[:, j] <= hi)
        return ok


class StudentTContaminationSimulator:
    """Fresh-simulation wrapper used for recovery and posterior prediction."""

    def __init__(self, events, variant: str, *, device=None):
        self.events = events
        self.variant = variant
        self.base = StudentTSimulator(events, device=device)
        self.n_base = 13
        self._covariates: dict[str, torch.Tensor] = {}

    @property
    def device(self):
        return self.base.device

    def covariates(self, subset: str) -> torch.Tensor | None:
        if self.variant == "constant":
            return None
        if subset not in self._covariates:
            self._covariates[subset] = contamination_features(
                self.events, subset, CONTAMX_FEATURES)
        return self._covariates[subset]

    def simulate(self, theta: torch.Tensor, subset="Train", seed=None,
                 log_scale=True):
        if theta.ndim == 1:
            theta = theta[None, :]
        expected = 15 if self.variant == "constant" else 17
        if theta.shape[1] != expected:
            raise ValueError(f"expected {expected} parameters")
        out = self.base.simulate(theta[:, :13], subset=subset, seed=seed,
                                 log_scale=False)
        flag_seed = None if seed is None else int(seed) + REPORT_SEED_OFFSET
        if flag_seed is None:
            # Preserve an explicit representation of the caller's current
            # stream while avoiding coupling to how much randomness base used.
            flag_seed = int(torch.randint(0, 2**31 - 1, ()).item())
        poisson_seed = flag_seed + REPORT_POISSON_SEED_OFFSET
        poly, total = augment_counts(
            out["poly"], out["total"], theta[:, 13:].cpu(),
            self.base.poly_event_index(subset), self.base.poly_empty_mask(subset),
            variant=self.variant, covariates=self.covariates(subset),
            flag_seed=flag_seed, poisson_seed=poisson_seed)
        if log_scale:
            poly = torch.log(poly + LOG_OFFSET)
            total = torch.log(total + LOG_OFFSET)
        return {"poly": poly, "total": total,
                "event_index": out["event_index"]}

    def poly_empty_mask(self, subset="Train"):
        return self.base.poly_empty_mask(subset)

    def poly_event_index(self, subset="Train"):
        return self.base.poly_event_index(subset)
