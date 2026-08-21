"""Constrained Phase 20 nonstationary local-variance simulator.

This is intentionally narrower than a spatially varying-coefficient or range
Gaussian process.  It adds one signed parameter, ``eta_mmi``, to the existing
13-parameter Student-t simulator.  A single outcome-blind cell covariate is
used: within-event, population-weighted standardised maximum MMI among cells
where at least one hazard exceeds the project's mortality threshold.

For event ``e`` and exposed cell ``j`` the local field becomes

    xi_ej = tau * sigma * A_ej(eta_mmi) * Z_ej * sqrt(nu / W_e),

where ``Z`` retains the thesis exponential correlation at rho=1 degree and

    A_ej = exp(eta_mmi * z_ej) / RMS_pop(exp(eta_mmi * z_e.)).

The RMS normalisation is performed separately for every event and parameter
row.  It fixes the population-weighted event-average local variance at the
Student-t value, so ``eta_mmi`` only redistributes local variance across the
fixed MMI design.  It cannot act as another ``tau`` or as the already-failed
magnitude-indexed event-scale model.  ``eta_mmi=0`` takes the unmodified
StudentTSimulator path and is bit-exact under a common public seed.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

import torch

from .config import MMI_THRESHOLD, UNIFORM_BOUNDS
from .priors import Prior
from .robust_sim import NU_MAX, NU_MIN, StudentTSimulator


ETA_MIN = -0.4
ETA_MAX = 0.4
COVARIATE_CLIP = 2.0
DESIGN_RULE = "phase20_within_event_popstd_maxmmi_local_variance_v1"


def _tensor_digest(value: torch.Tensor) -> str:
    array = value.detach().cpu().contiguous().numpy()
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(json.dumps(array.shape).encode("ascii"))
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _event_cell_design(event) -> tuple[torch.Tensor, torch.Tensor]:
    """Return fixed cell covariate and normalisation weights for one event."""

    mmi = event.haz_mmi.detach().cpu().to(torch.float64)
    valid = torch.isfinite(mmi)
    active = (valid & (mmi >= MMI_THRESHOLD)).any(1)
    maximum = torch.nan_to_num(mmi, nan=-torch.inf).max(1).values
    population = event.pop.detach().cpu().to(torch.float64).round().clamp_min(0)
    weight = population * active.to(torch.float64)
    if float(weight.sum()) <= 0:
        weight = active.to(torch.float64)

    z = torch.zeros(event.n_cells, dtype=torch.float64)
    if float(weight.sum()) > 0:
        safe_maximum = torch.where(active, maximum, torch.zeros_like(maximum))
        mean = (weight * safe_maximum).sum() / weight.sum()
        variance = (weight * torch.where(
            active, (maximum - mean).square(), torch.zeros_like(maximum))).sum()
        variance = variance / weight.sum()
        if float(variance) > 1e-12:
            z[active] = ((maximum[active] - mean) / variance.sqrt()).clamp(
                -COVARIATE_CLIP, COVARIATE_CLIP)
            # Clipping changes the first two moments.  Restore zero mean and
            # unit RMS on the exact weights later used by the variance channel.
            z[active] -= (weight * z).sum() / weight.sum()
            rms = ((weight * z.square()).sum() / weight.sum()).sqrt()
            if float(rms) > 1e-12:
                z[active] /= rms
            else:
                z.zero_()

    normalisation_weight = weight / weight.sum().clamp_min(1.0)
    return z, normalisation_weight


def _polygon_score(event, cell_covariate: torch.Tensor) -> torch.Tensor:
    """Population-weighted cell covariate projected to original polygons."""

    result = []
    population = event.pop.detach().cpu().to(torch.float64).round().clamp_min(0)
    for cells in event.poly_cell_idx:
        cells = cells.detach().cpu().to(torch.long)
        if len(cells) == 0:
            result.append(0.0)
            continue
        weight = population[cells]
        if float(weight.sum()) > 0:
            value = (weight * cell_covariate[cells]).sum() / weight.sum()
        else:
            value = cell_covariate[cells].mean()
        result.append(float(value))
    return torch.tensor(result, dtype=torch.float64)


@dataclass(frozen=True)
class NonstationaryDesign:
    subset: str
    event_names: tuple[str, ...]
    cell_covariate: tuple[torch.Tensor, ...]
    cell_weight: tuple[torch.Tensor, ...]
    polygon_score: torch.Tensor
    polygon_event_index: torch.Tensor
    nonempty_polygon: torch.Tensor
    polygon_offsets: torch.Tensor

    @property
    def n_events(self) -> int:
        return len(self.event_names)

    @property
    def n_polygons(self) -> int:
        return int(self.polygon_offsets[-1])

    @property
    def digest(self) -> str:
        digest = hashlib.sha256()
        digest.update(DESIGN_RULE.encode("ascii"))
        digest.update(self.subset.encode("ascii"))
        for name in self.event_names:
            digest.update(name.encode("utf-8"))
        for value in (self.polygon_score, self.polygon_event_index,
                      self.nonempty_polygon, self.polygon_offsets):
            digest.update(_tensor_digest(value).encode("ascii"))
        for covariate, weight in zip(self.cell_covariate, self.cell_weight):
            digest.update(_tensor_digest(covariate).encode("ascii"))
            digest.update(_tensor_digest(weight).encode("ascii"))
        return digest.hexdigest()

    def metadata(self) -> dict:
        cell = torch.cat(self.cell_covariate)
        polygon = self.polygon_score[self.nonempty_polygon]
        return {
            "rule": DESIGN_RULE,
            "subset": self.subset,
            "covariate": "within-event population-standardised maximum MMI",
            "mmi_threshold": MMI_THRESHOLD,
            "prestandardisation_clip": COVARIATE_CLIP,
            "n_events": self.n_events,
            "n_polygons": self.n_polygons,
            "n_nonempty_polygons": int(self.nonempty_polygon.sum()),
            "cell_covariate_min": float(cell.min()),
            "cell_covariate_max": float(cell.max()),
            "polygon_score_min": float(polygon.min()),
            "polygon_score_max": float(polygon.max()),
            "design_sha256": self.digest,
            "uses_observed_outcomes": False,
        }


def build_nonstationary_design(
        events, subset: str = "Train") -> NonstationaryDesign:
    """Build the fixed design for Train, Test, or All events."""

    if subset not in {"Train", "Test", "All"}:
        raise ValueError("subset must be Train, Test, or All")
    selected = [event for event in events
                if subset == "All" or event.flag == subset]
    if not selected:
        raise ValueError(f"no events in subset {subset}")

    names, covariates, weights, scores = [], [], [], []
    event_index, nonempty, offsets = [], [], [0]
    for position, event in enumerate(selected):
        covariate, weight = _event_cell_design(event)
        names.append(event.name)
        covariates.append(covariate)
        weights.append(weight)
        scores.append(_polygon_score(event, covariate))
        event_index.extend([position] * event.n_poly)
        nonempty.extend([len(cells) > 0 for cells in event.poly_cell_idx])
        offsets.append(offsets[-1] + event.n_poly)
    return NonstationaryDesign(
        subset=subset,
        event_names=tuple(names),
        cell_covariate=tuple(covariates),
        cell_weight=tuple(weights),
        polygon_score=torch.cat(scores),
        polygon_event_index=torch.tensor(event_index, dtype=torch.long),
        nonempty_polygon=torch.tensor(nonempty, dtype=torch.bool),
        polygon_offsets=torch.tensor(offsets, dtype=torch.long),
    )


def local_variance_multiplier(
        eta: torch.Tensor, covariate: torch.Tensor,
        weight: torch.Tensor) -> torch.Tensor:
    """Return B x J amplitudes with exact weighted mean square equal to one."""

    eta = torch.as_tensor(eta)
    if eta.ndim == 0:
        eta = eta[None]
    if eta.ndim != 1:
        raise ValueError("eta must be scalar or one-dimensional")
    if not bool(torch.isfinite(eta).all()):
        raise ValueError("eta must be finite")
    covariate = torch.as_tensor(covariate, device=eta.device, dtype=eta.dtype)
    weight = torch.as_tensor(weight, device=eta.device, dtype=eta.dtype)
    if covariate.ndim != 1 or weight.shape != covariate.shape:
        raise ValueError("covariate and weight must be aligned vectors")
    if not bool((weight >= 0).all()) or float(weight.sum()) <= 0:
        raise ValueError("weight must be non-negative with positive sum")
    raw = torch.exp(eta[:, None] * covariate[None, :])
    mean_square = (raw.square() * weight[None, :]).sum(1) / weight.sum()
    return raw / mean_square.sqrt()[:, None]


class NonstationaryMMIStudentTSimulator(StudentTSimulator):
    """Student-t simulator with one MMI-linked local-variance coefficient."""

    n_params = 14

    def __init__(self, events, **kwargs):
        super().__init__(events, **kwargs)
        all_design = build_nonstationary_design(events, "All")
        self.nonstationary_design = all_design
        self._cell_covariate = tuple(
            value.to(device=self.device, dtype=self.dtype)
            for value in all_design.cell_covariate)
        self._cell_weight = tuple(
            value.to(device=self.device, dtype=self.dtype)
            for value in all_design.cell_weight)

    def _draw_errors(self, i, theta, sigma, tau):
        eta = theta[:, 13]
        if bool(torch.all(eta == 0).item()):
            # Preserve the exact Student-t implementation and random draw order.
            return super()._draw_errors(i, theta[:, :13], sigma, tau)

        batch = theta.shape[0]
        nu = theta[:, 12].clamp(2.0, 200.0)
        event_t = torch.distributions.StudentT(df=nu).sample()[:, None]
        eps_event = sigma[:, None] * event_t.to(self.dtype)
        field = self._grf_for(i).draw(batch)
        chi = torch.distributions.Chi2(df=nu).sample().clamp_min(1e-6)
        scale = torch.sqrt(nu / chi).to(self.dtype)[:, None]
        amplitude = local_variance_multiplier(
            eta, self._cell_covariate[i], self._cell_weight[i])
        local = (tau * sigma)[:, None] * field * scale * amplitude
        return eps_event, local


def nonstationary_bounds() -> dict[int, tuple[float, float]]:
    return {**UNIFORM_BOUNDS, 12: (NU_MIN, NU_MAX),
            13: (ETA_MIN, ETA_MAX)}


class NonstationaryMMIPrior:
    """Student-t prior plus bounded signed eta_mmi ~ Uniform(-.4,.4)."""

    n_params = 14
    bounds = nonstationary_bounds()

    def __init__(self):
        self.base = Prior()

    def sample(self, n: int) -> torch.Tensor:
        nu = NU_MIN + torch.rand(n, 1) * (NU_MAX - NU_MIN)
        eta = ETA_MIN + torch.rand(n, 1) * (ETA_MAX - ETA_MIN)
        return torch.cat((self.base.sample(n), nu, eta), 1)

    def log_prob(self, theta: torch.Tensor) -> torch.Tensor:
        if theta.ndim == 1:
            theta = theta[None, :]
        base = self.base.log_prob(theta[:, :12]).to(theta.device)
        nu, eta = theta[:, 12], theta[:, 13]
        ok = ((nu >= NU_MIN) & (nu <= NU_MAX)
              & (eta >= ETA_MIN) & (eta <= ETA_MAX))
        constant = -math.log(NU_MAX - NU_MIN) - math.log(ETA_MAX - ETA_MIN)
        return base + torch.where(ok, torch.full_like(base, constant),
                                  torch.full_like(base, -torch.inf))

    def within_support(self, theta: torch.Tensor) -> torch.Tensor:
        if theta.ndim == 1:
            theta = theta[None, :]
        return (self.base.within_support(theta[:, :12]).to(theta.device)
                & (theta[:, 12] >= NU_MIN) & (theta[:, 12] <= NU_MAX)
                & (theta[:, 13] >= ETA_MIN) & (theta[:, 13] <= ETA_MAX))
