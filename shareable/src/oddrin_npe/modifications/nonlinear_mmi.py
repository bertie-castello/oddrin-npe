"""Bounded nonlinear MMI vulnerability direction used in Chapter 6.

The simulator and training-design basis support screening and model fitting.
The candidate replaces nominal MMI ``I`` in the latent damage predictor by

    g_gamma(I) = I + gamma * h(I),

where ``h`` is one frozen, saturating softplus bend.  The raw bend is projected off the
affine span ``[1, I]`` under event-equal, population/hazard-exposure weights
from the *training design only*.  Thus gamma cannot cheaply imitate the
fragility intercept/location or a global MMI scale change.  The residual is
normalised over the physical MMI interval [4.3, 12], and gamma is bounded so
``g_gamma`` is monotone for every allowed value.

The basis uses no magnitude interaction, outcome-selected pivot or second bend.
At gamma=0 it is bit-exactly the 13-parameter Student-t simulator.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math

import torch

from ..core.config import MMI_THRESHOLD
from ..simulation.robust import StudentTSimulator


RAW_PIVOT = 7.0
RAW_UPPER_PIVOT = 8.5
RAW_WIDTH = 0.75
PHYSICAL_MMI_MAX = 12.0
MAX_ABS_WARP = 0.50
MIN_DERIVATIVE = 0.20
GAMMA_PRIOR_SD = 0.25
BASIS_RULE = "phase19_eventequal_exposure_affine_orthogonal_saturating_softplus_v1"


def _tensor_sha(value: torch.Tensor) -> str:
    array = value.detach().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def _raw_basis(mmi: torch.Tensor) -> torch.Tensor:
    lower = (mmi - RAW_PIVOT) / RAW_WIDTH
    upper = (mmi - RAW_UPPER_PIVOT) / RAW_WIDTH
    # A smooth ramp that approaches a plateau of 1.5 MMI units.  Saturation is
    # important: MagX already found no support for an indefinitely increasing
    # high-MMI hinge, while the old convex arm grew even faster.
    return RAW_WIDTH * (torch.nn.functional.softplus(lower)
                        - torch.nn.functional.softplus(upper))


@dataclass(frozen=True)
class MMIBasis:
    intercept: float
    slope: float
    normalizer: float
    gamma_max: float
    weighted_mean: float
    weighted_mmi_covariance: float
    train_mmi_min: float
    train_mmi_max: float
    n_train_events: int
    n_weighted_cells: int

    def value(self, mmi: torch.Tensor) -> torch.Tensor:
        raw = _raw_basis(mmi)
        return (raw - self.intercept - self.slope * mmi) / self.normalizer

    def derivative(self, mmi: torch.Tensor) -> torch.Tensor:
        raw_derivative = (
            torch.sigmoid((mmi - RAW_PIVOT) / RAW_WIDTH)
            - torch.sigmoid((mmi - RAW_UPPER_PIVOT) / RAW_WIDTH))
        return (raw_derivative - self.slope) / self.normalizer

    @property
    def digest(self) -> str:
        fields = (
            BASIS_RULE, RAW_PIVOT, RAW_UPPER_PIVOT, RAW_WIDTH,
            PHYSICAL_MMI_MAX,
            MAX_ABS_WARP, MIN_DERIVATIVE, self.intercept, self.slope,
            self.normalizer, self.gamma_max, self.weighted_mean,
            self.weighted_mmi_covariance, self.train_mmi_min,
            self.train_mmi_max, self.n_train_events, self.n_weighted_cells,
        )
        return hashlib.sha256(repr(fields).encode("ascii")).hexdigest()

    def metadata(self) -> dict:
        grid = torch.linspace(MMI_THRESHOLD, PHYSICAL_MMI_MAX, 16_385,
                              dtype=torch.float64)
        basis = self.value(grid)
        derivative = self.derivative(grid)
        min_warp_derivative = float(torch.min(
            1.0 - self.gamma_max * derivative.abs()))
        return {
            "rule": BASIS_RULE,
            "raw_basis": (
                "0.75*(softplus((MMI-7)/0.75)-"
                "softplus((MMI-8.5)/0.75))"),
            "affine_projection_weighting": (
                "each train event total weight 1/E; within event, rounded "
                "population repeated over valid above-threshold hazards"),
            "physical_mmi_interval": [MMI_THRESHOLD, PHYSICAL_MMI_MAX],
            "intercept": self.intercept,
            "slope": self.slope,
            "normalizer": self.normalizer,
            "gamma_max": self.gamma_max,
            "gamma_if_authorized_prior": (
                f"Normal(0,{GAMMA_PRIOR_SD}^2) truncated to "
                f"[-{self.gamma_max},{self.gamma_max}]"),
            "weighted_basis_mean": self.weighted_mean,
            "weighted_basis_mmi_covariance": self.weighted_mmi_covariance,
            "train_mmi_min": self.train_mmi_min,
            "train_mmi_max": self.train_mmi_max,
            "n_train_events": self.n_train_events,
            "n_weighted_cell_hazard_pairs": self.n_weighted_cells,
            "max_abs_basis_physical_grid": float(basis.abs().max()),
            "max_abs_basis_derivative_physical_grid": float(
                derivative.abs().max()),
            "minimum_warp_derivative_physical_grid": min_warp_derivative,
            "maximum_abs_latent_deformation": self.gamma_max,
            "design_sha256": self.digest,
            "uses_observed_outcomes": False,
        }


def _event_design_values(event) -> tuple[torch.Tensor, torch.Tensor]:
    """Valid above-threshold MMI and exposure weights for one event."""

    mmi = event.haz_mmi.detach().cpu().to(torch.float64)
    population = event.pop.detach().cpu().to(torch.float64).round().clamp_min(0)
    valid = torch.isfinite(mmi) & (mmi >= MMI_THRESHOLD)
    weights = population[:, None].expand_as(mmi)
    use = valid & (weights > 0)
    values = mmi[use]
    weights = weights[use]
    if values.numel() == 0 or float(weights.sum()) <= 0:
        raise ValueError(f"no positive valid design exposure for {event.name}")
    return values, weights / weights.sum()


def fit_mmi_basis(events) -> MMIBasis:
    """Fit the fixed affine projection from redacted training designs only."""

    selected = [event for event in events if event.flag == "Train"]
    if not selected:
        raise ValueError("Phase19 requires at least one training event")

    # Each event contributes total weight one, so giant exposure footprints do
    # not determine the scientific direction for every other event.
    s0 = s1 = s2 = t0 = t1 = 0.0
    n_pairs = 0
    minima, maxima = [], []
    event_values = []
    for event in selected:
        mmi, weight = _event_design_values(event)
        phi = _raw_basis(mmi)
        s0 += float(weight.sum())
        s1 += float((weight * mmi).sum())
        s2 += float((weight * mmi.square()).sum())
        t0 += float((weight * phi).sum())
        t1 += float((weight * mmi * phi).sum())
        n_pairs += mmi.numel()
        minima.append(float(mmi.min()))
        maxima.append(float(mmi.max()))
        event_values.append((mmi, weight))
    determinant = s0 * s2 - s1 * s1
    if not math.isfinite(determinant) or determinant <= 1e-10:
        raise ValueError("training design cannot identify an affine projection")
    intercept = (t0 * s2 - t1 * s1) / determinant
    slope = (t1 * s0 - t0 * s1) / determinant

    physical_grid = torch.linspace(MMI_THRESHOLD, PHYSICAL_MMI_MAX, 65_537,
                                   dtype=torch.float64)
    residual = _raw_basis(physical_grid) - intercept - slope * physical_grid
    normalizer = float(residual.abs().max())
    if not math.isfinite(normalizer) or normalizer <= 1e-10:
        raise ValueError("degenerate nonlinear MMI basis")

    # Recompute weighted moments after normalisation.  Using event-normalised
    # weights makes division by E explicit and guards an implementation drift.
    weighted_mean = weighted_cov = 0.0
    for mmi, weight in event_values:
        h = (_raw_basis(mmi) - intercept - slope * mmi) / normalizer
        weighted_mean += float((weight * h).sum()) / len(selected)
        weighted_cov += float((weight * mmi * h).sum()) / len(selected)
    # Orthogonality to I is equivalently E[I h]=0 once E[h]=0.

    raw_derivative = (
        torch.sigmoid((physical_grid - RAW_PIVOT) / RAW_WIDTH)
        - torch.sigmoid((physical_grid - RAW_UPPER_PIVOT) / RAW_WIDTH))
    basis_derivative = (raw_derivative - slope) / normalizer
    max_derivative = float(basis_derivative.abs().max())
    derivative_limit = ((1.0 - MIN_DERIVATIVE) / max_derivative
                        if max_derivative > 0 else float("inf"))
    gamma_max = min(MAX_ABS_WARP, derivative_limit)
    if gamma_max <= 0:
        raise ValueError("non-positive monotone gamma range")

    result = MMIBasis(
        intercept=intercept, slope=slope, normalizer=normalizer,
        gamma_max=gamma_max, weighted_mean=weighted_mean,
        weighted_mmi_covariance=weighted_cov,
        train_mmi_min=min(minima), train_mmi_max=max(maxima),
        n_train_events=len(selected), n_weighted_cells=n_pairs)
    metadata = result.metadata()
    if abs(weighted_mean) > 2e-10 or abs(weighted_cov) > 2e-9:
        raise RuntimeError("affine orthogonalisation failed")
    if metadata["max_abs_basis_physical_grid"] > 1.0 + 1e-10:
        raise RuntimeError("basis normalisation failed")
    if metadata["minimum_warp_derivative_physical_grid"] < MIN_DERIVATIVE - 1e-8:
        raise RuntimeError("gamma range violates monotonicity")
    return result


@dataclass(frozen=True)
class NonlinearSummaryDesign:
    event_names: tuple[str, ...]
    polygon_score: torch.Tensor
    polygon_population: torch.Tensor
    polygon_event_index: torch.Tensor
    nonempty_polygon: torch.Tensor
    score_bin: torch.Tensor
    basis_sha256: str

    @property
    def n_events(self) -> int:
        return len(self.event_names)

    @property
    def n_polygons(self) -> int:
        return len(self.polygon_score)

    @property
    def digest(self) -> str:
        digest = hashlib.sha256(self.basis_sha256.encode("ascii"))
        for name in self.event_names:
            digest.update(name.encode("utf-8"))
        for value in (self.polygon_score, self.polygon_population,
                      self.polygon_event_index, self.nonempty_polygon,
                      self.score_bin):
            digest.update(_tensor_sha(value).encode("ascii"))
        return digest.hexdigest()


def build_summary_design(events, basis: MMIBasis) -> NonlinearSummaryDesign:
    """Freeze outcome-blind polygon scores for recovery summaries."""

    selected = [event for event in events if event.flag == "Train"]
    names, scores, populations, event_index, nonempty = [], [], [], [], []
    for event_position, event in enumerate(selected):
        names.append(event.name)
        mmi = event.haz_mmi.detach().cpu().to(torch.float64)
        population = event.pop.detach().cpu().to(torch.float64).round().clamp_min(0)
        valid = torch.isfinite(mmi) & (mmi >= MMI_THRESHOLD)
        h = basis.value(torch.nan_to_num(mmi, nan=MMI_THRESHOLD))
        for cells in event.poly_cell_idx:
            cells = cells.detach().cpu().to(torch.long)
            if cells.numel() == 0:
                scores.append(0.0)
                populations.append(0.0)
                nonempty.append(False)
                event_index.append(event_position)
                continue
            cell_population = population[cells]
            polygon_population = float(cell_population.sum())
            weights = cell_population[:, None].expand(-1, event.n_haz)
            use = valid[cells] & (weights > 0)
            denominator = float(weights[use].sum())
            structurally_usable = denominator > 0 and polygon_population > 0
            if structurally_usable:
                score = float((weights[use] * h[cells][use]).sum()) / denominator
            else:
                score = 0.0
            scores.append(score)
            populations.append(polygon_population)
            nonempty.append(structurally_usable)
            event_index.append(event_position)

    polygon_score = torch.tensor(scores, dtype=torch.float64)
    nonempty_tensor = torch.tensor(nonempty, dtype=torch.bool)
    usable_scores = polygon_score[nonempty_tensor]
    if usable_scores.numel() < 8:
        raise ValueError("too few usable polygons for Phase19 score strata")
    cuts = torch.quantile(usable_scores, torch.tensor([.25, .5, .75],
                                                      dtype=torch.float64))
    score_bin = torch.bucketize(polygon_score, cuts)
    return NonlinearSummaryDesign(
        event_names=tuple(names), polygon_score=polygon_score,
        polygon_population=torch.tensor(populations, dtype=torch.float64),
        polygon_event_index=torch.tensor(event_index, dtype=torch.long),
        nonempty_polygon=nonempty_tensor, score_bin=score_bin,
        basis_sha256=basis.digest)


def _jeffreys_logit(indicator: torch.Tensor) -> torch.Tensor:
    if indicator.ndim != 2 or indicator.shape[1] == 0:
        raise ValueError("Jeffreys summary needs a nonempty coordinate axis")
    hits = indicator.to(torch.float64).sum(1)
    probability = (hits + 0.5) / (indicator.shape[1] + 1.0)
    return torch.log(probability / (1.0 - probability))


def nonlinear_summaries(total: torch.Tensor, polygons: torch.Tensor,
                        design: NonlinearSummaryDesign
                        ) -> tuple[torch.Tensor, list[str]]:
    """Low-capacity count/rate summaries aligned to the fixed MMI direction.

    Inputs must be raw counts.  Polygon rates use only rounded design
    population; no observed label or outcome-derived stratum enters here.
    Within-event association statistics are event-equal, so an event with many
    overlapping reporting polygons cannot dominate the recovery screen.
    """

    total = total.detach().cpu().to(torch.float64)
    polygons = polygons.detach().cpu().to(torch.float64)
    if total.shape[1] != design.n_events:
        raise ValueError("event axis does not match Phase19 summary design")
    if polygons.shape[1] != design.n_polygons:
        raise ValueError("polygon axis does not match Phase19 summary design")
    keep = design.nonempty_polygon
    kept = polygons[:, keep]
    population = design.polygon_population[keep]
    log_count = torch.log(kept + 10.0)
    log_rate = torch.log((kept + 0.5) / (population[None, :] + 1.0))
    values, names = [], []

    def add(name, value):
        names.append(name)
        values.append(value.to(torch.float64))

    add("event_zero_logit", _jeffreys_logit(total == 0))
    add("event_le5_logit", _jeffreys_logit(total <= 5))
    add("event_log_mean", torch.log(total + 10).mean(1))
    add("event_log_var", torch.log(total + 10).var(1, unbiased=False))
    add("polygon_zero_logit", _jeffreys_logit(kept == 0))
    add("polygon_le5_logit", _jeffreys_logit(kept <= 5))
    add("polygon_log_mean", log_count.mean(1))
    add("polygon_log_var", log_count.var(1, unbiased=False))
    add("polygon_lograte_mean", log_rate.mean(1))
    add("polygon_lograte_var", log_rate.var(1, unbiased=False))

    kept_bin = design.score_bin[keep]
    for score_bin in range(4):
        use = kept_bin == score_bin
        if int(use.sum()) < 2:
            raise RuntimeError(f"empty Phase19 polygon score bin {score_bin}")
        add(f"score{score_bin}_zero_logit", _jeffreys_logit(kept[:, use] == 0))
        add(f"score{score_bin}_le5_logit", _jeffreys_logit(kept[:, use] <= 5))
        add(f"score{score_bin}_logcount_mean", log_count[:, use].mean(1))
        add(f"score{score_bin}_lograte_mean", log_rate[:, use].mean(1))

    low, high = kept_bin == 0, kept_bin == 3
    add("high_minus_low_zero_share",
        (kept[:, high] == 0).to(torch.float64).mean(1)
        - (kept[:, low] == 0).to(torch.float64).mean(1))
    add("high_minus_low_logcount",
        log_count[:, high].mean(1) - log_count[:, low].mean(1))
    add("high_minus_low_lograte",
        log_rate[:, high].mean(1) - log_rate[:, low].mean(1))

    # Event-equal association with the scientific direction.  These are not
    # spatial-independence assumptions; reporting polygons may overlap.
    covariances, correlations, rate_spreads = [], [], []
    kept_event = design.polygon_event_index[keep]
    kept_score = design.polygon_score[keep]
    for event in range(design.n_events):
        use = kept_event == event
        if int(use.sum()) < 2:
            continue
        score = kept_score[use]
        score_centered = score - score.mean()
        score_sd = score_centered.square().mean().sqrt()
        if float(score_sd) <= 1e-10:
            continue
        rate = log_rate[:, use]
        rate_centered = rate - rate.mean(1, keepdim=True)
        covariance = (rate_centered * score_centered[None, :]).mean(1)
        rate_sd = rate_centered.square().mean(1).sqrt()
        correlation = covariance / (rate_sd * score_sd).clamp_min(1e-8)
        covariances.append(covariance)
        correlations.append(correlation)
        rate_spreads.append(rate_sd)
    if len(covariances) < 2:
        raise RuntimeError("too few multi-polygon events for Phase19 summaries")
    for label, rows in (("within_event_score_lograte_cov", covariances),
                        ("within_event_score_lograte_cor", correlations),
                        ("within_event_lograte_sd", rate_spreads)):
        matrix = torch.stack(rows, 1)
        add(f"{label}_mean", matrix.mean(1))
        add(f"{label}_sd", matrix.std(1, unbiased=False))

    result = torch.stack(values, 1)
    if not bool(torch.isfinite(result).all()):
        raise RuntimeError("non-finite Phase19 summaries")
    return result, names


class NonlinearMMIStudentTSimulator(StudentTSimulator):
    """Student-t simulator plus gamma times the one frozen MMI basis.

    Theta columns are the usual 12 base parameters, Student-t ``nu`` at 12,
    and ``gamma`` at 13.  An all-zero gamma batch returns the scalar hook zero,
    preserving the exact baseline arithmetic and random-number consumption.
    """

    def __init__(self, events, basis: MMIBasis | None = None, **kwargs):
        self.basis = basis if basis is not None else fit_mmi_basis(events)
        super().__init__(events, **kwargs)
        self._phase19_basis = []
        for prep in self._prep:
            per_hazard = []
            for mmi_f, _below in prep["haz_mmi"]:
                per_hazard.append(self.basis.value(mmi_f).to(
                    device=self.device, dtype=self.dtype))
            self._phase19_basis.append(per_hazard)

    def _extra_vuln_cell(self, i, theta, h, mmi_f):
        gamma = theta[:, 13]
        if bool(torch.all(gamma == 0)):
            return 0.0
        if bool(torch.any(gamma.abs() > self.basis.gamma_max + 1e-7)):
            raise ValueError("gamma lies outside the monotone Phase19 range")
        return gamma[:, None] * self._phase19_basis[i][h][None, :]


def truncated_gamma_log_prob(gamma, basis: MMIBasis) -> torch.Tensor:
    """Log density of the proposed future truncated-Normal gamma prior."""

    value = torch.as_tensor(gamma)
    standard = torch.distributions.Normal(
        torch.tensor(0.0, dtype=value.dtype, device=value.device),
        torch.tensor(GAMMA_PRIOR_SD, dtype=value.dtype, device=value.device))
    z = torch.tensor(basis.gamma_max, dtype=value.dtype,
                     device=value.device)
    log_normalizer = torch.log(standard.cdf(z) - standard.cdf(-z))
    inside = value.abs() <= basis.gamma_max
    return torch.where(inside, standard.log_prob(value) - log_normalizer,
                       torch.full_like(value, -torch.inf))


from ..core.config import UNIFORM_BOUNDS
from ..simulation.robust import StudentTPrior, NU_MIN, NU_MAX

def nonlinear_bounds():
    return {**UNIFORM_BOUNDS, 12: (NU_MIN, NU_MAX), 13: (-.5, .5)}

class NonlinearPrior:
    """Student-t prior plus the frozen truncated N(0,.25^2) gamma prior."""

    def __init__(self):
        self.base = StudentTPrior()

    def sample(self, n: int) -> torch.Tensor:
        accepted = []
        remaining = int(n)
        while remaining:
            proposal = torch.randn(max(remaining * 2, 16)) * GAMMA_PRIOR_SD
            chosen = proposal[proposal.abs() <= .5][:remaining]
            accepted.append(chosen)
            remaining -= len(chosen)
        gamma = torch.cat(accepted)[:, None]
        return torch.cat((self.base.sample(n), gamma), 1)

    def log_prob(self, theta: torch.Tensor) -> torch.Tensor:
        if theta.ndim == 1:
            theta = theta[None]
        # The current frozen train-design basis has gamma_max exactly .5.
        simulator_basis = type("Basis", (), {"gamma_max": .5})()
        return (self.base.log_prob(theta[:, :13]).to(theta.device)
                + truncated_gamma_log_prob(theta[:, 13], simulator_basis))
