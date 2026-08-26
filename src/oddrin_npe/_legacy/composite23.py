"""Phase 23 coherent occurrence/reporting composite pilot.

Two post-hoc channels are applied to a Student-t simulator row, on disjoint
base-event strata:

1. A design-linked rescue may add exactly one death to an eligible *base-zero*
   event.  This is the Phase18 common-cell construction, not the earlier
   one-polygon shortcut.
2. Covariate-dependent reporting proposals may add ``1 + Poisson(lambda)``
   deaths only to *base-positive* events.  Proposal probabilities retain the
   Phase17 maximum-MMI and log-population polygon covariates.

Every proposal is assigned to a deterministic, outcome-blind atomic cell in
its source polygon (the cell with greatest reference fatality opportunity).
The new deaths are then reaggregated to the event total exactly once and to
every original polygon containing that cell.  Consequently overlaps and
nesting are coherent; polygon sums need not equal totals when polygons overlap,
but true partitions conserve exactly.

The two occurrence strengths ``pi_z`` and ``pi_c`` have separate exact zeros.
At their joint null the transform is bit-exact and consumes none of its three
private random streams.  The transformation needs only stored total/polygon
counts plus fixed design, so it is feasible post hoc on ``simbank_t``.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

import torch

from .config import LOG_OFFSET
from .rescue18 import build_rescue_design, rescue_probability
from .robust_sim import CONTAMX_FEATURES, contamination_features


PI_Z_MAX = 0.8
PI_C_MAX = 0.15
SLOPE_MIN = -2.0
SLOPE_MAX = 2.0
LAMBDA_MAX = 20.0
PI_Z_SPIKE_PROBABILITY = 0.25
DESIGN_RULE = "phase23_common_cell_rescue_positive_covreport_v1"


def _tensor_hash(value: torch.Tensor) -> str:
    array = value.detach().cpu().contiguous().numpy()
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(json.dumps(array.shape).encode("ascii"))
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


@dataclass(frozen=True)
class CompositeDesign:
    subset: str
    event_names: tuple[str, ...]
    event_scores: torch.Tensor
    eligible_rescue_event: torch.Tensor
    polygon_event_index: torch.Tensor
    nonempty_polygon: torch.Tensor
    polygon_offsets: torch.Tensor
    covariates: torch.Tensor
    rescue_projection: tuple[torch.Tensor, ...]
    reporting_projection: tuple[torch.Tensor, ...]
    source_cell: tuple[torch.Tensor, ...]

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
        for value in (self.event_scores, self.eligible_rescue_event,
                      self.polygon_event_index, self.nonempty_polygon,
                      self.polygon_offsets, self.covariates):
            digest.update(_tensor_hash(value).encode("ascii"))
        for values in (self.rescue_projection, self.reporting_projection,
                       self.source_cell):
            for value in values:
                digest.update(_tensor_hash(value).encode("ascii"))
        return digest.hexdigest()

    def metadata(self) -> dict:
        return {
            "rule": DESIGN_RULE,
            "subset": self.subset,
            "n_events": self.n_events,
            "n_polygons": self.n_polygons,
            "n_nonempty_polygons": int(self.nonempty_polygon.sum()),
            "n_rescue_eligible_events": int(self.eligible_rescue_event.sum()),
            "reporting_covariates": list(CONTAMX_FEATURES),
            "rescue_allocation": (
                "highest reference-opportunity covered cell per event"),
            "reporting_allocation": (
                "highest reference-opportunity cell within source polygon"),
            "aggregation": (
                "each atomic report enters event total once and all containing "
                "original polygons"),
            "design_sha256": self.digest,
            "uses_observed_outcomes": False,
        }


def build_composite_design(events, subset: str = "Train") -> CompositeDesign:
    """Create common-cell projections and frozen Phase17 covariates."""

    rescue = build_rescue_design(events, subset)
    selected = [event for event in events
                if subset == "All" or event.flag == subset]
    covariates = contamination_features(events, subset, CONTAMX_FEATURES).to(
        torch.float64)
    rescue_projection, reporting_projection, source_cells = [], [], []
    for event, opportunity, membership in zip(
            selected, rescue.cell_probabilities, rescue.polygon_membership):
        covered = membership.to(torch.bool).any(0)
        if not bool(covered.any()):
            raise ValueError(f"{event.name} has no polygon-covered cell")
        score = opportunity.clone()
        score[~covered] = -1.0
        rescue_cell = int(score.argmax())
        rescue_projection.append(membership[:, rescue_cell].to(torch.int64))

        cells, rows = [], []
        for polygon_cells in event.poly_cell_idx:
            polygon_cells = polygon_cells.detach().cpu().to(torch.long)
            if len(polygon_cells) == 0:
                cells.append(-1)
                rows.append(torch.zeros(event.n_poly, dtype=torch.int64))
                continue
            local = opportunity[polygon_cells]
            cell = int(polygon_cells[int(local.argmax())])
            cells.append(cell)
            rows.append(membership[:, cell].to(torch.int64))
        source_cells.append(torch.tensor(cells, dtype=torch.long))
        reporting_projection.append(torch.stack(rows, 0))

    return CompositeDesign(
        subset=subset, event_names=rescue.event_names,
        event_scores=rescue.event_scores,
        # Match the corrected dead-event screen exactly: eligibility means at
        # least two structurally nonempty polygons, not merely n_poly >= 2.
        eligible_rescue_event=torch.tensor([
            sum(len(cells) > 0 for cells in event.poly_cell_idx) >= 2
            for event in selected], dtype=torch.bool),
        polygon_event_index=rescue.polygon_event_index,
        nonempty_polygon=rescue.nonempty_polygon,
        polygon_offsets=rescue.polygon_offsets,
        covariates=covariates,
        rescue_projection=tuple(rescue_projection),
        reporting_projection=tuple(reporting_projection),
        source_cell=tuple(source_cells),
    )


def _parameter(value, n_rows: int, *, upper: float, name: str,
               dtype=torch.float64) -> torch.Tensor:
    result = torch.as_tensor(value, dtype=dtype, device="cpu")
    if result.ndim == 0:
        result = result.expand(n_rows)
    elif result.ndim == 2 and result.shape[1] == 1:
        result = result[:, 0]
    if result.shape != (n_rows,) or not bool(torch.isfinite(result).all()):
        raise ValueError(f"{name} must be finite scalar or row vector")
    if not bool(((result >= 0) & (result <= upper)).all()):
        raise ValueError(f"{name} must lie in [0,{upper}]")
    return result


def reporting_probability(
        pi_c: torch.Tensor, slopes: torch.Tensor, design: CompositeDesign,
) -> torch.Tensor:
    """Design-linked proposal probability with exact pi_c=0.

    The exponent is normalised by its median over nonempty polygons for each
    row, so ``pi_c`` remains the proposal probability at a typical design.
    """

    if slopes.ndim != 2 or slopes.shape != (len(pi_c), 2):
        raise ValueError("slopes must be B x 2")
    linear = slopes.to(torch.float64) @ design.covariates.T
    exponent = torch.exp((0.5 * linear).clamp(-4.0, 4.0))
    typical = exponent[:, design.nonempty_polygon].median(1).values.clamp_min(1e-8)
    exponent = exponent / typical[:, None]
    survival_log = torch.log1p(-pi_c.to(torch.float64))[:, None] * exponent
    probability = -torch.expm1(survival_log)
    probability[:, ~design.nonempty_polygon] = 0.0
    return probability.clamp(0.0, 1.0)


@dataclass(frozen=True)
class CompositeResult:
    total: torch.Tensor
    polygons: torch.Tensor
    total_increment: torch.Tensor
    polygon_increment: torch.Tensor
    rescued: torch.Tensor
    reporting_source_increment: torch.Tensor


def apply_composite_counts(
        total: torch.Tensor, polygons: torch.Tensor, *, pi_z, pi_c,
        slopes: torch.Tensor, lam: torch.Tensor, design: CompositeDesign,
        rescue_generator: torch.Generator, reporting_generator: torch.Generator,
        poisson_generator: torch.Generator,
) -> CompositeResult:
    """Apply both disjoint common-cell channels in exact integer arithmetic."""

    if total.ndim != 2 or polygons.ndim != 2 or len(total) != len(polygons):
        raise ValueError("total/polygons must be aligned matrices")
    if total.device.type != "cpu" or polygons.device.type != "cpu":
        raise ValueError("Phase23 post-hoc transform expects CPU tensors")
    if total.shape[1] != design.n_events or polygons.shape[1] != design.n_polygons:
        raise ValueError("count axes do not match Phase23 design")
    for name, value in (("total", total), ("polygons", polygons)):
        if (not bool(torch.isfinite(value).all()) or bool((value < 0).any())
                or not torch.equal(value, value.round())):
            raise ValueError(f"{name} must contain non-negative integer counts")
    n = len(total)
    pz = _parameter(pi_z, n, upper=PI_Z_MAX, name="pi_z")
    pc = _parameter(pi_c, n, upper=PI_C_MAX, name="pi_c")
    slopes = torch.as_tensor(slopes, dtype=torch.float64, device="cpu")
    lam = _parameter(lam, n, upper=LAMBDA_MAX, name="lambda")
    if slopes.shape != (n, 2) or not bool(torch.isfinite(slopes).all()):
        raise ValueError("slopes must be a finite B x 2 matrix")
    if not bool(((slopes >= SLOPE_MIN) & (slopes <= SLOPE_MAX)).all()):
        raise ValueError("reporting slopes outside frozen support")

    base_zero = total == 0
    rescued = torch.zeros_like(total, dtype=torch.bool)
    if bool((pz > 0).any()):
        probability = rescue_probability(pz, design.event_scores)
        uniform = torch.rand(total.shape, generator=rescue_generator,
                             dtype=torch.float64)
        rescued = (base_zero & design.eligible_rescue_event[None, :]
                   & (uniform < probability))

    source_increment = torch.zeros(
        (n, design.n_polygons), dtype=torch.int64)
    if bool((pc > 0).any()):
        probability = reporting_probability(pc, slopes, design)
        positive_source = (~base_zero)[:, design.polygon_event_index]
        flag = ((torch.rand(probability.shape, generator=reporting_generator)
                 < probability) & positive_source)
        severity = (1 + torch.poisson(
            lam[:, None].expand_as(probability), generator=poisson_generator)
                    ).to(torch.int64)
        source_increment = severity * flag.to(torch.int64)

    total_increment = rescued.to(torch.int64)
    polygon_increment = torch.zeros(
        (n, design.n_polygons), dtype=torch.int64)
    for event in range(design.n_events):
        lo, hi = int(design.polygon_offsets[event]), int(
            design.polygon_offsets[event + 1])
        source = source_increment[:, lo:hi]
        total_increment[:, event] += source.sum(1)
        polygon_increment[:, lo:hi] += (
            source @ design.reporting_projection[event])
        polygon_increment[:, lo:hi] += (
            rescued[:, event:event + 1].to(torch.int64)
            * design.rescue_projection[event][None, :])

    total_out = total.to(torch.int64) + total_increment
    polygon_out = polygons.to(torch.int64) + polygon_increment
    return CompositeResult(
        total_out, polygon_out, total_increment, polygon_increment, rescued,
        source_increment)


def counts_from_log(value: torch.Tensor) -> torch.Tensor:
    return (value.to(torch.float64).exp() - LOG_OFFSET).clamp_min(0).round()


def augment_composite_log(
        polygon_log: torch.Tensor, total_log: torch.Tensor, *, pi_z, pi_c,
        slopes: torch.Tensor, lam: torch.Tensor, design: CompositeDesign,
        rescue_seed: int, reporting_seed: int, poisson_seed: int,
) -> tuple[torch.Tensor, torch.Tensor, CompositeResult]:
    """Post-hoc bank transform preserving every untouched stored float bit."""

    rescue_generator = torch.Generator(device="cpu").manual_seed(rescue_seed)
    reporting_generator = torch.Generator(device="cpu").manual_seed(
        reporting_seed)
    poisson_generator = torch.Generator(device="cpu").manual_seed(poisson_seed)
    result = apply_composite_counts(
        counts_from_log(total_log), counts_from_log(polygon_log), pi_z=pi_z,
        pi_c=pi_c, slopes=slopes, lam=lam, design=design,
        rescue_generator=rescue_generator,
        reporting_generator=reporting_generator,
        poisson_generator=poisson_generator)
    total_out, polygon_out = total_log.clone(), polygon_log.clone()
    changed_total = result.total_increment > 0
    changed_polygon = result.polygon_increment > 0
    new_total = torch.logaddexp(
        total_log.to(torch.float64), result.total_increment.to(torch.float64).log())
    new_polygon = torch.logaddexp(
        polygon_log.to(torch.float64),
        result.polygon_increment.to(torch.float64).log())
    total_out[changed_total] = new_total.to(total_log.dtype)[changed_total]
    polygon_out[changed_polygon] = new_polygon.to(polygon_log.dtype)[changed_polygon]
    return polygon_out, total_out, result
