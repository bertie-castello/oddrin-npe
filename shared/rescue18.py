"""Phase 18: design-linked one-death rescue for base-zero events.

The earlier zero-hurdle established an identifiable shortage of non-zero
events, but it assigned a rescued death to one reporting polygon.  ODDRIN's
polygons overlap and nest, so a scientifically coherent occurrence mechanism
must instead act on the common cell field and then reaggregate every polygon.

This module is deliberately only a bounded simulator-screen primitive.  For a
base event with zero deaths,

    P(rescue event e | p0) = 1 - (1 - p0) ** s_e,

where ``p0`` is the rescue probability for a median-design event and ``s_e``
is frozen before outcomes are considered.  The event score is a log-compressed
reference fatality opportunity:

    r_ej = round(pop_ej) * P(at least one reference-fatal hazard at cell j)
    s_e  = min(3, log(1 + sum_j r_ej) / median_train(log(1 + sum_j r_ej))).

The reference probability uses the project's immutable ``THETA_REF``
fragility location/scale and the existing MMI threshold.  It is therefore a
design/simulator quantity, not a fitted outcome feature.  Conditional on a
rescue, exactly one cell is drawn proportional to ``r_ej``.  Its one-hot count
is added to the event total and to *all* original polygons containing that
cell.  Thus nested/overlapping polygons see the same death and true polygon
partitions conserve the event increment exactly.

The model is bit-exact at ``p0=0`` and leaves every positive base event
unchanged.  It cannot alter an upper tail by more than one death.  Occurrence
and allocation use separate local RNG streams and never mutate PyTorch's
global RNG.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import torch

from .config import LOG_OFFSET, MMI_THRESHOLD, THETA_REF


P0_ALPHA = 1.0
P0_BETA = 4.0
P0_SCREEN_MAX = 0.8
EVENT_SCORE_CAP = 3.0
REFERENCE_MU = float(THETA_REF[2])
REFERENCE_KAPPA = float(THETA_REF[3])
DESIGN_RULE = "phase18_reference_opportunity_logmedian_cap3_v1"


def _tensor_sha(value: torch.Tensor) -> str:
    array = value.detach().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def _reference_cell_opportunity(event) -> torch.Tensor:
    """Design-only expected reference fatalities for every exposed cell."""

    mmi = event.haz_mmi.detach().cpu().to(torch.float64)
    valid = torch.isfinite(mmi) & (mmi >= MMI_THRESHOLD)
    z = (torch.nan_to_num(mmi, nan=0.0) - REFERENCE_MU) / REFERENCE_KAPPA
    per_hazard = torch.where(valid, torch.special.ndtr(z), torch.zeros_like(z))
    at_least_one = 1.0 - torch.prod(1.0 - per_hazard, dim=1)
    population = event.pop.detach().cpu().to(torch.float64).round().clamp_min(0)
    opportunity = population * at_least_one
    if not bool(torch.isfinite(opportunity).all()):
        raise ValueError(f"non-finite reference opportunity for {event.name}")
    if float(opportunity.sum()) <= 0:
        raise ValueError(f"zero reference opportunity for {event.name}")
    return opportunity


def _train_log_opportunity_median(events) -> float:
    values = [
        math.log1p(float(_reference_cell_opportunity(event).sum()))
        for event in events if event.flag == "Train"
    ]
    if not values:
        raise ValueError("Phase18 requires at least one training event")
    result = float(torch.tensor(values, dtype=torch.float64).median())
    if not math.isfinite(result) or result <= 0:
        raise ValueError("invalid training-design opportunity normalizer")
    return result


@dataclass(frozen=True)
class RescueDesign:
    subset: str
    event_names: tuple[str, ...]
    event_scores: torch.Tensor
    raw_opportunity: torch.Tensor
    cell_probabilities: tuple[torch.Tensor, ...]
    polygon_membership: tuple[torch.Tensor, ...]
    polygon_offsets: torch.Tensor
    nonempty_polygon: torch.Tensor
    polygon_event_index: torch.Tensor
    score_bin: torch.Tensor
    train_log_opportunity_median: float

    @property
    def n_events(self) -> int:
        return len(self.event_names)

    @property
    def n_polygons(self) -> int:
        return int(self.polygon_offsets[-1]) if len(self.polygon_offsets) else 0

    @property
    def digest(self) -> str:
        digest = hashlib.sha256()
        digest.update(DESIGN_RULE.encode("ascii"))
        digest.update(self.subset.encode("ascii"))
        digest.update(repr(self.train_log_opportunity_median).encode("ascii"))
        for name in self.event_names:
            digest.update(name.encode("utf-8"))
        for value in (
                self.event_scores, self.raw_opportunity, self.polygon_offsets,
                self.nonempty_polygon, self.polygon_event_index,
                self.score_bin):
            digest.update(_tensor_sha(value).encode("ascii"))
        for probability, membership in zip(
                self.cell_probabilities, self.polygon_membership):
            digest.update(_tensor_sha(probability).encode("ascii"))
            digest.update(_tensor_sha(membership).encode("ascii"))
        return digest.hexdigest()

    def metadata(self) -> dict:
        score = self.event_scores.to(torch.float64)
        raw = self.raw_opportunity.to(torch.float64)
        return {
            "rule": DESIGN_RULE,
            "subset": self.subset,
            "reference_mu": REFERENCE_MU,
            "reference_kappa": REFERENCE_KAPPA,
            "mmi_threshold": MMI_THRESHOLD,
            "score_cap": EVENT_SCORE_CAP,
            "train_log_opportunity_median": self.train_log_opportunity_median,
            "n_events": self.n_events,
            "n_polygons": self.n_polygons,
            "n_nonempty_polygons": int(self.nonempty_polygon.sum()),
            "score_min": float(score.min()),
            "score_median": float(score.median()),
            "score_max": float(score.max()),
            "raw_opportunity_min": float(raw.min()),
            "raw_opportunity_median": float(raw.median()),
            "raw_opportunity_max": float(raw.max()),
            "design_sha256": self.digest,
            "uses_observed_outcomes": False,
        }


def build_rescue_design(events, subset: str = "Train") -> RescueDesign:
    """Build the frozen common-cell rescue mapping for a simulator subset."""

    if subset not in {"Train", "Test", "All"}:
        raise ValueError("subset must be Train, Test, or All")
    normalizer = _train_log_opportunity_median(events)
    selected = [event for event in events
                if subset == "All" or event.flag == subset]
    if not selected:
        raise ValueError(f"no events in subset {subset}")

    names, scores, raw_values = [], [], []
    probabilities, memberships = [], []
    offsets = [0]
    nonempty, polygon_event = [], []
    for event_position, event in enumerate(selected):
        opportunity = _reference_cell_opportunity(event)
        raw = float(opportunity.sum())
        probabilities.append(opportunity / raw)
        matrix = event.polygon_matrix().to_dense().detach().cpu().to(torch.uint8)
        if matrix.shape != (event.n_poly, event.n_cells):
            raise ValueError(f"polygon matrix shape mismatch for {event.name}")
        if not bool(torch.all((matrix == 0) | (matrix == 1))):
            raise ValueError(f"non-binary polygon matrix for {event.name}")
        memberships.append(matrix)
        names.append(event.name)
        raw_values.append(raw)
        scores.append(min(EVENT_SCORE_CAP, math.log1p(raw) / normalizer))
        offsets.append(offsets[-1] + event.n_poly)
        nonempty.extend([len(index) > 0 for index in event.poly_cell_idx])
        polygon_event.extend([event_position] * event.n_poly)

    event_scores = torch.tensor(scores, dtype=torch.float64)
    # Quantile bins are fixed from train design only.  They are summary strata,
    # not fitted parameters; bucketize remains deterministic under tied scores.
    train_scores = []
    for event in events:
        if event.flag == "Train":
            raw = float(_reference_cell_opportunity(event).sum())
            train_scores.append(min(
                EVENT_SCORE_CAP, math.log1p(raw) / normalizer))
    cuts = torch.quantile(torch.tensor(train_scores, dtype=torch.float64),
                          torch.tensor([.25, .5, .75], dtype=torch.float64))
    score_bin = torch.bucketize(event_scores, cuts)
    return RescueDesign(
        subset=subset,
        event_names=tuple(names),
        event_scores=event_scores,
        raw_opportunity=torch.tensor(raw_values, dtype=torch.float64),
        cell_probabilities=tuple(probabilities),
        polygon_membership=tuple(memberships),
        polygon_offsets=torch.tensor(offsets, dtype=torch.long),
        nonempty_polygon=torch.tensor(nonempty, dtype=torch.bool),
        polygon_event_index=torch.tensor(polygon_event, dtype=torch.long),
        score_bin=score_bin,
        train_log_opportunity_median=normalizer,
    )


def _normalise_p0(p0, n_rows: int, dtype: torch.dtype) -> torch.Tensor:
    value = torch.as_tensor(p0, dtype=dtype, device="cpu")
    if value.ndim == 0:
        value = value.expand(n_rows)
    elif value.ndim == 2 and value.shape[1] == 1:
        value = value[:, 0]
    if value.shape != (n_rows,):
        raise ValueError(f"p0 must be scalar, ({n_rows},), or ({n_rows},1)")
    if not bool(torch.isfinite(value).all()):
        raise ValueError("p0 must be finite")
    if not bool(((value >= 0) & (value <= 1)).all()):
        raise ValueError("p0 must lie in [0,1]")
    return value


def rescue_probability(p0: torch.Tensor, event_scores: torch.Tensor) -> torch.Tensor:
    """Stable B x E design-linked occurrence probabilities."""

    p0 = p0.to(torch.float64)
    score = event_scores.to(torch.float64)
    if bool((p0 == 1).any()):
        # log1p(-1) is intentionally -inf; exp(-inf)=0 gives probability one.
        log_survival = torch.log1p(-p0)[:, None] * score[None, :]
    else:
        log_survival = torch.log1p(-p0)[:, None] * score[None, :]
    return -torch.expm1(log_survival)


@dataclass(frozen=True)
class RescueResult:
    total: torch.Tensor
    polygons: torch.Tensor
    injected: torch.Tensor
    chosen_cell: torch.Tensor
    polygon_increment: torch.Tensor


def apply_rescue_counts(
        total: torch.Tensor, polygons: torch.Tensor, p0,
        design: RescueDesign, *, occurrence_generator: torch.Generator,
        allocation_generator: torch.Generator,
) -> RescueResult:
    """Apply one-death rescue on raw count-scale CPU tensors.

    At an injected event, ``polygon_increment`` is exactly the membership
    vector of the sampled cell.  This is the observable projection of adding a
    one-hot cell field and is sufficient to prove common-field conservation.
    """

    if total.ndim != 2 or polygons.ndim != 2:
        raise ValueError("total and polygons must be two-dimensional")
    if total.device.type != "cpu" or polygons.device.type != "cpu":
        raise ValueError("Phase18 post-hoc rescue expects CPU bank tensors")
    if len(total) != len(polygons):
        raise ValueError("total and polygon row counts differ")
    if total.shape[1] != design.n_events:
        raise ValueError("total event axis does not match rescue design")
    if polygons.shape[1] != design.n_polygons:
        raise ValueError("polygon axis does not match rescue design")
    for label, value in (("total", total), ("polygons", polygons)):
        if not bool(torch.isfinite(value).all()) or bool((value < 0).any()):
            raise ValueError(f"{label} counts must be finite and non-negative")
        if not torch.equal(value, value.round()):
            raise ValueError(f"{label} inputs must be integer-valued counts")

    p = _normalise_p0(p0, len(total), total.dtype)
    if not bool((p > 0).any()):
        # Exact null: bit-identical values and neither private stream advances.
        return RescueResult(
            total=total.clone(), polygons=polygons.clone(),
            injected=torch.zeros_like(total, dtype=torch.bool),
            chosen_cell=torch.full_like(total, -1, dtype=torch.long),
            polygon_increment=torch.zeros_like(polygons))

    probability = rescue_probability(p, design.event_scores).to(total.dtype)
    uniform = torch.rand(total.shape, dtype=total.dtype,
                         generator=occurrence_generator)
    injected = (total == 0) & (uniform < probability)
    total_aug = total.clone()
    polygon_aug = polygons.clone()
    total_aug.add_(injected.to(total.dtype))
    chosen = torch.empty_like(total, dtype=torch.long)
    polygon_increment = torch.zeros_like(polygons)

    for event in range(design.n_events):
        # Draw for every row, not only injected rows.  Resetting the allocation
        # seed across a p0 ladder therefore gives the same potential cell at
        # every rung and makes the intervention nested under common uniforms.
        cell = torch.multinomial(
            design.cell_probabilities[event].to(torch.float64), len(total),
            replacement=True, generator=allocation_generator)
        chosen[:, event] = cell
        lo = int(design.polygon_offsets[event])
        hi = int(design.polygon_offsets[event + 1])
        if hi > lo:
            membership = design.polygon_membership[event][:, cell].T.to(
                polygons.dtype)
            delta = membership * injected[:, event:event + 1].to(polygons.dtype)
            polygon_increment[:, lo:hi] = delta
            polygon_aug[:, lo:hi].add_(delta)

    return RescueResult(total_aug, polygon_aug, injected, chosen,
                        polygon_increment)


def counts_from_log(value: torch.Tensor) -> torch.Tensor:
    """Losslessly recover the integer counts stored as log(count+10)."""

    return (value.to(torch.float64).exp() - LOG_OFFSET).clamp_min(0).round()


def augment_log_counts(
        total_log: torch.Tensor, polygon_log: torch.Tensor, p0,
        design: RescueDesign, *, occurrence_seed: int, allocation_seed: int,
) -> tuple[torch.Tensor, torch.Tensor, RescueResult]:
    """Apply rescue while preserving every untouched stored float bit."""

    total = counts_from_log(total_log)
    polygons = counts_from_log(polygon_log)
    occurrence = torch.Generator(device="cpu").manual_seed(int(occurrence_seed))
    allocation = torch.Generator(device="cpu").manual_seed(int(allocation_seed))
    result = apply_rescue_counts(
        total, polygons, p0, design, occurrence_generator=occurrence,
        allocation_generator=allocation)
    total_aug = total_log.clone()
    polygon_aug = polygon_log.clone()
    total_aug[result.injected] = torch.log(
        result.total[result.injected].to(total_log.dtype) + LOG_OFFSET)
    changed_polygon = result.polygon_increment > 0
    polygon_aug[changed_polygon] = torch.log(
        result.polygons[changed_polygon].to(polygon_log.dtype) + LOG_OFFSET)
    return total_aug, polygon_aug, result


def beta14_log_prob(p0: torch.Tensor) -> torch.Tensor:
    """Log density of the authorized follow-up prior p0 ~ Beta(1,4)."""

    value = torch.as_tensor(p0)
    ok = (value >= 0) & (value < 1)
    safe = value.clamp(torch.finfo(value.dtype).eps,
                       1 - torch.finfo(value.dtype).eps)
    logp = math.log(4.0) + 3.0 * torch.log1p(-safe)
    return torch.where(ok, logp, torch.full_like(logp, -torch.inf))

