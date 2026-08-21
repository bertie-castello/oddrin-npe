"""Phase 28: positive-count polygon reporting dispersion on Student-t ODDRIN.

This is an isolated replacement for the unfinished Phase 9 ``polyerr``
experiment.  A structurally non-empty polygon with latent count ``y`` is
reported as

``y_rep = 0`` if ``y = 0`` and otherwise
``max(1, round(y * exp(-s**2/2 + s*z)))``, ``z ~ N(0,1)``.

The lognormal factor has mean one before integer rounding.  The channel is
therefore a two-sided positive-count dispersion mechanism: it cannot create a
death in a simulated zero polygon and cannot turn a positive count into zero.
``s=0`` is an exact count-space null.  Counts are converted to int64 *before*
the reporting operation; cached float32 log counts are deliberately not
accepted or inverted.

Scientific scope
----------------
Polygon records and event totals are treated as separate reporting products.
The event total is left unchanged.  This is not a cell-level reallocation or a
conservation model: independently perturbing overlapping/nested administrative
records can break child<=parent or duplicate-polygon equality.  The associated
design object enumerates those relations so every screen must quantify the
breakage rather than silently claiming a physical partition.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math

import torch

from .robust_sim import NU_MAX, NU_MIN, StudentTPrior, StudentTSimulator


S_MAX = 1.0
N_PARAMS = 14
MAX_EXACT_FLOAT64_INTEGER = 2 ** 53


def _tensor_sha(value: torch.Tensor) -> str:
    tensor = torch.as_tensor(value).detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode("ascii"))
    digest.update(json.dumps(list(tensor.shape)).encode("ascii"))
    digest.update(memoryview(tensor.numpy()).cast("B"))
    return digest.hexdigest()


class PositivePolygonReportingPrior:
    """Frozen 13-dimensional Student-t prior plus ``s ~ U(0, 1)``."""

    def __init__(self):
        self.base = StudentTPrior()

    def sample(self, n: int, *, reporting_generator=None) -> torch.Tensor:
        if n < 0:
            raise ValueError("n must be non-negative")
        s = torch.rand(n, 1, generator=reporting_generator) * S_MAX
        return torch.cat((self.base.sample(n), s), dim=1)

    def within_support(self, theta: torch.Tensor) -> torch.Tensor:
        if theta.ndim == 1:
            theta = theta[None, :]
        if theta.ndim != 2 or theta.shape[1] != N_PARAMS:
            raise ValueError("Phase28 theta must have 14 columns")
        base_ok = self.base.base.within_support(theta[:, :12])
        return (base_ok
                & (theta[:, 12] >= NU_MIN) & (theta[:, 12] <= NU_MAX)
                & (theta[:, 13] >= 0) & (theta[:, 13] <= S_MAX))

    def log_prob(self, theta: torch.Tensor) -> torch.Tensor:
        if theta.ndim == 1:
            theta = theta[None, :]
        ok = self.within_support(theta)
        value = self.base.log_prob(theta[:, :13]) - math.log(S_MAX)
        return torch.where(ok, value, torch.full_like(value, -torch.inf))


def canonical_int_counts(value: torch.Tensor) -> torch.Tensor:
    """Validate raw non-negative integer counts and return CPU int64.

    This function intentionally rejects log counts.  Floating input is allowed
    only for the existing simulator's raw count API and must already be exactly
    integral and within float64's exact-integer range.
    """

    value = torch.as_tensor(value).detach().cpu()
    if value.ndim != 2:
        raise ValueError("raw counts must be a two-dimensional matrix")
    if not bool(torch.isfinite(value).all()):
        raise ValueError("raw counts must be finite")
    if bool((value < 0).any()):
        raise ValueError("raw counts must be non-negative")
    if value.is_floating_point():
        if not bool(torch.equal(value, torch.round(value))):
            raise ValueError("floating raw counts must be exactly integral")
        if bool((value.to(torch.float64) > MAX_EXACT_FLOAT64_INTEGER).any()):
            raise OverflowError("floating raw count exceeds exact float64 integer range")
    return value.to(torch.int64)


def _normalise_scale(scale, rows: int) -> torch.Tensor:
    value = torch.as_tensor(scale, dtype=torch.float64, device="cpu")
    if value.ndim == 0:
        value = value.expand(rows)
    elif value.ndim == 2 and value.shape[1] == 1:
        value = value[:, 0]
    if value.shape != (rows,):
        raise ValueError(f"reporting scale must be scalar, ({rows},), or ({rows},1)")
    if not bool(torch.isfinite(value).all()):
        raise ValueError("reporting scale must be finite")
    if not bool(((value >= 0) & (value <= S_MAX)).all()):
        raise ValueError(f"reporting scale must lie in [0,{S_MAX}]")
    return value


@dataclass(frozen=True)
class ReportingResult:
    polygons: torch.Tensor
    changed: torch.Tensor
    positive_input: torch.Tensor


def apply_positive_polygon_reporting(
        polygons: torch.Tensor, scale, structural_empty: torch.Tensor, *,
        generator: torch.Generator | None = None,
        standard_normal: torch.Tensor | None = None,
) -> ReportingResult:
    """Apply the count-safe zero-preserving reporting channel.

    Exactly one of ``generator`` and ``standard_normal`` may be supplied.
    ``standard_normal`` is exposed for common-random-number mechanism ladders.
    At an all-null scale no random number is consumed.
    """

    if generator is not None and standard_normal is not None:
        raise ValueError("supply generator or standard_normal, not both")
    counts = canonical_int_counts(polygons)
    rows, columns = counts.shape
    empty = torch.as_tensor(structural_empty, dtype=torch.bool, device="cpu")
    if empty.shape != (columns,):
        raise ValueError("structural-empty mask does not match polygon axis")
    if bool((counts[:, empty] != 0).any()):
        raise ValueError("structurally empty polygons must have zero raw count")
    s = _normalise_scale(scale, rows)
    out = counts.clone()
    active = torch.where(s > 0)[0]
    positive = counts > 0
    if len(active) == 0:
        return ReportingResult(out, torch.zeros_like(out, dtype=torch.bool), positive)

    if standard_normal is None:
        z = torch.randn((len(active), columns), dtype=torch.float64,
                        generator=generator)
    else:
        supplied = torch.as_tensor(
            standard_normal, dtype=torch.float64, device="cpu")
        if supplied.shape != (rows, columns):
            raise ValueError("standard-normal matrix does not match count matrix")
        if not bool(torch.isfinite(supplied).all()):
            raise ValueError("standard normals must be finite")
        z = supplied[active]

    sa = s[active, None]
    factor = torch.exp(-0.5 * sa.square() + sa * z)
    source = counts[active].to(torch.float64)
    product = source * factor
    int64_max = float(torch.iinfo(torch.int64).max)
    if not bool(torch.isfinite(product).all()) or bool((product > int64_max).any()):
        raise OverflowError("reported count exceeds finite int64 range")
    reported = torch.round(product).clamp_min(1).to(torch.int64)
    reported[source == 0] = 0
    reported[:, empty] = 0
    out[active] = reported
    return ReportingResult(out, out != counts, positive)


@dataclass(frozen=True)
class PolygonReportingDesign:
    subset: str
    event_names: tuple[str, ...]
    polygon_event_index: torch.Tensor
    structural_empty: torch.Tensor
    nested_child: torch.Tensor
    nested_parent: torch.Tensor
    duplicate_left: torch.Tensor
    duplicate_right: torch.Tensor
    partial_overlap_left: torch.Tensor
    partial_overlap_right: torch.Tensor

    @property
    def n_events(self) -> int:
        return len(self.event_names)

    @property
    def n_polygons(self) -> int:
        return len(self.polygon_event_index)

    @property
    def digest(self) -> str:
        digest = hashlib.sha256()
        digest.update(b"phase28-independent-positive-polygon-reporting-v1")
        digest.update(self.subset.encode("ascii"))
        for name in self.event_names:
            digest.update(name.encode("utf-8"))
        for value in (
                self.polygon_event_index, self.structural_empty,
                self.nested_child, self.nested_parent,
                self.duplicate_left, self.duplicate_right,
                self.partial_overlap_left, self.partial_overlap_right):
            digest.update(_tensor_sha(value).encode("ascii"))
        return digest.hexdigest()

    def metadata(self) -> dict:
        return {
            "subset": self.subset,
            "n_events": self.n_events,
            "n_polygons": self.n_polygons,
            "n_structurally_empty": int(self.structural_empty.sum()),
            "n_nested_pairs": len(self.nested_child),
            "n_duplicate_pairs": len(self.duplicate_left),
            "n_partial_overlap_pairs": len(self.partial_overlap_left),
            "design_sha256": self.digest,
            "uses_observed_outcomes": False,
            "claim": (
                "administrative polygon records are separate reporting products; "
                "event totals remain the independent simulator total"),
            "claims_excluded": [
                "polygon records form an event partition",
                "reported polygons sum to the event total",
                "independent factors preserve nested administrative consistency",
                "the channel is a physical cell-level mortality reallocation",
            ],
        }


def build_polygon_reporting_design(events, subset: str = "Train") \
        -> PolygonReportingDesign:
    """Enumerate structural empties and within-event overlap relations."""

    if subset not in {"Train", "Test", "All"}:
        raise ValueError("subset must be Train, Test, or All")
    selected = [event for event in events
                if subset == "All" or event.flag == subset]
    if not selected:
        raise ValueError(f"no events in subset {subset}")
    event_index, empties = [], []
    nested, duplicate, partial = [], [], []
    offset = 0
    for event_position, event in enumerate(selected):
        sets = [frozenset(torch.as_tensor(index).tolist())
                for index in event.poly_cell_idx]
        event_index.extend([event_position] * len(sets))
        empties.extend(len(value) == 0 for value in sets)
        for left in range(len(sets)):
            if not sets[left]:
                continue
            for right in range(left + 1, len(sets)):
                if not sets[right]:
                    continue
                a, b = sets[left], sets[right]
                if a == b:
                    duplicate.append((offset + left, offset + right))
                elif a < b:
                    nested.append((offset + left, offset + right))
                elif b < a:
                    nested.append((offset + right, offset + left))
                elif a.intersection(b):
                    partial.append((offset + left, offset + right))
        offset += len(sets)

    def columns(pairs, column):
        return torch.tensor([pair[column] for pair in pairs], dtype=torch.long)

    return PolygonReportingDesign(
        subset=subset, event_names=tuple(event.name for event in selected),
        polygon_event_index=torch.tensor(event_index, dtype=torch.long),
        structural_empty=torch.tensor(empties, dtype=torch.bool),
        nested_child=columns(nested, 0), nested_parent=columns(nested, 1),
        duplicate_left=columns(duplicate, 0), duplicate_right=columns(duplicate, 1),
        partial_overlap_left=columns(partial, 0),
        partial_overlap_right=columns(partial, 1),
    )


def relation_diagnostics(polygons: torch.Tensor,
                         design: PolygonReportingDesign) -> dict[str, torch.Tensor]:
    """Per-row nesting/duplicate inconsistencies induced by reporting."""

    counts = canonical_int_counts(polygons)
    if counts.shape[1] != design.n_polygons:
        raise ValueError("polygon count axis does not match reporting design")
    rows = counts.shape[0]
    if len(design.nested_child):
        child = counts[:, design.nested_child]
        parent = counts[:, design.nested_parent]
        violation = child > parent
        nesting_rate = violation.to(torch.float64).mean(1)
        nesting_excess = (child - parent).clamp_min(0).to(torch.float64).mean(1)
    else:
        nesting_rate = torch.zeros(rows, dtype=torch.float64)
        nesting_excess = torch.zeros(rows, dtype=torch.float64)
    if len(design.duplicate_left):
        left = counts[:, design.duplicate_left]
        right = counts[:, design.duplicate_right]
        duplicate_rate = (left != right).to(torch.float64).mean(1)
        duplicate_absdiff = (left - right).abs().to(torch.float64).mean(1)
    else:
        duplicate_rate = torch.zeros(rows, dtype=torch.float64)
        duplicate_absdiff = torch.zeros(rows, dtype=torch.float64)
    return {
        "nesting_violation_rate": nesting_rate,
        "nesting_mean_excess": nesting_excess,
        "duplicate_disagreement_rate": duplicate_rate,
        "duplicate_mean_absdiff": duplicate_absdiff,
    }


class PositivePolygonReportingStudentSimulator:
    """Fresh-count Student-t simulator plus the isolated reporting channel."""

    def __init__(self, events, device: str = "cpu"):
        self.base = StudentTSimulator(events, device=device)
        self.events = events
        self.designs: dict[str, PolygonReportingDesign] = {}

    def design(self, subset: str) -> PolygonReportingDesign:
        if subset not in self.designs:
            self.designs[subset] = build_polygon_reporting_design(
                self.events, subset)
        return self.designs[subset]

    def simulate_counts(self, theta: torch.Tensor, subset: str = "Train", *,
                        base_seed: int, reporting_seed: int) -> dict:
        if theta.ndim == 1:
            theta = theta[None, :]
        if theta.ndim != 2 or theta.shape[1] != N_PARAMS:
            raise ValueError("Phase28 simulator requires 14-column theta")
        base = self.base.simulate(theta[:, :13], subset=subset,
                                  seed=base_seed, log_scale=False)
        total = canonical_int_counts(base["total"])
        polygon = canonical_int_counts(base["poly"])
        generator = torch.Generator(device="cpu").manual_seed(reporting_seed)
        result = apply_positive_polygon_reporting(
            polygon, theta[:, 13], self.design(subset).structural_empty,
            generator=generator)
        return {
            "total": total,
            "poly": result.polygons,
            "base_poly": polygon,
            "changed": result.changed,
            "event_index": base["event_index"],
        }

