"""Conservation-correct reporting dropout on a common cell-count field.

This is an isolated successor to the rejected polygon-count ZIPoly wrapper.
ODDRIN's polygon sets are not an additive event partition: some cells occur in
nested administrative polygons and a small fraction occur in no polygon.  A
polygon-level subtraction can therefore double-remove a cell from the event
total.  Here reporting dropout acts on *disjoint latent reporting groups* of
cells and both outputs are freshly aggregated from the resulting cell field::

    latent cell deaths -> group dropout -> reported cell deaths
                         |-> event total = sum over cells
                         `-> polygon p = sum over cells in p

Overlapping polygons see the same reported cell value.  Exact set nesting is
therefore monotone, and events whose polygons form a true partition satisfy
total == sum(polygons) in exact integer-count arithmetic.  Independent
float32 reductions can differ by last-place roundoff for extreme totals, so
the audit proves this identity after lossless float64 promotion of integer cell
counts and reports float32 roundoff separately.  Events with overlap/uncovered
cells retain their correct mapping identity rather than being falsely forced
into that equality.

Reporting groups use a fixed, design-only rule: the smallest (finest) polygon
containing a cell wins; uncovered cells form one event-rest group.  A group
with latent count K is suppressed with probability

    pi_drop / (1 + K / 1 death).

The one-death scale is preregistered and deliberately not configurable or
tuned.  Only ``pi_drop ~ Uniform(0, 0.8)`` is inferred.  The default model is a
one-parameter extension of the Student-t simulator and is exactly, bit-for-bit
nested in it at pi_drop=0.  Dropout uses a separate local RNG and cannot alter
the base simulator's stream.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import torch

from .config import (LAPLACE_SCALE, LOG_OFFSET, MMI_THRESHOLD, PARAM_NAMES,
                     UNIFORM_BOUNDS)
from .flows import ParamTransform
from .robust_sim import NU_MAX, NU_MIN, StudentTPrior, StudentTSimulator
from .simulator import MortalitySimulator


PI_DROP_MAX = 0.8
DROP_COUNT_SCALE = 1.0
REPORTING_RULE = "finest_disjoint_cell_groups_v1"
REPORTING_SEED = 74_021
REPORTING_SEED_OFFSET = 1_000_003

CELLREPORT_DIM = 14
CELLREPORT_PI_INDEX = 13
CELLREPORT_NAMES = PARAM_NAMES + ["nu", "pi_drop"]
CELLREPORT_BOUNDS = {
    **UNIFORM_BOUNDS,
    12: (NU_MIN, NU_MAX),
    CELLREPORT_PI_INDEX: (0.0, PI_DROP_MAX),
}


def _sha(value: torch.Tensor) -> str:
    data = value.detach().cpu().contiguous().numpy().tobytes()
    return hashlib.sha256(data).hexdigest()


def event_design_sha256(events) -> str:
    """Hash every simulator/mapping input while explicitly excluding outcomes."""
    h = hashlib.sha256()

    def update_tensor(label, value):
        tensor = torch.as_tensor(value).detach().cpu().contiguous()
        array = tensor.numpy()
        h.update(label.encode("utf-8"))
        h.update(array.dtype.str.encode("ascii"))
        h.update(str(tuple(array.shape)).encode("ascii"))
        h.update(array.tobytes())

    for position, event in enumerate(events):
        h.update((f"event:{position}:{event.event_id}:{event.name}:"
                  f"{event.flag}:{event.nrow}:{event.ncol}").encode("utf-8"))
        for label in (
                "pop", "covs", "haz_mmi", "night", "first_haz",
                "first_haz_night", "exposed_idx", "poly_empty"):
            update_tensor(label, getattr(event, label))
        h.update(f"n_polygon_sets:{len(event.poly_cell_idx)}".encode("ascii"))
        for polygon, cells in enumerate(event.poly_cell_idx):
            update_tensor(f"poly_cell_idx:{polygon}", cells)
    return h.hexdigest()


def finest_cell_groups(event) -> torch.Tensor:
    """Return one disjoint reporting-group index per exposed cell.

    Values ``0..P-1`` refer to an observed polygon and ``P`` is the uncovered
    event-rest group.  Smallest containing polygon wins, with polygon index as
    the deterministic tie-break.  Observed polygon aggregation continues to
    use the original sets; this assignment only defines correlated dropout.
    """
    group = torch.full((event.n_cells,), event.n_poly, dtype=torch.long)
    # Largest writes first; smallest writes last.  Reverse polygon index in
    # the key means the lower index writes last on equal sizes.
    order = sorted(range(event.n_poly),
                   key=lambda p: (-len(event.poly_cell_idx[p]), -p))
    for polygon in order:
        cells = torch.as_tensor(event.poly_cell_idx[polygon], dtype=torch.long)
        if len(cells):
            group[cells] = polygon
    return group


def nested_polygon_pairs(event) -> torch.Tensor:
    """Exact non-empty child,parent set-inclusion pairs for invariant checks."""
    sets = [set(torch.as_tensor(x).tolist()) for x in event.poly_cell_idx]
    pairs = []
    for child, child_set in enumerate(sets):
        if not child_set:
            continue
        for parent, parent_set in enumerate(sets):
            if child != parent and child_set < parent_set:
                pairs.append((child, parent))
    return (torch.tensor(pairs, dtype=torch.long) if pairs else
            torch.empty(0, 2, dtype=torch.long))


def mapping_record(events) -> dict:
    """Design-only provenance and coverage diagnostics for the fixed mapping."""
    groups, matrices = [], []
    n_cells = n_covered = n_overlap = n_rest = n_active = n_nested = 0
    partition_events = 0
    for event in events:
        group = finest_cell_groups(event)
        matrix = event.polygon_matrix().to_dense().to(torch.uint8)
        if not bool(torch.all((matrix == 0) | (matrix == 1))):
            raise ValueError(f"{event.name} polygon mapping is not binary")
        cover = matrix.sum(dim=0)
        groups.append(group)
        matrices.append(matrix.flatten())
        n_cells += event.n_cells
        n_covered += int((cover > 0).sum())
        n_overlap += int((cover > 1).sum())
        n_rest += int((group == event.n_poly).sum())
        n_active += int(torch.unique(group).numel())
        n_nested += len(nested_polygon_pairs(event))
        partition_events += int(bool(torch.all(cover == 1)))
    return {
        "rule": REPORTING_RULE,
        "n_events": len(events), "n_cells": n_cells,
        "covered_fraction": n_covered / max(n_cells, 1),
        "overlap_fraction": n_overlap / max(n_cells, 1),
        "uncovered_fraction": n_rest / max(n_cells, 1),
        "active_groups": n_active, "nested_polygon_pairs": n_nested,
        "partition_events": partition_events,
        "simulator_design_sha256_outcomes_excluded": event_design_sha256(events),
        "group_index_sha256": _sha(torch.cat(groups)),
        "polygon_mapping_sha256": _sha(torch.cat(matrices)),
    }


@dataclass
class DropoutResult:
    reported_cells: torch.Tensor
    total: torch.Tensor
    polygons: torch.Tensor
    removed_cells: torch.Tensor
    dropped_groups: torch.Tensor


def aggregate_after_group_dropout(
        deaths: torch.Tensor, pi_drop: torch.Tensor,
        group_index: torch.Tensor, polygon_matrix: torch.Tensor, *,
        generator: torch.Generator,
        count_scale: float = DROP_COUNT_SCALE,
        _known_all_pi_zero: bool | None = None,
        _pi_prevalidated: bool = False) -> DropoutResult:
    """Pure common-field dropout and aggregation primitive.

    ``deaths`` is ``(B,J)``, ``group_index`` is a disjoint ``(J,)`` mapping,
    and ``polygon_matrix`` is the original possibly overlapping ``(P,J)``
    binary map.  The local generator is the only RNG touched.
    """
    if deaths.ndim != 2 or group_index.shape != (deaths.shape[1],):
        raise ValueError("deaths/group_index shapes are inconsistent")
    if polygon_matrix.ndim != 2 or polygon_matrix.shape[1] != deaths.shape[1]:
        raise ValueError("polygon_matrix must have one column per cell")
    if count_scale != DROP_COUNT_SCALE:
        raise ValueError("dropout count scale is preregistered at one death")
    pi = torch.as_tensor(pi_drop, device=deaths.device,
                         dtype=deaths.dtype).flatten()
    if pi.shape != (deaths.shape[0],):
        raise ValueError("pi_drop must contain one value per simulation")
    if not _pi_prevalidated and not bool(torch.isfinite(pi).all()):
        raise ValueError("non-finite pi_drop")
    pi = pi.clamp(0.0, PI_DROP_MAX)
    group = group_index.to(deaths.device)
    matrix = polygon_matrix.to(device=deaths.device, dtype=deaths.dtype)
    # P polygon-labelled groups plus the event-rest group.  Using the fixed
    # design size avoids a device synchronization from ``int(group.max())``
    # for every event on CUDA; inactive groups simply retain zero count.
    n_groups = int(polygon_matrix.shape[0]) + 1

    # Exact null: no draw, no rounding and no RNG-state movement.
    all_pi_zero = (bool(_known_all_pi_zero)
                   if _known_all_pi_zero is not None
                   else not bool((pi > 0).any()))
    if all_pi_zero:
        reported = deaths
        dropped = torch.zeros(deaths.shape[0], n_groups, dtype=torch.bool,
                              device=deaths.device)
    else:
        group_count = torch.zeros(
            deaths.shape[0], n_groups, dtype=deaths.dtype,
            device=deaths.device)
        group_count.scatter_add_(1, group[None, :].expand(len(deaths), -1),
                                 deaths)
        probability = pi[:, None] / (1.0 + group_count / DROP_COUNT_SCALE)
        uniform = torch.rand(probability.shape, generator=generator,
                             device=deaths.device, dtype=deaths.dtype)
        dropped = (uniform < probability) & (group_count > 0)
        cell_drop = dropped.gather(1, group[None, :].expand(len(deaths), -1))
        reported = torch.where(cell_drop, torch.zeros_like(deaths), deaths)

    removed = deaths - reported
    total = reported.sum(dim=1)
    polygons = reported @ matrix.T
    return DropoutResult(reported, total, polygons, removed, dropped)


class CellReportingPrior:
    """Student-t base prior plus pi_drop ~ Uniform(0, 0.8)."""

    def __init__(self):
        self.base = StudentTPrior()

    def sample(self, n):
        pi = torch.rand(n, 1) * PI_DROP_MAX
        return torch.cat((self.base.sample(n), pi), dim=1)

    def log_prob(self, theta):
        if theta.ndim == 1:
            theta = theta[None, :]
        if theta.ndim != 2 or theta.shape[1] != CELLREPORT_DIM:
            raise ValueError(f"theta must have shape (B,{CELLREPORT_DIM})")
        lp = torch.zeros(theta.shape[0], device=theta.device, dtype=theta.dtype)
        for index in range(12):
            if index in UNIFORM_BOUNDS:
                lo, hi = UNIFORM_BOUNDS[index]
                inside = (theta[:, index] >= lo) & (theta[:, index] <= hi)
                term = torch.full_like(lp, -math.log(hi - lo))
                lp = lp + torch.where(inside, term,
                                      torch.full_like(lp, -torch.inf))
            else:
                lp = lp - theta[:, index].abs() / LAPLACE_SCALE \
                    - math.log(2.0 * LAPLACE_SCALE)
        for index, lo, hi in ((12, NU_MIN, NU_MAX),
                              (CELLREPORT_PI_INDEX, 0.0, PI_DROP_MAX)):
            inside = (theta[:, index] >= lo) & (theta[:, index] <= hi)
            term = torch.full_like(lp, -math.log(hi - lo))
            lp = lp + torch.where(inside, term,
                                  torch.full_like(lp, -torch.inf))
        return lp


class CellReportingStudentTSimulator(StudentTSimulator):
    """Student-t mortality plus finest-group cell-field reporting dropout."""

    PI_INDEX = CELLREPORT_PI_INDEX

    def __init__(self, events, *, reporting_seed=REPORTING_SEED, **kwargs):
        super().__init__(events, **kwargs)
        self.reporting_seed = int(reporting_seed)
        self._report_generator = torch.Generator(device=self.device)
        self._report_generator.manual_seed(self.reporting_seed)
        self._collect_audit = False
        self._audit_rows = []
        self._known_all_pi_zero = None
        for prep, event in zip(self._prep, events):
            prep["report_group"] = finest_cell_groups(event).to(self.device)
            prep["nested_pairs"] = nested_polygon_pairs(event).to(self.device)
            prep["coverage"] = prep["poly_mat"].sum(dim=0) \
                if prep["poly_mat"] is not None else torch.zeros(
                    event.n_cells, device=self.device)

    def reset_reporting_rng(self, seed=None):
        seed = self.reporting_seed if seed is None else int(seed)
        self._report_generator.manual_seed(seed)

    def simulate(self, theta, subset="Train", seed=None, log_scale=True, *,
                 reporting_seed=None, return_audit=False):
        if reporting_seed is not None:
            self.reset_reporting_rng(reporting_seed)
        elif seed is not None:
            self.reset_reporting_rng(int(seed) + REPORTING_SEED_OFFSET)
        self._collect_audit = bool(return_audit)
        self._audit_rows = []
        theta_input = torch.as_tensor(theta)
        if theta_input.ndim == 1:
            theta_input = theta_input[None, :]
        if theta_input.ndim != 2 or theta_input.shape[1] != CELLREPORT_DIM:
            raise ValueError(f"theta must have shape (B,{CELLREPORT_DIM})")
        if not bool(torch.isfinite(theta_input[:, self.PI_INDEX]).all()):
            raise ValueError("non-finite pi_drop")
        self._known_all_pi_zero = not bool(
            (theta_input[:, self.PI_INDEX] > 0).any())
        try:
            out = super().simulate(theta, subset=subset, seed=seed,
                                   log_scale=log_scale)
            if return_audit:
                out["audit"] = {
                    "schema": "cellreport_common_field_audit_v1",
                    "events_checked": len(self._audit_rows),
                    "all_common_field_equalities_exact": all(
                        row["common_field_exact"] for row in self._audit_rows),
                    "all_nested_pairs_monotone": all(
                        row["nested_monotone"] for row in self._audit_rows),
                    "all_partition_events_conserve": all(
                        row["partition_conserves"] for row in self._audit_rows),
                    "all_removal_balances_exact": all(
                        row["removal_balance_exact"] for row in self._audit_rows),
                    "all_cells_nonincreasing": all(
                        row["cells_nonincreasing"] for row in self._audit_rows),
                    "rows": self._audit_rows,
                }
            return out
        finally:
            self._collect_audit = False
            self._known_all_pi_zero = None

    def _simulate_event(self, i: int, theta: torch.Tensor):
        """Copy the base count kernel only until its single cell field exists."""
        event, prep = self.events[i], self._prep[i]
        batch = theta.shape[0]
        sigma, tau, mu, kappa = (theta[:, 0], theta[:, 1], theta[:, 2],
                                 theta[:, 3])
        beta_cov = theta[:, 4:9]
        b_night, b_first, b_nf = theta[:, 9], theta[:, 10], theta[:, 11]
        eps_event, xi = self._draw_errors(i, theta, sigma, tau)
        base = beta_cov @ prep["covs"].T + eps_event + xi
        night, first_haz = prep["night"], prep["first_haz"]
        inter = (night * first_haz if self.use_legacy_interaction
                 else prep["first_haz_night"])
        vuln_haz = (b_night[:, None] * night[None, :]
                    + b_first[:, None] * first_haz[None, :]
                    + b_nf[:, None] * inter[None, :]
                    + self._extra_vuln_haz(i, theta))
        remaining = prep["pop_rounded"].expand(batch, -1).clone()
        deaths = torch.zeros(batch, event.n_cells, dtype=self.dtype,
                             device=self.device)
        for hazard in range(event.n_haz):
            mmi, below = prep["haz_mmi"][hazard]
            valid = prep["haz_masks"][hazard]
            damage = (mmi[None, :] + base + vuln_haz[:, hazard:hazard + 1]
                      + self._extra_vuln_cell(i, theta, hazard, mmi))
            if self.apply_mmi_threshold:
                damage = torch.where(below[None, :],
                                     torch.zeros_like(damage), damage)
            probability = self._link_cdf(
                (damage - mu[:, None]) / kappa[:, None], theta)
            probability = torch.where(valid[None, :], probability,
                                      torch.zeros_like(probability)).clamp(0, 1)
            draw = torch.distributions.Binomial(
                total_count=remaining, probs=probability,
                validate_args=False).sample()
            deaths += draw
            remaining = (remaining - draw).clamp_min(0)

        result = aggregate_after_group_dropout(
            deaths, theta[:, self.PI_INDEX], prep["report_group"],
            prep["poly_mat"], generator=self._report_generator,
            _known_all_pi_zero=self._known_all_pi_zero,
            _pi_prevalidated=True)
        if self._collect_audit:
            common_total = bool(torch.equal(
                result.total, result.reported_cells.sum(dim=1)))
            common_poly = bool(torch.equal(
                result.polygons,
                result.reported_cells @ prep["poly_mat"].T))
            removed_total = result.removed_cells.sum(dim=1)
            removed_poly = result.removed_cells @ prep["poly_mat"].T
            removal_balance = (bool(torch.equal(
                deaths.sum(dim=1), result.total + removed_total))
                and bool(torch.equal(
                    deaths @ prep["poly_mat"].T,
                    result.polygons + removed_poly)))
            nonincreasing = bool(torch.all(
                (result.reported_cells >= 0)
                & (result.reported_cells <= deaths)))
            cells64 = result.reported_cells.to(torch.float64)
            total64 = cells64.sum(dim=1)
            polygons64 = cells64 @ prep["poly_mat"].to(torch.float64).T
            pairs = prep["nested_pairs"]
            monotone = (True if not len(pairs) else bool(torch.all(
                polygons64[:, pairs[:, 0]]
                <= polygons64[:, pairs[:, 1]])))
            monotone_float32 = (True if not len(pairs) else bool(torch.all(
                result.polygons[:, pairs[:, 0]]
                <= result.polygons[:, pairs[:, 1]])))
            partition = bool(torch.all(prep["coverage"] == 1))
            # Cell deaths are integer-valued but stored as float32 to preserve
            # exact nesting in the base simulator.  For very large events,
            # separately ordered float32 reductions can differ by an ulp even
            # when polygon sets are a true partition.  Float64 represents all
            # possible event counts here exactly, so this is an exact count
            # identity rather than a numerical tolerance.
            partition_ok = (not partition or bool(torch.equal(
                total64, polygons64.sum(dim=1))))
            partition_float32_roundoff = (
                0.0 if not partition else float(torch.max(torch.abs(
                    result.total - result.polygons.sum(dim=1)))))
            self._audit_rows.append({
                "event_index": int(i), "event_name": event.name,
                "common_field_exact": common_total and common_poly,
                "removal_balance_exact": removal_balance,
                "cells_nonincreasing": nonincreasing,
                "nested_pairs": int(len(pairs)),
                "nested_monotone": monotone,
                "nested_check_arithmetic": (
                    "exact float64 arithmetic on integer-valued cell counts"),
                "nested_float32_monotone": monotone_float32,
                "polygon_partition": partition,
                "partition_conserves": partition_ok,
                "partition_check_arithmetic": (
                    "exact float64 arithmetic on integer-valued cell counts"),
                "partition_float32_max_abs_roundoff": (
                    partition_float32_roundoff),
                "dropped_groups": int(result.dropped_groups.sum()),
                "removed_deaths": float(result.removed_cells.sum()),
            })
        return result.total, result.polygons


def null_equivalence(base, extension, theta_base, *, subset="Train", seed=7):
    """Bit-exact pi=0 check against the actual wrapped Student-t simulator."""
    theta_base = torch.as_tensor(theta_base).cpu()
    theta_null = torch.cat((theta_base, torch.zeros(len(theta_base), 1)), dim=1)
    base_out = base.simulate(theta_base, subset=subset, seed=seed)
    extension.reset_reporting_rng(int(seed) + REPORTING_SEED_OFFSET)
    report_state = extension._report_generator.get_state().clone()
    ext_out = extension.simulate(theta_null, subset=subset, seed=seed)
    return {
        "total_bit_exact": bool(torch.equal(base_out["total"], ext_out["total"])),
        "polygon_bit_exact": bool(torch.equal(base_out["poly"], ext_out["poly"])),
        "report_rng_unchanged": bool(torch.equal(
            report_state, extension._report_generator.get_state())),
        "seed": int(seed), "subset": subset, "n_theta": int(len(theta_base)),
    }


def self_test():
    """CPU-only pure invariant, separate-RNG, null, and nesting tests."""
    deaths = torch.tensor([[1., 2., 3., 4.], [4., 0., 2., 1.]])
    # p0={0,1}; p1={0,1,2} contains p0; p2={3}.  p1/p2 partition cells.
    matrix = torch.tensor([[1., 1., 0., 0.],
                           [1., 1., 1., 0.],
                           [0., 0., 0., 1.]])
    groups = torch.tensor([0, 0, 1, 2])
    global_before = torch.random.get_rng_state().clone()
    generator = torch.Generator().manual_seed(123)
    null_before = generator.get_state().clone()
    null = aggregate_after_group_dropout(
        deaths, torch.zeros(2), groups, matrix, generator=generator)
    assert torch.equal(null.reported_cells, deaths)
    assert torch.equal(null.total, deaths.sum(1))
    assert torch.equal(null.polygons, deaths @ matrix.T)
    assert torch.equal(null_before, generator.get_state())
    assert torch.equal(global_before, torch.random.get_rng_state())

    def run():
        return aggregate_after_group_dropout(
            deaths, torch.tensor([0.8, 0.8]), groups, matrix,
            generator=torch.Generator().manual_seed(991))
    one, two = run(), run()
    assert torch.equal(one.reported_cells, two.reported_cells)
    assert torch.equal(one.total, one.reported_cells.sum(1))
    assert torch.equal(one.polygons, one.reported_cells @ matrix.T)
    assert bool(torch.all(one.polygons[:, 0] <= one.polygons[:, 1]))
    assert torch.equal(one.total, one.polygons[:, 1] + one.polygons[:, 2])
    assert torch.equal(global_before, torch.random.get_rng_state())
    assert DROP_COUNT_SCALE == 1.0 and REPORTING_RULE.endswith("_v1")
    return {
        "status": "PASS", "pi0_bit_exact_and_no_rng_draw": True,
        "report_rng_repeatable_and_separate": True,
        "common_field_aggregation_exact": True,
        "nested_polygons_monotone": True,
        "partition_conservation_exact": True,
    }


def transform():
    return ParamTransform(CELLREPORT_DIM, CELLREPORT_BOUNDS)
