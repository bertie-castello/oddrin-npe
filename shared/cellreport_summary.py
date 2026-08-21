"""Identifiability refinement for conservation-correct cell reporting.

This module is intentionally isolated from :mod:`npe_oddrin.cellreport`.
It retains the same common cell-count field and finest-disjoint reporting
groups, but fixes the count scale at five deaths and exposes a small set of
interpretable low-count summaries to the posterior network.

The fixed production channel is

    P(drop group | K, pi) = pi / (1 + K / 5 deaths).

Five deaths is not an outcome-fitted parameter.  It is selected by the paired
simulation-only Phase-14b pilot and then frozen before any real held-out
outcomes are made accessible.  The summaries are deterministic functions of
the existing event/polygon observations; they do not reweight the likelihood
or simulator outcomes.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .cellreport import (
    CELLREPORT_BOUNDS, CELLREPORT_DIM, CELLREPORT_PI_INDEX, DropoutResult,
    PI_DROP_MAX, REPORTING_SEED, CellReportingPrior,
    CellReportingStudentTSimulator,
)
from .config import LOG_OFFSET
from .embedding import HierarchicalEmbedding
from .flows import ParamTransform


FIXED_COUNT_SCALE = 5.0
PILOT_CANDIDATE_SCALES = (1.0, 3.0, 5.0, 10.0)
SUMMARY_NAMES = (
    "event_zero_share_logit",
    "event_exactly_one_share_logit",
    "event_1_to_5_share_logit",
    "nonempty_polygon_zero_share_logit",
    "nonempty_polygon_exactly_one_share_logit",
    "nonempty_polygon_1_to_5_share_logit",
)
N_REPORTING_SUMMARIES = len(SUMMARY_NAMES)
SUMMARY_SCHEMA = "phase14b_train_low_count_summaries_v1"


def aggregate_after_scaled_group_dropout(
        deaths: torch.Tensor, pi_drop: torch.Tensor,
        group_index: torch.Tensor, polygon_matrix: torch.Tensor, *,
        generator: torch.Generator, count_scale: float,
        known_all_pi_zero: bool | None = None) -> DropoutResult:
    """Apply fixed-scale dropout and aggregate from one common cell field.

    ``count_scale`` is exposed here only for the outcome-blind paired pilot.
    Production constructs :class:`ScaledCellReportingStudentTSimulator` with
    exactly :data:`FIXED_COUNT_SCALE` and the driver rejects any other value.
    """
    if deaths.ndim != 2 or group_index.shape != (deaths.shape[1],):
        raise ValueError("deaths/group_index shapes are inconsistent")
    if polygon_matrix.ndim != 2 or polygon_matrix.shape[1] != deaths.shape[1]:
        raise ValueError("polygon_matrix must have one column per cell")
    scale = float(count_scale)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("count_scale must be finite and positive")
    pi = torch.as_tensor(pi_drop, device=deaths.device,
                         dtype=deaths.dtype).flatten()
    if pi.shape != (deaths.shape[0],) or not bool(torch.isfinite(pi).all()):
        raise ValueError("pi_drop must be finite with one value per simulation")
    pi = pi.clamp(0.0, PI_DROP_MAX)
    group = group_index.to(deaths.device)
    matrix = polygon_matrix.to(device=deaths.device, dtype=deaths.dtype)
    n_groups = int(polygon_matrix.shape[0]) + 1

    all_zero = (bool(known_all_pi_zero) if known_all_pi_zero is not None
                else not bool((pi > 0).any()))
    if all_zero:
        reported = deaths
        dropped = torch.zeros(len(deaths), n_groups, dtype=torch.bool,
                              device=deaths.device)
    else:
        group_count = torch.zeros(len(deaths), n_groups, dtype=deaths.dtype,
                                  device=deaths.device)
        group_count.scatter_add_(
            1, group[None, :].expand(len(deaths), -1), deaths)
        probability = pi[:, None] / (1.0 + group_count / scale)
        uniform = torch.rand(probability.shape, generator=generator,
                             device=deaths.device, dtype=deaths.dtype)
        dropped = (uniform < probability) & (group_count > 0)
        cell_drop = dropped.gather(
            1, group[None, :].expand(len(deaths), -1))
        reported = torch.where(cell_drop, torch.zeros_like(deaths), deaths)

    removed = deaths - reported
    return DropoutResult(
        reported_cells=reported,
        total=reported.sum(1),
        polygons=reported @ matrix.T,
        removed_cells=removed,
        dropped_groups=dropped,
    )


class ScaledCellReportingStudentTSimulator(CellReportingStudentTSimulator):
    """Phase14 common-field simulator with an explicit fixed count scale."""

    def __init__(self, events, *, count_scale=FIXED_COUNT_SCALE,
                 reporting_seed=REPORTING_SEED, pilot_mode=False, **kwargs):
        scale = float(count_scale)
        if not pilot_mode and scale != FIXED_COUNT_SCALE:
            raise ValueError(
                f"production count scale is frozen at {FIXED_COUNT_SCALE:g}")
        if scale not in PILOT_CANDIDATE_SCALES:
            raise ValueError("scale is outside the preregistered pilot grid")
        self.count_scale = scale
        self.pilot_mode = bool(pilot_mode)
        super().__init__(events, reporting_seed=reporting_seed, **kwargs)

    def _simulate_event(self, i: int, theta: torch.Tensor):
        """Generate one cell field, apply dropout, and reaggregate it."""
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

        result = aggregate_after_scaled_group_dropout(
            deaths, theta[:, self.PI_INDEX], prep["report_group"],
            prep["poly_mat"], generator=self._report_generator,
            count_scale=self.count_scale,
            known_all_pi_zero=self._known_all_pi_zero)
        if self._collect_audit:
            self._append_audit(i, deaths, result)
        return result.total, result.polygons

    def _append_audit(self, i, deaths, result):
        event, prep = self.events[i], self._prep[i]
        removed_total = result.removed_cells.sum(1)
        removed_poly = result.removed_cells @ prep["poly_mat"].T
        common = (torch.equal(result.total, result.reported_cells.sum(1))
                  and torch.equal(
                      result.polygons,
                      result.reported_cells @ prep["poly_mat"].T))
        balance = (torch.equal(
            deaths.sum(1), result.total + removed_total)
            and torch.equal(deaths @ prep["poly_mat"].T,
                            result.polygons + removed_poly))
        nonincrease = bool(torch.all(
            (result.reported_cells >= 0) & (result.reported_cells <= deaths)))
        cells64 = result.reported_cells.to(torch.float64)
        total64 = cells64.sum(1)
        poly64 = cells64 @ prep["poly_mat"].to(torch.float64).T
        pairs = prep["nested_pairs"]
        nested = (True if not len(pairs) else bool(torch.all(
            poly64[:, pairs[:, 0]] <= poly64[:, pairs[:, 1]])))
        partition = bool(torch.all(prep["coverage"] == 1))
        partition_ok = (not partition or torch.equal(
            total64, poly64.sum(1)))
        self._audit_rows.append({
            "event_index": int(i), "event_name": event.name,
            "count_scale": self.count_scale,
            "common_field_exact": bool(common),
            "removal_balance_exact": bool(balance),
            "cells_nonincreasing": nonincrease,
            "nested_pairs": int(len(pairs)),
            "nested_monotone": nested,
            "nested_check_arithmetic": "float64 on integer-valued counts",
            "polygon_partition": partition,
            "partition_conserves": bool(partition_ok),
            "partition_check_arithmetic": "float64 on integer-valued counts",
            "dropped_groups": int(result.dropped_groups.sum()),
            "removed_deaths": float(result.removed_cells.sum()),
        })


def _count_categories(log_values: torch.Tensor, low_max: int):
    count = torch.round(
        (log_values.to(torch.float64).exp() - LOG_OFFSET).clamp_min(0))
    return count == 0, count == 1, (count >= 1) & (count <= low_max)


def _jeffreys_logit(indicator: torch.Tensor) -> torch.Tensor:
    """Finite logit share using fixed Jeffreys 1/2 pseudo-counts."""
    if indicator.ndim != 2 or indicator.shape[1] == 0:
        raise ValueError("summary category requires at least one column")
    hits = indicator.to(torch.float64).sum(1)
    probability = (hits + 0.5) / (indicator.shape[1] + 1.0)
    return torch.log(probability / (1.0 - probability))


def reporting_summaries(poly_log: torch.Tensor, event_log: torch.Tensor,
                        nonempty_poly_mask: torch.Tensor, *,
                        count_scale=FIXED_COUNT_SCALE) -> torch.Tensor:
    """Six exact low-count summaries from conditioning observations only."""
    if poly_log.ndim == 1:
        poly_log = poly_log[None, :]
    if event_log.ndim == 1:
        event_log = event_log[None, :]
    if poly_log.ndim != 2 or event_log.ndim != 2:
        raise ValueError("polygon/event observations must be matrices")
    if len(poly_log) != len(event_log):
        raise ValueError("polygon/event batch sizes differ")
    mask = torch.as_tensor(nonempty_poly_mask, dtype=torch.bool,
                           device=poly_log.device)
    if mask.shape != (poly_log.shape[1],):
        raise ValueError("nonempty polygon mask has the wrong length")
    scale = float(count_scale)
    if not scale.is_integer() or scale < 1:
        raise ValueError("summary count scale must be a positive integer")
    event_zero, event_one, event_low = _count_categories(
        event_log, int(scale))
    poly_zero, poly_one, poly_low = _count_categories(
        poly_log[:, mask], int(scale))
    return torch.stack([
        _jeffreys_logit(event_zero),
        _jeffreys_logit(event_one),
        _jeffreys_logit(event_low),
        _jeffreys_logit(poly_zero),
        _jeffreys_logit(poly_one),
        _jeffreys_logit(poly_low),
    ], dim=1)


class ExplicitReportingSummaryEmbedding(nn.Module):
    """Unchanged hierarchy plus standardized explicit reporting summaries."""

    def __init__(self, events, subset="Train", base_d_out=128,
                 use_poly=True, event_channels=1):
        super().__init__()
        if not use_poly or event_channels != 1:
            raise ValueError("Phase14b summaries require polygon + one total channel")
        self.base = HierarchicalEmbedding(
            events, subset=subset, d_out=base_d_out, use_poly=True,
            event_channels=1)
        self.d_out = int(base_d_out) + N_REPORTING_SUMMARIES
        self.register_buffer(
            "summary_mean", torch.zeros(N_REPORTING_SUMMARIES,
                                         dtype=torch.float64))
        self.register_buffer(
            "summary_std", torch.ones(N_REPORTING_SUMMARIES,
                                       dtype=torch.float64))

    def raw_summaries(self, poly_x, event_x):
        if event_x.ndim == 3:
            if event_x.shape[-1] != 1:
                raise ValueError("Phase14b expects one event channel")
            event_x = event_x[..., 0]
        return reporting_summaries(
            poly_x, event_x, self.base.keep_poly,
            count_scale=FIXED_COUNT_SCALE)

    def set_standardisation(self, poly_x, event_x):
        # train_npe passes its fit rows only, so both base and explicit
        # preprocessing remain independent of validation/test observations.
        self.base.set_standardisation(poly_x, event_x)
        raw = self.raw_summaries(poly_x, event_x)
        self.summary_mean.copy_(raw.mean(0))
        self.summary_std.copy_(raw.std(0).clamp_min(1e-6))

    def forward(self, poly_x, event_x):
        context = self.base(poly_x, event_x)
        raw = self.raw_summaries(poly_x, event_x)
        z = (raw - self.summary_mean) / self.summary_std
        return torch.cat((context, z.to(context.dtype)), dim=1)


def build_cellreport_summary_npe(events, *, subset="Train", use_poly=True,
                                 **kwargs):
    """Build the matching 14-D flow with 128+6 context coordinates."""
    from .npe import NPEModel
    if not use_poly:
        raise ValueError("Phase14b requires polygon conditioning")
    expected = 128 + N_REPORTING_SUMMARIES
    if "d_ctx" in kwargs and kwargs["d_ctx"] != expected:
        raise ValueError(f"Phase14b requires d_ctx={expected}")
    kwargs["d_ctx"] = expected
    transform = kwargs.pop(
        "transform", ParamTransform(CELLREPORT_DIM, CELLREPORT_BOUNDS))
    embedding = ExplicitReportingSummaryEmbedding(
        events, subset=subset, base_d_out=128, use_poly=True,
        event_channels=int(kwargs.get("event_channels", 1)))
    return NPEModel(
        events, subset=subset, use_poly=True, dim=CELLREPORT_DIM,
        transform=transform, embedding=embedding, **kwargs)


def load_cellreport_summary_model(events, path):
    """Load Phase14b custom-embedding checkpoint fail closed."""
    from .npe import CACHE_DIR
    path = CACHE_DIR / f"{path}.pt" if not str(path).endswith(".pt") else path
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    meta = checkpoint.get("meta", {})
    if meta.get("summary_schema") != SUMMARY_SCHEMA:
        raise ValueError("checkpoint is not a Phase14b explicit-summary model")
    if float(meta.get("fixed_count_scale", -1)) != FIXED_COUNT_SCALE:
        raise ValueError("checkpoint count scale mismatch")
    hp = dict(checkpoint["hparams"])
    hp.pop("dim", None); hp.pop("d_ctx", None)
    transform = ParamTransform(CELLREPORT_DIM, checkpoint["bounds"])
    model = build_cellreport_summary_npe(
        events, subset=checkpoint["subset"], use_poly=checkpoint["use_poly"],
        transform=transform, **hp)
    model.load_state_dict(checkpoint["state"])
    model.eval()
    return model


def self_test() -> dict:
    """Pure scale/null/RNG, summaries, and normalization tests."""
    deaths = torch.tensor([[0., 1., 2., 5.], [1., 1., 0., 9.]])
    group = torch.tensor([0, 1, 1, 2])
    matrix = torch.tensor([[1., 1., 1., 0.], [0., 0., 0., 1.]])
    generator = torch.Generator().manual_seed(91)
    before = generator.get_state().clone()
    null = aggregate_after_scaled_group_dropout(
        deaths, torch.zeros(2), group, matrix, generator=generator,
        count_scale=FIXED_COUNT_SCALE)
    assert torch.equal(null.reported_cells, deaths)
    assert torch.equal(before, generator.get_state())
    one = aggregate_after_scaled_group_dropout(
        deaths, torch.full((2,), 0.8), group, matrix,
        generator=torch.Generator().manual_seed(92), count_scale=5)
    two = aggregate_after_scaled_group_dropout(
        deaths, torch.full((2,), 0.8), group, matrix,
        generator=torch.Generator().manual_seed(92), count_scale=5)
    assert torch.equal(one.reported_cells, two.reported_cells)
    assert torch.equal(one.total, one.reported_cells.sum(1))
    assert torch.equal(one.polygons, one.reported_cells @ matrix.T)

    poly_count = torch.tensor([[0., 1., 5., 9.], [1., 1., 0., 2.]])
    event_count = torch.tensor([[0., 1., 6.], [1., 5., 0.]])
    poly_log = torch.log(poly_count + LOG_OFFSET)
    event_log = torch.log(event_count + LOG_OFFSET)
    summary = reporting_summaries(
        poly_log, event_log, torch.tensor([True, True, False, True]))
    assert summary.shape == (2, N_REPORTING_SUMMARIES)
    assert bool(torch.isfinite(summary).all())
    # The excluded structural-empty third polygon cannot change summaries.
    changed = poly_log.clone(); changed[:, 2] = torch.log(torch.tensor(999.0))
    assert torch.equal(summary, reporting_summaries(
        changed, event_log, torch.tensor([True, True, False, True])))
    return {
        "status": "PASS", "fixed_count_scale": FIXED_COUNT_SCALE,
        "pi0_bit_exact_and_rng_unchanged": True,
        "common_field_aggregation_exact": True,
        "report_rng_repeatable": True,
        "summary_schema": SUMMARY_SCHEMA,
        "summary_names": list(SUMMARY_NAMES),
        "structural_empty_exclusion_exact": True,
    }

