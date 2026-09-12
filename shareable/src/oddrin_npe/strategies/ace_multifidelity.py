"""Observation-anchored, multi-fidelity ACE for Gaussian ODDRIN GBI.

This is the missing bridge between the globally amortised Phase-5 ACE model
and the scalar, observation-local Phase-11 repair.  It keeps Gao et al.'s
``(theta, target) -> expected cost`` construction and the broad prior bank,
but gives the known real observation explicit support and retains one output
per event throughout refinement.

The generalized posterior is

    pi_beta(theta | x_o) proportional to
        pi(theta) exp(-beta * sum_e c_e(theta, x_o)).

The network sees *native*, standardized parameters.  Only the MCMC engine is
allowed to use an unconstrained coordinate system.  Event costs are positive
by construction (softplus), and an observation-local residual is trained on
top of the amortised predictor using low-J bank labels plus fresh high-J
labels.  A small deep ensemble supplies epistemic disagreement for active
label acquisition.
"""
from __future__ import annotations

import copy
import hashlib
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..core.config import LOG_OFFSET, UNIFORM_BOUNDS
from ..core.embedding import HierarchicalEmbedding

TARGET_PRIOR = 0
TARGET_STRUCTURED = 1
TARGET_OBSERVATION = 2
TARGET_NAMES = {
    TARGET_PRIOR: "prior_predictive",
    TARGET_STRUCTURED: "structured_event_scale",
    TARGET_OBSERVATION: "exact_observation",
}


def _seg_sum(values: torch.Tensor, event_index: torch.Tensor,
             n_events: int) -> torch.Tensor:
    output = torch.zeros(values.shape[0], n_events, device=values.device,
                         dtype=values.dtype)
    return output.index_add_(1, event_index.to(values.device), values)


def per_event_crps(
    draws: torch.Tensor,
    observation: torch.Tensor,
    event_index: torch.Tensor,
    n_events: int,
    *,
    polygon_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Unbiased marginal ensemble CRPS over non-empty polygons by event.

    Empty observation polygons are excluded from both numerator and event
    denominator, matching the public mortality scoring protocol.  The sorted
    identity evaluates all J(J-1)/2 cross-pairs in O(J log J).
    """
    if draws.ndim != 3 or observation.ndim != 2:
        raise ValueError("draws/observation must have shapes (B,J,P)/(B,P)")
    batch, n_draws, n_poly = draws.shape
    if n_draws < 2:
        raise ValueError("unbiased ensemble CRPS needs at least two draws")
    if observation.shape != (batch, n_poly):
        raise ValueError("observation does not align with simulator draws")
    event_index = torch.as_tensor(event_index, dtype=torch.long,
                                  device=draws.device)
    if event_index.shape != (n_poly,):
        raise ValueError("event_index must contain one entry per polygon")
    if polygon_mask is not None:
        mask = torch.as_tensor(polygon_mask, dtype=torch.bool,
                               device=draws.device)
        if mask.shape != (n_poly,):
            raise ValueError("polygon_mask must contain one entry per polygon")
        draws = draws[:, :, mask]
        observation = observation[:, mask]
        event_index = event_index[mask]
    count = _seg_sum(torch.ones_like(observation), event_index,
                     n_events).clamp_min(1.0)
    cross = (draws - observation[:, None, :]).abs().mean(dim=1)
    ordered = draws.sort(dim=1).values
    coefficient = (2 * torch.arange(n_draws, device=draws.device,
                                    dtype=draws.dtype) - n_draws + 1)
    pair_sum = (ordered * coefficient[None, :, None]).sum(dim=1)
    pair_mean = pair_sum / (n_draws * (n_draws - 1) / 2)
    coordinate_crps = cross - 0.5 * pair_mean
    return _seg_sum(coordinate_crps, event_index, n_events) / count


def tensor_sha256(value: torch.Tensor) -> str:
    """Stable hash of a tensor's dtype, shape, and contiguous CPU bytes."""
    tensor = torch.as_tensor(value).detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode())
    digest.update(str(tuple(tensor.shape)).encode())
    digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _average_rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and values[order[stop]] == values[order[start]]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + stop - 1)
        start = stop
    return ranks


def validation_record(truth, surrogate, member_sd=None) -> dict:
    """Affine, scale, and rank diagnostics for direct versus surrogate cost."""
    truth = np.asarray(truth, dtype=float)
    surrogate = np.asarray(surrogate, dtype=float)
    if truth.ndim != 1 or surrogate.shape != truth.shape or len(truth) < 4:
        raise ValueError("validation needs matching 1-D arrays with >=4 rows")
    slope, intercept = np.polyfit(truth, surrogate, 1)
    affine = intercept + slope * truth
    scale = float(np.std(truth, ddof=1))
    record = {
        "n": len(truth),
        "pearson_r": float(np.corrcoef(truth, surrogate)[0, 1]),
        "spearman_r": float(np.corrcoef(
            _average_rank(truth), _average_rank(surrogate))[0, 1]),
        "slope": float(slope), "intercept": float(intercept),
        "rmse": float(np.sqrt(np.mean((surrogate - truth) ** 2))),
        "affine_nrmse": float(
            np.sqrt(np.mean((surrogate - affine) ** 2)) / max(scale, 1e-12)),
        "truth_mean": float(truth.mean()), "truth_sd": scale,
        "surrogate_mean": float(surrogate.mean()),
    }
    record["nrmse"] = record["rmse"] / max(scale, 1e-12)
    if member_sd is not None:
        spread = np.asarray(member_sd, dtype=float)
        if spread.shape != truth.shape:
            raise ValueError("member_sd does not align with validation rows")
        record.update(member_sd_mean=float(spread.mean()),
                      member_sd_max=float(spread.max()))
    return record


def structured_event_perturbation(
    poly_log: torch.Tensor,
    event_log: torch.Tensor,
    polygon_event_index: torch.Tensor,
    event_log_scale_noise: torch.Tensor,
    *,
    log_offset: float = LOG_OFFSET,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply one multiplicative count-scale perturbation per event.

    A common factor is applied to every polygon and the total of an event.
    This preserves zero counts, within-event polygon ratios, and all linear
    aggregation identities represented by the simulator output.  Independent
    coordinate-wise Gaussian noise would violate those design constraints.
    """
    poly_log = torch.as_tensor(poly_log)
    event_log = torch.as_tensor(event_log)
    index = torch.as_tensor(polygon_event_index, dtype=torch.long,
                            device=poly_log.device)
    noise = torch.as_tensor(event_log_scale_noise, device=poly_log.device,
                            dtype=poly_log.dtype)
    if poly_log.ndim != 2 or event_log.ndim != 2 or noise.ndim != 2:
        raise ValueError("poly/event/noise tensors must be two-dimensional")
    if event_log.shape != noise.shape:
        raise ValueError("event target and event-scale noise shapes differ")
    if len(index) != poly_log.shape[1]:
        raise ValueError("polygon_event_index must have one entry per polygon")
    if index.numel() and (int(index.min()) < 0 or
                          int(index.max()) >= event_log.shape[1]):
        raise ValueError("polygon event index is outside the event target")

    factor_event = torch.exp(noise)
    factor_poly = factor_event[:, index]
    offset = torch.as_tensor(log_offset, device=poly_log.device,
                             dtype=poly_log.dtype)
    poly_count = (torch.exp(poly_log) - offset).clamp_min(0.0)
    event_count = (torch.exp(event_log) - offset).clamp_min(0.0)
    return (torch.log(poly_count * factor_poly + offset),
            torch.log(event_count * factor_event + offset))


@dataclass(frozen=True)
class TargetBatch:
    poly: torch.Tensor
    event: torch.Tensor
    kind: torch.Tensor
    bank_index: torch.Tensor

    @property
    def counts(self) -> dict[str, int]:
        return {
            TARGET_NAMES[key]: int((self.kind == key).sum())
            for key in TARGET_NAMES
        }


def sample_target_batch(
    pool_poly: torch.Tensor,
    pool_event: torch.Tensor,
    pool_index: torch.Tensor,
    observation_poly: torch.Tensor,
    observation_event: torch.Tensor,
    polygon_event_index: torch.Tensor,
    n: int,
    *,
    generator: torch.Generator,
    forced_kind: int | None = None,
    exclude_bank_index: torch.Tensor | None = None,
    observation_probability: float = 0.50,
    structured_probability: float = 0.25,
    structured_noise_sd: float = 0.35,
) -> TargetBatch:
    """Draw independent ACE targets with the exact observation oversampled."""
    if n < 1:
        raise ValueError("target batch size must be positive")
    if not 0 <= observation_probability <= 1:
        raise ValueError("observation_probability must be in [0,1]")
    if not 0 <= structured_probability <= 1:
        raise ValueError("structured_probability must be in [0,1]")
    if observation_probability + structured_probability > 1:
        raise ValueError("target probabilities sum to more than one")
    if structured_noise_sd < 0:
        raise ValueError("structured_noise_sd must be non-negative")
    pool_index = torch.as_tensor(pool_index, dtype=torch.long).cpu()
    if len(pool_index) < 1:
        raise ValueError("target pool is empty")
    if pool_poly.ndim != 2 or pool_event.ndim != 2:
        raise ValueError("target pools must be matrices")
    if len(pool_poly) != len(pool_event):
        raise ValueError("polygon and event target pools are not aligned")

    draw = torch.randint(len(pool_index), (n,), generator=generator)
    bank_index = pool_index[draw]
    if exclude_bank_index is not None:
        excluded = torch.as_tensor(exclude_bank_index, dtype=torch.long).cpu()
        if excluded.shape != (n,):
            raise ValueError("exclude_bank_index must align with target rows")
        if len(pool_index) < 2 and bool((bank_index == excluded).any()):
            raise ValueError("cannot derange a one-row target pool")
        collision = bank_index == excluded
        if bool(collision.any()):
            draw[collision] = (draw[collision] + 1) % len(pool_index)
            bank_index = pool_index[draw]
        if bool((bank_index == excluded).any()):
            # Non-contiguous/custom pools may still collide after one step.
            # Walk deterministically until the independently selected row is
            # different from the scoring row.
            for _ in range(len(pool_index)):
                collision = bank_index == excluded
                if not bool(collision.any()):
                    break
                draw[collision] = (draw[collision] + 1) % len(pool_index)
                bank_index = pool_index[draw]
            if bool((bank_index == excluded).any()):
                raise RuntimeError("failed to derange ACE target indices")
    poly = pool_poly[bank_index].clone()
    event = pool_event[bank_index].clone()
    if forced_kind is None:
        uniform = torch.rand(n, generator=generator)
        kind = torch.full((n,), TARGET_PRIOR, dtype=torch.long)
        structured = uniform < structured_probability
        observed = uniform >= (1.0 - observation_probability)
        kind[structured] = TARGET_STRUCTURED
        kind[observed] = TARGET_OBSERVATION
    else:
        if forced_kind not in TARGET_NAMES:
            raise ValueError("unknown forced target kind")
        kind = torch.full((n,), int(forced_kind), dtype=torch.long)
        structured = kind == TARGET_STRUCTURED
        observed = kind == TARGET_OBSERVATION

    if bool(structured.any()):
        rows = torch.where(structured)[0]
        noise = torch.randn((len(rows), event.shape[1]), generator=generator,
                            dtype=event.dtype) * float(structured_noise_sd)
        noisy_poly, noisy_event = structured_event_perturbation(
            poly[rows], event[rows], polygon_event_index, noise)
        poly[rows], event[rows] = noisy_poly, noisy_event
    if bool(observed.any()):
        rows = torch.where(observed)[0]
        obs_poly = torch.as_tensor(observation_poly).reshape(1, -1)
        obs_event = torch.as_tensor(observation_event).reshape(1, -1)
        if obs_poly.shape[1] != poly.shape[1] or obs_event.shape[1] != event.shape[1]:
            raise ValueError("observation and target-pool dimensions differ")
        poly[rows] = obs_poly.expand(len(rows), -1)
        event[rows] = obs_event.expand(len(rows), -1)
        bank_index[rows] = -1
    return TargetBatch(poly=poly, event=event, kind=kind,
                       bank_index=bank_index)


class ResidualBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, width)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        hidden = F.silu(self.fc1(self.norm(value)))
        return value + self.fc2(hidden) / math.sqrt(2.0)


class NativeCostMember(nn.Module):
    """One ensemble member with global logits plus an anchored residual."""

    def __init__(self, dim: int, n_events: int, d_event: int, d_ctx: int, *,
                 width=128, depth=3):
        super().__init__()
        self.theta_in = nn.Linear(dim, width)
        self.theta_blocks = nn.ModuleList(
            [ResidualBlock(width) for _ in range(depth)])
        joined = width + d_event + d_ctx
        self.global_in = nn.Linear(joined, width)
        self.global_blocks = nn.ModuleList(
            [ResidualBlock(width) for _ in range(depth)])
        self.global_out = nn.Linear(width, 1)
        self.local_in = nn.Linear(joined, width)
        self.local_blocks = nn.ModuleList(
            [ResidualBlock(width) for _ in range(max(depth - 1, 1))])
        self.local_out = nn.Linear(width, 1)
        # Refinement starts exactly at the amortised predictor.
        nn.init.zeros_(self.local_out.weight)
        nn.init.zeros_(self.local_out.bias)
        self.n_events = int(n_events)

    def theta_features(self, standardized_theta: torch.Tensor) -> torch.Tensor:
        value = F.silu(self.theta_in(standardized_theta))
        for block in self.theta_blocks:
            value = block(value)
        return value

    @staticmethod
    def _context_batch(theta_feature: torch.Tensor, tokens: torch.Tensor,
                       pooled: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch = theta_feature.shape[0]
        if tokens.ndim == 2:
            tokens = tokens.unsqueeze(0).expand(batch, -1, -1)
        if pooled.ndim == 1:
            pooled = pooled.unsqueeze(0).expand(batch, -1)
        if tokens.shape[0] != batch or pooled.shape[0] != batch:
            raise ValueError("theta and observation context batch sizes differ")
        return tokens, pooled

    def logits(self, standardized_theta: torch.Tensor, tokens: torch.Tensor,
               pooled: torch.Tensor, *, anchored: bool) -> torch.Tensor:
        theta_feature = self.theta_features(standardized_theta)
        tokens, pooled = self._context_batch(theta_feature, tokens, pooled)
        event_count = tokens.shape[1]
        joined = torch.cat((
            theta_feature[:, None, :].expand(-1, event_count, -1),
            tokens,
            pooled[:, None, :].expand(-1, event_count, -1),
        ), dim=-1)
        value = F.silu(self.global_in(joined))
        for block in self.global_blocks:
            value = block(value)
        output = self.global_out(value).squeeze(-1)
        if anchored:
            local = F.silu(self.local_in(joined))
            for block in self.local_blocks:
                local = block(local)
            output = output + self.local_out(local).squeeze(-1)
        return output


class AnchoredCostEnsemble(nn.Module):
    """Per-event ACE ensemble with a fixed-observation residual branch."""

    def __init__(self, events, *, subset="Train", dim=12, n_members=3,
                 d_poly=32, d_event=48, d_ctx=64, hidden=96,
                 head_width=128, head_depth=3, init_seed=0, bounds=None):
        super().__init__()
        if n_members < 2:
            raise ValueError("at least two members are needed for uncertainty")
        self.dim = int(dim)
        self.n_members = int(n_members)
        self.embedding = HierarchicalEmbedding(
            events, subset=subset, d_poly=d_poly, d_event=d_event,
            d_out=d_ctx, hidden=hidden)
        with torch.random.fork_rng():
            torch.manual_seed(int(init_seed))
            self.members = nn.ModuleList([
                NativeCostMember(dim, self.embedding.n_events, d_event, d_ctx,
                                 width=head_width, depth=head_depth)
                for _ in range(n_members)
            ])
        self.n_events = self.embedding.n_events
        bounds = UNIFORM_BOUNDS if bounds is None else bounds
        bound_items = sorted((int(index), tuple(value))
                             for index, value in bounds.items())
        self.register_buffer("bound_index", torch.tensor(
            [item[0] for item in bound_items], dtype=torch.long))
        self.register_buffer("bound_low", torch.tensor(
            [item[1][0] for item in bound_items], dtype=torch.float32))
        self.register_buffer("bound_high", torch.tensor(
            [item[1][1] for item in bound_items], dtype=torch.float32))
        self.register_buffer("theta_mean", torch.zeros(dim))
        self.register_buffer("theta_std", torch.ones(dim))
        self.register_buffer("label_scale", torch.ones(self.n_events))
        self.observation_anchored = True
        self._config = {
            "subset": subset, "dim": dim, "n_members": n_members,
            "d_poly": d_poly, "d_event": d_event, "d_ctx": d_ctx,
            "hidden": hidden, "head_width": head_width,
            "head_depth": head_depth, "init_seed": init_seed,
            "bounds": {index: value for index, value in bound_items},
        }

    @torch.no_grad()
    def set_theta_standardisation(self, theta: torch.Tensor):
        """Fit preprocessing directly in native theta coordinates."""
        theta = torch.as_tensor(theta)
        if theta.ndim != 2 or theta.shape[1] != self.dim:
            raise ValueError("theta standardisation matrix has wrong shape")
        self.theta_mean.copy_(theta.mean(0))
        self.theta_std.copy_(theta.std(0).clamp_min(1e-5))

    @torch.no_grad()
    def set_label_scale(self, labels: torch.Tensor):
        labels = torch.as_tensor(labels)
        if labels.ndim != 2 or labels.shape[1] != self.n_events:
            raise ValueError("per-event label matrix has wrong shape")
        # softplus(0) * scale starts at the mean positive cost.
        mean = labels.clamp_min(0).mean(0).clamp_min(1e-4)
        self.label_scale.copy_(mean / F.softplus(torch.zeros_like(mean)))

    def native_features(self, theta: torch.Tensor) -> torch.Tensor:
        """Standardized native parameters (never logit-transformed)."""
        if theta.ndim != 2 or theta.shape[1] != self.dim:
            raise ValueError("theta matrix has wrong shape")
        selected = theta[:, self.bound_index]
        if bool(((selected < self.bound_low) |
                 (selected > self.bound_high)).any()):
            raise ValueError("theta lies outside bounded prior support")
        return (theta - self.theta_mean) / self.theta_std

    def _native_features_unchecked(self, theta: torch.Tensor) -> torch.Tensor:
        if theta.ndim != 2 or theta.shape[1] != self.dim:
            raise ValueError("theta matrix has wrong shape")
        return (theta - self.theta_mean) / self.theta_std

    def _embed(self, poly_x: torch.Tensor,
               event_x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = self.embedding.event_tokens(poly_x, event_x)
        pooled = self.embedding.out_net(torch.cat(
            (tokens.mean(dim=1), tokens.max(dim=1).values), dim=-1))
        return tokens, pooled

    def member_event_costs(self, theta: torch.Tensor, ctx,
                           *, anchored=True,
                           check_support=True) -> torch.Tensor:
        tokens, pooled = ctx[:2]
        features = (self.native_features(theta) if check_support else
                    self._native_features_unchecked(theta))
        values = [
            F.softplus(member.logits(features, tokens, pooled,
                                     anchored=anchored)) * self.label_scale
            for member in self.members
        ]
        return torch.stack(values, dim=1)  # (B, M, E)

    def forward(self, theta: torch.Tensor, poly_x: torch.Tensor,
                event_x: torch.Tensor, *, anchored=False) -> torch.Tensor:
        tokens, pooled = self._embed(poly_x, event_x)
        return self.member_event_costs(
            theta, (tokens, pooled), anchored=anchored,
            check_support=False)

    @torch.no_grad()
    def context(self, poly_x: torch.Tensor, event_x: torch.Tensor):
        tokens, pooled = self._embed(poly_x, event_x)
        # A tensor flag keeps compatibility with ace.GBIPosterior, which moves
        # every context element onto its sampler device.
        anchored = torch.ones((), dtype=tokens.dtype, device=tokens.device)
        return tokens[0], pooled[0], anchored

    def cost_given_ctx(self, theta: torch.Tensor, ctx) -> torch.Tensor:
        anchored = len(ctx) >= 3
        return self.member_event_costs(
            theta, ctx, anchored=anchored,
            check_support=False).mean(dim=1)

    def total_cost(self, theta: torch.Tensor, ctx, weights=None) -> torch.Tensor:
        event_cost = self.cost_given_ctx(theta, ctx)
        if weights is None:
            return event_cost.sum(dim=1)
        if weights.ndim == 1:
            return (event_cost * weights[None, :]).sum(dim=1)
        return (event_cost * weights).sum(dim=1)

    def total_member_costs(self, theta: torch.Tensor, ctx,
                           weights=None) -> torch.Tensor:
        event_cost = self.member_event_costs(theta, ctx, anchored=True)
        if weights is None:
            return event_cost.sum(dim=2)
        if weights.ndim == 1:
            return (event_cost * weights[None, None, :]).sum(dim=2)
        return (event_cost * weights[:, None, :]).sum(dim=2)

    def set_trainable_stage(self, stage: str):
        if stage not in {"global", "local"}:
            raise ValueError("stage must be 'global' or 'local'")
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        if stage == "global":
            for parameter in self.embedding.parameters():
                parameter.requires_grad_(True)
            for member in self.members:
                for module in (member.theta_in, member.theta_blocks,
                               member.global_in, member.global_blocks,
                               member.global_out):
                    for parameter in module.parameters():
                        parameter.requires_grad_(True)
        else:
            for member in self.members:
                for module in (member.local_in, member.local_blocks,
                               member.local_out):
                    for parameter in module.parameters():
                        parameter.requires_grad_(True)

    def config(self) -> dict:
        return dict(self._config, target="equal-event mean-polygon CRPS",
                    theta_input="native standardized",
                    output="positive per-event softplus",
                    refinement="observation-local residual")


def _bootstrap_loss(prediction: torch.Tensor, labels: torch.Tensor,
                    scale: torch.Tensor, *, bootstrap=True,
                    bootstrap_weights: torch.Tensor | None = None,
                    total_scale: torch.Tensor | None = None,
                    total_weight=0.0) -> torch.Tensor:
    """Bayesian-bootstrap loss for event costs and their posterior-relevant sum."""
    # prediction (B,M,E), labels (B,E)
    squared = ((prediction - labels[:, None, :]) / scale[None, None, :]) ** 2
    row_loss = squared.mean(dim=2)
    if total_weight:
        if total_scale is None or torch.as_tensor(total_scale).numel() != 1:
            raise ValueError("positive total_weight requires scalar total_scale")
        total_scale = torch.as_tensor(
            total_scale, device=prediction.device, dtype=prediction.dtype)
        total_error = (
            prediction.sum(dim=2) - labels.sum(dim=1, keepdim=True))
        # Additive cost constants cancel from exp(-beta * cost), so the
        # posterior-relevant supervision is the variation over theta.
        total_error = total_error - total_error.mean(dim=0, keepdim=True)
        total_squared = (total_error / total_scale.clamp_min(1e-4)) ** 2
        row_loss = (
            row_loss + float(total_weight) * total_squared
        ) / (1.0 + float(total_weight))
    if not bootstrap:
        return row_loss.mean()
    if bootstrap_weights is None:
        weights = torch.empty_like(row_loss).exponential_()
        weights = weights / weights.mean(dim=0, keepdim=True).clamp_min(1e-6)
    else:
        weights = torch.as_tensor(
            bootstrap_weights, device=row_loss.device, dtype=row_loss.dtype)
        if weights.shape != row_loss.shape:
            raise ValueError("bootstrap weights do not align with rows/members")
    return (row_loss * weights).mean()


def compute_anchor_labels(draws: torch.Tensor, observation_poly: torch.Tensor,
                          event_index: torch.Tensor, n_events: int, *,
                          polygon_mask: torch.Tensor | None = None,
                          batch=2048) -> torch.Tensor:
    """Compute per-event CRPS labels at exact x_o without copying all draws."""
    if draws.ndim != 3:
        raise ValueError("draws must have shape (N,J,P)")
    observation = torch.as_tensor(observation_poly).reshape(1, -1)
    if draws.shape[2] != observation.shape[1]:
        raise ValueError("draw and observation polygon dimensions differ")
    output = []
    for lo in range(0, len(draws), batch):
        value = draws[lo:lo + batch]
        target = observation.expand(len(value), -1)
        output.append(per_event_crps(
            value, target, event_index, n_events,
            polygon_mask=polygon_mask).cpu())
    return torch.cat(output)


@torch.no_grad()
def simulate_anchor_labels(
    simulator,
    theta: torch.Tensor,
    observation_poly: torch.Tensor,
    polygon_train_mask: torch.Tensor,
    train_polygon_nonempty: torch.Tensor,
    train_event_index: torch.Tensor,
    n_events: int,
    *,
    n_draws: int,
    simulator_batch: int,
    seed0: int,
    score_device="cuda",
    se_blocks=4,
) -> dict:
    """Fresh matched high-J labels and a block Monte-Carlo standard error."""
    theta = torch.as_tensor(theta).detach().cpu()
    observation = torch.as_tensor(observation_poly).reshape(-1)
    if theta.ndim != 2 or len(theta) < 1:
        raise ValueError("theta must be a non-empty matrix")
    if n_draws < 2:
        raise ValueError("n_draws must be at least two")
    if simulator_batch < n_draws:
        raise ValueError("simulator_batch must be at least n_draws")
    se_blocks = min(int(se_blocks), n_draws // 2)
    if se_blocks < 2 or n_draws // se_blocks < 2:
        raise ValueError("SE estimation needs at least two blocks of two draws")
    dev = torch.device(score_device)
    event_index_d = train_event_index.to(dev)
    nonempty_d = train_polygon_nonempty.to(dev)
    observation_d = observation.to(dev)
    per_theta_batch = max(1, simulator_batch // n_draws)
    event_values, standard_errors, seeds = [], [], []
    for lo in range(0, len(theta), per_theta_batch):
        current = theta[lo:lo + per_theta_batch]
        seed = int(seed0 + lo)
        seeds.append(seed)
        output = simulator.simulate(
            current.repeat_interleave(n_draws, dim=0),
            subset="All", seed=seed)
        draws = output["poly"][:, polygon_train_mask].reshape(
            len(current), n_draws, -1).to(dev)
        target = observation_d[None, :].expand(len(current), -1)
        full = per_event_crps(
            draws, target, event_index_d, n_events,
            polygon_mask=nonempty_d)
        event_values.append(full.cpu())

        block_size = n_draws // se_blocks
        usable = block_size * se_blocks
        block_cost = []
        for block in range(se_blocks):
            subset = draws[:, block * block_size:(block + 1) * block_size]
            score = per_event_crps(
                subset, target, event_index_d, n_events,
                polygon_mask=nonempty_d)
            block_cost.append(score.sum(dim=1))
        block_cost = torch.stack(block_cost, dim=1)
        standard_errors.append(
            (block_cost.std(dim=1, unbiased=True) / math.sqrt(se_blocks)).cpu())
    per_event = torch.cat(event_values)
    cost_se = torch.cat(standard_errors)
    if not torch.isfinite(per_event).all() or not torch.isfinite(cost_se).all():
        raise RuntimeError("non-finite fresh CRPS labels")
    return {
        "cost": per_event.sum(dim=1),
        "per_event": per_event,
        "cost_mc_se": cost_se,
        "n_theta": len(theta), "n_draws": int(n_draws),
        "n_simulations": int(len(theta) * n_draws),
        "seed0": int(seed0), "chunk_seeds": seeds,
        "se_blocks": int(se_blocks),
        "se_block_draws": int(n_draws // se_blocks),
        "discarded_for_se": int(n_draws - usable),
        "simulator_device": str(getattr(simulator, "device", "unknown")),
        "score_device": str(dev),
        "empty_polygon_policy": "excluded from numerator and event denominator",
    }


def _context_standardisation_rows(index: torch.Tensor, n_prior: int,
                                  observation_repeats: int,
                                  generator: torch.Generator) -> torch.Tensor:
    if n_prior > len(index):
        choice = torch.randint(len(index), (n_prior,), generator=generator)
        return index[choice]
    return index[torch.randperm(len(index), generator=generator)[:n_prior]]


def target_recipe(targets_per_theta: int) -> tuple[int, ...]:
    """Deterministic 2--5 target recipe with guaranteed x_o exposure.

    Production uses four targets: one independent prior predictive, one
    structured perturbation, and two effective copies of exact x_o.
    """
    recipes = {
        2: (TARGET_PRIOR, TARGET_OBSERVATION),
        3: (TARGET_PRIOR, TARGET_STRUCTURED, TARGET_OBSERVATION),
        4: (TARGET_PRIOR, TARGET_STRUCTURED,
            TARGET_OBSERVATION, TARGET_OBSERVATION),
        5: (TARGET_PRIOR, TARGET_STRUCTURED, TARGET_OBSERVATION,
            TARGET_OBSERVATION, TARGET_OBSERVATION),
    }
    try:
        return recipes[int(targets_per_theta)]
    except KeyError as exc:
        raise ValueError("targets_per_theta must be between two and five") from exc


def train_global_amortiser(
    model: AnchoredCostEnsemble,
    theta: torch.Tensor,
    draws: torch.Tensor,
    pool_poly: torch.Tensor,
    pool_event: torch.Tensor,
    observation_poly: torch.Tensor,
    observation_event: torch.Tensor,
    event_index: torch.Tensor,
    train_index: torch.Tensor,
    validation_index: torch.Tensor,
    *,
    score_polygon_mask: torch.Tensor | None = None,
    device="cuda",
    targets_per_theta=2,
    observation_probability=0.50,
    structured_probability=0.25,
    structured_noise_sd=0.35,
    batch=384,
    lr=5e-4,
    max_epochs=120,
    patience=15,
    seed=0,
    verbose=True,
) -> dict:
    """Train the globally amortised branch on Gao-style independent targets."""
    recipe = target_recipe(targets_per_theta)
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    train_index = torch.as_tensor(train_index, dtype=torch.long).cpu()
    validation_index = torch.as_tensor(validation_index, dtype=torch.long).cpu()
    generator = torch.Generator().manual_seed(int(seed))
    bootstrap_generator = torch.Generator().manual_seed(int(seed) + 77_777)
    bootstrap_weights = torch.empty(
        len(theta), model.n_members).exponential_(generator=bootstrap_generator)
    bootstrap_weights /= bootstrap_weights.mean(
        dim=0, keepdim=True).clamp_min(1e-6)
    model.set_theta_standardisation(theta[train_index])

    prior_rows = _context_standardisation_rows(
        train_index, min(4096, len(train_index)), 0, generator)
    repeat_count = max(1, len(prior_rows) // 2)
    standard_poly = torch.cat((
        pool_poly[prior_rows],
        observation_poly.reshape(1, -1).expand(repeat_count, -1),
    ))
    standard_event = torch.cat((
        pool_event[prior_rows],
        observation_event.reshape(1, -1).expand(repeat_count, -1),
    ))
    model.embedding.set_standardisation(standard_poly, standard_event)

    scale_rows = train_index[
        torch.randperm(len(train_index), generator=generator)[:
            min(4096, len(train_index))]]
    scale_target = sample_target_batch(
        pool_poly, pool_event, train_index, observation_poly,
        observation_event, event_index, len(scale_rows), generator=generator,
        observation_probability=observation_probability,
        structured_probability=structured_probability,
        structured_noise_sd=structured_noise_sd)
    scale_labels = per_event_crps(
        draws[scale_rows], scale_target.poly, event_index, model.n_events,
        polygon_mask=score_polygon_mask)
    model.set_label_scale(scale_labels)
    model.set_trainable_stage("global")

    dev = torch.device(device)
    model.to(dev)
    event_index_d = event_index.to(dev)
    score_polygon_mask_d = (None if score_polygon_mask is None else
                            score_polygon_mask.to(dev))
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=5)
    best, best_state, bad = math.inf, None, 0
    history = {"train": [], "validation": [], "target_counts": []}

    def one_pass(indices: torch.Tensor, *, training: bool,
                 epoch: int) -> tuple[float, dict[str, int]]:
        local_generator = (generator if training else
                           torch.Generator().manual_seed(seed + 90_000))
        order = (indices[torch.randperm(len(indices), generator=local_generator)]
                 if training else indices)
        total_loss, rows_seen = 0.0, 0
        counts = {name: 0 for name in TARGET_NAMES.values()}
        for lo in range(0, len(order), batch):
            bank_rows = order[lo:lo + batch]
            if len(bank_rows) == 0:
                continue
            batch_loss = 0.0
            draw_d = draws[bank_rows].to(dev)
            theta_d = theta[bank_rows].to(dev)
            for target_kind in recipe:
                target = sample_target_batch(
                    pool_poly, pool_event,
                    train_index if training else validation_index,
                    observation_poly, observation_event, event_index,
                    len(bank_rows), generator=local_generator,
                    forced_kind=target_kind,
                    exclude_bank_index=bank_rows,
                    observation_probability=observation_probability,
                    structured_probability=structured_probability,
                    structured_noise_sd=structured_noise_sd)
                for name, count in target.counts.items():
                    counts[name] += count
                label = per_event_crps(
                    draw_d, target.poly.to(dev), event_index_d,
                    model.n_events,
                    polygon_mask=score_polygon_mask_d)
                prediction = model(
                    theta_d, target.poly.to(dev),
                    target.event.to(dev), anchored=False)
                batch_loss = batch_loss + _bootstrap_loss(
                    prediction, label, model.label_scale,
                    bootstrap=training,
                    bootstrap_weights=(
                        bootstrap_weights[bank_rows].to(dev)
                        if training else None))
            batch_loss = batch_loss / len(recipe)
            if training:
                optimizer.zero_grad(set_to_none=True)
                batch_loss.backward()
                nn.utils.clip_grad_norm_(parameters, 5.0)
                optimizer.step()
            total_loss += float(batch_loss.detach()) * len(bank_rows)
            rows_seen += len(bank_rows)
        return total_loss / max(rows_seen, 1), counts

    for epoch in range(max_epochs):
        start = time.time()
        model.train()
        train_loss, target_counts = one_pass(
            train_index, training=True, epoch=epoch)
        model.eval()
        with torch.no_grad():
            val_loss, _ = one_pass(validation_index, training=False,
                                   epoch=epoch)
        scheduler.step(val_loss)
        history["train"].append(train_loss)
        history["validation"].append(val_loss)
        history["target_counts"].append(target_counts)
        if val_loss < best - 1e-6:
            best, bad = val_loss, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        if verbose and (epoch % 5 == 0 or bad >= patience):
            print(f"anchor global epoch {epoch:3d}: train {train_loss:.5f}, "
                  f"val {val_loss:.5f}, best {best:.5f}, bad {bad} "
                  f"[{time.time() - start:.1f}s]", flush=True)
        if bad >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    history.update(best_validation=float(best), epochs=len(history["train"]),
                   persistent_theta_member_bootstrap=True,
                   bootstrap_seed=int(seed) + 77_777,
                   targets_per_theta=int(targets_per_theta),
                   target_recipe=[TARGET_NAMES[value] for value in recipe],
                   target_probabilities={
                       TARGET_NAMES[value]: recipe.count(value) / len(recipe)
                       for value in TARGET_NAMES
                   })
    return history


@dataclass(frozen=True)
class LabelComponent:
    name: str
    theta: torch.Tensor
    per_event: torch.Tensor

    def __post_init__(self):
        if self.theta.ndim != 2 or self.per_event.ndim != 2:
            raise ValueError("label components require theta/cost matrices")
        if len(self.theta) != len(self.per_event):
            raise ValueError("label component theta and costs are unaligned")


def train_anchor_residual(
    model: AnchoredCostEnsemble,
    observation_poly: torch.Tensor,
    observation_event: torch.Tensor,
    train_components: Sequence[LabelComponent],
    validation_components: Sequence[LabelComponent],
    *,
    device="cuda",
    batch=512,
    steps_per_epoch: int | None = None,
    lr=5e-4,
    max_epochs=160,
    patience=20,
    total_loss_weight=1.0,
    total_loss_components: Sequence[str] | None = None,
    component_weights: dict[str, float] | None = None,
    bootstrap_seed: int | None = None,
    seed=0,
    verbose=True,
) -> dict:
    """Fit the exact-observation residual to event costs and their total."""
    if not train_components or not validation_components:
        raise ValueError("local refinement needs train and validation components")
    for component in (*train_components, *validation_components):
        if component.per_event.shape[1] != model.n_events:
            raise ValueError(f"{component.name} has the wrong event dimension")
    model.set_trainable_stage("local")
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    dev = torch.device(device)
    model.to(dev).eval()
    ctx = model.context(observation_poly.to(dev), observation_event.to(dev))
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=6)
    generator = torch.Generator().manual_seed(int(seed))
    if total_loss_weight < 0:
        raise ValueError("total_loss_weight cannot be negative")
    available_components = {component.name for component in train_components}
    if total_loss_components is None:
        summed_cost_components = available_components
    else:
        summed_cost_components = set(total_loss_components)
        unknown_components = summed_cost_components - available_components
        if unknown_components:
            raise ValueError(
                "unknown summed-cost components: "
                + ", ".join(sorted(unknown_components)))
    total_scales = {
        component.name: component.per_event.sum(dim=1).std().clamp_min(1e-4)
        for component in train_components
    }
    if len(total_scales) != len(train_components):
        raise ValueError("training label component names must be unique")
    missing_scales = {
        component.name for component in validation_components
        if component.name not in total_scales
    }
    if missing_scales:
        raise ValueError(
            "validation components lack matching training total scales: "
            + ", ".join(sorted(missing_scales)))
    if component_weights is None:
        normalized_component_weights = {
            name: 1.0 / len(available_components)
            for name in available_components
        }
    else:
        if set(component_weights) != available_components:
            raise ValueError(
                "component_weights must name every training component")
        if any(not np.isfinite(value) or value <= 0
               for value in component_weights.values()):
            raise ValueError("component weights must be finite and positive")
        weight_sum = sum(component_weights.values())
        normalized_component_weights = {
            name: float(value) / weight_sum
            for name, value in component_weights.items()
        }
    bootstrap_seed = (
        int(seed) + 77_777 if bootstrap_seed is None else int(bootstrap_seed))
    bootstrap_generator = torch.Generator().manual_seed(bootstrap_seed)
    persistent_bootstrap = {}
    for component in train_components:
        weights = torch.empty(
            len(component.theta), model.n_members).exponential_(
                generator=bootstrap_generator)
        weights /= weights.mean(dim=0, keepdim=True).clamp_min(1e-6)
        persistent_bootstrap[component.name] = weights
    if steps_per_epoch is None:
        steps_per_epoch = max(math.ceil(len(c.theta) / batch)
                              for c in train_components)

    def component_loss(component: LabelComponent, index: torch.Tensor):
        prediction = model.member_event_costs(
            component.theta[index].to(dev), ctx, anchored=True,
            check_support=False)
        labels = component.per_event[index].to(dev)
        return _bootstrap_loss(
            prediction, labels, model.label_scale,
            bootstrap_weights=persistent_bootstrap[component.name][index],
            total_scale=total_scales[component.name],
            total_weight=(total_loss_weight
                          if component.name in summed_cost_components else 0.0))

    @torch.no_grad()
    def validation_loss() -> tuple[float, dict[str, float]]:
        values = {}
        for component in validation_components:
            total, seen = 0.0, 0
            for lo in range(0, len(component.theta), batch * 4):
                index = torch.arange(
                    lo, min(lo + batch * 4, len(component.theta)))
                prediction = model.member_event_costs(
                    component.theta[index].to(dev), ctx,
                    anchored=True, check_support=False).mean(
                        dim=1, keepdim=True)
                labels = component.per_event[index].to(dev)
                loss = _bootstrap_loss(
                    prediction, labels, model.label_scale, bootstrap=False,
                    total_scale=total_scales[component.name],
                    total_weight=(
                        total_loss_weight
                        if component.name in summed_cost_components else 0.0))
                total += float(loss) * len(index)
                seen += len(index)
            values[component.name] = total / max(seen, 1)
        weighted = sum(
            normalized_component_weights[name] * value
            for name, value in values.items())
        return float(weighted), values

    best, initial_values = validation_loss()
    best_state = copy.deepcopy(model.state_dict())
    bad = 0
    history = {"train": [], "validation": [best],
               "validation_components": [initial_values]}
    for epoch in range(max_epochs):
        start = time.time()
        model.train()
        total = 0.0
        for _ in range(steps_per_epoch):
            loss = 0.0
            for component in train_components:
                index = torch.randint(
                    len(component.theta), (min(batch, len(component.theta)),),
                    generator=generator)
                loss = loss + (
                    normalized_component_weights[component.name]
                    * component_loss(component, index))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(parameters, 5.0)
            optimizer.step()
            total += float(loss.detach())
        train_loss = total / steps_per_epoch
        model.eval()
        val_loss, values = validation_loss()
        scheduler.step(val_loss)
        history["train"].append(train_loss)
        history["validation"].append(val_loss)
        history["validation_components"].append(values)
        if val_loss < best - 1e-6:
            best, bad = val_loss, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        if verbose and (epoch % 5 == 0 or bad >= patience):
            detail = ", ".join(f"{key}={value:.4f}"
                               for key, value in values.items())
            print(f"anchor residual epoch {epoch:3d}: train {train_loss:.5f}, "
                  f"val {val_loss:.5f} ({detail}), best {best:.5f}, bad {bad} "
                  f"[{time.time() - start:.1f}s]", flush=True)
        if bad >= patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    history.update(best_validation=float(best),
                   epochs=len(history["train"]),
                   total_loss_weight=float(total_loss_weight),
                   total_loss_components=sorted(summed_cost_components),
                   component_weights=normalized_component_weights,
                   persistent_theta_member_bootstrap=True,
                   bootstrap_seed=bootstrap_seed,
                   training_total_scales={
                       name: float(value) for name, value in total_scales.items()
                   },
                   train_components={c.name: len(c.theta)
                                     for c in train_components},
                   validation_component_sizes={c.name: len(c.theta)
                                               for c in validation_components})
    return history


@torch.no_grad()
def predict_anchor_cost(model: AnchoredCostEnsemble, theta: torch.Tensor,
                        observation_poly: torch.Tensor,
                        observation_event: torch.Tensor, *, device="cuda",
                        batch=4096) -> tuple[np.ndarray, np.ndarray]:
    """Return ensemble mean and member SD of the summed anchored cost."""
    dev = torch.device(device)
    model.to(dev).eval()
    ctx = model.context(observation_poly.to(dev), observation_event.to(dev))
    mean, spread = [], []
    for lo in range(0, len(theta), batch):
        values = model.total_member_costs(theta[lo:lo + batch].to(dev), ctx)
        mean.append(values.mean(dim=1).cpu())
        spread.append(values.std(dim=1, unbiased=False).cpu())
    return (torch.cat(mean).double().numpy(),
            torch.cat(spread).double().numpy())


def uncertainty_aware_indices(
    mean_cost: torch.Tensor,
    member_sd: torch.Tensor,
    native_features: torch.Tensor,
    n_select: int,
    *,
    low_fraction=0.25,
    uncertainty_weight=1.0,
    n_bins=16,
) -> tuple[torch.Tensor, dict]:
    """LCB acquisition with feature diversity and local uncertainty tie-breaks."""
    mean = torch.as_tensor(mean_cost).double().cpu().flatten()
    sd = torch.as_tensor(member_sd).double().cpu().flatten()
    features = torch.as_tensor(native_features).double().cpu()
    if mean.shape != sd.shape or features.ndim != 2 or len(features) != len(mean):
        raise ValueError("acquisition inputs are not aligned")
    if not (torch.isfinite(mean).all() and torch.isfinite(sd).all()
            and torch.isfinite(features).all()):
        raise ValueError("acquisition inputs contain non-finite values")
    if bool((sd < 0).any()):
        raise ValueError("ensemble uncertainty cannot be negative")
    if not 0 < low_fraction <= 1:
        raise ValueError("low_fraction must lie in (0,1]")
    if not 0 < n_select <= len(mean):
        raise ValueError("n_select must lie in [1,N]")
    if n_bins < 1:
        raise ValueError("n_bins must be positive")
    scale = mean.std().clamp_min(1e-8)
    acquisition = ((mean - mean.median()) / scale
                   - float(uncertainty_weight) * sd / scale)
    eligible_count = min(len(mean), max(
        n_select, math.ceil(low_fraction * len(mean))))
    eligible = torch.argsort(acquisition, stable=True)[:eligible_count]
    bins = min(int(n_bins), n_select, eligible_count)
    edges = torch.div(torch.arange(bins + 1) * eligible_count, bins,
                      rounding_mode="floor")
    base, extra = divmod(n_select, bins)
    quotas = [base] * bins
    sizes = [int(edges[i + 1] - edges[i]) for i in range(bins)]
    for index in range(bins):
        if extra and quotas[index] < sizes[index]:
            quotas[index] += 1
            extra -= 1
    if extra:
        raise RuntimeError("could not allocate acquisition-bin quotas")

    selected, records = [], []
    for bin_index in range(bins):
        rows = eligible[int(edges[bin_index]):int(edges[bin_index + 1])]
        quota = quotas[bin_index]
        dimension = bin_index % features.shape[1]
        ordered = rows[torch.argsort(features[rows, dimension], stable=True)]
        local_edges = torch.div(torch.arange(quota + 1) * len(ordered), quota,
                                rounding_mode="floor")
        chosen = []
        for cell in range(quota):
            segment = ordered[int(local_edges[cell]):int(local_edges[cell + 1])]
            if len(segment) < 1:
                raise RuntimeError("empty acquisition diversity cell")
            # Highest epistemic uncertainty in each feature-quantile cell;
            # acquisition rank resolves ties deterministically.
            chosen.append(segment[int(torch.argmax(sd[segment]))])
        chosen = torch.stack(chosen)
        selected.append(chosen)
        records.append({
            "bin": bin_index, "quota": quota,
            "feature_dimension": dimension,
            "acquisition_min": float(acquisition[rows].min()),
            "acquisition_max": float(acquisition[rows].max()),
            "selected_sd_mean": float(sd[chosen].mean()),
        })
    index = torch.cat(selected)
    if len(index) != n_select or index.unique().numel() != n_select:
        raise RuntimeError("uncertainty acquisition did not return unique rows")
    return index, {
        "method": ("lower-confidence-bound acquisition followed by native-"
                   "theta quantile diversity; highest ensemble SD per cell"),
        "n_candidates": len(mean),
        "n_eligible": int(eligible_count),
        "n_selected": int(n_select),
        "low_fraction": float(low_fraction),
        "uncertainty_weight": float(uncertainty_weight),
        "n_bins": int(bins),
        "candidate_cost_range": [float(mean.min()), float(mean.max())],
        "selected_cost_range": [float(mean[index].min()), float(mean[index].max())],
        "candidate_sd_mean": float(sd.mean()),
        "selected_sd_mean": float(sd[index].mean()),
        "selected_sd_max": float(sd[index].max()),
        "selected_index_sha256": tensor_sha256(index),
        "bins": records,
    }


def device_prior_log_prob(theta: torch.Tensor, bounds: dict, *,
                          laplace_scale=0.2) -> torch.Tensor:
    """ODDRIN's mixed uniform/Laplace log prior on the tensor device."""
    output = torch.zeros(theta.shape[0], device=theta.device,
                         dtype=theta.dtype)
    bounded = {int(index): value for index, value in bounds.items()}
    for index in range(theta.shape[1]):
        if index in bounded:
            low, high = bounded[index]
            low = torch.as_tensor(low, device=theta.device, dtype=theta.dtype)
            high = torch.as_tensor(high, device=theta.device, dtype=theta.dtype)
            inside = (theta[:, index] >= low) & (theta[:, index] <= high)
            output += torch.where(
                inside, -torch.log(high - low),
                torch.full_like(output, -torch.inf))
        else:
            scale = torch.as_tensor(laplace_scale, device=theta.device,
                                    dtype=theta.dtype)
            output += (-theta[:, index].abs() / scale
                       - torch.log(2 * scale))
    return output


def deterministic_mixture_weights(
    theta: torch.Tensor,
    component: torch.Tensor,
    log_q: torch.Tensor,
    log_prior: torch.Tensor,
    cost: torch.Tensor,
    beta: float,
) -> dict:
    """Balance-heuristic weights for fixed NPE/prior proposal samples."""
    theta = torch.as_tensor(theta).detach().cpu()
    component = torch.as_tensor(component).detach().cpu()
    log_q = torch.as_tensor(log_q).double().cpu()
    log_prior = torch.as_tensor(log_prior).double().cpu()
    cost = torch.as_tensor(cost).double().cpu()
    n = len(theta)
    if (component.shape != (n,) or log_q.shape != (n,)
            or log_prior.shape != (n,) or cost.shape != (n,)):
        raise ValueError("importance arrays are not aligned")
    n_q = int((component == 1).sum())
    n_prior = int((component == 0).sum())
    if n_q + n_prior != n or min(n_q, n_prior) < 1:
        raise ValueError("components must contain NPE=1 and prior=0 rows")
    if beta <= 0:
        raise ValueError("beta must be positive")
    alpha = n_q / n
    log_proposal = torch.logaddexp(
        math.log(alpha) + log_q,
        math.log1p(-alpha) + log_prior)
    log_weight = log_prior - float(beta) * cost - log_proposal
    if not torch.isfinite(log_weight).all():
        raise ValueError("non-finite deterministic-mixture log weights")
    log_normalized = log_weight - torch.logsumexp(log_weight, dim=0)
    weight = torch.exp(log_normalized)
    return {
        "theta": theta, "component": component,
        "log_q": log_q, "log_prior": log_prior, "cost": cost,
        "log_proposal": log_proposal, "log_weight": log_weight,
        "log_normalized_weight": log_normalized,
        "normalized_weight": weight,
        "diagnostics": importance_diagnostics(log_weight, weight, beta=beta,
                                               alpha=alpha),
    }


def importance_diagnostics(log_weight: torch.Tensor, weight: torch.Tensor, *,
                           beta: float, alpha: float) -> dict:
    weight = torch.as_tensor(weight).double().cpu()
    log_weight = torch.as_tensor(log_weight).double().cpu()
    ess = float(1.0 / weight.square().sum())
    ordered = torch.sort(log_weight, descending=True).values
    tail_n = min(1000, max(20, int(0.2 * len(ordered))), len(ordered) - 1)
    hill = float((ordered[:tail_n] - ordered[tail_n]).mean())
    sorted_weight = torch.sort(weight, descending=True).values
    return {
        "n_candidates": len(weight), "beta": float(beta),
        "alpha_npe": float(alpha), "ess": ess,
        "relative_ess": ess / len(weight),
        "max_weight": float(weight.max()),
        "top10_weight": float(sorted_weight[:10].sum()),
        "hill_k": hill, "hill_tail_n": tail_n,
        "weight_sum": float(weight.sum()),
    }


def importance_failures(record: dict, *, min_ess=500.0,
                        min_relative_ess=0.01, max_weight=0.02,
                        max_hill_k=0.70) -> list[str]:
    failures = []
    keys = ("ess", "relative_ess", "max_weight", "hill_k", "weight_sum")
    if not all(np.isfinite(record[key]) for key in keys):
        return ["non-finite importance diagnostics"]
    if abs(record["weight_sum"] - 1.0) > 1e-8:
        failures.append("importance weights do not sum to one")
    if record["ess"] < min_ess:
        failures.append(f"ESS {record['ess']:.1f} < {min_ess:.1f}")
    if record["relative_ess"] < min_relative_ess:
        failures.append(
            f"relative ESS {record['relative_ess']:.4f} < {min_relative_ess:.4f}")
    if record["max_weight"] > max_weight:
        failures.append(
            f"max weight {record['max_weight']:.5f} > {max_weight:.5f}")
    if record["hill_k"] > max_hill_k:
        failures.append(
            f"Hill tail index {record['hill_k']:.3f} > {max_hill_k:.3f}")
    return failures


def weighted_quantiles(theta: torch.Tensor, weight: torch.Tensor,
                       probabilities=(0.1, 0.5, 0.9)) -> torch.Tensor:
    theta = torch.as_tensor(theta).double().cpu()
    weight = torch.as_tensor(weight).double().cpu()
    probabilities = torch.as_tensor(probabilities, dtype=torch.float64)
    output = torch.empty(len(probabilities), theta.shape[1], dtype=torch.float64)
    for dimension in range(theta.shape[1]):
        order = torch.argsort(theta[:, dimension])
        cdf = torch.cumsum(weight[order], dim=0)
        cdf = cdf / cdf[-1]
        selected = torch.searchsorted(cdf, probabilities).clamp_max(len(order) - 1)
        output[:, dimension] = theta[order[selected], dimension]
    return output


def importance_replicate_stability(results: Sequence[dict], *,
                                   max_mean_z=0.20,
                                   max_quantile_z=0.35) -> dict:
    """Pairwise weighted mean/q10/q50/q90 stability in pooled-SD units."""
    if len(results) < 2:
        raise ValueError("importance stability needs at least two replicates")
    summaries = []
    for result in results:
        theta = result["theta"].double()
        weight = result["normalized_weight"].double()
        mean = (theta * weight[:, None]).sum(0)
        variance = ((theta - mean) ** 2 * weight[:, None]).sum(0)
        summaries.append((mean, variance.sqrt().clamp_min(1e-12),
                          weighted_quantiles(theta, weight)))
    worst_mean = 0.0
    worst_quantile = 0.0
    pairs = []
    for left in range(len(summaries)):
        for right in range(left + 1, len(summaries)):
            scale = torch.sqrt(0.5 * (summaries[left][1] ** 2
                                      + summaries[right][1] ** 2))
            mean_z = (summaries[left][0] - summaries[right][0]).abs() / scale
            quantile_z = ((summaries[left][2] - summaries[right][2]).abs()
                          / scale[None, :])
            pair = {"left": left, "right": right,
                    "max_mean_z": float(mean_z.max()),
                    "max_quantile_z": float(quantile_z.max())}
            pairs.append(pair)
            worst_mean = max(worst_mean, pair["max_mean_z"])
            worst_quantile = max(worst_quantile, pair["max_quantile_z"])
    failures = []
    if worst_mean > max_mean_z:
        failures.append(
            f"replicate mean stability {worst_mean:.3f} > {max_mean_z:.3f}")
    if worst_quantile > max_quantile_z:
        failures.append(
            f"replicate quantile stability {worst_quantile:.3f} > "
            f"{max_quantile_z:.3f}")
    return {"max_mean_z": worst_mean, "max_quantile_z": worst_quantile,
            "pairs": pairs, "gate_passed": not failures,
            "failures": failures}


def combine_importance_results(results: Sequence[dict]) -> dict:
    """Pool equal deterministic-mixture replicates and renormalize exactly."""
    if not results:
        raise ValueError("no importance results to combine")
    alpha = [result["diagnostics"]["alpha_npe"] for result in results]
    if max(alpha) - min(alpha) > 1e-12:
        raise ValueError("cannot combine different proposal mixtures")
    keys = ("theta", "component", "log_q", "log_prior", "cost",
            "log_proposal", "log_weight")
    output = {key: torch.cat([result[key] for result in results])
              for key in keys}
    output["log_normalized_weight"] = (
        output["log_weight"] - torch.logsumexp(output["log_weight"], dim=0))
    output["normalized_weight"] = torch.exp(output["log_normalized_weight"])
    output["diagnostics"] = importance_diagnostics(
        output["log_weight"], output["normalized_weight"],
        beta=results[0]["diagnostics"]["beta"], alpha=alpha[0])
    output["diagnostics"]["n_replicates"] = len(results)
    return output


def gumbel_topk(log_normalized_weight: torch.Tensor, n_select: int, *,
                seed: int) -> torch.Tensor:
    """Probability-proportional sampling without replacement."""
    log_weight = torch.as_tensor(log_normalized_weight).double().cpu()
    if not 0 < n_select <= len(log_weight):
        raise ValueError("n_select must lie in [1,N]")
    generator = torch.Generator().manual_seed(int(seed))
    uniform = torch.rand(len(log_weight), generator=generator,
                         dtype=torch.float64).clamp_(1e-15, 1 - 1e-15)
    gumbel = -torch.log(-torch.log(uniform))
    return torch.topk(log_weight + gumbel, n_select).indices


def systematic_resample_shuffled(weight: torch.Tensor, n_samples: int, *,
                                 seed: int) -> torch.Tensor:
    """Systematic resampling followed by a required deterministic shuffle."""
    weight = torch.as_tensor(weight).double().cpu()
    weight = weight / weight.sum()
    generator = torch.Generator().manual_seed(int(seed))
    start = torch.rand((), generator=generator,
                       dtype=torch.float64) / n_samples
    positions = start + torch.arange(n_samples, dtype=torch.float64) / n_samples
    cdf = torch.cumsum(weight, dim=0)
    cdf[-1] = 1.0
    index = torch.searchsorted(cdf, positions)
    shuffle = torch.randperm(n_samples, generator=generator)
    return index[shuffle]


def beta_validation_record(truth, surrogate, member_sd, beta: float,
                           direct_mc_se=None) -> dict:
    """Direct-cost diagnostics in both cost and log-posterior units."""
    if beta <= 0:
        raise ValueError("beta must be positive")
    record = validation_record(truth, surrogate, member_sd)
    truth = np.asarray(truth, dtype=float)
    surrogate = np.asarray(surrogate, dtype=float)
    member_sd = np.asarray(member_sd, dtype=float)
    centered_error = ((surrogate - surrogate.mean())
                      - (truth - truth.mean()))
    log_target_error = float(beta) * centered_error
    record.update({
        "beta": float(beta),
        "beta_centered_rmse": float(np.sqrt(np.mean(log_target_error ** 2))),
        "beta_centered_abs_q95": float(
            np.quantile(np.abs(log_target_error), 0.95)),
        "beta_member_sd_mean": float(beta * member_sd.mean()),
        "beta_member_sd_max": float(beta * member_sd.max()),
    })
    if direct_mc_se is not None:
        direct_mc_se = np.asarray(direct_mc_se, dtype=float)
        if direct_mc_se.shape != truth.shape:
            raise ValueError("direct_mc_se does not align with validation rows")
        record.update(
            beta_direct_mc_se_q95=float(
                np.quantile(float(beta) * direct_mc_se, 0.95)),
            beta_direct_mc_se_mean=float(float(beta) * direct_mc_se.mean()))
    return record


def beta_validation_failures(
    record: dict,
    *,
    min_r=0.90,
    max_affine_nrmse=0.35,
    min_slope=0.90,
    max_slope=1.10,
    max_beta_centered_rmse=0.25,
    max_beta_centered_abs_q95=0.50,
    max_beta_member_sd=0.25,
    max_beta_direct_mc_se_q95=0.10,
) -> list[str]:
    """Fail closed when surrogate error can materially tilt this beta target."""
    failures = []
    required = ("pearson_r", "spearman_r", "slope", "affine_nrmse",
                "beta_centered_rmse", "beta_centered_abs_q95",
                "beta_member_sd_mean")
    if not all(np.isfinite(record[key]) for key in required):
        return ["non-finite beta-specific direct-cost diagnostics"]
    if record["pearson_r"] < min_r:
        failures.append(
            f"Pearson r {record['pearson_r']:.4f} < {min_r:.4f}")
    if record["spearman_r"] < min_r:
        failures.append(
            f"Spearman r {record['spearman_r']:.4f} < {min_r:.4f}")
    if record["affine_nrmse"] > max_affine_nrmse:
        failures.append(
            f"affine NRMSE {record['affine_nrmse']:.4f} > "
            f"{max_affine_nrmse:.4f}")
    if not min_slope <= record["slope"] <= max_slope:
        failures.append(
            f"slope {record['slope']:.4f} outside "
            f"[{min_slope:.4f},{max_slope:.4f}]")
    if record["beta_centered_rmse"] > max_beta_centered_rmse:
        failures.append(
            f"beta-scaled centered RMSE {record['beta_centered_rmse']:.4f} > "
            f"{max_beta_centered_rmse:.4f}")
    if record["beta_centered_abs_q95"] > max_beta_centered_abs_q95:
        failures.append(
            f"beta-scaled centered |error| q95 "
            f"{record['beta_centered_abs_q95']:.4f} > "
            f"{max_beta_centered_abs_q95:.4f}")
    if record["beta_member_sd_mean"] > max_beta_member_sd:
        failures.append(
            f"beta-scaled mean ensemble SD "
            f"{record['beta_member_sd_mean']:.4f} > {max_beta_member_sd:.4f}")
    if ("beta_direct_mc_se_q95" in record
            and record["beta_direct_mc_se_q95"] > max_beta_direct_mc_se_q95):
        failures.append(
            f"beta-scaled direct MC-SE q95 "
            f"{record['beta_direct_mc_se_q95']:.4f} > "
            f"{max_beta_direct_mc_se_q95:.4f}")
    return failures


def select_largest_contiguous_beta(records: Sequence[dict]) -> float | None:
    """Select the largest passing beta before the first failed rung.

    A high beta cannot be resurrected after a lower-beta posterior-region gate
    has failed: that disconnected pass is usually an MC accident or a distinct
    unsupported basin.
    """
    if not records:
        raise ValueError("beta ladder is empty")
    betas = [float(record["beta"]) for record in records]
    if any(not np.isfinite(beta) or beta <= 0 for beta in betas):
        raise ValueError("beta ladder must contain finite positive values")
    if betas != sorted(betas) or len(set(betas)) != len(betas):
        raise ValueError("beta ladder must be sorted and unique")
    selected = None
    for record in records:
        if not bool(record.get("gate_passed", False)):
            break
        selected = float(record["beta"])
    return selected


def save_model(model: AnchoredCostEnsemble, path: str | Path,
               metadata: dict | None = None) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save({"schema": "observation_anchored_ace_v1",
                "state": model.state_dict(), "config": model.config(),
                "metadata": metadata or {}}, temporary)
    temporary.replace(destination)
    return destination


def load_model(events, path: str | Path) -> tuple[AnchoredCostEnsemble, dict]:
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=False)
    if checkpoint.get("schema") != "observation_anchored_ace_v1":
        raise ValueError("not an observation-anchored ACE checkpoint")
    config = dict(checkpoint["config"])
    for key in ("target", "theta_input", "output", "refinement"):
        config.pop(key, None)
    model = AnchoredCostEnsemble(events, **config)
    model.load_state_dict(checkpoint["state"])
    model.eval()
    return model, checkpoint.get("metadata", {})
