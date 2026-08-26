"""Observation-local CRPS cost refinement for generalized Bayes.

This module deliberately does *not* implement a globally amortised cost.  It
learns the map theta -> sum_e CRPS_e(theta, x_o) for one fixed observation,
using fresh simulator ensembles at that observation.  It is therefore a
semi-amortised inference method: simulator work is reused across all MCMC
target evaluations for this x_o, but neither the surrogate nor its validation
can be transferred to another observation.

Only mean marginal polygon CRPS is used.  Events enter with equal weight and
polygons are averaged within event, matching the plain ACE target exactly.
"""
from __future__ import annotations

import copy
import hashlib
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .flows import ParamTransform


def tensor_sha256(value: torch.Tensor) -> str:
    array = value.detach().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def device_prior_log_prob(theta: torch.Tensor, bounds: dict, *,
                          laplace_scale=0.2) -> torch.Tensor:
    """Device-safe project prior density for arbitrary supported dimension."""
    logp = torch.zeros(theta.shape[0], device=theta.device, dtype=theta.dtype)
    bounded = set(int(key) for key in bounds)
    for index in range(theta.shape[1]):
        if index in bounded:
            lo, hi = bounds[index]
            lo_t = torch.as_tensor(lo, device=theta.device, dtype=theta.dtype)
            hi_t = torch.as_tensor(hi, device=theta.device, dtype=theta.dtype)
            inside = (theta[:, index] >= lo_t) & (theta[:, index] <= hi_t)
            constant = -torch.log(hi_t - lo_t)
            logp += torch.where(inside, constant,
                                torch.full_like(logp, -torch.inf))
        else:
            scale = torch.as_tensor(laplace_scale, device=theta.device,
                                    dtype=theta.dtype)
            logp += -theta[:, index].abs() / scale - torch.log(2 * scale)
    return logp


def _seg_sum(values: torch.Tensor, event_index: torch.Tensor,
             n_events: int) -> torch.Tensor:
    out = torch.zeros(values.shape[0], n_events, device=values.device,
                      dtype=values.dtype)
    return out.index_add_(1, event_index.to(values.device), values)


def per_event_crps(draws: torch.Tensor, observation: torch.Tensor,
                   event_index: torch.Tensor, n_events: int) -> torch.Tensor:
    """Unbiased ensemble CRPS, averaged over polygons within each event.

    Args:
        draws: ``(B, J, P)`` log(y+10) simulator draws.
        observation: ``(B, P)`` fixed targets (usually repeated x_o).
        event_index: event membership for the P polygon coordinates.

    Returns:
        ``(B, E)`` event scores.  Their unweighted sum is the plain target.
    """
    if draws.ndim != 3 or observation.ndim != 2:
        raise ValueError("draws/observation must have shapes (B,J,P)/(B,P)")
    batch, n_draws, n_poly = draws.shape
    if n_draws < 2:
        raise ValueError("an unbiased CRPS U-statistic needs at least two draws")
    if observation.shape != (batch, n_poly):
        raise ValueError(
            f"observation shape {tuple(observation.shape)} does not match "
            f"draws {tuple(draws.shape)}")
    if event_index.ndim != 1 or len(event_index) != n_poly:
        raise ValueError("event_index must contain one entry per polygon")
    counts = _seg_sum(torch.ones_like(observation), event_index,
                      n_events).clamp_min(1.0)
    # The sorted-ensemble identity evaluates the pair term in O(J log J), not
    # O(J^2): sum_{i<j}|x_j-x_i| = sum_k (2k-J+1)x_(k).  This matters for the
    # deliberately higher-J independent truth checks.
    cross_poly = (draws - observation[:, None, :]).abs().mean(dim=1)
    ordered = draws.sort(dim=1).values
    coefficient = (2 * torch.arange(n_draws, device=draws.device,
                                    dtype=draws.dtype) - n_draws + 1)
    pair_sum_poly = (ordered * coefficient[None, :, None]).sum(dim=1)
    pair_mean_poly = pair_sum_poly / (n_draws * (n_draws - 1) / 2)
    crps_poly = cross_poly - 0.5 * pair_mean_poly
    return _seg_sum(crps_poly, event_index, n_events) / counts


@torch.no_grad()
def simulate_cost_labels(simulator, theta: torch.Tensor,
                         observation_poly: torch.Tensor,
                         polygon_train_mask: torch.Tensor,
                         event_index: torch.Tensor, n_events: int, *,
                         n_draws: int, simulator_batch: int,
                         seed0: int, score_device=None) -> dict:
    """Generate fresh matched ensembles and exact plain-CRPS labels.

    A simulator call contains all J replicates for every theta in its chunk,
    so the U-statistic never combines different theta rows.  Every chunk uses
    an explicit, recorded seed.  Simulator and scoring devices are recorded in
    the result; the production driver requires CUDA unless explicitly running
    its CPU smoke mode.
    """
    theta = torch.as_tensor(theta).detach().cpu()
    observation_poly = torch.as_tensor(observation_poly).detach()
    if observation_poly.ndim == 2 and observation_poly.shape[0] == 1:
        observation_poly = observation_poly[0]
    if observation_poly.ndim != 1:
        raise ValueError("observation_poly must be a single polygon vector")
    if n_draws < 2:
        raise ValueError("n_draws must be at least two")
    if simulator_batch < 1:
        raise ValueError("simulator_batch must be positive")
    device = torch.device(score_device or getattr(simulator, "device", "cpu"))
    per_theta_batch = max(1, int(simulator_batch) // int(n_draws))
    event_index_d = event_index.to(device)
    observation_d = observation_poly.to(device)
    event_scores, seeds = [], []
    for lo in range(0, len(theta), per_theta_batch):
        th = theta[lo:lo + per_theta_batch]
        seed = int(seed0 + lo)
        seeds.append(seed)
        out = simulator.simulate(
            th.repeat_interleave(n_draws, dim=0), subset="All", seed=seed)
        batch = len(th)
        poly = out["poly"][:, polygon_train_mask].reshape(
            batch, n_draws, -1).to(device)
        event_scores.append(per_event_crps(
            poly, observation_d[None, :].expand(batch, -1),
            event_index_d, n_events).cpu())
    per_event = torch.cat(event_scores)
    return {
        "cost": per_event.sum(dim=1),
        "per_event": per_event,
        "n_theta": int(len(theta)),
        "n_draws": int(n_draws),
        "n_simulations": int(len(theta) * n_draws),
        "seed0": int(seed0),
        "chunk_seeds": seeds,
        "simulator_device": str(getattr(simulator, "device", "unknown")),
        "score_device": str(device),
    }


def _member(dim: int, width: int, depth: int) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Linear(dim, width), nn.SiLU()]
    for _ in range(max(depth - 1, 0)):
        layers.extend([nn.Linear(width, width), nn.SiLU()])
    layers.append(nn.Linear(width, 1))
    return nn.Sequential(*layers)


class LocalCostSurrogate(nn.Module):
    """Deep-ensemble scalar surrogate for one fixed observation's plain cost.

    The ensemble mean is the MCMC cost.  Transformed-theta and cost
    standardisation are fitted only on the supplied training design.
    ``context`` intentionally returns an empty tuple: this class is compatible
    with :class:`ace.GBIPosterior`, while making its observation-specific nature
    impossible to mistake for an x-conditioned global amortiser.
    """

    def __init__(self, dim: int, transform: ParamTransform, *, width=256,
                 depth=4, n_members=3, init_seed=0):
        super().__init__()
        if n_members < 1:
            raise ValueError("n_members must be positive")
        self.dim = int(dim)
        self.transform = transform
        self.width = int(width)
        self.depth = int(depth)
        self.n_members = int(n_members)
        with torch.random.fork_rng():
            torch.manual_seed(int(init_seed))
            self.members = nn.ModuleList([
                _member(self.dim, self.width, self.depth)
                for _ in range(self.n_members)
            ])
        self.register_buffer("z_mean", torch.zeros(self.dim))
        self.register_buffer("z_std", torch.ones(self.dim))
        self.register_buffer("cost_mean", torch.zeros(()))
        self.register_buffer("cost_std", torch.ones(()))
        self.observation_specific = True

    @torch.no_grad()
    def set_standardisation(self, theta_train: torch.Tensor,
                            cost_train: torch.Tensor):
        z, _ = self.transform.forward(theta_train)
        self.z_mean.copy_(z.mean(dim=0))
        self.z_std.copy_(z.std(dim=0).clamp_min(1e-4))
        self.cost_mean.copy_(cost_train.mean())
        self.cost_std.copy_(cost_train.std().clamp_min(1e-4))

    def _features(self, theta: torch.Tensor) -> torch.Tensor:
        z, _ = self.transform.forward(theta)
        return (z - self.z_mean) / self.z_std

    def member_cost(self, member: int, theta: torch.Tensor) -> torch.Tensor:
        standard = self.members[member](self._features(theta)).squeeze(-1)
        return standard * self.cost_std + self.cost_mean

    def member_costs(self, theta: torch.Tensor) -> torch.Tensor:
        features = self._features(theta)
        values = [m(features).squeeze(-1) for m in self.members]
        standard = torch.stack(values, dim=1)
        return standard * self.cost_std + self.cost_mean

    def forward(self, theta: torch.Tensor) -> torch.Tensor:
        return self.member_costs(theta).mean(dim=1)

    @torch.no_grad()
    def context(self, poly_x=None, event_x=None):
        return ()

    def total_cost(self, theta: torch.Tensor, ctx=(), weights=None):
        if weights is not None:
            raise ValueError("LocalCostSurrogate implements the plain target only")
        return self(theta)

    def config(self) -> dict:
        return {"dim": self.dim, "width": self.width, "depth": self.depth,
                "n_members": self.n_members,
                "observation_specific": True,
                "target": "sum of equal-event mean polygon CRPS at fixed x_o"}


def train_local_surrogate(model: LocalCostSurrogate,
                          theta_train: torch.Tensor, cost_train: torch.Tensor,
                          theta_val: torch.Tensor, cost_val: torch.Tensor, *,
                          device=None, batch=512, lr=5e-4,
                          max_epochs=300, patience=25, seed=0,
                          verbose=True) -> dict:
    """Train independent ensemble members with validation early stopping."""
    if len(theta_train) < 4 or len(theta_val) < 4:
        raise ValueError("local surrogate needs at least four train/val rows")
    if theta_train.shape[1] != model.dim or theta_val.shape[1] != model.dim:
        raise ValueError("theta dimension does not match local surrogate")
    cost_train = cost_train.flatten()
    cost_val = cost_val.flatten()
    model.set_standardisation(theta_train, cost_train)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(dev)
    theta_train_d, cost_train_d = theta_train.to(dev), cost_train.to(dev)
    theta_val_d, cost_val_d = theta_val.to(dev), cost_val.to(dev)
    histories = []

    for member_index, member in enumerate(model.members):
        member_seed = int(seed + 1009 * member_index)
        torch.manual_seed(member_seed)
        opt = torch.optim.AdamW(member.parameters(), lr=lr, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, factor=0.5, patience=7)
        best, best_state, bad = math.inf, None, 0
        train_curve, val_curve = [], []
        for epoch in range(max_epochs):
            member.train()
            start = time.time()
            order = torch.randperm(len(theta_train), device=dev)
            total, seen = 0.0, 0
            for lo in range(0, len(order), batch):
                idx = order[lo:lo + batch]
                pred = model.member_cost(member_index, theta_train_d[idx])
                loss = F.mse_loss(
                    (pred - model.cost_mean) / model.cost_std,
                    (cost_train_d[idx] - model.cost_mean) / model.cost_std)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(member.parameters(), 5.0)
                opt.step()
                total += loss.detach().item() * len(idx)
                seen += len(idx)
            train_loss = total / max(seen, 1)
            member.eval()
            with torch.no_grad():
                pred_val = model.member_cost(member_index, theta_val_d)
                val_loss = float(F.mse_loss(
                    (pred_val - model.cost_mean) / model.cost_std,
                    (cost_val_d - model.cost_mean) / model.cost_std))
            scheduler.step(val_loss)
            train_curve.append(train_loss)
            val_curve.append(val_loss)
            if val_loss < best - 1e-6:
                best, bad = val_loss, 0
                best_state = copy.deepcopy(member.state_dict())
            else:
                bad += 1
            if verbose and (epoch % 10 == 0 or bad >= patience):
                print(f"local member {member_index + 1}/{model.n_members} "
                      f"epoch {epoch:3d}: train {train_loss:.5f}, "
                      f"val {val_loss:.5f}, best {best:.5f}, bad {bad} "
                      f"[{time.time() - start:.1f}s]", flush=True)
            if bad >= patience:
                break
        if best_state is not None:
            member.load_state_dict(best_state)
        histories.append({"member": member_index, "seed": member_seed,
                          "best_val": float(best), "train": train_curve,
                          "val": val_curve, "epochs": len(train_curve)})
    model.eval()
    return {"members": histories,
            "best_val_mean": float(np.mean([h["best_val"] for h in histories]))}


@torch.no_grad()
def predict_cost(model: LocalCostSurrogate, theta: torch.Tensor, *,
                 device=None, batch=4096) -> tuple[np.ndarray, np.ndarray]:
    """Return ensemble-mean costs and between-member standard deviations."""
    dev = torch.device(device or next(model.parameters()).device)
    model.to(dev).eval()
    means, spreads = [], []
    for lo in range(0, len(theta), batch):
        values = model.member_costs(theta[lo:lo + batch].to(dev))
        means.append(values.mean(dim=1).cpu())
        spreads.append(values.std(dim=1, unbiased=False).cpu())
    return (torch.cat(means).double().numpy(),
            torch.cat(spreads).double().numpy())


def _hill_tail_index(log_weight: torch.Tensor) -> tuple[float, int]:
    """Hill estimate of the raw importance-weight upper-tail shape.

    This is not PSIS and is labelled accordingly.  It is a defensible warning
    diagnostic for catastrophic heavy tails: k >= 0.7 implies unstable weight
    variance under the conventional generalized-Pareto interpretation.
    """
    finite = log_weight[torch.isfinite(log_weight)].double()
    if len(finite) < 40:
        return float("nan"), 0
    tail_n = min(1000, max(20, int(0.20 * len(finite))), len(finite) - 1)
    ordered = torch.sort(finite, descending=True).values
    threshold = ordered[tail_n]
    estimate = (ordered[:tail_n] - threshold).mean()
    return float(estimate), int(tail_n)


def importance_diagnostics(log_weight: torch.Tensor,
                           normalized_weight: torch.Tensor) -> dict:
    log_weight = torch.as_tensor(log_weight).double().cpu()
    weight = torch.as_tensor(normalized_weight).double().cpu()
    finite = {
        "log_weight": bool(torch.isfinite(log_weight).all()),
        "normalized_weight": bool(torch.isfinite(weight).all()),
        "normalization": bool(torch.isfinite(weight.sum())),
    }
    ess = (float(1.0 / weight.square().sum())
           if finite["normalized_weight"] else float("nan"))
    hill_k, hill_tail_n = _hill_tail_index(log_weight)
    sorted_weight = torch.sort(weight, descending=True).values
    return {
        "n_candidates": int(len(weight)),
        "finite": finite,
        "weight_sum": float(weight.sum()),
        "ess": ess, "relative_ess": ess / max(len(weight), 1),
        "max_weight": float(weight.max()),
        "top10_weight": float(sorted_weight[:10].sum()),
        "top100_weight": float(sorted_weight[:100].sum()),
        "hill_k": hill_k, "hill_tail_n": hill_tail_n,
        "hill_note": "Hill upper-tail index; diagnostic only, not PSIS k",
        "log_weight_min": float(log_weight.min()),
        "log_weight_max": float(log_weight.max()),
        "log_weight_sha256": tensor_sha256(log_weight),
        "normalized_weight_sha256": tensor_sha256(weight),
    }


@torch.no_grad()
def deterministic_mixture_importance(
        q_theta: torch.Tensor, prior_theta: torch.Tensor, *,
        log_q_fn, log_prior_fn, cost_fn, beta: float,
        device=None, batch=4096) -> dict:
    """Balance-heuristic deterministic-mixture importance sampling.

    ``q_theta`` and ``prior_theta`` are fixed stratified samples from q and p.
    The denominator is the exact mixture using their realised proportions,

        m(theta) = alpha q(theta) + (1-alpha) p(theta),

    and the unnormalised target is p(theta) exp(-beta c(theta)).  All density
    and cost callbacks are evaluated in batches on ``device``.  Returned raw
    arrays remain on CPU for auditability and resampling.
    """
    q_theta = torch.as_tensor(q_theta).detach().cpu()
    prior_theta = torch.as_tensor(prior_theta).detach().cpu()
    if q_theta.ndim != 2 or prior_theta.ndim != 2:
        raise ValueError("q/prior samples must be matrices")
    if q_theta.shape[1] != prior_theta.shape[1]:
        raise ValueError("q/prior proposal dimensions differ")
    n_q, n_prior = len(q_theta), len(prior_theta)
    n_total = n_q + n_prior
    if n_q < 1 or n_prior < 1:
        raise ValueError("deterministic mixture requires both q and prior rows")
    if beta <= 0:
        raise ValueError("beta must be positive")
    alpha = n_q / n_total
    theta = torch.cat((q_theta, prior_theta))
    component = torch.cat((torch.ones(n_q, dtype=torch.int8),
                           torch.zeros(n_prior, dtype=torch.int8)))
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    log_q, log_prior, cost = [], [], []
    for lo in range(0, n_total, batch):
        th = theta[lo:lo + batch].to(dev)
        log_q.append(torch.as_tensor(log_q_fn(th)).detach().cpu())
        log_prior.append(torch.as_tensor(log_prior_fn(th)).detach().cpu())
        cost.append(torch.as_tensor(cost_fn(th)).detach().cpu())
    log_q = torch.cat(log_q).double()
    log_prior = torch.cat(log_prior).double()
    cost = torch.cat(cost).double()
    if log_q.shape != (n_total,) or log_prior.shape != (n_total,) \
            or cost.shape != (n_total,):
        raise ValueError("log-density/cost callbacks must return one value per row")
    log_proposal = torch.logaddexp(
        math.log(alpha) + log_q,
        math.log1p(-alpha) + log_prior)
    log_target = log_prior - float(beta) * cost
    log_weight = log_target - log_proposal
    if torch.isfinite(log_weight).any():
        log_normalized_weight = log_weight - torch.logsumexp(log_weight, dim=0)
        normalized_weight = torch.exp(log_normalized_weight)
    else:
        log_normalized_weight = torch.full_like(log_weight, -torch.inf)
        normalized_weight = torch.full_like(log_weight, float("nan"))
    diagnostics = importance_diagnostics(log_weight, normalized_weight)
    diagnostics.update({
        "alpha_npe": float(alpha), "n_npe": int(n_q),
        "n_prior": int(n_prior), "beta": float(beta),
        "device": str(dev), "balance_heuristic": True,
        "theta_sha256": tensor_sha256(theta),
        "component_sha256": tensor_sha256(component),
        "log_q_sha256": tensor_sha256(log_q),
        "log_prior_sha256": tensor_sha256(log_prior),
        "cost_sha256": tensor_sha256(cost),
        "log_proposal_sha256": tensor_sha256(log_proposal),
        "log_target_sha256": tensor_sha256(log_target),
    })
    return {
        "theta": theta, "component": component,
        "log_q": log_q, "log_prior": log_prior,
        "cost": cost, "log_proposal": log_proposal,
        "log_target": log_target, "log_weight": log_weight,
        "log_normalized_weight": log_normalized_weight,
        "normalized_weight": normalized_weight,
        "diagnostics": diagnostics,
    }


def importance_failures(diagnostics: dict, *, min_ess: float,
                        min_relative_ess: float, max_weight: float,
                        max_hill_k: float, label="importance") -> list[str]:
    failures = []
    if not all(diagnostics["finite"].values()):
        failures.append(f"{label}: non-finite weights or normalization")
        return failures
    if not abs(diagnostics["weight_sum"] - 1.0) <= 1e-8:
        failures.append(
            f"{label}: normalized weights sum to {diagnostics['weight_sum']:.12g}")
    if diagnostics["ess"] < min_ess:
        failures.append(
            f"{label}: ESS {diagnostics['ess']:.1f} < {min_ess:.1f}")
    if diagnostics["relative_ess"] < min_relative_ess:
        failures.append(
            f"{label}: relative ESS {diagnostics['relative_ess']:.4f} < "
            f"{min_relative_ess:.4f}")
    if diagnostics["max_weight"] > max_weight:
        failures.append(
            f"{label}: max normalized weight {diagnostics['max_weight']:.6f} > "
            f"{max_weight:.6f}")
    if (not np.isfinite(diagnostics["hill_k"])
            or diagnostics["hill_k"] > max_hill_k):
        failures.append(
            f"{label}: Hill tail index {diagnostics['hill_k']:.4f} > "
            f"{max_hill_k:.4f} or non-finite")
    return failures


def combine_importance_results(results: list[dict]) -> dict:
    """Pool equal-proposal deterministic-mixture replicates exactly."""
    if len(results) < 1:
        raise ValueError("no importance results to combine")
    alpha = [r["diagnostics"]["alpha_npe"] for r in results]
    if max(alpha) - min(alpha) > 1e-12:
        raise ValueError("cannot pool replicates with different proposal mixtures")
    keys = ("theta", "component", "log_q", "log_prior", "cost",
            "log_proposal", "log_target", "log_weight")
    combined = {key: torch.cat([r[key] for r in results]) for key in keys}
    log_weight = combined["log_weight"]
    combined["log_normalized_weight"] = (
        log_weight - torch.logsumexp(log_weight, dim=0))
    combined["normalized_weight"] = torch.exp(
        combined["log_normalized_weight"])
    combined["diagnostics"] = importance_diagnostics(
        combined["log_weight"], combined["normalized_weight"])
    combined["diagnostics"].update({
        "n_replicates": len(results),
        "alpha_npe": alpha[0],
        "pooled_equal_proposal_replicates": True,
        "theta_sha256": tensor_sha256(combined["theta"]),
        "component_sha256": tensor_sha256(combined["component"]),
        "log_q_sha256": tensor_sha256(combined["log_q"]),
        "log_prior_sha256": tensor_sha256(combined["log_prior"]),
        "cost_sha256": tensor_sha256(combined["cost"]),
        "log_proposal_sha256": tensor_sha256(combined["log_proposal"]),
        "log_target_sha256": tensor_sha256(combined["log_target"]),
    })
    return combined


def gumbel_topk_without_replacement(log_normalized_weight: torch.Tensor,
                                    n_select: int, *, seed: int,
                                    shuffle_seed: int) -> tuple[torch.Tensor, dict]:
    """PPS sampling without replacement via the Gumbel-top-k construction."""
    log_weight = torch.as_tensor(log_normalized_weight).double().cpu()
    if not 0 < n_select <= len(log_weight):
        raise ValueError("n_select must be in [1, number of proposal rows]")
    generator = torch.Generator().manual_seed(int(seed))
    uniform = torch.rand(len(log_weight), generator=generator,
                         dtype=torch.float64).clamp_(1e-15, 1 - 1e-15)
    gumbel = -torch.log(-torch.log(uniform))
    selected = torch.topk(log_weight + gumbel, n_select).indices
    shuffle = torch.randperm(
        n_select, generator=torch.Generator().manual_seed(int(shuffle_seed)))
    selected = selected[shuffle]
    return selected, {
        "method": "Gumbel-top-k PPS without replacement, then random split shuffle",
        "seed": int(seed), "shuffle_seed": int(shuffle_seed),
        "n_selected": int(n_select), "unique": int(selected.unique().numel()),
        "selected_index_sha256": tensor_sha256(selected),
    }


def diverse_low_cost_quantile_indices(cost: torch.Tensor,
                                      features: torch.Tensor,
                                      n_select: int, *,
                                      low_fraction=0.20,
                                      n_cost_bins=8) -> tuple[torch.Tensor, dict]:
    """Deterministic active-learning design, explicitly not posterior sampling.

    The lowest-surrogate-cost ``low_fraction`` of a proposal pool is split into
    contiguous cost-rank bins.  Each bin contributes an equal quota selected at
    evenly spaced quantiles of a rotating transformed-theta coordinate.  This
    buys labels across the entire suspected low-cost basin while preventing a
    single boundary point or one parameter direction from filling the design.
    Bins are disjoint, so selected rows are unique by construction.
    """
    cost = torch.as_tensor(cost).double().cpu().flatten()
    features = torch.as_tensor(features).double().cpu()
    if features.ndim != 2 or len(features) != len(cost):
        raise ValueError("features must be (N,D) aligned with cost")
    if not torch.isfinite(cost).all() or not torch.isfinite(features).all():
        raise ValueError("active-learning cost/features contain non-finite values")
    if not 0 < low_fraction <= 1:
        raise ValueError("low_fraction must lie in (0,1]")
    if not 0 < n_select <= len(cost):
        raise ValueError("n_select must lie in [1,N]")
    if n_cost_bins < 1:
        raise ValueError("n_cost_bins must be positive")
    low_count = max(n_select, int(math.ceil(len(cost) * low_fraction)))
    low_count = min(low_count, len(cost))
    low_index = torch.argsort(cost, stable=True)[:low_count]
    n_bins = min(int(n_cost_bins), n_select, low_count)
    bin_edges = torch.div(torch.arange(n_bins + 1) * low_count, n_bins,
                          rounding_mode="floor")
    base_quota, extra = divmod(n_select, n_bins)
    bin_sizes = [int(bin_edges[i + 1] - bin_edges[i])
                 for i in range(n_bins)]
    quotas = [base_quota] * n_bins
    # Put remainder rows only in bins with capacity.  Floor-spaced rank bins
    # can be one row smaller at the start (e.g. 3 rows / 2 bins), so assigning
    # every remainder to the first bin would incorrectly demand duplicates.
    for bin_index in range(n_bins):
        if extra and quotas[bin_index] < bin_sizes[bin_index]:
            quotas[bin_index] += 1
            extra -= 1
    if extra:
        raise RuntimeError("unable to allocate active-selection bin quotas")
    selected, bins = [], []
    for bin_index in range(n_bins):
        start, stop = int(bin_edges[bin_index]), int(bin_edges[bin_index + 1])
        candidates = low_index[start:stop]
        quota = quotas[bin_index]
        if quota > len(candidates):
            raise ValueError("cost-bin quota exceeds available unique candidates")
        dimension = bin_index % features.shape[1]
        ordered = candidates[
            torch.argsort(features[candidates, dimension], stable=True)]
        # Midpoint quantiles are unique whenever quota <= bin size.
        positions = torch.floor(
            (torch.arange(quota, dtype=torch.float64) + 0.5)
            * len(ordered) / quota).long().clamp_max(len(ordered) - 1)
        chosen = ordered[positions]
        selected.append(chosen)
        bins.append({
            "bin": int(bin_index), "cost_rank_start": start,
            "cost_rank_stop": stop, "quota": int(quota),
            "spread_dimension": int(dimension),
            "candidate_cost_min": float(cost[candidates].min()),
            "candidate_cost_max": float(cost[candidates].max()),
            "selected_cost_min": float(cost[chosen].min()),
            "selected_cost_max": float(cost[chosen].max()),
        })
    index = torch.cat(selected)
    if len(index) != n_select or index.unique().numel() != n_select:
        raise RuntimeError("active quantile-spread selection lost exact uniqueness")
    chosen_features = features[index]
    low_features = features[low_index]
    return index, {
        "method": ("Bayesian-optimization-style deterministic diverse low-"
                   "surrogate-cost quantile spread; NOT posterior sampling"),
        "n_candidates": int(len(cost)), "n_low_cost": int(low_count),
        "low_fraction_requested": float(low_fraction),
        "low_fraction_realized": float(low_count / len(cost)),
        "n_selected": int(len(index)), "unique": int(index.unique().numel()),
        "n_cost_bins": int(n_bins), "covered_cost_bins": len(bins),
        "low_cost_cutoff": float(cost[low_index[-1]]),
        "candidate_cost_range": [float(cost.min()), float(cost.max())],
        "low_cost_range": [float(cost[low_index].min()),
                           float(cost[low_index].max())],
        "selected_cost_range": [float(cost[index].min()),
                                float(cost[index].max())],
        "low_feature_min": low_features.min(dim=0).values.tolist(),
        "low_feature_max": low_features.max(dim=0).values.tolist(),
        "selected_feature_min": chosen_features.min(dim=0).values.tolist(),
        "selected_feature_max": chosen_features.max(dim=0).values.tolist(),
        "bins": bins,
        "selected_index_sha256": tensor_sha256(index),
    }


def systematic_resample(normalized_weight: torch.Tensor, n_samples: int, *,
                        seed: int) -> tuple[torch.Tensor, dict]:
    """Exact-size systematic resampling indices from normalized weights."""
    weight = torch.as_tensor(normalized_weight).double().cpu()
    if n_samples < 1 or not torch.isfinite(weight).all() or weight.sum() <= 0:
        raise ValueError("invalid weights or requested sample count")
    weight = weight / weight.sum()
    generator = torch.Generator().manual_seed(int(seed))
    start = torch.rand((), generator=generator, dtype=torch.float64) / n_samples
    positions = start + torch.arange(n_samples, dtype=torch.float64) / n_samples
    cdf = torch.cumsum(weight, dim=0)
    cdf[-1] = 1.0
    index = torch.searchsorted(cdf, positions, right=False)
    return index, {
        "method": "systematic resampling", "seed": int(seed),
        "requested": int(n_samples), "actual": int(len(index)),
        "unique_source_rows": int(index.unique().numel()),
        "index_sha256": tensor_sha256(index),
    }


def _weighted_quantiles(theta: torch.Tensor, weight: torch.Tensor,
                        probabilities=(0.1, 0.5, 0.9)) -> torch.Tensor:
    theta = theta.double().cpu()
    weight = weight.double().cpu()
    output = torch.empty(len(probabilities), theta.shape[1], dtype=torch.float64)
    probs = torch.as_tensor(probabilities, dtype=torch.float64)
    for dimension in range(theta.shape[1]):
        order = torch.argsort(theta[:, dimension])
        cdf = torch.cumsum(weight[order], dim=0)
        cdf = cdf / cdf[-1]
        index = torch.searchsorted(cdf, probs).clamp_max(len(order) - 1)
        output[:, dimension] = theta[order[index], dimension]
    return output


def importance_replicate_stability(results: list[dict], parameter_names, *,
                                   max_mean_z=0.15,
                                   max_quantile_z=0.25) -> dict:
    """Pairwise weighted mean/quantile stability normalized by pooled SD."""
    if len(results) < 2:
        raise ValueError("at least two independent proposal replicates are required")
    nonfinite = [index for index, result in enumerate(results)
                 if (not torch.isfinite(result["theta"]).all()
                     or not torch.isfinite(
                         result["normalized_weight"]).all())]
    if nonfinite:
        failure = f"non-finite theta/weights in replicates {nonfinite}"
        return {
            "n_replicates": len(results),
            "probabilities": [0.1, 0.5, 0.9],
            "max_mean_z": float("nan"),
            "max_quantile_z": float("nan"),
            "thresholds": {"max_mean_z": float(max_mean_z),
                           "max_quantile_z": float(max_quantile_z)},
            "pairs": [], "replicate_summaries": [],
            "gate_passed": False, "failures": [failure],
        }
    summaries = []
    for result in results:
        theta = result["theta"].double()
        weight = result["normalized_weight"].double()
        mean = (theta * weight[:, None]).sum(dim=0)
        variance = ((theta - mean) ** 2 * weight[:, None]).sum(dim=0)
        summaries.append({"mean": mean, "sd": variance.sqrt().clamp_min(1e-12),
                          "quantiles": _weighted_quantiles(theta, weight)})
    worst_mean = (-1.0, None)
    worst_quantile = (-1.0, None)
    pairs = []
    names = list(parameter_names)
    for left in range(len(summaries)):
        for right in range(left + 1, len(summaries)):
            scale = torch.sqrt(0.5 * (summaries[left]["sd"] ** 2
                                      + summaries[right]["sd"] ** 2))
            mean_z = (summaries[left]["mean"]
                      - summaries[right]["mean"]).abs() / scale
            quantile_z = (summaries[left]["quantiles"]
                          - summaries[right]["quantiles"]).abs() / scale[None, :]
            mean_max = float(mean_z.max())
            quantile_max = float(quantile_z.max())
            mean_dim = int(mean_z.argmax())
            flat = int(quantile_z.argmax())
            quantile_index = flat // quantile_z.shape[1]
            quantile_dim = flat % quantile_z.shape[1]
            pairs.append({
                "left": left, "right": right,
                "max_mean_z": mean_max,
                "max_mean_parameter": names[mean_dim],
                "max_quantile_z": quantile_max,
                "max_quantile_probability": [0.1, 0.5, 0.9][quantile_index],
                "max_quantile_parameter": names[quantile_dim],
            })
            if mean_max > worst_mean[0]:
                worst_mean = (mean_max, pairs[-1])
            if quantile_max > worst_quantile[0]:
                worst_quantile = (quantile_max, pairs[-1])
    failures = []
    if worst_mean[0] > max_mean_z:
        failures.append(
            f"replicate mean stability {worst_mean[0]:.4f} > {max_mean_z:.4f}")
    if worst_quantile[0] > max_quantile_z:
        failures.append(
            f"replicate quantile stability {worst_quantile[0]:.4f} > "
            f"{max_quantile_z:.4f}")
    return {
        "n_replicates": len(results),
        "probabilities": [0.1, 0.5, 0.9],
        "max_mean_z": worst_mean[0],
        "max_quantile_z": worst_quantile[0],
        "thresholds": {"max_mean_z": float(max_mean_z),
                       "max_quantile_z": float(max_quantile_z)},
        "pairs": pairs,
        "replicate_summaries": [{
            "mean": value["mean"].tolist(), "sd": value["sd"].tolist(),
            "quantiles": value["quantiles"].tolist()}
            for value in summaries],
        "gate_passed": not failures, "failures": failures,
    }


def _average_rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and values[order[j]] == values[order[i]]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1)
        i = j
    return ranks


def validation_record(truth, surrogate, member_sd=None) -> dict:
    """Affine and rank diagnostics for direct cost versus its surrogate."""
    truth = np.asarray(truth, dtype=float)
    surrogate = np.asarray(surrogate, dtype=float)
    if truth.ndim != 1 or surrogate.shape != truth.shape or len(truth) < 4:
        raise ValueError("validation requires matching 1-D arrays with >=4 rows")
    slope, intercept = np.polyfit(truth, surrogate, 1)
    affine = intercept + slope * truth
    scale = float(np.std(truth, ddof=1))
    rmse = float(np.sqrt(np.mean((surrogate - truth) ** 2)))
    affine_rmse = float(np.sqrt(np.mean((surrogate - affine) ** 2)))
    record = {
        "n": int(len(truth)),
        "pearson_r": float(np.corrcoef(truth, surrogate)[0, 1]),
        "spearman_r": float(np.corrcoef(_average_rank(truth),
                                         _average_rank(surrogate))[0, 1]),
        "slope": float(slope), "intercept": float(intercept),
        "rmse": rmse, "nrmse": rmse / max(scale, 1e-12),
        "affine_rmse": affine_rmse,
        "affine_nrmse": affine_rmse / max(scale, 1e-12),
        "truth_mean": float(np.mean(truth)), "truth_sd": scale,
        "surrogate_mean": float(np.mean(surrogate)),
    }
    if member_sd is not None:
        member_sd = np.asarray(member_sd, dtype=float)
        if member_sd.shape != truth.shape:
            raise ValueError("member_sd shape does not match validation rows")
        record.update(member_sd_mean=float(member_sd.mean()),
                      member_sd_max=float(member_sd.max()))
    return record


def validation_failures(record: dict, *, label: str, min_r: float,
                        max_affine_nrmse: float) -> list[str]:
    failures = []
    keys = ("pearson_r", "spearman_r", "slope", "intercept",
            "affine_nrmse")
    if not all(np.isfinite(record[k]) for k in keys):
        failures.append(f"{label}: non-finite direct-cost diagnostics")
    else:
        if record["pearson_r"] < min_r:
            failures.append(
                f"{label}: Pearson r {record['pearson_r']:.4f} < {min_r:.4f}")
        if record["affine_nrmse"] > max_affine_nrmse:
            failures.append(
                f"{label}: affine NRMSE {record['affine_nrmse']:.4f} > "
                f"{max_affine_nrmse:.4f}")
    return failures


def mcmc_diagnostic_record(result: dict, parameter_names, *,
                           max_rhat=1.05, min_ess=400.0,
                           warn_ess=1000.0) -> dict:
    """JSON-safe split-Rhat/ESS/acceptance diagnostics with hard gates."""
    chains = torch.as_tensor(result["chains"])
    rhat = torch.as_tensor(result["rhat"], dtype=torch.float64)
    effective = torch.as_tensor(result["ess"], dtype=torch.float64)
    acceptance = torch.as_tensor(result["acceptance_by_chain"],
                                 dtype=torch.float64)
    names = list(parameter_names[:rhat.numel()])
    names += [f"theta_{i}" for i in range(len(names), rhat.numel())]
    finite = {
        "chains": bool(torch.isfinite(chains).all()),
        "rhat": bool(torch.isfinite(rhat).all()),
        "ess": bool(torch.isfinite(effective).all()),
        "acceptance": bool(torch.isfinite(acceptance).all()),
        "step_size": bool(np.isfinite(result["final_step_size"])),
    }
    failures, warnings = [], []
    bad = [name for name, ok in finite.items() if not ok]
    if bad:
        failures.append("non-finite " + ", ".join(bad))
    rhat_max = float(rhat.max()) if finite["rhat"] else float("nan")
    ess_min = float(effective.min()) if finite["ess"] else float("nan")
    if finite["rhat"] and rhat_max > max_rhat:
        i = int(rhat.argmax())
        failures.append(
            f"max split-Rhat {rhat_max:.4f} for {names[i]} > {max_rhat:.4f}")
    if finite["ess"] and ess_min < min_ess:
        i = int(effective.argmin())
        failures.append(f"minimum ESS {ess_min:.1f} for {names[i]} < {min_ess:.1f}")
    elif finite["ess"] and ess_min < warn_ess:
        i = int(effective.argmin())
        warnings.append(
            f"minimum ESS {ess_min:.1f} for {names[i]} < {warn_ess:.1f}")
    acceptance_mean = (float(acceptance.mean()) if finite["acceptance"]
                       else float("nan"))
    if finite["acceptance"] and not 0.05 <= acceptance_mean <= 0.80:
        warnings.append(
            f"post-warmup acceptance {acceptance_mean:.3f} outside [0.05, 0.80]")
    return {
        "device": result["device"],
        "requested_draws": result["requested_draws"],
        "actual_draws": result["actual_draws"],
        "diagnostic_draws": result["diagnostic_draws"],
        "n_chains": result["n_chains"],
        "draws_per_chain": result["draws_per_chain"],
        "burn": result["burn"], "thin": result["thin"],
        "n_iter": result["n_iter"],
        "post_warmup_proposals_per_chain":
            result["post_warmup_proposals_per_chain"],
        "acceptance_mean": acceptance_mean,
        "acceptance_min": (float(acceptance.min())
                           if finite["acceptance"] else float("nan")),
        "acceptance_max": (float(acceptance.max())
                           if finite["acceptance"] else float("nan")),
        "final_step_size": result["final_step_size"],
        "rhat_max": rhat_max,
        "rhat_median": float(rhat.median()) if finite["rhat"] else float("nan"),
        "ess_min": ess_min,
        "ess_median": (float(effective.median())
                       if finite["ess"] else float("nan")),
        "rhat_by_parameter": rhat.tolist(),
        "ess_by_parameter": effective.tolist(),
        "parameter_names": names,
        "acceptance_by_chain": acceptance.tolist(),
        "initialization": result.get("initialization"),
        "finite": finite,
        "thresholds": {"max_rhat": float(max_rhat),
                       "min_ess": float(min_ess),
                       "warn_ess": float(warn_ess)},
        "gate_passed": not failures,
        "failures": failures, "warnings": warnings,
    }
